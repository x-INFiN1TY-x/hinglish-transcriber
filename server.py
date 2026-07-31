#!/usr/bin/env python3
"""
server.py — persistent transcription daemon.

Loads the Whisper model ONCE and serves transcription jobs over a TCP loopback
socket, eliminating the per-run model-load cost. Implements the design agreed
when resolving the LLD's CRITICAL blockers:

  * C-1/C-2  Synchronous, connection-scoped delivery. Each accepted connection
             runs in its own thread; a transcribe request becomes a Job carrying
             a PRIVATE result_queue (never the raw socket). The single worker
             thread — which exclusively owns the resident model — puts the
             result on that queue; the acceptor thread writes it back to its own
             socket. Sockets never cross threads.
  * C-3      Path allowlist: requested paths are realpath-resolved, must be an
             existing regular file, and must live under an allowed directory
             (home dir by default; extend with --allow-dir).
  * H-2      pid/port/token files are written AFTER binding but BEFORE warmup.
  * H-3      Graceful shutdown: stop accepting, drain the queue, join the worker.
  * H-4      Bounded queue; put_nowait → BUSY (atomic, no TOCTOU).
  * H-5      Per-connection recv timeout + 1 MB request cap.
  * Auth     127.0.0.1-only bind + secrets.token_hex(32), compared with
             hmac.compare_digest. Ping/status/shutdown need a valid token too.

Security note: this is a LOCAL, loopback-only, token-authenticated endpoint. It
is not network-exposed. The path allowlist is defence-in-depth (the daemon runs
as the invoking user).
"""

import argparse
import hmac
import os
import queue
import secrets
import signal
import socket
import sys
import threading

import formats
import protocol as P
from engine import DEFAULT_MODEL_ID, ModelLoadError, TranscriberEngine

_SENTINEL = object()  # queue marker that tells the worker to stop


class Job:
    """A unit of work handed to the worker. Carries a private result queue so the
    worker never touches the client socket (resolves blocker C-1)."""

    __slots__ = ("path", "options", "result_queue")

    def __init__(self, path, options):
        self.path = path
        self.options = options or {}
        self.result_queue = queue.Queue(maxsize=1)


class TranscriptionServer:
    def __init__(
        self,
        engine,
        host="127.0.0.1",
        preferred_port=18764,
        max_queue=8,
        allow_dirs=None,
        recv_timeout=30.0,
    ):
        self.engine = engine
        self.host = host
        self.preferred_port = preferred_port
        self.recv_timeout = recv_timeout
        self.token = secrets.token_hex(32)
        self.work_queue = queue.Queue(maxsize=max_queue)
        self._shutdown = threading.Event()
        self._sock = None
        self.port = None
        # Allowlist: realpath'd home dir plus any user-supplied directories.
        dirs = [os.path.expanduser("~")] + list(allow_dirs or [])
        self.allow_dirs = [os.path.realpath(os.path.expanduser(d)) for d in dirs]

    # ── lifecycle ────────────────────────────────────────────────────────────
    def _bind(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((self.host, self.preferred_port))
        except OSError:
            s.bind((self.host, 0))  # fall back to an ephemeral port (race-free)
        s.listen(16)
        s.settimeout(1.0)  # so accept() periodically checks the shutdown flag
        self._sock = s
        self.port = s.getsockname()[1]

    def _write_state(self):
        d = P.state_dir()
        os.makedirs(d, exist_ok=True)
        # token first, 0600, before anything advertises the port
        tf = P.token_file()
        fd = os.open(tf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(self.token)
        with open(P.port_file(), "w") as f:
            f.write(str(self.port))
        with open(P.pid_file(), "w") as f:
            f.write(str(os.getpid()))

    def _cleanup_state(self):
        for path in (P.pid_file(), P.port_file(), P.token_file()):
            try:
                os.remove(path)
            except OSError:
                pass

    def run(self):
        self._bind()
        self._write_state()  # H-2: advertise BEFORE the (slow) warmup
        print(f"[daemon] listening on {self.host}:{self.port} (pid {os.getpid()})")
        print(f"[daemon] state dir: {P.state_dir()}")

        worker = threading.Thread(target=self._worker_loop, name="worker", daemon=True)
        worker.start()

        # Signal handlers only register on the main thread; under tests the
        # server may run in a worker thread, so tolerate ValueError.
        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: self._shutdown.set())
        except ValueError:
            pass

        try:
            while not self._shutdown.is_set():
                try:
                    conn, _ = self._sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(
                    target=self._handle_conn, args=(conn,), daemon=True
                ).start()
        finally:
            self._shutdown.set()
            try:
                self._sock.close()
            except OSError:
                pass
            self.work_queue.put(_SENTINEL)  # drain then stop
            worker.join(timeout=60)
            self._cleanup_state()
            print("[daemon] stopped")

    # ── worker (owns the resident model) ──────────────────────────────────────
    def _worker_loop(self):
        try:
            self.engine.load()  # warm the model once
            print("[daemon] model warmed; ready")
        except ModelLoadError as e:
            print(f"[daemon] FATAL: {e}", file=sys.stderr)
            self._shutdown.set()
            try:
                self._sock.close()
            except OSError:
                pass
            return
        while True:
            job = self.work_queue.get()
            if job is _SENTINEL:
                break
            try:
                result = self.engine.transcribe(
                    job.path,
                    output=job.options.get("output"),
                    prompt=job.options.get("prompt"),
                    output_formats=formats.parse_formats(job.options.get("formats")),
                )
                job.result_queue.put(("ok", result))
            except Exception as e:  # deliver failure to the waiting acceptor
                job.result_queue.put(("error", e))

    # ── per-connection handler ────────────────────────────────────────────────
    def _handle_conn(self, conn):
        conn.settimeout(self.recv_timeout)
        try:
            try:
                req = P.recv_message(conn)
                P.validate_request(req)
                self._check_token(req.get("token", ""))
            except P.ProtocolError as e:
                P.send(conn, P.error_response(_req_id(None), e.code, e.message))
                return

            req_id = req.get("id")
            cmd = req["cmd"]

            if cmd == P.CMD_PING:
                P.send(
                    conn,
                    P.make_response(
                        req_id, P.STATUS_OK, pong=True, ready=self.engine.loaded
                    ),
                )
            elif cmd == P.CMD_STATUS:
                P.send(
                    conn,
                    P.make_response(
                        req_id,
                        P.STATUS_OK,
                        ready=self.engine.loaded,
                        queue_size=self.work_queue.qsize(),
                        model=self.engine.model_id,
                        device=self.engine.device,
                    ),
                )
            elif cmd == P.CMD_SHUTDOWN:
                P.send(conn, P.make_response(req_id, P.STATUS_OK, stopping=True))
                self._shutdown.set()
                try:
                    self._sock.close()
                except OSError:
                    pass
            elif cmd == P.CMD_TRANSCRIBE:
                self._handle_transcribe(conn, req_id, req)
        except (OSError, P.ProtocolError):
            pass  # client vanished / bad frame after validation — nothing to do
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _handle_transcribe(self, conn, req_id, req):
        try:
            path = self._validate_path(req["path"])
        except P.ProtocolError as e:
            P.send(conn, P.error_response(req_id, e.code, e.message))
            return

        job = Job(path, req.get("options"))
        try:
            self.work_queue.put_nowait(job)  # H-4: atomic; raises Full if saturated
        except queue.Full:
            P.send(
                conn,
                P.make_response(
                    req_id,
                    P.STATUS_BUSY,
                    error={"code": P.ERR_BUSY, "message": "server busy; try again"},
                ),
            )
            return

        status, payload = job.result_queue.get()  # block until the worker finishes
        if status == "ok":
            P.send(
                conn,
                P.make_response(
                    req_id,
                    P.STATUS_OK,
                    text=payload["text"],
                    segments=payload["segments"],
                    timing=payload["timing"],
                    output_path=payload["output_path"],
                    output_paths=payload.get("output_paths"),
                    n_segments=payload["n_segments"],
                ),
            )
        else:
            code = (
                P.ERR_INTERNAL
                if not isinstance(payload, ModelLoadError)
                else "model_load"
            )
            P.send(conn, P.error_response(req_id, code, str(payload)))

    # ── helpers ───────────────────────────────────────────────────────────────
    def _check_token(self, token):
        if not hmac.compare_digest(str(token), self.token):
            raise P.ProtocolError(P.ERR_BAD_TOKEN, "invalid or missing token")

    def _validate_path(self, path):
        """Resolve + allowlist-check (blocker C-3)."""
        if not isinstance(path, str) or not path:
            raise P.ProtocolError(P.ERR_BAD_PATH, "path must be a non-empty string")
        real = os.path.realpath(os.path.expanduser(path))
        if not os.path.isfile(real):
            raise P.ProtocolError(P.ERR_BAD_PATH, f"not a regular file: {path}")
        if not any(_within(real, base) for base in self.allow_dirs):
            raise P.ProtocolError(
                P.ERR_BAD_PATH, "path is outside the allowed directories"
            )
        return real


def _within(path, base):
    try:
        return os.path.commonpath([path, base]) == base
    except ValueError:  # different drives on Windows, etc.
        return False


def _req_id(x):
    return x if x else "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Hinglish Transcriber daemon.")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (loopback only).")
    ap.add_argument("--port", type=int, default=18764, help="Preferred port.")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--prompt", default=None, help="Domain prompt string or .txt path.")
    ap.add_argument("--corrections", default=None, help="Correction dictionary JSON.")
    ap.add_argument(
        "--allow-dir",
        action="append",
        default=[],
        help="Extra directory the daemon may read audio from (repeatable).",
    )
    ap.add_argument("--max-queue", type=int, default=8)
    args = ap.parse_args(argv)

    if args.host != "127.0.0.1":
        print("[daemon] refusing non-loopback bind for safety", file=sys.stderr)
        sys.exit(2)

    prompt = args.prompt
    if prompt and os.path.isfile(prompt):
        with open(prompt, encoding="utf-8") as fh:
            prompt = fh.read().strip()

    engine = TranscriberEngine(
        model_id=args.model,
        device=args.device,
        prompt=prompt,
        corrections_path=args.corrections,
    )
    server = TranscriptionServer(
        engine,
        host=args.host,
        preferred_port=args.port,
        max_queue=args.max_queue,
        allow_dirs=args.allow_dir,
    )
    server.run()


if __name__ == "__main__":
    main()
