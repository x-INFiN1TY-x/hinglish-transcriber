#!/usr/bin/env python3
"""
client.py — talk to the Hinglish Transcriber daemon (or fall back to one-shot).

Subcommands:
    python3 client.py serve [--device ... --allow-dir ...]   # start the daemon
    python3 client.py transcribe path/to/audio.m4a [--no-daemon] [--output OUT]
    python3 client.py status
    python3 client.py stop

`transcribe` auto-detects a running daemon (reads the port + token, pings it) and
uses it — skipping the model reload. If no daemon is running (or --no-daemon is
given), it transcribes in-process. The heavy ML stack (torch/transformers) is
only imported when a one-shot fallback is actually needed, so daemon calls stay
lightweight.
"""

import argparse
import os
import socket
import sys

import formats
import protocol as P

_RESP_MAX_BYTES = 16_000_000  # transcripts can be large; allow generous responses


def _conn_info():
    """Return (port, token) from the state files, or None if unavailable."""
    try:
        with open(P.port_file()) as f:
            port = int(f.read().strip())
        with open(P.token_file()) as f:
            token = f.read().strip()
        return port, token
    except (OSError, ValueError):
        return None


def _request(cmd, port, token, path=None, options=None, timeout=600.0):
    """Send one request to the daemon and return the decoded response dict."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as conn:
        conn.settimeout(timeout)
        P.send(conn, P.make_request(cmd, token, path=path, options=options))
        return P.recv_message(conn, max_bytes=_RESP_MAX_BYTES)


def is_running():
    """True if a daemon answers a ping with a valid token."""
    info = _conn_info()
    if not info:
        return False
    port, token = info
    try:
        resp = _request(P.CMD_PING, port, token, timeout=3.0)
        return resp.get("status") == P.STATUS_OK and resp.get("pong") is True
    except (OSError, P.ProtocolError):
        return False


def _print_result(resp):
    """Render a daemon transcribe response for the terminal."""
    if resp.get("status") == P.STATUS_OK:
        print(resp.get("text", ""))
        saved = resp.get("output_paths") or (
            [resp["output_path"]] if resp.get("output_path") else []
        )
        if saved:
            print(f"[saved] {', '.join(saved)}", file=sys.stderr)
        return 0
    if resp.get("status") == P.STATUS_BUSY:
        print("daemon busy; try again shortly", file=sys.stderr)
        return 3
    err = resp.get("error", {})
    print(f"error [{err.get('code')}]: {err.get('message')}", file=sys.stderr)
    return 1


def cmd_transcribe(args):
    path = os.path.abspath(os.path.expanduser(args.audio))
    if not os.path.isfile(path):
        print(f"file not found: {path}", file=sys.stderr)
        return 1
    options = {}
    if args.output:
        options["output"] = os.path.abspath(os.path.expanduser(args.output))
    if args.prompt:
        options["prompt"] = args.prompt
    options["formats"] = args.format

    if not args.no_daemon and is_running():
        port, token = _conn_info()
        try:
            resp = _request(P.CMD_TRANSCRIBE, port, token, path=path, options=options)
            return _print_result(resp)
        except (OSError, P.ProtocolError) as e:
            print(
                f"daemon call failed ({e}); falling back to one-shot", file=sys.stderr
            )

    # One-shot fallback — import the heavy stack lazily.
    from engine import ModelLoadError, TranscriberEngine

    try:
        engine = TranscriberEngine(
            device=args.device, prompt=args.prompt, corrections_path=args.corrections
        )
        result = engine.transcribe(
            path,
            output=options.get("output"),
            output_formats=formats.parse_formats(args.format),
        )
    except ModelLoadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(result["text"])
    print(f"[saved] {result['output_path']}", file=sys.stderr)
    return 0


def cmd_status(args):
    if not is_running():
        print("daemon: not running")
        return 0
    port, token = _conn_info()
    resp = _request(P.CMD_STATUS, port, token, timeout=5.0)
    print(f"daemon: running on 127.0.0.1:{port}")
    print(
        f"  ready={resp.get('ready')} queue={resp.get('queue_size')} "
        f"device={resp.get('device')} model={resp.get('model')}"
    )
    return 0


def cmd_stop(args):
    if not is_running():
        print("daemon: not running")
        return 0
    port, token = _conn_info()
    try:
        _request(P.CMD_SHUTDOWN, port, token, timeout=5.0)
        print("daemon: stop requested")
    except (OSError, P.ProtocolError) as e:
        print(f"stop failed: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_serve(args):
    # Delegate to the daemon entry point (imports the ML stack).
    import server

    server.main(args.rest)
    return 0


def build_parser():
    ap = argparse.ArgumentParser(
        description="Hinglish Transcriber client / daemon control."
    )
    sub = ap.add_subparsers(dest="command", required=True)

    t = sub.add_parser("transcribe", help="Transcribe a file (via daemon if running).")
    t.add_argument("audio")
    t.add_argument(
        "--no-daemon", action="store_true", help="Force in-process one-shot."
    )
    t.add_argument(
        "--format", default="txt", help="Output formats: txt,srt,vtt,json (comma-sep)."
    )
    t.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    t.add_argument("--prompt", default=None)
    t.add_argument("--corrections", default=None)
    t.add_argument("--output", default=None)
    t.set_defaults(func=cmd_transcribe)

    sub.add_parser("status", help="Show daemon status.").set_defaults(func=cmd_status)
    sub.add_parser("stop", help="Stop the daemon.").set_defaults(func=cmd_stop)

    s = sub.add_parser(
        "serve", help="Start the daemon (passes remaining args through)."
    )
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s.set_defaults(func=cmd_serve)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
