"""
Integration tests for server.py using a FakeEngine (no Whisper model, no torch
inference). Exercises the resolved blocker behaviour: token auth, path allowlist
(C-3), protocol/version/size errors, BUSY backpressure (H-4), and shutdown.
"""

import os
import socket
import threading
import time


import protocol as P
import server


class FakeEngine:
    """Stand-in for TranscriberEngine — no model, optional gate to simulate work."""

    def __init__(self, gate=None):
        self.model_id = "fake/model"
        self.device = "cpu"
        self.dtype = "float32"
        self._loaded = False
        self.gate = gate
        self.calls = []
        self.entered = threading.Event()  # set once a job reaches the worker

    @property
    def loaded(self):
        return self._loaded

    def load(self):
        self._loaded = True

    def transcribe(self, path, output=None, prompt=None, output_formats=("txt",)):
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(timeout=10)
        self.calls.append(path)
        out = output or (os.path.splitext(path)[0] + ".txt")
        return {
            "text": "hello world",
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello world"}],
            "n_segments": 1,
            "audio_dur": 1.0,
            "speech_dur": 1.0,
            "output_path": out,
            "output_paths": [out],
            "timing": {"total": 0.01},
        }


def _start(monkeypatch, tmp_path, engine, max_queue=8):
    monkeypatch.setattr(P, "state_dir", lambda: str(tmp_path / "state"))
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    srv = server.TranscriptionServer(
        engine, preferred_port=0, max_queue=max_queue, allow_dirs=[str(allowed)]
    )
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    deadline = time.time() + 10
    while time.time() < deadline and (not srv.port or not engine.loaded):
        time.sleep(0.02)
    assert srv.port and engine.loaded, "server did not become ready"
    return srv, th, allowed


def _stop(srv, th):
    srv._shutdown.set()
    try:
        srv._sock.close()
    except OSError:
        pass
    srv.work_queue.put(server._SENTINEL)
    th.join(timeout=5)


def _send_recv(port, obj, timeout=5):
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as c:
        c.settimeout(timeout)
        P.send(c, obj)
        return P.recv_message(c, max_bytes=16_000_000)


def test_ping_ok(monkeypatch, tmp_path):
    srv, th, _ = _start(monkeypatch, tmp_path, FakeEngine())
    try:
        resp = _send_recv(srv.port, P.make_request(P.CMD_PING, srv.token))
        assert resp["status"] == P.STATUS_OK
        assert resp["pong"] is True and resp["ready"] is True
    finally:
        _stop(srv, th)


def test_transcribe_ok(monkeypatch, tmp_path):
    eng = FakeEngine()
    srv, th, allowed = _start(monkeypatch, tmp_path, eng)
    try:
        f = allowed / "a.wav"
        f.write_bytes(b"RIFFxxxx")
        resp = _send_recv(
            srv.port, P.make_request(P.CMD_TRANSCRIBE, srv.token, path=str(f))
        )
        assert resp["status"] == P.STATUS_OK
        assert resp["text"] == "hello world"
        assert resp["n_segments"] == 1
        assert eng.calls  # engine was actually invoked
    finally:
        _stop(srv, th)


def test_bad_token_rejected(monkeypatch, tmp_path):
    srv, th, _ = _start(monkeypatch, tmp_path, FakeEngine())
    try:
        resp = _send_recv(srv.port, P.make_request(P.CMD_PING, "wrong-token"))
        assert resp["status"] == P.STATUS_ERROR
        assert resp["error"]["code"] == P.ERR_BAD_TOKEN
    finally:
        _stop(srv, th)


def test_unsupported_version_rejected(monkeypatch, tmp_path):
    srv, th, _ = _start(monkeypatch, tmp_path, FakeEngine())
    try:
        resp = _send_recv(
            srv.port, {"v": 2, "id": "x", "token": srv.token, "cmd": "ping"}
        )
        assert resp["status"] == P.STATUS_ERROR
        assert resp["error"]["code"] == P.ERR_UNSUPPORTED_VERSION
    finally:
        _stop(srv, th)


def test_nonexistent_path_rejected(monkeypatch, tmp_path):
    srv, th, allowed = _start(monkeypatch, tmp_path, FakeEngine())
    try:
        resp = _send_recv(
            srv.port,
            P.make_request(P.CMD_TRANSCRIBE, srv.token, path=str(allowed / "nope.wav")),
        )
        assert resp["status"] == P.STATUS_ERROR
        assert resp["error"]["code"] == P.ERR_BAD_PATH
    finally:
        _stop(srv, th)


def test_path_outside_allowlist_rejected(monkeypatch, tmp_path):
    """C-3: a real file outside the allowlist must be refused."""
    # The server always allows the home dir; on Windows the temp dir lives
    # inside it, so give this test its own home outside tmp_path's files.
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    srv, th, _ = _start(monkeypatch, tmp_path, FakeEngine())
    try:
        outside = tmp_path / "outside.wav"  # exists but NOT under allowed/
        outside.write_bytes(b"RIFFxxxx")
        resp = _send_recv(
            srv.port, P.make_request(P.CMD_TRANSCRIBE, srv.token, path=str(outside))
        )
        assert resp["status"] == P.STATUS_ERROR
        assert resp["error"]["code"] == P.ERR_BAD_PATH
    finally:
        _stop(srv, th)


def test_busy_under_saturation(monkeypatch, tmp_path):
    """H-4: with a blocked worker and max_queue=1, the 3rd request gets BUSY."""
    gate = threading.Event()
    eng = FakeEngine(gate=gate)
    srv, th, allowed = _start(monkeypatch, tmp_path, eng, max_queue=1)
    try:
        f = allowed / "a.wav"
        f.write_bytes(b"RIFFxxxx")
        results = {}
        lock = threading.Lock()

        def fire(idx):
            try:
                r = _send_recv(
                    srv.port,
                    P.make_request(P.CMD_TRANSCRIBE, srv.token, path=str(f)),
                    timeout=15,
                )
            except Exception as e:  # noqa: BLE001
                r = {"status": "exc", "error": {"message": str(e)}}
            with lock:
                results[idx] = r

        # Sequence on real server state instead of sleeping (the old 0.6 s
        # sleep was flaky under load): job 0 in the worker, job 1 queued, then
        # job 2 must be rejected with BUSY.
        threads = [threading.Thread(target=fire, args=(i,)) for i in range(3)]
        threads[0].start()
        assert eng.entered.wait(timeout=10), "job 0 never reached the worker"
        threads[1].start()
        deadline = time.time() + 10
        while srv.work_queue.qsize() < 1 and time.time() < deadline:
            time.sleep(0.01)
        assert srv.work_queue.qsize() == 1, "job 1 was not queued"
        threads[2].start()
        threads[2].join(timeout=10)  # BUSY is immediate; no need to release
        gate.set()  # release the blocked worker
        for t in threads[:2]:
            t.join(timeout=15)

        assert results[2]["status"] == P.STATUS_BUSY
        assert results[0]["status"] == results[1]["status"] == P.STATUS_OK
    finally:
        gate.set()
        _stop(srv, th)


def test_shutdown_cmd(monkeypatch, tmp_path):
    srv, th, _ = _start(monkeypatch, tmp_path, FakeEngine())
    resp = _send_recv(srv.port, P.make_request(P.CMD_SHUTDOWN, srv.token))
    assert resp["status"] == P.STATUS_OK and resp["stopping"] is True
    th.join(timeout=5)
    assert not th.is_alive()  # server actually stopped
