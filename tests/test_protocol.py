"""Unit tests for protocol.py — codec, validation, framing, state paths."""

import socket

import pytest

import protocol as P


def test_encode_decode_roundtrip():
    msg = {"v": 1, "id": "abc", "cmd": "ping", "token": "t"}
    assert P.decode(P.encode(msg)) == msg


def test_encode_is_newline_terminated():
    assert P.encode({"a": 1}).endswith(b"\n")


def test_decode_bad_json_raises():
    with pytest.raises(P.ProtocolError) as e:
        P.decode("{not json")
    assert e.value.code == P.ERR_PROTO


def test_decode_non_object_raises():
    with pytest.raises(P.ProtocolError):
        P.decode("[1,2,3]")


def test_make_request_shape():
    r = P.make_request(P.CMD_TRANSCRIBE, "tok", path="/a.wav", options={"x": 1})
    assert r["v"] == P.PROTOCOL_VERSION
    assert r["cmd"] == P.CMD_TRANSCRIBE
    assert r["token"] == "tok"
    assert r["path"] == "/a.wav"
    assert r["options"] == {"x": 1}
    assert r["id"]


def test_make_response_omits_none():
    r = P.make_response("id1", P.STATUS_OK, text="hi", extra=None)
    assert r["text"] == "hi"
    assert "extra" not in r


def test_validate_rejects_bad_version():
    with pytest.raises(P.ProtocolError) as e:
        P.validate_request({"v": 2, "cmd": "ping", "token": "t"})
    assert e.value.code == P.ERR_UNSUPPORTED_VERSION


def test_validate_rejects_unknown_command():
    with pytest.raises(P.ProtocolError) as e:
        P.validate_request({"v": 1, "cmd": "frobnicate", "token": "t"})
    assert e.value.code == P.ERR_BAD_REQUEST


def test_validate_transcribe_requires_path():
    with pytest.raises(P.ProtocolError) as e:
        P.validate_request({"v": 1, "cmd": "transcribe", "token": "t"})
    assert e.value.code == P.ERR_BAD_REQUEST


def test_validate_accepts_good_request():
    req = {"v": 1, "cmd": "transcribe", "token": "t", "path": "/a.wav"}
    assert P.validate_request(req) is req


def test_recv_message_roundtrip():
    a, b = socket.socketpair()
    try:
        P.send(a, {"v": 1, "cmd": "ping", "token": "t"})
        got = P.recv_message(b)
        assert got["cmd"] == "ping"
    finally:
        a.close()
        b.close()


def test_recv_message_size_cap():
    a, b = socket.socketpair()
    try:
        # 500 bytes with no newline is well under the OS socket buffer (so sendall
        # returns immediately, no deadlock) but exceeds the small cap below.
        a.sendall(b"x" * 500)
        with pytest.raises(P.ProtocolError) as e:
            P.recv_message(b, max_bytes=100)
        assert e.value.code == P.ERR_PROTO
    finally:
        a.close()
        b.close()


def test_recv_message_closed_before_newline():
    a, b = socket.socketpair()
    a.close()  # peer closed with nothing sent
    try:
        with pytest.raises(P.ProtocolError):
            P.recv_message(b)
    finally:
        b.close()


def test_state_paths_under_state_dir():
    sd = P.state_dir()
    assert P.pid_file().startswith(sd)
    assert P.port_file().startswith(sd)
    assert P.token_file().startswith(sd)
    assert P.token_file().endswith("daemon.token")
