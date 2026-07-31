#!/usr/bin/env python3
"""
protocol.py — wire protocol for the Hinglish Transcriber daemon.

Transport: newline-delimited JSON over a TCP loopback socket (one request →
one response → connection closed; the synchronous model chosen when resolving
LLD blockers C-1/C-2).

Request:
    {"v":1, "id":"<uuid>", "token":"<hex>", "cmd":"transcribe|ping|status|shutdown",
     "path":"<abs audio path>", "options":{...}}

Response:
    {"v":1, "id":"<uuid>", "status":"ok|error|busy",
     "text":"...", "segments":[{"start","end","text"}], "timing":{...},
     "error":{"code":"...","message":"..."}}

This module is pure/deterministic (except the tiny socket helpers) so it can be
unit-tested without a running server or the Whisper model.
"""

import json
import os
import uuid

PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 1_000_000  # 1 MB cap on a single request line (H-5: DoS guard)

# Commands
CMD_PING = "ping"
CMD_STATUS = "status"
CMD_TRANSCRIBE = "transcribe"
CMD_SHUTDOWN = "shutdown"
VALID_COMMANDS = {CMD_PING, CMD_STATUS, CMD_TRANSCRIBE, CMD_SHUTDOWN}

# Response statuses
STATUS_OK = "ok"
STATUS_ERROR = "error"
STATUS_BUSY = "busy"

# Error codes
ERR_BAD_TOKEN = "bad_token"
ERR_UNSUPPORTED_VERSION = "unsupported_version"
ERR_PROTO = "proto_error"
ERR_BAD_REQUEST = "bad_request"
ERR_BAD_PATH = "bad_path"
ERR_BUSY = "busy"
ERR_INTERNAL = "internal"


class ProtocolError(Exception):
    """A protocol-level failure carrying a machine-readable code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


# ─────────────────────────────────────────────────────────────────────────────
# Message construction
# ─────────────────────────────────────────────────────────────────────────────
def make_request(cmd, token, path=None, options=None, req_id=None):
    req = {
        "v": PROTOCOL_VERSION,
        "id": req_id or uuid.uuid4().hex,
        "token": token,
        "cmd": cmd,
    }
    if path is not None:
        req["path"] = path
    if options:
        req["options"] = options
    return req


def make_response(req_id, status, **fields):
    resp = {"v": PROTOCOL_VERSION, "id": req_id, "status": status}
    resp.update({k: v for k, v in fields.items() if v is not None})
    return resp


def error_response(req_id, code, message):
    return make_response(req_id, STATUS_ERROR, error={"code": code, "message": message})


# ─────────────────────────────────────────────────────────────────────────────
# Encode / decode
# ─────────────────────────────────────────────────────────────────────────────
def encode(obj):
    """Serialise a message to a single newline-terminated UTF-8 bytes payload."""
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


def decode(data):
    """Parse a single JSON message (bytes or str). Raises ProtocolError on bad JSON."""
    if isinstance(data, (bytes, bytearray)):
        data = data.decode("utf-8", errors="replace")
    try:
        obj = json.loads(data)
    except (ValueError, json.JSONDecodeError) as e:
        raise ProtocolError(ERR_PROTO, f"invalid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise ProtocolError(ERR_PROTO, "message must be a JSON object")
    return obj


# ─────────────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────────────
def validate_request(obj):
    """Validate a decoded request. Raises ProtocolError with the right code."""
    v = obj.get("v")
    if v != PROTOCOL_VERSION:
        raise ProtocolError(
            ERR_UNSUPPORTED_VERSION,
            f"unsupported protocol version {v!r}; server speaks v{PROTOCOL_VERSION}",
        )
    cmd = obj.get("cmd")
    if cmd not in VALID_COMMANDS:
        raise ProtocolError(ERR_BAD_REQUEST, f"unknown command {cmd!r}")
    if not isinstance(obj.get("token", ""), str):
        raise ProtocolError(ERR_BAD_REQUEST, "token must be a string")
    if cmd == CMD_TRANSCRIBE and not obj.get("path"):
        raise ProtocolError(ERR_BAD_REQUEST, "transcribe requires a 'path'")
    return obj


# ─────────────────────────────────────────────────────────────────────────────
# Socket framing (thin; testable with socket.socketpair)
# ─────────────────────────────────────────────────────────────────────────────
def send(conn, obj):
    """Send one encoded message on a socket."""
    conn.sendall(encode(obj))


def recv_message(conn, max_bytes=MAX_REQUEST_BYTES):
    """Read one newline-delimited message from a socket.

    Enforces `max_bytes` (raises ProtocolError proto_error if exceeded) and
    treats a closed connection before any newline as a protocol error.
    Relies on the caller having set a socket timeout for slow-client protection.
    """
    buf = bytearray()
    while True:
        try:
            chunk = conn.recv(4096)
        except (TimeoutError, OSError) as e:
            raise ProtocolError(ERR_PROTO, f"read failed: {e}") from e
        if not chunk:
            if not buf:
                raise ProtocolError(ERR_PROTO, "connection closed before request")
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ProtocolError(ERR_PROTO, f"request exceeds {max_bytes} bytes")
        if b"\n" in chunk:
            break
    return decode(bytes(buf).split(b"\n", 1)[0])


# ─────────────────────────────────────────────────────────────────────────────
# Daemon state files (shared by server + client; stdlib-only, no torch)
# ─────────────────────────────────────────────────────────────────────────────
def state_dir():
    """Directory holding daemon.pid / daemon.port / daemon.token."""
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share"
    )
    return os.path.join(base, "hinglish-transcriber")


def pid_file():
    return os.path.join(state_dir(), "daemon.pid")


def port_file():
    return os.path.join(state_dir(), "daemon.port")


def token_file():
    return os.path.join(state_dir(), "daemon.token")
