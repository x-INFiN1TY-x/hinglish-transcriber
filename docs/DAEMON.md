# Daemon Mode

The daemon loads the Whisper model **once** and serves transcription jobs over a
local socket, so repeated/batch transcriptions skip the ~10-second model reload
that a fresh `transcribe.py` run pays every time.

## Why

| | One-shot (`transcribe.py`) | Daemon (`client.py`) |
|---|---|---|
| Model load | every run (~8–13 s) | once, at startup |
| Best for | occasional single files | many files / watch-folder / repeated runs |

## Quick start

```bash
# 1. Start the daemon (loads the model once, stays resident)
python3 client.py serve            # add --device cpu / --allow-dir ~/recordings

# 2. In another shell, transcribe as many files as you like — each reuses the
#    already-loaded model:
python3 client.py transcribe ~/recordings/meeting1.m4a
python3 client.py transcribe ~/recordings/meeting2.m4a

# 3. Check health / stop
python3 client.py status
python3 client.py stop
```

`client.py transcribe` auto-detects a running daemon (reads the port + token and
pings it). If none is running, it transcribes in-process. Force in-process with
`--no-daemon`.

## Security model

- Binds **`127.0.0.1` only** — never network-exposed.
- Every request must carry a random per-session token (`secrets.token_hex`,
  stored `0600`, compared with `hmac.compare_digest`).
- Requested audio paths are `realpath`-resolved and must live under an
  **allowlist** (your home directory by default; extend with `--allow-dir DIR`).
- 1 MB request cap + 30 s read timeout guard against slow/oversized clients.

This is a **local, single-user** convenience daemon. The allowlist and token are
defence-in-depth (the daemon runs as you), not a multi-tenant trust boundary.

## State files

`$XDG_DATA_HOME/hinglish-transcriber/` (default `~/.local/share/hinglish-transcriber/`):
`daemon.pid`, `daemon.port`, `daemon.token` — written after the socket binds and
removed on graceful shutdown.

## Options

```
python3 client.py serve --device auto|cuda|mps|cpu \
                        --model <hf-id> \
                        --prompt "<domain prompt or .txt path>" \
                        --corrections corrections.json \
                        --allow-dir /extra/dir \
                        --max-queue 8
```
