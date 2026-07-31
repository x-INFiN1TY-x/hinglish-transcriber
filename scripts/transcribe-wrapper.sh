#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Hinglish Transcriber — convenience launcher (macOS / Linux)
# ─────────────────────────────────────────────────────────────────────────────
# Resolves its own location so it works no matter where you clone the repo.
# On macOS it also shows a desktop notification and opens the result.
#
# Usage:
#   scripts/transcribe-wrapper.sh                 # scan current dir for newest audio
#   scripts/transcribe-wrapper.sh path/to/file.m4a
#   PYTHON=python3.11 scripts/transcribe-wrapper.sh file.m4a   # choose interpreter
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
PYTHON="${PYTHON:-python3}"

# Make common ffmpeg install locations discoverable (Homebrew, MacPorts, /usr/local).
export PATH="/opt/homebrew/bin:/opt/local/bin:/usr/local/bin:$PATH"

is_macos() { [ "$(uname -s)" = "Darwin" ]; }
notify() {  # $1 = subtitle, $2 = message  (macOS only; no-op elsewhere)
    is_macos || return 0
    # Escape backslashes and double-quotes so a crafted filename cannot break out of
    # the AppleScript string literal and inject arbitrary commands.
    local sub msg
    sub=$(printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g')
    msg=$(printf '%s' "$2" | sed 's/\\/\\\\/g; s/"/\\"/g')
    osascript -e "display notification \"$msg\" with title \"🎙️ Hinglish Transcriber\" subtitle \"$sub\"" 2>/dev/null || true
}

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "ERROR: ffmpeg not found." >&2
    echo "  macOS:  brew install ffmpeg" >&2
    echo "  Linux:  sudo apt install ffmpeg   (or your distro's package manager)" >&2
    exit 1
fi

AUDIO="${1:-}"
[ -n "$AUDIO" ] && notify "$(basename "$AUDIO")" "Starting transcription… ⏳"

# Run the engine. Pass through all CLI args (file, --device, --model, etc.).
"$PYTHON" "$REPO_DIR/transcribe.py" "$@"
STATUS=$?

# On macOS, open the produced .txt for convenience. Honor --output if the caller
# passed one; otherwise the transcript sits next to the audio file.
if [ $STATUS -eq 0 ] && [ -n "$AUDIO" ] && is_macos; then
    OUT_OVERRIDE=""
    prev=""
    for a in "$@"; do
        [ "$prev" = "--output" ] && OUT_OVERRIDE="$a"
        prev="$a"
    done
    TXT="${OUT_OVERRIDE:-${AUDIO%.*}.txt}"
    [ -f "$TXT" ] && { notify "$(basename "$AUDIO")" "✅ Done"; sleep 1; open "$TXT"; }
fi

exit $STATUS
