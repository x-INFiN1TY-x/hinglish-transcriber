#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Hinglish Transcriber — convenience launcher (macOS / Linux)
# ─────────────────────────────────────────────────────────────────────────────
# Resolves its own location so it works no matter where you clone the repo.
#
#   scripts/transcribe-wrapper.sh                  # interactive: pick newest audio
#   scripts/transcribe-wrapper.sh path/to/file.m4a # queued, logged, notifies
#
# With a file argument (the droplet path) it:
#   * runs ONE transcription at a time — the droplet launches every dropped file
#     in parallel, and concurrent runs each load a 1.6 GB model;
#   * writes one log per run under $STATE_DIR/logs (latest also linked at
#     ~/.transcriber-log.txt);
#   * prepends default arguments from $CONFIG_DIR/transcriber.args (one argument
#     per line, '#' comments, leading ~ expanded) — e.g. --prompt / --corrections;
#   * on macOS shows notifications, opens the transcript, or shows the error.
#
# Environment: PYTHON (interpreter; default: the installer's private Python, then
#              /usr/bin/python3), HINGLISH_CONFIG_DIR, HT_NO_GUI=1 (no popups),
#              HT_NO_SELF_HEAL=1 (don't auto-repair a broken installation),
#              HT_NO_OPEN=1 (notify but don't open the transcript),
#              HT_UNATTENDED=1 (failures notify only — no modal dialog).
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail # deliberately NOT -e: the engine's exit status must be captured

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
CONFIG_DIR="${HINGLISH_CONFIG_DIR:-$HOME/.config/hinglish-transcriber}"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/hinglish-transcriber"

# Make common ffmpeg install locations discoverable (Homebrew, MacPorts, /usr/local).
export PATH="/opt/homebrew/bin:/opt/local/bin:/usr/local/bin:$PATH"

APP_HOME="${HT_APP_HOME:-$HOME/Library/Application Support/Hinglish Transcriber}"
if [ -z "${HT_APP_HOME:-}" ] && [ -f "$REPO_DIR/.installed" ]; then
    # An installed copy belongs to the install it lives in (…/current or
    # …/releases/<version>) — never to whatever $HOME happens to point at.
    case "$(basename "$(dirname "$REPO_DIR")")" in
        releases) APP_HOME="$(dirname "$(dirname "$REPO_DIR")")" ;;
        *) APP_HOME="$(dirname "$REPO_DIR")" ;;
    esac
fi
resolve_python() {
    if [ -n "${HT_PYTHON_OVERRIDE:-}" ]; then
        PYTHON="$HT_PYTHON_OVERRIDE"
    elif [ -x "$APP_HOME/venv/bin/python" ] || [ -f "$REPO_DIR/.installed" ]; then
        # The installer's private Python. An installed copy never falls back to
        # /usr/bin/python3: without Xcode tools that is a stub that pops up an
        # "install developer tools" dialog. If it is missing, self-heal repairs it.
        PYTHON="$APP_HOME/venv/bin/python"
    elif [ "$(uname -s)" = "Darwin" ] && [ -x /usr/bin/python3 ]; then
        PYTHON=/usr/bin/python3
    else
        PYTHON=python3
    fi
}
HT_PYTHON_OVERRIDE="${PYTHON:-}" # an explicit PYTHON always wins
resolve_python
# An installed copy has its model pinned and downloaded: never touch the network.
[ -f "$REPO_DIR/.installed" ] && export HF_HUB_OFFLINE=1

gui() { [ "$(uname -s)" = "Darwin" ] && [ -z "${HT_NO_GUI:-}" ]; }
as_escape() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; } # AppleScript-safe
notify() { # $1 = subtitle, $2 = message
    gui || { echo "notify: $1 — $2" >&2; return 0; }
    osascript -e "display notification \"$(as_escape "$2")\" with title \"🎙️ Hinglish Transcriber\" subtitle \"$(as_escape "$1")\"" 2>/dev/null || true
}
alert() { # $1 = message
    gui || { echo "$1" >&2; return 0; }
    osascript -e "display dialog \"$(as_escape "$1")\" with title \"Transcriber Error\" buttons {\"OK\"} default button \"OK\" with icon stop" >/dev/null 2>&1 || true
}

# ffmpeg: on PATH, or bundled with the installer's Python (imageio-ffmpeg).
# (Installed copies skip this: a broken install is handled by the self-heal.)
if [ ! -f "$REPO_DIR/.installed" ] && ! command -v ffmpeg >/dev/null 2>&1 &&
    ! "$PYTHON" -c "import imageio_ffmpeg" >/dev/null 2>&1; then
    alert "ffmpeg not found. Re-run the Hinglish Transcriber installer, or install ffmpeg (brew install ffmpeg / sudo apt install ffmpeg)."
    exit 1
fi

# Default arguments from the private config (bash 3.2 compatible: no mapfile).
EXTRA_ARGS=()
if [ -f "$CONFIG_DIR/transcriber.args" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%%#*}"
        line="$(printf '%s' "$line" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
        [ -z "$line" ] && continue
        EXTRA_ARGS+=("${line/#\~/$HOME}")
    done <"$CONFIG_DIR/transcriber.args"
fi
ENGINE=("$PYTHON" "$REPO_DIR/transcribe.py" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})

AUDIO="${1:-}"
if [ -z "$AUDIO" ]; then
    "${ENGINE[@]}" "$@" # interactive mode: no queue, output to the terminal
    exit $?
fi
NAME="$(basename "$AUDIO")"

# ── one run at a time ────────────────────────────────────────────────────────
# A kernel advisory lock (flock) is held for the lifetime of the engine process.
# The OS releases it when the holder exits or dies, so there are no stale locks
# to detect or reclaim (and no reclaim races).
if ! mkdir -p "$STATE_DIR/logs"; then
    alert "Cannot create $STATE_DIR — check permissions."
    exit 1
fi
LOCKFILE="$STATE_DIR/run.lock"
locked() { # locked MARKER CMD...: take LOCKFILE, touch MARKER, exec CMD
    # The lock fd is inherited by CMD (exec, close-on-exec cleared), so the
    # ENGINE holds the lock until it exits — killing a helper can't free it
    # early. MARKER is touched only once the lock is held, so a queued run
    # never mistakes the previous run's transcript for its own.
    local marker="$1"
    shift
    if command -v flock >/dev/null 2>&1; then
        flock "$LOCKFILE" sh -c ': >"$1"; shift; exec "$@"' sh "$marker" "$@"
    else
        perl -MFcntl=:flock,F_SETFD -e '
            my ($lock, $mark) = splice(@ARGV, 0, 2);
            open(my $fh, ">>", $lock) or die "lock: $!\n";
            flock($fh, LOCK_EX) or die "flock: $!\n";
            fcntl($fh, F_SETFD, 0) or die "fcntl: $!\n";
            open(my $m, ">", $mark) or die "marker: $!\n";
            close($m);
            exec { $ARGV[0] } @ARGV or die "exec $ARGV[0]: $!\n";
        ' "$LOCKFILE" "$marker" "$@"
    fi
}
lock_busy() { # best effort, only used for the "queued" notice
    if command -v flock >/dev/null 2>&1; then
        ! flock -n "$LOCKFILE" true
    else
        perl -MFcntl=:flock -e \
            'open(my $f, ">>", shift) or exit 1; exit(flock($f, LOCK_EX | LOCK_NB) ? 1 : 0)' \
            "$LOCKFILE"
    fi
}
lock_busy && notify "$NAME" "Queued — another transcription is running ⏸"

LOG="$STATE_DIR/logs/$(date +%Y%m%d-%H%M%S)-${NAME%.*}.log"
ln -sfn "$LOG" "$HOME/.transcriber-log.txt" 2>/dev/null || true

notify "$NAME" "Starting transcription… ⏳"
START="$STATE_DIR/.started.$$" # touched once the lock is held; outputs must be newer
trap 'rm -f "$START"' EXIT
STATUS=0
BROKEN_ENV=0
if [ ! -x "$PYTHON" ] && [ "${PYTHON#*/}" != "$PYTHON" ]; then
    # The interpreter itself is missing — don't depend on how the lock helper
    # words its exec error; go straight to the self-heal below.
    echo "the Python interpreter is missing: $PYTHON" >"$LOG"
    STATUS=127
    BROKEN_ENV=1
else
    locked "$START" "${ENGINE[@]}" "$@" >"$LOG" 2>&1 || STATUS=$?
fi

# Self-heal: if the run failed because the INSTALLATION is broken (a missing
# interpreter, package, model or ffmpeg), repair it once and retry the same
# file. At most once an hour, so a batch of files can't trigger a repair each.
INSTALLER="${HT_INSTALLER:-}"
if [ -z "$INSTALLER" ] && [ -f "$REPO_DIR/.installed" ]; then
    INSTALLER="$REPO_DIR/installer/install.sh"
fi
HEAL_STAMP="$STATE_DIR/self-heal.stamp"
if [ $STATUS -ne 0 ] && [ -n "$INSTALLER" ] && [ -f "$INSTALLER" ] &&
    [ -z "${HT_NO_SELF_HEAL:-}" ] &&
    { [ ! -f "$HEAL_STAMP" ] || [ -n "$(find "$HEAL_STAMP" -mmin +60 2>/dev/null)" ]; } &&
    { [ $BROKEN_ENV -eq 1 ] || grep -qE "No module named|ModuleNotFoundError|ImportError|Failed to load model|ffmpeg not found|Library not loaded|cannot open shared object|exec .*: No such file" "$LOG"; }; then
    touch "$HEAL_STAMP"
    notify "$NAME" "Repairing the installation, then retrying… 🔧"
    echo "=== self-heal: $INSTALLER repair ===" >>"$LOG"
    if /bin/bash "$INSTALLER" repair --non-interactive >>"$LOG" 2>&1; then
        echo "=== self-heal: retrying ===" >>"$LOG"
        resolve_python # the repair may have (re)created the private Python
        ENGINE[0]="$PYTHON"
        STATUS=0
        locked "$START" "${ENGINE[@]}" "$@" >>"$LOG" 2>&1 || STATUS=$?
    else
        echo "=== self-heal: repair failed ===" >>"$LOG"
    fi
fi

if [ $STATUS -eq 0 ]; then
    # --output may come from transcriber.args or the command line, as
    # "--output X" or "--output=X"; the last one wins (argparse semantics).
    OUT_OVERRIDE="" prev=""
    for a in ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} "$@"; do
        case "$a" in --output=*) OUT_OVERRIDE="${a#--output=}" ;; esac
        [ "$prev" = "--output" ] && OUT_OVERRIDE="$a"
        prev="$a"
    done
    TXT="${OUT_OVERRIDE:-${AUDIO%.*}.txt}"
    # Only trust a transcript written by THIS run, never a stale .txt from an
    # earlier one. (Not "newer than the log": the engine writes the log last.)
    # "! -ot" accepts same-second writes (bash 3.2 compares whole seconds).
    if [ -f "$TXT" ] && ! [ "$TXT" -ot "$START" ]; then
        WORDS="$(wc -w <"$TXT" | tr -d ' ')"
        notify "✅ $NAME" "$WORDS words transcribed"
        gui && [ -z "${HT_NO_OPEN:-}" ] && { sleep 1; open "$TXT"; }
    else
        notify "$NAME" "⚠️ Finished but no transcript was written"
    fi
else
    ESC="$(printf '\033')" # BSD sed has no \x1b escape
    ERRMSG="$(sed "s/${ESC}\[[0-9;]*m//g" "$LOG" | grep -iE "error|exception|traceback|fail|license|not found|denied" | tail -5)"
    [ -z "$ERRMSG" ] && ERRMSG="$(tail -5 "$LOG")"
    notify "$NAME" "❌ Failed — see log"
    # Unattended (watcher) mode: never block the queue on a modal dialog nobody
    # is there to dismiss — the notification and the log are enough.
    [ -n "${HT_UNATTENDED:-}" ] && exit $STATUS
    alert "Transcription failed:

$(printf '%s' "$ERRMSG" | head -c 1000)

Full log: $LOG"
fi
exit $STATUS
