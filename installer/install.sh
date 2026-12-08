#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Hinglish Transcriber — one-step, self-healing installer for macOS
# (Apple Silicon). Used by "Install Hinglish Transcriber.app", by the Terminal
# one-liner, by the launcher's self-heal, and by the daily health check.
#
#   install.sh [install]      install, or repair whatever is missing/broken
#   install.sh repair         same as install (idempotent)
#   install.sh doctor         check everything, change nothing (exit 1 if broken)
#   install.sh steps          list the steps (machine-readable: NAME<TAB>TITLE)
#   install.sh step NAME      run one step (the installer app shows progress)
#   install.sh where          print the watched folder
#   install.sh uninstall [--all]
#
# Options: --non-interactive   never show dialogs (repair from the launcher/agent)
#          --watch-dir DIR     folder to watch (default: keep the existing one,
#                              else ~/Hinglish Transcriber)
#          --voice-memos yes|no  also import new Voice Memos (needs Full Disk Access)
#          --skip-model        don't download the model / run the self-test (CI)
#          --source DIR        app code to install (default: this repo/payload)
#
# Every step is CHECK → (APPLY → CHECK) and safe to re-run, so a failed install
# is resumed simply by running it again; nothing finished is redone.
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(cd "$SELF_DIR/.." && pwd)"
APP_HOME="${HT_APP_HOME:-$HOME/Library/Application Support/Hinglish Transcriber}"
LOG_DIR="${HT_LOG_DIR:-$HOME/Library/Logs/Hinglish Transcriber}"
LOG="$LOG_DIR/install.log"
CONFIG_DIR="${HINGLISH_CONFIG_DIR:-$HOME/.config/hinglish-transcriber}"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/hinglish-transcriber"

UV_VERSION="0.13.13"
UV_URL="${HT_UV_URL:-https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz}"
UV_SHA256="${HT_UV_SHA256:-9e859ab62a9ad9a37ad8f33bb6982fd1529f1d6cd166355b77eb30fec703a5e5}"
PY_VERSION="3.12"
REPO_SLUG="${HT_REPO:-x-INFiN1TY-x/hinglish-transcriber}"
MODEL_ID="Oriserve/Whisper-Hindi2Hinglish-Apex"
MODEL_REV="f3214eed20b4e4d4144e739982d911f87b9cb223"
MIN_FREE_GB="${HT_MIN_FREE_GB:-6}"
MIN_MACOS_MAJOR=12

UV="$APP_HOME/bin/uv"
VENV="$APP_HOME/venv"
PY="$VENV/bin/python"
CURRENT="$APP_HOME/current"
RELEASES="$APP_HOME/releases"
# Overridable for sandboxed end-to-end tests, so they never touch a real install.
LABEL_PREFIX="${HT_LABEL_PREFIX:-local.hinglish-transcriber}"
WATCH_LABEL="$LABEL_PREFIX.watch"
DOCTOR_LABEL="$LABEL_PREFIX.doctor"
export HT_WATCH_LABEL="$WATCH_LABEL" # read by install-watcher.sh
DOCTOR_PLIST="$HOME/Library/LaunchAgents/$DOCTOR_LABEL.plist"
WATCH_PLIST="$HOME/Library/LaunchAgents/$WATCH_LABEL.plist"
WATCHER_APP="$HOME/Applications/Hinglish Transcriber Watcher.app"
VOICE_MEMOS="$HOME/Library/Group Containers/group.com.apple.VoiceMemos.shared/Recordings"
if [ -n "${HT_APPS_DIR:-}" ]; then APPS_DIR="$HT_APPS_DIR"
elif [ -w /Applications ]; then APPS_DIR="/Applications"
else APPS_DIR="$HOME/Applications"; fi
DROPLET_APP="$APPS_DIR/Hinglish Transcriber.app"
export UV_PYTHON_INSTALL_DIR="$APP_HOME/python" UV_CACHE_DIR="$APP_HOME/cache/uv"
export UV_PYTHON_PREFERENCE=only-managed # never pick up some other Python on the Mac
export HF_HUB_DISABLE_TELEMETRY=1
unset HF_HUB_OFFLINE # inherited from the launcher's self-heal; downloads may be needed

STEPS="preflight uv python packages code model selftest app watcher voicememos healthcheck"
title_of() {
    case "$1" in
        preflight) echo "Checking your Mac" ;;
        uv) echo "Installing the Python manager" ;;
        python) echo "Installing a private Python" ;;
        packages) echo "Installing speech-recognition software (≈ 300 MB)" ;;
        code) echo "Installing Hinglish Transcriber" ;;
        model) echo "Downloading the Hinglish speech model (≈ 1.6 GB)" ;;
        selftest) echo "Testing a transcription" ;;
        app) echo "Creating the Hinglish Transcriber app" ;;
        watcher) echo "Setting up automatic transcription" ;;
        voicememos) echo "Connecting Voice Memos (optional)" ;;
        healthcheck) echo "Turning on the daily self-repair check" ;;
        *) echo "$1" ;;
    esac
}

# ── options ──────────────────────────────────────────────────────────────────
MODE="install"
STEP_NAME=""
INTERACTIVE=1
WATCH_DIR=""
VOICE_MEMOS_OPT=""
SKIP_MODEL="${HT_SKIP_MODEL:-}"
ALL=0
case "${1:-}" in
    install | repair | doctor | steps | uninstall | where | session-begin | session-end) MODE="$1" && shift ;;
    step) MODE="step" && STEP_NAME="${2:?step NAME}" && shift 2 ;;
esac
while [ $# -gt 0 ]; do
    case "$1" in
        --non-interactive) INTERACTIVE=0 ;;
        --watch-dir) WATCH_DIR="${2:?}" && shift ;;
        --voice-memos) VOICE_MEMOS_OPT="${2:?}" && shift ;;
        --skip-model) SKIP_MODEL=1 ;;
        --source) SRC="$(cd "${2:?}" && pwd)" && shift ;;
        --all) ALL=1 ;;
        *) echo "unknown option: $1" >&2 && exit 2 ;;
    esac
    shift
done
[ -t 0 ] || [ -n "${HT_FORCE_INTERACTIVE:-}" ] || [ "$MODE" = "step" ] || INTERACTIVE=0

case "$MODE" in # only modes that change things create folders
    install | repair | step | session-begin) mkdir -p "$APP_HOME" "$LOG_DIR" "$CONFIG_DIR" "$STATE_DIR" ;;
esac
log() { [ -d "$LOG_DIR" ] && echo "$(date '+%Y-%m-%d %H:%M:%S') [$MODE] $*" >>"$LOG"; return 0; }
progress() { echo "$*"; log "$*"; } # user-facing line. NOT "say": that is a macOS command
LAST_ERR="$APP_HOME/.last-error"
fail() { # fail "plain-English reason" — this is what the installer app shows
    log "FAILED: $1"
    # Keep the FIRST (most specific) reason of this run; later ones are follow-ons.
    [ -d "$APP_HOME" ] && [ ! -s "$LAST_ERR" ] && echo "$1" >"$LAST_ERR"
    echo "$1" >&2
    return 1
}
gui() { [ "$(uname -s)" = "Darwin" ] && [ -z "${HT_NO_GUI:-}" ]; }
notify() {
    gui || return 0
    osascript -e "display notification \"$(printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g')\" with title \"🎙️ Hinglish Transcriber\"" 2>/dev/null || true
}
retry() { # retry N CMD... — exponential backoff for network-dependent work
    local n="$1" i=1 delay="${HT_RETRY_DELAY:-2}"
    shift
    until "$@"; do
        [ "$i" -ge "$n" ] && return 1
        log "attempt $i/$n failed: $*; retrying in ${delay}s"
        sleep "$delay"
        i=$((i + 1))
        delay=$((delay * 2))
    done
}
sha_of() { shasum -a 256 "$1" 2>/dev/null | cut -d' ' -f1; }

# Persisted choices (so repairs keep what the user picked).
CHOICES="$APP_HOME/choices"
get_choice() { [ -f "$CHOICES" ] && sed -n "s/^$1=//p" "$CHOICES" | tail -1; }
set_choice() {
    { [ -f "$CHOICES" ] && grep -v "^$1=" "$CHOICES"; echo "$1=$2"; } >"$CHOICES.tmp" && mv "$CHOICES.tmp" "$CHOICES"
}
existing_watch_dir() { # keep the folder of an existing watcher installation
    [ -f "$WATCH_PLIST" ] && /usr/libexec/PlistBuddy -c "Print :WatchPaths:0" "$WATCH_PLIST" 2>/dev/null
}
[ -n "$WATCH_DIR" ] || WATCH_DIR="$(get_choice watch_dir)"
[ -n "$WATCH_DIR" ] || WATCH_DIR="$(existing_watch_dir)"
[ -n "$WATCH_DIR" ] || WATCH_DIR="$HOME/Hinglish Transcriber"
[ -n "$VOICE_MEMOS_OPT" ] || VOICE_MEMOS_OPT="$(get_choice voice_memos)"
# An existing setup that already imports Voice Memos keeps doing so on upgrade.
[ -n "$VOICE_MEMOS_OPT" ] || ! grep -qF "import_from=$VOICE_MEMOS" "$CONFIG_DIR/watch.conf" 2>/dev/null ||
    VOICE_MEMOS_OPT="yes"
[ -n "$VOICE_MEMOS_OPT" ] || VOICE_MEMOS_OPT="no"

# ── steps: check_X returns 0 when step X is done; apply_X makes it so ─────────
check_preflight() {
    [ "$(uname -s)" = "Darwin" ] || { fail "Hinglish Transcriber needs macOS."; return 1; }
    [ "$(uname -m)" = "arm64" ] || { fail "This Mac has an Intel processor; Hinglish Transcriber needs an Apple Silicon Mac (M1 or newer)."; return 1; }
    local major
    major="$(sw_vers -productVersion | cut -d. -f1)"
    [ "$major" -ge "$MIN_MACOS_MAJOR" ] || { fail "Please update macOS to version $MIN_MACOS_MAJOR or newer first."; return 1; }
    local free_kb need_kb=$((MIN_FREE_GB * 1024 * 1024))
    free_kb="$(df -k "$HOME" | awk 'NR == 2 { print $4 }')"
    [ "${free_kb:-0}" -ge "$need_kb" ] || [ -f "$APP_HOME/selftest.ok" ] ||
        { fail "Not enough free disk space: about ${MIN_FREE_GB} GB is needed."; return 1; }
    return 0
}
apply_preflight() { return 1; } # nothing to fix automatically

check_uv() { [ -x "$UV" ] && "$UV" --version 2>/dev/null | grep -q "$UV_VERSION"; }
apply_uv() {
    local dl="$APP_HOME/downloads" tmp
    mkdir -p "$dl" "$APP_HOME/bin"
    retry 5 curl -fsSL --connect-timeout 20 -C - -o "$dl/uv.tgz" "$UV_URL" ||
        { rm -f "$dl/uv.tgz"; retry 3 curl -fsSL --connect-timeout 20 -o "$dl/uv.tgz" "$UV_URL"; } ||
        { fail "Could not download the Python manager. Check your internet connection and try again."; return 1; }
    if [ "$(sha_of "$dl/uv.tgz")" != "$UV_SHA256" ]; then
        rm -f "$dl/uv.tgz" # corrupt or tampered: never run it
        fail "The downloaded Python manager failed its security check. Please try again."
        return 1
    fi
    tmp="$(mktemp -d)"
    tar -xzf "$dl/uv.tgz" -C "$tmp" && mv -f "$tmp"/*/uv "$UV" && chmod +x "$UV"
    local rc=$?
    rm -rf "$tmp"
    [ $rc -eq 0 ] || fail "Could not unpack the Python manager."
}

check_python() {
    [ -x "$PY" ] && "$PY" -c "import sys; assert sys.version_info[:2] == (3, 12)" 2>/dev/null
}
apply_python() {
    retry 3 "$UV" python install "$PY_VERSION" >>"$LOG" 2>&1 ||
        { fail "Could not install Python. Check your internet connection and try again."; return 1; }
    rm -rf "$VENV" # a broken venv is rebuilt from scratch
    "$UV" venv --python "$PY_VERSION" "$VENV" >>"$LOG" 2>&1 || { fail "Could not create the Python environment."; return 1; }
}

LOCK="$SRC/installer/requirements-macos.lock"
IMPORT_CHECK='import torch, torchaudio, transformers, silero_vad, rapidfuzz, numpy, huggingface_hub, imageio_ffmpeg, subprocess
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-version"], check=True, capture_output=True)'
check_packages() {
    [ -f "$VENV/.lock-sha256" ] && [ "$(cat "$VENV/.lock-sha256")" = "$(sha_of "$LOCK")" ] &&
        "$PY" -c "$IMPORT_CHECK" >/dev/null 2>&1
}
apply_packages() {
    rm -f "$VENV/.lock-sha256"
    retry 3 "$UV" pip install --python "$PY" --require-hashes -r "$LOCK" >>"$LOG" 2>&1 ||
        { fail "Could not install the speech-recognition software. Check your internet connection and try again."; return 1; }
    sha_of "$LOCK" >"$VENV/.lock-sha256"
}

manifest_of() { # manifest_of DIR — sorted "sha256  path" of the app files
    (cd "$1" && find . -type f ! -path "./.*" ! -path "*/__pycache__/*" ! -path "./tests/*" -print0 |
        LC_ALL=C sort -z | xargs -0 shasum -a 256)
}
same_dir() { [ "$(cd "$1" 2>/dev/null && pwd -P)" = "$(cd "$2" 2>/dev/null && pwd -P)" ]; }
check_code() {
    [ -L "$CURRENT" ] && [ -f "$CURRENT/.installed" ] && [ -f "$CURRENT/.manifest" ] || return 1
    # Every listed file intact (extra files such as .DS_Store don't matter)…
    (cd "$CURRENT" && shasum -a 256 -c --quiet .manifest >/dev/null 2>&1) || return 1
    # …and the same release as the source being installed.
    same_dir "$SRC" "$CURRENT" && return 0
    [ "$(manifest_of "$SRC")" = "$(cat "$CURRENT/.manifest")" ]
}
valid_version() { printf '%s' "$1" | grep -Eq '^[0-9][0-9A-Za-z._-]*$'; }
FETCH_TMP=""
FETCH_SRC=""
fetch_release_source() { # fetch_release_source VER — sets FETCH_TMP / FETCH_SRC.
    # Globals, NOT stdout: under $(...) a subshell would lose FETCH_TMP, and the
    # download would never be cleaned up.
    FETCH_TMP="$(mktemp -d)"
    FETCH_SRC=""
    retry 3 curl -fsSL --connect-timeout 20 -o "$FETCH_TMP/src.tgz" \
        "https://github.com/$REPO_SLUG/archive/refs/tags/v$1.tar.gz" >>"$LOG" 2>&1 &&
        tar -xzf "$FETCH_TMP/src.tgz" -C "$FETCH_TMP" || return 1
    FETCH_SRC="$(ls -d "$FETCH_TMP"/*/ 2>/dev/null | head -1)"
    [ -n "$FETCH_SRC" ]
}
apply_code() {
    local ver stage src="$SRC" only_listed=""
    if same_dir "$SRC" "$CURRENT"; then
        # Repairing from the damaged copy itself: RESTORE that exact release. The
        # download is only used if every file listed in the installed manifest
        # matches it byte-for-byte, and only those files are copied — this can
        # never become an unattended update to different code.
        ver="$(cat "$CURRENT/VERSION" 2>/dev/null)"
        src=""
        valid_version "$ver" && fetch_release_source "$ver" && src="$FETCH_SRC"
        if [ -z "$src" ] || ! (cd "$src" && shasum -a 256 -c --quiet "$CURRENT/.manifest" >/dev/null 2>&1); then
            [ -n "$FETCH_TMP" ] && rm -rf "$FETCH_TMP"
            fail "Some app files are damaged and could not be restored automatically. Please open the Install Hinglish Transcriber app and choose Repair."
            return 1
        fi
        only_listed="$CURRENT/.manifest"
        cp "$only_listed" "$FETCH_TMP/manifest" && only_listed="$FETCH_TMP/manifest"
        log "restoring release $ver (verified against its manifest)"
    fi
    ver="$(cat "$src/VERSION" 2>/dev/null)"
    valid_version "$ver" || { fail "The app files to install are incomplete (no valid VERSION)."; return 1; }
    stage="$RELEASES/.$ver.$$"
    mkdir -p "$RELEASES"
    rm -rf "$stage"
    if [ -n "$only_listed" ]; then # restore: exactly the verified, listed files
        mkdir -p "$stage" &&
            (cd "$src" && cut -c67- "$only_listed" | tr '\n' '\0' | cpio -0pdm "$stage" 2>>"$LOG")
    else
        mkdir -p "$stage" &&
            (cd "$src" && find . -type f ! -path "./.*" ! -path "*/__pycache__/*" ! -path "./tests/*" \
                -print0 | cpio -0pdm "$stage" 2>>"$LOG")
    fi
    local copied=$?
    [ -n "$FETCH_TMP" ] && rm -rf "$FETCH_TMP"
    [ $copied -eq 0 ] || { rm -rf "$stage"; fail "Could not copy the app files."; return 1; }
    xattr -dr com.apple.quarantine "$stage" 2>/dev/null || true
    manifest_of "$stage" >"$stage/.manifest"
    : >"$stage/.installed"
    rm -rf "$RELEASES/$ver.old"
    [ -d "$RELEASES/$ver" ] && mv "$RELEASES/$ver" "$RELEASES/$ver.old"
    mv "$stage" "$RELEASES/$ver" || { fail "Could not install the app files."; return 1; }
    # Atomic switch: a half-finished update never leaves 'current' broken.
    ln -sfn "releases/$ver" "$APP_HOME/.current.new" && mv -fh "$APP_HOME/.current.new" "$CURRENT"
    rm -rf "$RELEASES/$ver.old"
    # Keep only the newest two releases (the previous one is the rollback).
    (cd "$RELEASES" && ls -1t | grep -v '^\.' | tail -n +3 | while IFS= read -r d; do rm -rf "./$d"; done)
    return 0
}

MODEL_PY="from huggingface_hub import snapshot_download as s; s('$MODEL_ID', revision='$MODEL_REV'"
check_model() {
    [ -n "$SKIP_MODEL" ] && return 0
    "$PY" -c "$MODEL_PY, local_files_only=True)" >/dev/null 2>&1
}
apply_model() {
    retry 4 "$PY" -c "$MODEL_PY)" >>"$LOG" 2>&1 ||
        { fail "Could not download the speech model. Check your internet connection and try again — the download resumes where it stopped."; return 1; }
}

selftest_key() { echo "$(cat "$CURRENT/VERSION" 2>/dev/null) $(sha_of "$LOCK") $MODEL_REV"; }
check_selftest() {
    [ -n "$SKIP_MODEL" ] && return 0
    [ -f "$APP_HOME/selftest.ok" ] && [ "$(cat "$APP_HOME/selftest.ok")" = "$(selftest_key)" ]
}
apply_selftest() {
    local tmp words
    tmp="$(mktemp -d)"
    /usr/bin/say -o "$tmp/test.aiff" "Hello. This is a quick test of the Hinglish transcriber. Theek hai." 2>>"$LOG" ||
        { rm -rf "$tmp"; fail "Could not create the test recording."; return 1; }
    HF_HUB_OFFLINE=1 "$PY" "$CURRENT/transcribe.py" "$tmp/test.aiff" --output "$tmp/out.txt" >>"$LOG" 2>&1
    words="$(wc -w <"$tmp/out.txt" 2>/dev/null | tr -d ' ')"
    rm -rf "$tmp"
    [ "${words:-0}" -ge 3 ] || { fail "The test transcription did not work. Details are in the log: $LOG"; return 1; }
    selftest_key >"$APP_HOME/selftest.ok"
}

as_quote() { printf '"%s"' "$(printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g')"; }
WRAPPER="$CURRENT/scripts/transcribe-wrapper.sh"
check_app() {
    [ -d "$DROPLET_APP" ] && osadecompile "$DROPLET_APP/Contents/Resources/Scripts/main.scpt" 2>/dev/null | grep -qF "$WRAPPER"
}
apply_app() {
    local tmp
    tmp="$(mktemp -d)"
    # Literal substitution (awk index/substr): no regex or escape processing.
    W="$(as_quote "$WRAPPER")" awk '{ i = index($0, "@WRAPPER@")
        if (i) $0 = substr($0, 1, i - 1) ENVIRON["W"] substr($0, i + 9); print }' \
        "$SRC/installer/app/droplet.applescript" >"$tmp/droplet.applescript"
    rm -rf "$DROPLET_APP"
    mkdir -p "$APPS_DIR"
    osacompile -o "$DROPLET_APP" "$tmp/droplet.applescript" 2>>"$LOG" || { rm -rf "$tmp"; fail "Could not create the app."; return 1; }
    rm -rf "$tmp"
    /usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier local.hinglish-transcriber.droplet" "$DROPLET_APP/Contents/Info.plist" 2>/dev/null ||
        /usr/libexec/PlistBuddy -c "Add :CFBundleIdentifier string local.hinglish-transcriber.droplet" "$DROPLET_APP/Contents/Info.plist"
    codesign --force --deep --sign - "$DROPLET_APP" >>"$LOG" 2>&1 || true
}

agent_loaded() { launchctl print "gui/$(id -u)/$1" >/dev/null 2>&1; }
check_watcher() {
    agent_loaded "$WATCH_LABEL" && [ -d "$WATCHER_APP" ] && [ -d "$WATCH_DIR" ] &&
        [ "$(existing_watch_dir)" = "$WATCH_DIR" ] &&
        grep -qF "$CURRENT/scripts/watch-folder.sh" <(osadecompile "$WATCHER_APP/Contents/Resources/Scripts/main.scpt" 2>/dev/null)
}
apply_watcher() {
    mkdir -p "$WATCH_DIR"
    local args=()
    [ "$VOICE_MEMOS_OPT" = "yes" ] && args+=(--voice-memos)
    "$CURRENT/scripts/install-watcher.sh" ${args[@]+"${args[@]}"} "$WATCH_DIR" >>"$LOG" 2>&1 ||
        { fail "Could not set up automatic transcription."; return 1; }
    set_choice watch_dir "$WATCH_DIR"
}

FDA_PANE="x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles"
watcher_can_read_voice_memos() { # kick the watcher; require a FRESH positive status
    local since row i
    # A status from the last 15 min counts: a busy watcher (mid-transcription)
    # ignores the kick, and its 10-min periodic scan guarantees a recent row.
    since=$(($(date +%s) - 900))
    launchctl kickstart "gui/$(id -u)/$WATCH_LABEL" >/dev/null 2>&1 || return 1
    for i in 1 2 3 4 5 6 7 8 9 10 11 12; do # up to ~24 s
        sleep 2
        # import-status lines (written by watch-folder.sh): EPOCH<TAB>ok|denied<TAB>DIR
        row="$(D="$VOICE_MEMOS" awk -F'\t' '$3 == ENVIRON["D"]' "$STATE_DIR/import-status" 2>/dev/null | tail -1)"
        [ -n "$row" ] && [ "$(printf '%s' "$row" | cut -f1)" -ge "$since" ] || continue
        [ "$(printf '%s' "$row" | cut -f2)" = ok ]
        return
    done
    return 1
}
check_voicememos() {
    [ "$VOICE_MEMOS_OPT" = "yes" ] || return 0
    grep -qF "import_from=$VOICE_MEMOS" "$CONFIG_DIR/watch.conf" 2>/dev/null && watcher_can_read_voice_memos
}
apply_voicememos() {
    grep -qF "import_from=$VOICE_MEMOS" "$CONFIG_DIR/watch.conf" 2>/dev/null || apply_watcher || return 1
    watcher_can_read_voice_memos && return 0
    if [ $INTERACTIVE -eq 0 ]; then
        local stamp="$STATE_DIR/fda-reminded"
        if [ ! -f "$stamp" ] || [ -n "$(find "$stamp" -mtime +6 2>/dev/null)" ]; then # weekly at most
            notify "Voice Memos can't be imported until \"Hinglish Transcriber Watcher\" has Full Disk Access."
            touch "$stamp"
        fi
        fail "Voice Memos needs Full Disk Access for \"Hinglish Transcriber Watcher\" (System Settings → Privacy & Security → Full Disk Access)."
        return 1
    fi
    open "$FDA_PANE" 2>/dev/null
    open -R "$WATCHER_APP" 2>/dev/null
    progress "Waiting for Full Disk Access to be turned on for \"Hinglish Transcriber Watcher\"…"
    local i
    for i in $(seq 1 60); do # up to 5 minutes
        sleep 5
        watcher_can_read_voice_memos && return 0
    done
    fail "Full Disk Access was not turned on. You can do it later; everything else works without it."
}

check_healthcheck() { agent_loaded "$DOCTOR_LABEL" && [ -f "$DOCTOR_PLIST" ] && grep -qF "$CURRENT/installer/install.sh" "$DOCTOR_PLIST"; }
apply_healthcheck() {
    mkdir -p "$(dirname "$DOCTOR_PLIST")"
    local xml_script xml_log
    xml_script="$(printf '%s' "$CURRENT/installer/install.sh" | sed 's/&/\&amp;/g; s/</\&lt;/g')"
    xml_log="$(printf '%s' "$LOG_DIR/healthcheck.log" | sed 's/&/\&amp;/g; s/</\&lt;/g')"
    cat >"$DOCTOR_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$DOCTOR_LABEL</string>
  <key>ProgramArguments</key>
  <array><string>/bin/bash</string><string>$xml_script</string><string>repair</string><string>--non-interactive</string></array>
  <key>RunAtLoad</key><true/>
  <key>StartInterval</key><integer>86400</integer>
  <key>LowPriorityIO</key><true/>
  <key>ProcessType</key><string>Background</string>
  <key>StandardOutPath</key><string>$xml_log</string>
  <key>StandardErrorPath</key><string>$xml_log</string>
</dict>
</plist>
EOF
    plutil -lint -s "$DOCTOR_PLIST" || { fail "Could not set up the health check."; return 1; }
    launchctl bootout "gui/$(id -u)/$DOCTOR_LABEL" 2>/dev/null || true
    launchctl bootstrap "gui/$(id -u)" "$DOCTOR_PLIST" 2>>"$LOG" || { fail "Could not start the health check."; return 1; }
}

# ── runner ───────────────────────────────────────────────────────────────────
run_step() { # run_step NAME → 0 ok, 1 failed
    local s="$1"
    case " ${HT_SKIP_STEPS:-} " in *" $s "*)
        log "step $s: skipped (HT_SKIP_STEPS)"
        return 0
        ;;
    esac
    if "check_$s" 2>/dev/null; then
        log "step $s: ok"
        return 0
    fi
    log "step $s: applying"
    "apply_$s" || return 1
    if "check_$s"; then
        log "step $s: fixed"
        return 0
    fi
    fail "$(title_of "$s") did not complete. Details are in the log: $LOG"
}
take_lock() { # take_lock WAIT_SECONDS — one installer at a time (app, Terminal,
    # self-heal, health check). A kernel lock (flock) on fd 9, held until this
    # script exits: released automatically even if it crashes — no stale locks.
    exec 9>>"$APP_HOME/.install.lock"
    /usr/bin/perl -MFcntl=:flock -e '
        open(my $f, ">&=9") or exit 2;
        my $wait = shift;
        if ($wait > 0) {
            local $SIG{ALRM} = sub { exit 1 };
            alarm $wait;
            flock($f, LOCK_EX) or exit 1;
            exit 0;
        }
        exit(flock($f, LOCK_EX | LOCK_NB) ? 0 : 1);
    ' "${1:-0}" && return 0
    # Not fail(): a busy lock is not a problem with the installation, so it must
    # not overwrite the error the user may be shown.
    log "lock busy: another installation or repair is running"
    echo "Another installation or repair is already running." >&2
    exit 75
}
SESSION="$APP_HOME/.gui-session" # present while the installer app runs its steps
gui_session_active() { [ -f "$SESSION" ] && [ -z "$(find "$SESSION" -mmin +180 2>/dev/null)" ]; }
notify_failure_once() { # background repairs: tell the user once per distinct problem
    local msg key seen="$STATE_DIR/repair-notified"
    msg="$(cat "$LAST_ERR" 2>/dev/null)"
    [ -n "$msg" ] || return 0
    key="$(printf '%s' "$msg" | shasum | cut -c1-12)"
    grep -qx "$key" "$seen" 2>/dev/null && return 0
    echo "$key" >>"$seen"
    notify "Needs attention: $msg"
}

case "$MODE" in
    steps)
        for s in $STEPS; do printf '%s\t%s\n' "$s" "$(title_of "$s")"; done
        ;;
    session-begin) : >"$SESSION" ;;
    session-end) rm -f "$SESSION" ;;
    step)
        case " $STEPS " in *" $STEP_NAME "*) ;; *) echo "unknown step: $STEP_NAME" >&2 && exit 2 ;; esac
        take_lock 900 # wait for a background repair to finish instead of failing
        [ "$STEP_NAME" = "voicememos" ] && [ -n "${HT_VOICE_MEMOS:-}" ] && VOICE_MEMOS_OPT="$HT_VOICE_MEMOS"
        set_choice voice_memos "$VOICE_MEMOS_OPT"
        rm -f "$LAST_ERR"
        # Only the plain-English reason reaches the app; tool noise goes to the log.
        run_step "$STEP_NAME" 2>>"$LOG"
        rc=$?
        [ $rc -ne 0 ] && cat "$LAST_ERR" >&2 2>/dev/null
        exit $rc
        ;;
    where)
        echo "$WATCH_DIR"
        ;;
    install | repair)
        if [ $INTERACTIVE -eq 0 ] && gui_session_active; then
            log "the installer app is running; background $MODE skipped"
            exit 0
        fi
        take_lock 0
        set_choice voice_memos "$VOICE_MEMOS_OPT"
        rm -f "$LAST_ERR"
        log "=== $MODE (source $SRC) ==="
        failed=0
        for s in $STEPS; do
            progress "• $(title_of "$s")…"
            if ! run_step "$s"; then
                if [ "$s" = voicememos ]; then # optional: never blocks the rest
                    progress "  (skipped — Voice Memos import needs Full Disk Access)"
                    continue
                fi
                failed=1
                # A first install stops (later steps need earlier ones); a repair of
                # an existing install keeps going so one broken part never stops
                # the others from being fixed.
                [ -f "$CURRENT/.installed" ] || break
            fi
        done
        if [ $failed -eq 1 ]; then
            [ $INTERACTIVE -eq 0 ] && notify_failure_once
            exit 1
        fi
        rm -f "$STATE_DIR/repair-notified" # all good: a problem that returns is reported again
        progress "✓ Hinglish Transcriber is ready. Drop recordings into: $WATCH_DIR"
        ;;
    doctor)
        broken=0
        for s in $STEPS; do
            case " ${HT_SKIP_STEPS:-} " in *" $s "*) echo "skipped $(title_of "$s")" && continue ;; esac
            if "check_$s" 2>/dev/null; then echo "ok      $(title_of "$s")"; else
                echo "BROKEN  $(title_of "$s")"
                broken=1
            fi
        done
        exit $broken
        ;;
    uninstall)
        [ -d "$APP_HOME" ] && take_lock 60 # (leftovers are removed even without it)
        for label in "$WATCH_LABEL" "$DOCTOR_LABEL"; do launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true; done
        rm -f "$WATCH_PLIST" "$DOCTOR_PLIST"
        rm -rf "$DROPLET_APP" "$WATCHER_APP"
        rm -rf "$APP_HOME" "$LOG_DIR"
        if [ $ALL -eq 1 ]; then
            for d in "$CONFIG_DIR" "$STATE_DIR"; do # only ever our own, app-specific folders
                [ "$(basename "$d")" = hinglish-transcriber ] && rm -rf "$d"
            done
            rm -rf "$HOME/.cache/huggingface/hub/models--${MODEL_ID//\//--}"
        fi
        echo "Hinglish Transcriber was removed. Your recordings and transcripts were not touched."
        ;;
esac
