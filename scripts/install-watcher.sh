#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Install (or remove) automatic transcription of new recordings in a folder.
# macOS only.
#
#   scripts/install-watcher.sh [--voice-memos] [--import-from DIR]... "/path/to/Audio Recordings"
#   scripts/install-watcher.sh --uninstall
#
# --voice-memos: also import new recordings from the Voice Memos library
#   (iPhone recordings synced via iCloud included) into the watched folder.
#
# How it works: a LaunchAgent watches the folder and, on any change, launches
# "Hinglish Transcriber Watcher.app" — a tiny AppleScript applet that runs
# scripts/watch-folder.sh. The applet (not bash) is what macOS asks you to allow
# when the folder is privacy-protected (Desktop/Documents/Downloads): granting
# access to ONE small app is much safer than giving bash Full Disk Access.
# Files already in the folder at install time are left alone.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LABEL="${HT_WATCH_LABEL:-local.hinglish-transcriber.watch}" # overridable for sandboxed tests
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
APP="$HOME/Applications/Hinglish Transcriber Watcher.app"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/hinglish-transcriber"
LOG="$STATE_DIR/watch.log"
DOMAIN="gui/$(id -u)"

[ "$(uname -s)" = "Darwin" ] || { echo "macOS only" >&2; exit 1; }

uninstall() {
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
    rm -rf "$APP"
    echo "Removed the watcher (transcripts and logs are kept)."
}

if [ "${1:-}" = "--uninstall" ]; then
    uninstall
    exit 0
fi

VOICE_MEMOS="$HOME/Library/Group Containers/group.com.apple.VoiceMemos.shared/Recordings"
IMPORT_DIRS=()
while [ $# -gt 1 ]; do
    case "$1" in
        --voice-memos) IMPORT_DIRS+=("$VOICE_MEMOS") && shift ;;
        --import-from) IMPORT_DIRS+=("$2") && shift 2 ;;
        *) break ;;
    esac
done
WATCH_DIR="${1:?usage: install-watcher.sh [--voice-memos] [--import-from DIR]... WATCH_DIR | --uninstall}"
WATCH_DIR="$(cd "$WATCH_DIR" && pwd)" # absolute; also fails early if unreadable
mkdir -p "$STATE_DIR" "$HOME/Applications" "$HOME/Library/LaunchAgents"
launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true # reinstall cleanly

# 1. Leave the existing backlog alone. The applet below pins the same
#    XDG_STATE_HOME, so installer and watcher always share one seen list.
# Import folders go to watch.conf (read by watch-folder.sh), NOT into the applet:
# changing them later never re-signs the app, so its folder permission survives.
CONF_DIR="${HINGLISH_CONFIG_DIR:-$HOME/.config/hinglish-transcriber}"
mkdir -p "$CONF_DIR"
{
    echo "# Written by install-watcher.sh — folders whose new recordings are imported."
    for d in ${IMPORT_DIRS[@]+"${IMPORT_DIRS[@]}"}; do echo "import_from=$d"; done
} >"$CONF_DIR/watch.conf"
# Only on the FIRST install: re-running (a repair) must not re-mark recordings
# that arrived while the watcher was down as backlog. New import folders are
# initialised by the watcher itself on its first readable scan.
if [ ! -f "$STATE_DIR/watch-seen.txt" ]; then
    XDG_STATE_HOME="$(dirname "$STATE_DIR")" HINGLISH_CONFIG_DIR="$CONF_DIR" \
        "$SCRIPT_DIR/watch-folder.sh" --init "$WATCH_DIR"
fi

# 2. Build the applet. Paths are embedded as AppleScript string literals.
as_quote() { printf '"%s"' "$(printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g')"; }
TMP="$(mktemp -d)"
SRC="$TMP/watcher.applescript"
cat >"$SRC" <<EOF
-- Hinglish Transcriber Watcher — launched by launchd ($LABEL) on folder changes.
on run
	do shell script "XDG_STATE_HOME=" & quoted form of $(as_quote "$(dirname "$STATE_DIR")") & " HINGLISH_CONFIG_DIR=" & quoted form of $(as_quote "$CONF_DIR") & " " & quoted form of $(as_quote "$SCRIPT_DIR/watch-folder.sh") & " " & quoted form of $(as_quote "$WATCH_DIR") & " >> " & quoted form of $(as_quote "$LOG") & " 2>&1"
end run
EOF
# Rebuild the applet only if its command changed: macOS ties folder / Full Disk
# Access permissions to the exact app, so a rebuilt applet loses them.
if [ -d "$APP" ] && [ "$(osadecompile "$APP/Contents/Resources/Scripts/main.scpt" 2>/dev/null)" = "$(osacompile -o "$TMP/check.scpt" "$SRC" >/dev/null 2>&1 && osadecompile "$TMP/check.scpt" 2>/dev/null)" ]; then
    echo "Watcher app unchanged — keeping it (and its permissions)."
    REBUILT=0
else
    rm -rf "$APP"
    osacompile -o "$APP" "$SRC"
    REBUILT=1
fi
rm -rf "$TMP"
if [ "$REBUILT" -eq 1 ]; then # never touch a kept app: edits break its signature
    INFO="$APP/Contents/Info.plist"
    plist_put() { # plist_put KEY TYPE VALUE — set, or add if missing
        /usr/libexec/PlistBuddy -c "Set :$1 $3" "$INFO" 2>/dev/null ||
            /usr/libexec/PlistBuddy -c "Add :$1 $2 $3" "$INFO"
    }
    plist_put CFBundleIdentifier string local.hinglish-transcriber.watcher
    plist_put LSUIElement bool true # no Dock icon
    for key in NSDesktopFolderUsageDescription NSDocumentsFolderUsageDescription \
        NSDownloadsFolderUsageDescription; do
        plist_put "$key" string "Transcribes new recordings in the folder you chose."
    done
    codesign --force --deep --sign - "$APP" # re-sign after editing Info.plist
fi

# 3. LaunchAgent: run the applet whenever the folder changes (and at login).
xml() { printf '%s' "$1" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g'; }
cat >"$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array><string>/usr/bin/open</string><string>-W</string><string>-g</string><string>$(xml "$APP")</string></array>
  <key>WatchPaths</key><array><string>$(xml "$WATCH_DIR")</string>$(for d in ${IMPORT_DIRS[@]+"${IMPORT_DIRS[@]}"}; do printf '<string>%s</string>' "$(xml "$d")"; done)</array>
  <key>RunAtLoad</key><true/>
  <key>ThrottleInterval</key><integer>15</integer>
  <key>StartInterval</key><integer>600</integer>
  <key>StandardOutPath</key><string>$(xml "$LOG")</string>
  <key>StandardErrorPath</key><string>$(xml "$LOG")</string>
</dict>
</plist>
EOF
plutil -lint -s "$PLIST"
launchctl bootstrap "$DOMAIN" "$PLIST"
echo "Watching: $WATCH_DIR"
echo "Log:      $LOG"
echo "Remove:   $0 --uninstall"
