#!/bin/bash
# Build "dist/Install Hinglish Transcriber.app" and its zip from the COMMITTED
# tree (git archive — never stray local files). macOS only. Used by the release
# workflow; run locally to test:  installer/build-app.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VER="$(cat "$ROOT/VERSION")"
DIST="$ROOT/dist"
APP="$DIST/Install Hinglish Transcriber.app"
[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] ||
    echo "warning: uncommitted changes are NOT included (built from HEAD)" >&2

rm -rf "$DIST"
mkdir -p "$DIST"
osacompile -o "$APP" "$ROOT/installer/app/installer.applescript"
PAYLOAD="$APP/Contents/Resources/payload"
mkdir -p "$PAYLOAD"
git -C "$ROOT" archive --format=tar HEAD | tar -x -C "$PAYLOAD"
rm -rf "$PAYLOAD/tests" "$PAYLOAD/.github" "$PAYLOAD/evaluation" # not needed to run
INFO="$APP/Contents/Info.plist"
put() { /usr/libexec/PlistBuddy -c "Set :$1 $3" "$INFO" 2>/dev/null || /usr/libexec/PlistBuddy -c "Add :$1 $2 $3" "$INFO"; }
put CFBundleIdentifier string local.hinglish-transcriber.installer
put CFBundleShortVersionString string "$VER"
codesign --force --deep --sign - "$APP" # ad-hoc: unsigned for Gatekeeper ("Open Anyway" once)
(cd "$DIST" && ditto -c -k --keepParent "Install Hinglish Transcriber.app" "Install-Hinglish-Transcriber-$VER.zip")
echo "built: $DIST/Install-Hinglish-Transcriber-$VER.zip"
