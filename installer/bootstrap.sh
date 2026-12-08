#!/bin/bash
# Terminal one-liner install (no Gatekeeper prompt):
#   curl -fsSL https://raw.githubusercontent.com/x-INFiN1TY-x/hinglish-transcriber/main/installer/bootstrap.sh | bash
# Downloads the latest release (or HT_REF) and runs installer/install.sh.
set -euo pipefail
REPO="${HT_REPO:-x-INFiN1TY-x/hinglish-transcriber}"
REF="${HT_REF:-}"
if [ -z "$REF" ]; then
    REF="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" 2>/dev/null |
        sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -1)"
fi
REF="${REF:-main}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "Downloading Hinglish Transcriber ($REF)…"
curl -fsSL --retry 5 "https://github.com/$REPO/archive/$REF.tar.gz" | tar -xz -C "$tmp"
bash "$tmp"/*/installer/install.sh install "$@"
