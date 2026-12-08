#!/bin/bash
# Terminal one-liner install (no Gatekeeper prompt):
#   curl -fsSL https://raw.githubusercontent.com/x-INFiN1TY-x/hinglish-transcriber/main/installer/bootstrap.sh | bash
# Installs the latest RELEASE (or HT_REF=<tag> explicitly) — never unreleased code.
# Trust model: HTTPS to github.com and this repository's owner account; tags are
# mutable and the tarball has no separate signature. The installer itself then
# verifies everything it downloads (pinned uv checksum, hash-locked packages,
# pinned model revision).
set -euo pipefail

TMP_DIR="" # global: the EXIT trap runs after main() returns
cleanup() { [ -n "$TMP_DIR" ] && rm -rf "$TMP_DIR"; return 0; }
trap cleanup EXIT

main() { # everything inside a function: a truncated download cannot run partway
    local repo="${HT_REPO:-x-INFiN1TY-x/hinglish-transcriber}" ref="${HT_REF:-}"
    if [ -z "$ref" ]; then
        ref="$(curl -fsSL "https://api.github.com/repos/$repo/releases/latest" |
            sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -1)" || ref=""
        if [ -z "$ref" ]; then
            echo "Could not look up the latest Hinglish Transcriber release (no internet, or" >&2
            echo "GitHub's rate limit). Please try again in a few minutes." >&2
            exit 1
        fi
    fi
    TMP_DIR="$(mktemp -d)"
    echo "Downloading Hinglish Transcriber ${ref}..." # braces: bash 3.2 may read UTF-8 bytes as name chars
    curl -fsSL --retry 5 "https://github.com/$repo/archive/refs/tags/$ref.tar.gz" | tar -xz -C "$TMP_DIR"
    /bin/bash "$TMP_DIR"/*/installer/install.sh install "$@"
}

main "$@"
