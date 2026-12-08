# Installer (maintainers)

| File | Role |
|---|---|
| `install.sh` | The installer core: install / repair / doctor / uninstall, one idempotent step at a time |
| `app/installer.applescript` | "Install Hinglish Transcriber.app" — the double-click GUI around `install.sh` |
| `app/droplet.applescript` | The drag-and-drop "Hinglish Transcriber.app" the installer creates |
| `build-app.sh` | Builds the installer app + zip from the committed tree (`dist/`) |
| `bootstrap.sh` | Terminal one-liner: downloads the latest release and runs `install.sh` |
| `requirements-macos.in` / `.lock` | Runtime dependencies; the lock pins every package + sha256 |

Installed layout: `~/Library/Application Support/Hinglish Transcriber/` (`bin/uv`, `python/`,
`venv/`, `releases/<version>/`, `current` → active release), logs in
`~/Library/Logs/Hinglish Transcriber/`. A LaunchAgent runs `install.sh repair` at login and daily;
the launcher runs it when a transcription fails because the installation is broken.

## Updating dependencies

Edit `requirements-macos.in`, then regenerate the lock for every macOS-arm64 wheel variant
(downloads only — nothing is executed):

```bash
for p in macosx_11_0_arm64 macosx_12_0_arm64 macosx_13_0_arm64 macosx_14_0_arm64; do
  pip download -r installer/requirements-macos.in --platform $p --python-version 3.12 \
    --implementation cp --abi cp312 --only-binary=:all: -d /tmp/wheels/$p
done
# then write "name==version --hash=sha256:…" for every wheel (see git history of the lock)
```

Bump `UV_VERSION`/`UV_SHA256` or `MODEL_REV` in `install.sh` the same way: pin, never "latest".

## Releasing

Bump `VERSION`, commit, then `git tag v$(cat VERSION) && git push --tags`. The *Release*
workflow builds the app on macOS and attaches the zip to the GitHub release.

## Trust model

- **What is verified:** `uv` (pinned version + SHA-256, checked before it ever runs); every
  Python package (`--require-hashes`, no extra index); the model (pinned commit, safetensors).
- **What is trusted:** HTTPS to github.com and this repository's owner account — the
  installer app and the bootstrap tarball are not separately signed, and git tags are mutable.
  Each release publishes the zip's SHA-256. The app is ad-hoc signed, not notarized, which is
  why macOS asks for "Open Anyway" once.
- **Permissions:** the watcher app's folder / Full Disk Access permission extends to the code
  it runs (all user-writable) — see `docs/WATCHER.md` before enabling Voice Memos import.
