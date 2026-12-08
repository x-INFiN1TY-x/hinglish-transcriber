# Automatic transcription of a folder (macOS)

```bash
scripts/install-watcher.sh "/path/to/Audio Recordings"                 # watch a folder
scripts/install-watcher.sh --voice-memos "/path/to/Audio Recordings"   # + import Voice Memos
scripts/install-watcher.sh --uninstall                                  # remove
```

## How it works

- A LaunchAgent (`local.hinglish-transcriber.watch`) watches the folder and runs
  `scripts/watch-folder.sh` whenever it changes, every 10 minutes, and at login.
- New audio files without a `.txt` are transcribed one at a time through
  `scripts/transcribe-wrapper.sh` (notification when done, and the transcript
  opens, as with the droplet). Files already present at install time are left alone,
  and failures are not retried in a loop.
- Files still being written are waited for (size stable for 30 s). A file that
  changes after an attempt (e.g. a recording that kept growing) is retried, at
  most 3 times; a transcript older than its audio is redone; renames are not
  re-transcribed.
- If the folder is privacy-protected (Desktop, Documents, Downloads), macOS asks
  once whether **Hinglish Transcriber Watcher** may access it. Only that small
  applet gets access (bash is never granted anything). If access is missing,
  the log and a notification say so.
- Log: `~/.local/state/hinglish-transcriber/watch.log` (only scans that do
  something; rotated at 1 MB; `HT_VERBOSE=1` logs every scan); seen list:
  `watch-seen.txt` in the same directory (delete a file's line and its `.txt`
  to re-transcribe it, or `touch` the audio file; deleting the whole list re-marks
  everything as backlog). Before any redo the old transcript is kept as
  `<name>.before-<timestamp>.txt`, so edits are never lost.
- Unattended mode: failures only notify (no modal dialog that would stall the queue).

## Voice Memos (iPhone recordings included)

With `--voice-memos` (or `import_from=DIR` lines in
`~/.config/hinglish-transcriber/watch.conf`), new recordings in the Voice Memos
library — including iPhone recordings synced via iCloud — are copied into the
watched folder as `Voice Memo YYYY-MM-DD HH.MM.m4a` and transcribed. Recordings
already in the library at install time are left alone; a recording you also
export by hand is never transcribed twice (identical content is detected, and a
later manual export reuses the existing transcript).

The Voice Memos library is Apple app data: macOS only lets the watcher read it
with **Full Disk Access** (System Settings → Privacy & Security → Full Disk
Access → add "Hinglish Transcriber Watcher"). There is no prompt; without it the
log and a notification say "cannot read import folder". Whatever is in the
library when access first works is treated as backlog and never imported.

Import sources live in `~/.config/hinglish-transcriber/watch.conf`
(`import_from=DIR`, whole-line `#` comments). Editing it takes effect within 10
minutes (the agent also scans every 10 minutes as a safety net); a newly added
folder's existing contents become backlog. Re-running the installer rebuilds
the app, after which macOS may ask for its permissions again.

If iCloud "Desktop & Documents" sync is on, imported memos (and transcripts) in a
Desktop folder are uploaded to iCloud Drive.

## Security trade-off — read before granting Full Disk Access

Whatever permission the watcher app holds is inherited by everything it runs:
the repo scripts, `transcribe.py`/`engine.py`, your Python site-packages and
ffmpeg — all of which any program running as your user account can modify.

- **Desktop/Documents access** (folder watcher only): a program that modifies
  one of those files can read that folder whenever it changes and every 10
  minutes (the watcher's safety-net scan).
- **Full Disk Access** (needed for Voice Memos import): the same program could
  read *all* protected user data — Mail, Messages, Safari, other apps' data and
  iCloud-synced files — and possibly privacy settings — on the same schedule.

Grant Full Disk Access only on a machine where you trust all installed
software. Lower-risk alternative that needs no grant at all: drag new
recordings from Voice Memos into the watched folder (or onto the Hinglish
Transcriber app), and keep the watched folder outside Desktop/Documents.
To undo: `scripts/install-watcher.sh --uninstall`, then remove the app under
System Settings → Privacy & Security → Full Disk Access / Files and Folders.
