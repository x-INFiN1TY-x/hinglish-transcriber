#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Hinglish Transcriber — folder watcher (one scan; launchd re-runs it on change)
# ─────────────────────────────────────────────────────────────────────────────
# Transcribes audio files in WATCH_DIR that need it, through
# transcribe-wrapper.sh (queued one at a time, notifies). Bookkeeping lives in
# $STATE_DIR/watch-seen.txt, one line per file:  PATH<TAB>SIZE<TAB>MTIME<TAB>N
#   N = "init"  file was present at install time (or a rename) → never touched
#   N = 1,2,3   number of attempts on that path
# (A legacy line holding only a path is treated like "init".)
# A file is transcribed when ALL hold:
#   * its transcript is missing or older than the audio;
#   * it was never attempted, or changed (size/mtime) since the last attempt —
#     so a failure is not retried in a loop, but a recording that kept growing
#     after an attempt is retried (at most MAX_ATTEMPTS times);
#   * it is not a rename of an already-handled file (same size + mtime);
#   * its size has been stable for STABLE_SECS (still being written otherwise).
# A missing seen list is re-initialised (everything present = backlog), so
# deleting it never transcribes the whole folder.
#
# Import: with --import-from DIR (repeatable) or `import_from=DIR` lines in
# $HINGLISH_CONFIG_DIR/watch.conf, new audio in DIR (e.g. the Voice Memos
# library) is first COPIED into WATCH_DIR — "20261208 103938.m4a" becomes
# "Voice Memo 2026-12-08 10.39.m4a" — and then transcribed like any other file.
# Sources present at --init time are backlog ($STATE_DIR/import-seen.txt); a
# source whose content is already in WATCH_DIR (manual export) is not copied,
# and a manual export of an already-transcribed file reuses its transcript.
#
#   scripts/watch-folder.sh [--import-from DIR]... WATCH_DIR          # scan
#   scripts/watch-folder.sh --init [--import-from DIR]... WATCH_DIR   # backlog
#
# Environment: HT_WRAPPER, HT_STABLE_SECS (30), HT_WAIT_SECS (10),
#              HT_MAX_WAITS (60), HT_MAX_ATTEMPTS (3), XDG_STATE_HOME.
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WRAPPER="${HT_WRAPPER:-$SCRIPT_DIR/transcribe-wrapper.sh}"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/hinglish-transcriber"
SEEN="$STATE_DIR/watch-seen.txt"
STABLE_SECS="${HT_STABLE_SECS:-30}"
MAX_ATTEMPTS="${HT_MAX_ATTEMPTS:-3}"
EXTS="m4a mp3 wav flac ogg aac webm mp4 wma"
TAB="$(printf '\t')"

INIT=0
IMPORT_DIRS=()
while [ $# -gt 1 ]; do
    case "$1" in
        --init) INIT=1 && shift ;;
        --import-from) IMPORT_DIRS+=("$2") && shift 2 ;;
        *) break ;;
    esac
done
WATCH_DIR="${1:?usage: watch-folder.sh [--init] [--import-from DIR]... WATCH_DIR}"
CONF="${HINGLISH_CONFIG_DIR:-$HOME/.config/hinglish-transcriber}/watch.conf"
if [ -f "$CONF" ]; then # bash 3.2 compatible
    while IFS= read -r line || [ -n "$line" ]; do
        line="$(printf '%s' "$line" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
        case "$line" in "#"*) continue ;; esac # whole-line comments only: paths may contain '#'
        case "$line" in import_from=*)
            d="${line#import_from=}"
            IMPORT_DIRS+=("${d/#\~/$HOME}")
            ;;
        esac
    done <"$CONF"
fi
IMPORTED="$STATE_DIR/import-seen.txt"
# import-seen.txt lines:  #dir<TAB>DIR                        folder initialised
#                         SRC<TAB>DEST<TAB>SIZE<TAB>MTIME<TAB>KIND<TAB>AT<TAB>DSIZE<TAB>DMTIME
#   KIND = backlog|copied|dup; AT = first import (epoch); DSIZE/DMTIME = our copy
# (legacy SRC<TAB>DEST lines are final: never re-imported)
mkdir -p "$STATE_DIR"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }
# Keep the log (launchd appends our stdout to it) bounded: rotate at 1 MB.
WLOG="$STATE_DIR/watch.log"
if [ -f "$WLOG" ] && [ "$(wc -c <"$WLOG" | tr -d ' ')" -gt 1048576 ]; then
    mv -f "$WLOG" "$WLOG.1"
fi
notify_err() {
    osascript -e "display notification \"$(printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g')\" with title \"🎙️ Hinglish Transcriber\"" 2>/dev/null || true
}

# A privacy denial (macOS TCC) makes the glob below silently match nothing, so
# check readability explicitly and say so — never fail quietly.
if ! ls "$WATCH_DIR" >/dev/null 2>&1; then
    log "ERROR: cannot read $WATCH_DIR — allow folder access for the watcher app in"
    log "       System Settings → Privacy & Security → Files and Folders"
    osascript -e 'display notification "Cannot read the watched folder — allow access in Privacy & Security → Files and Folders" with title "🎙️ Hinglish Transcriber"' 2>/dev/null || true
    exit 1
fi

audio_files() { # one path per line, non-recursive, no hidden files
    local f ext lower
    for f in "$WATCH_DIR"/*; do
        [ -f "$f" ] || continue
        case "$f" in *"$TAB"* | *"
"*)
            log "skipping (tab/newline in name): $f" >&2
            continue
            ;;
        esac
        ext="${f##*.}"
        lower="$(printf '%s' "$ext" | tr '[:upper:]' '[:lower:]')"
        case " $EXTS " in *" $lower "*) printf '%s\n' "$f" ;; esac
    done
}
# GNU stat (Linux) vs BSD stat (macOS). Probe once: on Linux `stat -f` means
# "file system status" and prints garbage instead of failing.
if stat -c %s / >/dev/null 2>&1; then
    size_of() { stat -c %s "$1" 2>/dev/null || echo -1; }
    mtime_of() { stat -c %Y "$1" 2>/dev/null || echo -1; }
else
    size_of() { stat -f %z "$1" 2>/dev/null || echo -1; }
    mtime_of() { stat -f %m "$1" 2>/dev/null || echo -1; }
fi
entry_of() { P="$1" awk -F'\t' '$1 == ENVIRON["P"] { print; exit }' "$SEEN"; } # path → line
field() { printf '%s' "$1" | cut -f"$2"; }
put_entry() { # put_entry PATH SIZE MTIME N — replace any line for PATH
    local tmp="$SEEN.tmp.$$"
    # All-or-nothing: a truncated list would lose the backlog markers.
    if P="$1" awk -F'\t' '$1 != ENVIRON["P"]' "$SEEN" >"$tmp" &&
        printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >>"$tmp" &&
        mv "$tmp" "$SEEN"; then
        return 0
    fi
    rm -f "$tmp"
    log "ERROR: could not update $SEEN — stopping"
    exit 1
}
is_rename_of_handled() { # same size+mtime as an entry whose path no longer exists
    local s="$1" m="$2" p ps pm rest
    while IFS="$TAB" read -r p ps pm rest; do
        [ -n "$ps" ] && [ "$ps" = "$s" ] && [ "$pm" = "$m" ] && [ ! -e "$p" ] && return 0
    done <"$SEEN"
    return 1
}
init_backlog() {
    local n=0 f
    touch "$SEEN"
    while IFS= read -r f; do
        [ -n "$(entry_of "$f")" ] && continue
        put_entry "$f" "$(size_of "$f")" "$(mtime_of "$f")" init
        n=$((n + 1))
    done < <(audio_files)
    log "init: marked $n existing file(s) in $WATCH_DIR as backlog"
}

# ── import from other folders (e.g. the Voice Memos library) ─────────────────
# Each folder's existing contents become backlog the first time it is READABLE
# (marked "#dir"), so installing without access and granting it later — or
# adding a folder to watch.conf by hand — never floods the folder with imports.
import_sources_in() { # top-level audio files of one import dir
    local f
    for f in "$1"/*; do
        [ -f "$f" ] || continue
        case "$f" in *"$TAB"* | *"
"*) continue ;; esac
        case "$(printf '%s' "${f##*.}" | tr '[:upper:]' '[:lower:]')" in
            m4a | mp3 | wav | aac | caf | flac) printf '%s\n' "$f" ;;
        esac
    done
}
import_sources() {
    local d
    for d in ${IMPORT_DIRS[@]+"${IMPORT_DIRS[@]}"}; do import_sources_in "$d"; done
}
import_entry() { P="$1" awk -F'\t' '$1 == ENVIRON["P"] { print; exit }' "$IMPORTED"; }
dir_initialised() {
    P="$1" awk -F'\t' '$1 == "#dir" && $2 == ENVIRON["P"] { f = 1; exit } END { exit !f }' "$IMPORTED"
}
put_import() { # put_import SRC DEST SIZE MTIME KIND [AT DSIZE DMTIME] — replace SRC's line
    local tmp="$IMPORTED.tmp.$$"
    if P="$1" awk -F'\t' '$1 != ENVIRON["P"]' "$IMPORTED" >"$tmp" &&
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" \
            "${6:-}" "${7:-}" "${8:-}" >>"$tmp" &&
        mv "$tmp" "$IMPORTED"; then
        return 0
    fi
    rm -f "$tmp"
    log "ERROR: could not update $IMPORTED — stopping"
    exit 1
}
init_import_dir() { # mark a readable folder's current contents as backlog
    local d="$1" n=0 src
    if ! ls "$d" >/dev/null 2>&1; then
        log "WARNING: $d is not readable now; its contents will become backlog on the"
        log "         first scan that can read it (nothing already there is imported)"
        return 1
    fi
    while IFS= read -r src; do
        [ -n "$(import_entry "$src")" ] && continue
        put_import "$src" "" "$(size_of "$src")" "$(mtime_of "$src")" backlog
        n=$((n + 1))
    done < <(import_sources_in "$d")
    printf '#dir\t%s\n' "$d" >>"$IMPORTED" || { log "ERROR: could not update $IMPORTED"; exit 1; }
    log "init: marked $n existing file(s) in $d as backlog"
}
VM_NAME_RE='^([0-9]{4})([0-9]{2})([0-9]{2}) ([0-9]{2})([0-9]{2})[0-9]{2}(.*)\.([A-Za-z0-9]+)$'
pretty_name() { # "20261208 103938.m4a" → "Voice Memo 2026-12-08 10.39.m4a"
    local b="${1##*/}"
    if [[ $b =~ $VM_NAME_RE ]]; then
        printf 'Voice Memo %s-%s-%s %s.%s%s.%s' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" \
            "${BASH_REMATCH[3]}" "${BASH_REMATCH[4]}" "${BASH_REMATCH[5]}" \
            "${BASH_REMATCH[6]}" "${BASH_REMATCH[7]}"
    else
        printf '%s' "$b"
    fi
}
identical_in_watch() { # print a WATCH_DIR file with the same content as SRC
    local src="$1" s g
    s="$(size_of "$src")"
    while IFS= read -r g; do
        [ "$(size_of "$g")" = "$s" ] && cmp -s "$src" "$g" && { printf '%s' "$g"; return 0; }
    done < <(audio_files)
    return 1
}
stable_size() { # print the size if stable over STABLE_SECS, else fail
    local s1 s2
    s1="$(size_of "$1")"
    sleep "$STABLE_SECS"
    s2="$(size_of "$1")"
    [ "$s1" = "$s2" ] && [ "$s2" -gt 0 ] && printf '%s' "$s2"
}
copy_in() { # copy_in SRC DEST — under a non-audio name first, so no scan sees a partial file
    cp "$1" "$2.part" && mv "$2.part" "$2" && return 0
    rm -f "$2.part"
    return 1
}
PENDING_IMPORT=0 # kept for the main loop; imports never wait in-process
IMPORT_STATUS="$STATE_DIR/import-status" # EPOCH<TAB>ok|denied<TAB>DIR — read by the installer
record_import_status() {
    printf '%s\t%s\t%s\n' "$(date +%s)" "$1" "$2" >>"$IMPORT_STATUS"
    if [ "$(wc -l <"$IMPORT_STATUS" | tr -d ' ')" -gt 200 ]; then # stay small
        tail -n 50 "$IMPORT_STATUS" >"$IMPORT_STATUS.tmp" && mv "$IMPORT_STATUS.tmp" "$IMPORT_STATUS"
    fi
}
import_new() {
    local d src e kind dest s m base n at
    [ ${#IMPORT_DIRS[@]} -eq 0 ] && return 0
    for d in "${IMPORT_DIRS[@]}"; do
        if ! ls "$d" >/dev/null 2>&1; then
            record_import_status denied "$d"
            log "ERROR: cannot read import folder $d — grant the watcher app access"
            log "       (Voice Memos: System Settings → Privacy & Security → Full Disk Access)"
            notify_err "Cannot read $(basename "$d") — grant access in Privacy & Security"
            continue
        fi
        record_import_status ok "$d"
        if ! dir_initialised "$d"; then
            init_import_dir "$d" # first readable scan: existing contents are backlog
            continue
        fi
        while IFS= read -r src; do
            e="$(import_entry "$src")"
            s="$(size_of "$src")"
            m="$(mtime_of "$src")"
            if [ -n "$e" ]; then
                kind="$(field "$e" 5)"
                dest="$(field "$e" 2)"
                case "$kind" in "" | backlog) continue ;; esac # legacy/backlog: final
                [ "$(field "$e" 3)" = "$s" ] && [ "$(field "$e" 4)" = "$m" ] && continue
                at="$(field "$e" 6)"
                # Re-copy only a recording that kept GROWING shortly after import
                # (e.g. caught mid-recording), and only over our untouched copy —
                # never for renames/trims in Voice Memos or user-edited copies.
                if [ "$kind" != copied ] || [ ! -e "$dest" ] ||
                    [ "$s" -le "$(field "$e" 3)" ] ||
                    [ $(($(date +%s) - ${at:-0})) -gt $((6 * 3600)) ] ||
                    [ "$(size_of "$dest")" != "$(field "$e" 7)" ] ||
                    [ "$(mtime_of "$dest")" != "$(field "$e" 8)" ]; then
                    put_import "$src" "$dest" "$s" "$m" "$kind" "$at" "$(field "$e" 7)" "$(field "$e" 8)"
                    log "import: $src changed; $dest left alone"
                    continue
                fi
                s="$(stable_size "$src")" || { log "import: still being written: $src"; continue; }
                if copy_in "$src" "$dest"; then # recording continued after import
                    put_import "$src" "$dest" "$s" "$(mtime_of "$src")" copied "$at" \
                        "$(size_of "$dest")" "$(mtime_of "$dest")"
                    log "import: re-copied grown source $src → $dest"
                fi
                continue
            fi
            s="$(stable_size "$src")" || { log "import: still being written: $src"; continue; }
            m="$(mtime_of "$src")"
            if dest="$(identical_in_watch "$src")"; then
                put_import "$src" "$dest" "$s" "$m" dup
                log "import: $src is already here as $dest"
                continue
            fi
            base="$(pretty_name "$src")"
            dest="$WATCH_DIR/$base"
            n=2
            while [ -e "$dest" ]; do
                dest="$WATCH_DIR/${base%.*} ($n).${base##*.}"
                n=$((n + 1))
            done
            if copy_in "$src" "$dest"; then
                put_import "$src" "$dest" "$s" "$m" copied "$(date +%s)" \
                    "$(size_of "$dest")" "$(mtime_of "$dest")"
                log "import: $src → $dest"
            else
                log "ERROR: import failed: $src"
            fi
        done < <(import_sources_in "$d")
    done
}

# Manual export of a file that was already imported + transcribed: same bytes,
# different name — reuse the transcript instead of transcribing twice.
copy_duplicate_transcript() {
    local f="$1" s g gt
    s="$(size_of "$f")"
    while IFS= read -r g; do
        [ "$g" = "$f" ] && continue
        [ "$(size_of "$g")" = "$s" ] || continue
        gt="${g%.*}.txt"
        { [ -f "$gt" ] && ! [ "$gt" -ot "$g" ]; } || continue
        cmp -s "$f" "$g" || continue
        if [ -f "${f%.*}.txt" ]; then # never destroy an edited transcript
            mv "${f%.*}.txt" "${f%.*}.before-$(date +%Y%m%d-%H%M%S).txt"
        fi
        cp "$gt" "${f%.*}.txt" && log "duplicate of $g — reused its transcript"
        return 0
    done < <(audio_files)
    return 1
}

if [ $INIT -eq 1 ] || [ ! -f "$SEEN" ]; then
    init_backlog # also the safe default when the seen list is missing
fi
touch "$IMPORTED"
if [ $INIT -eq 1 ]; then
    for d in ${IMPORT_DIRS[@]+"${IMPORT_DIRS[@]}"}; do
        dir_initialised "$d" || init_import_dir "$d" || true
    done
fi
[ $INIT -eq 1 ] && exit 0

needs_work() { # 0 if FILE should be transcribed now (stability checked later)
    local f="$1" e n s m txt="${1%.*}.txt"
    e="$(entry_of "$f")"
    case "$e" in
        "" | *"$TAB"*) ;;
        *) return 1 ;; # legacy path-only line = backlog
    esac
    n="$(field "$e" 4)"
    [ "$n" = "init" ] && return 1
    s="$(size_of "$f")"
    m="$(mtime_of "$f")"
    # Content (size) changed since the last attempt → redo, whatever the
    # timestamps say (they only have 1 s resolution here).
    if [ -n "$e" ] && [ "$(field "$e" 2)" != "$s" ]; then
        [ "${n:-0}" -ge "$MAX_ATTEMPTS" ] && return 1
        return 0
    fi
    if [ -f "$txt" ] && ! [ "$txt" -ot "$f" ]; then
        return 1 # transcript is up to date
    fi
    if [ -n "$e" ]; then
        [ "$(field "$e" 2)" = "$s" ] && [ "$(field "$e" 3)" = "$m" ] && return 1 # unchanged since attempt
        [ "${n:-0}" -ge "$MAX_ATTEMPTS" ] && return 1
        return 0
    fi
    if is_rename_of_handled "$s" "$m"; then
        put_entry "$f" "$s" "$m" init # renamed, not new
        return 1
    fi
    if copy_duplicate_transcript "$f"; then
        put_entry "$f" "$s" "$m" init
        return 1
    fi
    return 0
}

# Periodic scans that find nothing stay silent (StartInterval would otherwise
# add ~150 log lines a day); HT_VERBOSE=1 logs every scan.
[ -n "${HT_VERBOSE:-}" ] && log "scan: $(audio_files | wc -l | tr -d ' ') audio file(s) in $WATCH_DIR$(
    [ ${#IMPORT_DIRS[@]} -gt 0 ] && printf '; %s import source(s) visible' "$(import_sources | wc -l | tr -d ' ')"
)"
waited=0
while :; do
    import_new
    todo=()
    while IFS= read -r f; do
        needs_work "$f" && todo+=("$f")
    done < <(audio_files)
    if [ ${#todo[@]} -eq 0 ] && [ $PENDING_IMPORT -eq 0 ]; then
        break
    fi

    progressed=0
    for f in ${todo[@]+"${todo[@]}"}; do
        s1="$(size_of "$f")"
        sleep "$STABLE_SECS"
        s2="$(size_of "$f")"
        m2="$(mtime_of "$f")"
        if [ "$s1" != "$s2" ] || [ "$s2" -le 0 ]; then
            log "still being written, later: $f"
            continue
        fi
        n="$(field "$(entry_of "$f")" 4)"
        n=$((${n:-0} + 1))
        # Record size/mtime BEFORE running: a failure on unchanged content is
        # not retried; if the file changes later it becomes eligible again.
        put_entry "$f" "$s2" "$m2" "$n"
        txt="${f%.*}.txt"
        if [ -f "$txt" ]; then # a redo must never destroy an edited transcript
            mv "$txt" "${f%.*}.before-$(date +%Y%m%d-%H%M%S).txt"
            log "kept previous transcript as ${f%.*}.before-*.txt"
        fi
        log "transcribing (attempt $n): $f"
        HT_UNATTENDED=1 "$WRAPPER" "$f" # opens the transcript; no modal on failure
        log "finished ($?): $f"
        progressed=1
    done
    if [ $progressed -eq 0 ]; then
        # Only files still being written. Their completion will not change the
        # directory (so no new launchd event): keep waiting here, bounded.
        waited=$((waited + 1))
        [ "$waited" -gt "${HT_MAX_WAITS:-60}" ] && { log "gave up waiting for writes"; break; }
        sleep "${HT_WAIT_SECS:-10}"
    fi
done
