"""Behavioural tests for scripts/watch-folder.sh with a fake launcher."""

import os
import subprocess
import sys
import threading
import time

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="bash script")

SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "scripts", "watch-folder.sh"
)

FAKE_WRAPPER = """#!/bin/bash
echo "$1" >> "$HT_CALLS"
[ -n "${HT_UNATTENDED:-}" ] || echo "HT_UNATTENDED missing" >> "$HT_CALLS"
[ -z "${HT_NO_OPEN:-}" ] || echo "HT_NO_OPEN must not be set" >> "$HT_CALLS"
case "$1" in *fail*) exit 1 ;; esac
if [ -n "${HT_FAIL_ONCE:-}" ] && [ ! -e "$HT_FAIL_ONCE" ]; then : > "$HT_FAIL_ONCE"; exit 1; fi
echo "words" > "${1%.*}.txt"
"""


@pytest.fixture
def env(tmp_path):
    wrapper = tmp_path / "fake-wrapper"
    wrapper.write_text(FAKE_WRAPPER)
    wrapper.chmod(0o755)
    watch = tmp_path / "Audio Recordings"  # spaces in the path on purpose
    watch.mkdir()
    e = dict(
        os.environ,
        HT_WRAPPER=str(wrapper),
        HT_CALLS=str(tmp_path / "calls"),
        XDG_STATE_HOME=str(tmp_path / "state"),
        HINGLISH_CONFIG_DIR=str(tmp_path / "cfg"),  # never read the real config
        HT_STABLE_SECS="0",
        HT_WAIT_SECS="0.5",
    )
    return e, watch, tmp_path


def _init_empty(e, watch):
    subprocess.run(
        ["/bin/bash", SCRIPT, "--init", str(watch)],
        env=e,
        capture_output=True,
        timeout=30,
    )


def _scan(e, watch, *extra):
    return subprocess.run(
        ["/bin/bash", SCRIPT, *extra, str(watch)],
        env=e,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _calls(tmp):
    p = tmp / "calls"
    return p.read_text().splitlines() if p.exists() else []


def test_init_marks_backlog_then_only_new_files_are_transcribed(env):
    e, watch, tmp = env
    (watch / "old meeting.m4a").write_bytes(b"x")
    assert _scan(e, watch, "--init").returncode == 0
    (watch / "new meeting.m4a").write_bytes(b"x")
    (watch / "notes.pdf").write_bytes(b"x")  # not audio
    (watch / ".hidden.m4a").write_bytes(b"x")  # hidden
    r = _scan(e, watch)
    assert r.returncode == 0, r.stderr
    assert _calls(tmp) == [str(watch / "new meeting.m4a")]  # HT_NO_OPEN was set
    assert (watch / "new meeting.txt").exists()
    _scan(e, watch)  # second scan: nothing new
    assert len(_calls(tmp)) == 1


def test_files_with_transcripts_are_skipped(env):
    e, watch, tmp = env
    _init_empty(e, watch)
    (watch / "done.M4A").write_bytes(b"x")  # extension case-insensitive
    (watch / "done.txt").write_text("already")
    _scan(e, watch)
    assert _calls(tmp) == []


def test_failures_are_not_retried(env):
    e, watch, tmp = env
    _init_empty(e, watch)
    (watch / "will-fail.m4a").write_bytes(b"x")
    _scan(e, watch)
    _scan(e, watch)
    assert _calls(tmp) == [str(watch / "will-fail.m4a")]


def test_file_still_being_written_is_waited_for(env):
    e, watch, tmp = env
    _init_empty(e, watch)
    e["HT_STABLE_SECS"] = "1"
    growing = watch / "recording.m4a"
    growing.write_bytes(b"x")

    def writer():
        for _ in range(4):
            time.sleep(0.4)
            with open(growing, "ab") as f:
                f.write(b"more")

    t = threading.Thread(target=writer)
    t.start()
    r = _scan(e, watch)
    t.join()
    assert r.returncode == 0, r.stderr
    assert "still being written" in r.stdout
    assert _calls(tmp) == [str(growing)]  # transcribed once it stopped growing


def test_unreadable_folder_is_reported_not_silent(env):
    e, watch, tmp = env
    r = _scan(e, tmp / "does-not-exist")
    assert r.returncode == 1 and "cannot read" in r.stdout


def _seen(tmp):
    p = tmp / "state" / "hinglish-transcriber" / "watch-seen.txt"
    return [ln.split("\t") for ln in p.read_text().splitlines()]


def test_recording_that_changed_after_a_failed_attempt_is_retried(env):
    e, watch, tmp = env
    _init_empty(e, watch)
    e["HT_FAIL_ONCE"] = str(tmp / "failed-once")
    rec = watch / "rec.m4a"
    rec.write_bytes(b"partial")
    _scan(e, watch)  # attempt 1 fails (e.g. caught mid-write)
    assert not (watch / "rec.txt").exists()
    _scan(e, watch)  # unchanged → not retried
    assert len(_calls(tmp)) == 1
    with open(rec, "ab") as f:
        f.write(b" more audio")  # the recording grew afterwards
    os.utime(rec, (time.time() + 5, time.time() + 5))
    _scan(e, watch)
    assert len(_calls(tmp)) == 2 and (watch / "rec.txt").exists()
    assert _seen(tmp)[-1][3] == "2"


def test_attempts_are_capped(env):
    e, watch, tmp = env
    _init_empty(e, watch)
    rec = watch / "will-fail.m4a"
    for i in range(5):
        rec.write_bytes(b"x" * (i + 1))  # changes every time
        _scan(e, watch)
    assert len(_calls(tmp)) == 3  # HT_MAX_ATTEMPTS default


def test_stale_transcript_older_than_audio_is_redone(env):
    e, watch, tmp = env
    _init_empty(e, watch)
    rec = watch / "rec.m4a"
    rec.write_bytes(b"x")
    txt = watch / "rec.txt"
    txt.write_text("old partial")
    old = time.time() - 600
    os.utime(txt, (old, old))
    _scan(e, watch)
    assert _calls(tmp) == [str(rec)] and txt.read_text().strip() == "words"


def test_renamed_recording_is_not_transcribed_again(env):
    e, watch, tmp = env
    _init_empty(e, watch)
    (watch / "a.m4a").write_bytes(b"audio")
    _scan(e, watch)
    os.rename(watch / "a.m4a", watch / "b.m4a")
    _scan(e, watch)
    assert _calls(tmp) == [str(watch / "a.m4a")]


def test_missing_seen_list_reinitialises_instead_of_transcribing_backlog(env):
    e, watch, tmp = env
    for name in ("one.m4a", "two.m4a"):
        (watch / name).write_bytes(b"x")
    r = _scan(e, watch)  # first ever scan, no seen list
    assert "init: marked 2" in r.stdout and _calls(tmp) == []


def test_legacy_path_only_lines_are_backlog(env):
    e, watch, tmp = env
    (watch / "old.m4a").write_bytes(b"x")
    seen = tmp / "state" / "hinglish-transcriber" / "watch-seen.txt"
    seen.parent.mkdir(parents=True)
    seen.write_text(str(watch / "old.m4a") + "\n")
    _scan(e, watch)
    assert _calls(tmp) == []


def test_redo_keeps_the_previous_transcript(env):
    e, watch, tmp = env
    _init_empty(e, watch)
    rec = watch / "rec.m4a"
    rec.write_bytes(b"x")
    txt = watch / "rec.txt"
    txt.write_text("my hand-edited notes")
    old = time.time() - 600
    os.utime(txt, (old, old))
    _scan(e, watch)
    backups = list(watch.glob("rec.before-*.txt"))
    assert len(backups) == 1 and backups[0].read_text() == "my hand-edited notes"
    assert txt.read_text().strip() == "words"


def test_names_with_tabs_are_skipped(env):
    e, watch, tmp = env
    _init_empty(e, watch)
    (watch / "bad\tname.m4a").write_bytes(b"x")
    r = _scan(e, watch)
    assert _calls(tmp) == [] and "skipping" in r.stderr


# ── import from another folder (Voice Memos library) ─────────────────────────
@pytest.fixture
def vm(env):
    e, watch, tmp = env
    lib = tmp / "VoiceMemos" / "Recordings"
    lib.mkdir(parents=True)
    (lib / "Capture").mkdir()  # in-progress recordings live in a subfolder
    return e, watch, tmp, lib


def _scan_import(e, watch, lib, *extra):
    return _scan(e, watch, *extra, "--import-from", str(lib))


def test_new_voice_memo_is_imported_with_readable_name_and_transcribed(vm):
    e, watch, tmp, lib = vm
    _scan_import(e, watch, lib, "--init")
    (lib / "20261208 103938.m4a").write_bytes(b"memo audio")
    (lib / "20261208 103938-track0.waveform").write_bytes(b"w")  # not audio
    r = _scan_import(e, watch, lib)
    assert r.returncode == 0, r.stderr
    dest = watch / "Voice Memo 2026-12-08 10.39.m4a"
    assert dest.read_bytes() == b"memo audio"
    assert (
        _calls(tmp) == [str(dest)]
        and (watch / "Voice Memo 2026-12-08 10.39.txt").exists()
    )
    _scan_import(e, watch, lib)  # nothing new
    assert len(_calls(tmp)) == 1 and len(list(watch.glob("*.m4a"))) == 1


def test_existing_library_is_backlog(vm):
    e, watch, tmp, lib = vm
    (lib / "20261101 090000.m4a").write_bytes(b"old")
    r = _scan_import(e, watch, lib)  # first run, no import list yet → backlog
    assert "backlog" in r.stdout and not list(watch.iterdir())


def test_manual_export_is_not_imported_twice(vm):
    e, watch, tmp, lib = vm
    _scan_import(e, watch, lib, "--init")
    (watch / "Standup.m4a").write_bytes(b"same bytes")  # user exported it by hand
    (lib / "20261208 110000.m4a").write_bytes(b"same bytes")
    _scan_import(e, watch, lib)
    assert sorted(p.name for p in watch.glob("*.m4a")) == ["Standup.m4a"]
    assert _calls(tmp) == [str(watch / "Standup.m4a")]


def test_manual_export_after_import_reuses_transcript(vm):
    e, watch, tmp, lib = vm
    _scan_import(e, watch, lib, "--init")
    (lib / "20261208 110000.m4a").write_bytes(b"memo")
    _scan_import(e, watch, lib)
    (watch / "My name.m4a").write_bytes(b"memo")  # exported later under a new name
    r = _scan_import(e, watch, lib)
    assert "reused its transcript" in r.stdout
    assert (
        len(_calls(tmp)) == 1 and (watch / "My name.txt").read_text().strip() == "words"
    )


def test_name_collision_gets_a_suffix(vm):
    e, watch, tmp, lib = vm
    _scan_import(e, watch, lib, "--init")
    (watch / "Voice Memo 2026-12-08 11.00.m4a").write_bytes(b"different")
    (lib / "20261208 110005.m4a").write_bytes(b"memo")
    _scan_import(e, watch, lib)
    assert (watch / "Voice Memo 2026-12-08 11.00 (2).m4a").read_bytes() == b"memo"


def test_unreadable_import_folder_is_reported_but_folder_scan_continues(vm):
    e, watch, tmp, lib = vm
    _init_empty(e, watch)
    (watch / "new.m4a").write_bytes(b"x")
    r = _scan(e, watch, "--import-from", str(tmp / "missing"))
    assert "cannot read import folder" in r.stdout
    assert _calls(tmp) == [str(watch / "new.m4a")]


def test_import_dirs_can_come_from_watch_conf(vm):
    e, watch, tmp, lib = vm
    cfg = tmp / "cfg"
    cfg.mkdir()
    (cfg / "watch.conf").write_text(f"# comment\nimport_from={lib}\n")
    _scan(e, watch, "--init")
    (lib / "20261208 120000.m4a").write_bytes(b"memo")
    _scan(e, watch)
    assert (watch / "Voice Memo 2026-12-08 12.00.m4a").exists()


def test_unreadable_at_init_then_readable_becomes_backlog_not_imported(vm):
    e, watch, tmp, lib = vm
    missing = tmp / "later"
    r = _scan(e, watch, "--init", "--import-from", str(missing))
    assert "not readable now" in r.stdout
    missing.mkdir()
    (missing / "20261101 090000.m4a").write_bytes(b"old memo")  # access granted later
    r = _scan(e, watch, "--import-from", str(missing))
    assert "as backlog" in r.stdout and not list(watch.glob("*.m4a"))
    (missing / "20261209 090000.m4a").write_bytes(b"new memo")
    _scan(e, watch, "--import-from", str(missing))
    assert [p.name for p in watch.glob("*.m4a")] == ["Voice Memo 2026-12-09 09.00.m4a"]


def test_folder_added_to_conf_by_hand_does_not_import_its_contents(vm):
    e, watch, tmp, lib = vm
    _scan(e, watch, "--init")
    (lib / "20261101 090000.m4a").write_bytes(b"old memo")
    cfg = tmp / "cfg"
    cfg.mkdir()
    (cfg / "watch.conf").write_text(f"import_from={lib}\n")
    _scan(e, watch)
    assert not list(watch.glob("*.m4a"))


def test_source_that_changes_after_import_is_recopied_and_retranscribed(vm):
    e, watch, tmp, lib = vm
    _scan_import(e, watch, lib, "--init")
    src = lib / "20261208 110000.m4a"
    src.write_bytes(b"first half")
    _scan_import(e, watch, lib)
    dest = watch / "Voice Memo 2026-12-08 11.00.m4a"
    assert dest.read_bytes() == b"first half"
    src.write_bytes(b"first half + second half")  # recording continued
    later = time.time() + 5
    os.utime(src, (later, later))
    _scan_import(e, watch, lib)
    assert dest.read_bytes() == b"first half + second half"
    assert _calls(tmp) == [str(dest), str(dest)]
    assert list(
        watch.glob("Voice Memo 2026-12-08 11.00.before-*.txt")
    )  # old transcript kept


def test_changed_source_never_overwrites_a_manual_export(vm):
    e, watch, tmp, lib = vm
    _scan_import(e, watch, lib, "--init")
    (watch / "Mine.m4a").write_bytes(b"same")
    src = lib / "20261208 110000.m4a"
    src.write_bytes(b"same")
    _scan_import(e, watch, lib)
    src.write_bytes(b"same, edited in Voice Memos")
    _scan_import(e, watch, lib)
    assert (watch / "Mine.m4a").read_bytes() == b"same"


def test_conf_paths_may_contain_hash(vm):
    e, watch, tmp, lib = vm
    odd = tmp / "Recordings #1"
    odd.mkdir()
    cfg = tmp / "cfg"
    cfg.mkdir()
    (cfg / "watch.conf").write_text(f"# my sources\nimport_from={odd}\n")
    _scan(e, watch, "--init")
    (odd / "20261208 120000.m4a").write_bytes(b"memo")
    _scan(e, watch)
    assert (watch / "Voice Memo 2026-12-08 12.00.m4a").exists()


def test_trimmed_or_renamed_source_is_not_recopied(vm):
    e, watch, tmp, lib = vm
    _scan_import(e, watch, lib, "--init")
    src = lib / "20261208 110000.m4a"
    src.write_bytes(b"a long recording")
    _scan_import(e, watch, lib)
    src.write_bytes(b"trimmed")  # Voice Memos trim: smaller
    later = time.time() + 5
    os.utime(src, (later, later))
    _scan_import(e, watch, lib)
    assert (
        watch / "Voice Memo 2026-12-08 11.00.m4a"
    ).read_bytes() == b"a long recording"
    assert len(_calls(tmp)) == 1


def test_user_edited_copy_is_never_overwritten(vm):
    e, watch, tmp, lib = vm
    _scan_import(e, watch, lib, "--init")
    src = lib / "20261208 110000.m4a"
    src.write_bytes(b"part one")
    _scan_import(e, watch, lib)
    dest = watch / "Voice Memo 2026-12-08 11.00.m4a"
    dest.write_bytes(b"my trimmed copy")  # user edited our copy
    src.write_bytes(b"part one and part two")  # source grew afterwards
    later = time.time() + 5
    os.utime(src, (later, later))
    _scan_import(e, watch, lib)
    assert dest.read_bytes() == b"my trimmed copy"


def test_idle_periodic_scans_are_silent(vm):
    e, watch, tmp, lib = vm
    _scan_import(e, watch, lib, "--init")
    r = _scan_import(e, watch, lib)
    assert r.stdout.strip() == ""
    e["HT_VERBOSE"] = "1"
    assert "scan:" in _scan_import(e, watch, lib).stdout
