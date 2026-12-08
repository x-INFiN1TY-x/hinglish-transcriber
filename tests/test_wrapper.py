"""Behavioural tests for scripts/transcribe-wrapper.sh using a fake interpreter.

The fake "python" records its argv and start/end times, then succeeds or fails
depending on the audio file name — so queueing, logging, config-args and error
reporting are tested without the model.
"""

import os
import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="bash wrapper")

WRAPPER = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "scripts", "transcribe-wrapper.sh"
)

FAKE_PY = """#!/bin/bash
# args: <transcribe.py> [extra args...] <audio>
shift
audio="${@: -1}"
echo "ARGS: $*"
echo "start $(date +%s.%N 2>/dev/null || date +%s) $audio" >> "$HT_TRACE"
sleep "${HT_SLEEP:-0}"
case "$audio" in
  *fail*) echo "Error: decoder exploded"; exit 1 ;;
esac
[ -n "${HT_FAKE_NO_OUTPUT:-}" ] || echo "words words words" > "${audio%.*}.txt"
echo "end $(date +%s) $audio" >> "$HT_TRACE"
sleep 1.1  # make the log measurably newer than the transcript (regression guard)
echo "Saved to: ${audio%.*}.txt"
"""


@pytest.fixture
def env(tmp_path):
    fake = tmp_path / "fakepy"
    fake.write_text(FAKE_PY)
    fake.chmod(0o755)
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    bin_dir = tmp_path / "bin"  # the launcher requires ffmpeg on PATH; CI has none
    bin_dir.mkdir()
    (bin_dir / "ffmpeg").write_text("#!/bin/sh\nexit 0\n")
    (bin_dir / "ffmpeg").chmod(0o755)
    e = dict(
        os.environ,
        PYTHON=str(fake),
        HT_NO_GUI="1",
        HINGLISH_CONFIG_DIR=str(cfg),
        XDG_STATE_HOME=str(tmp_path / "state"),
        HOME=str(tmp_path),
        HT_TRACE=str(tmp_path / "trace"),
        PATH=f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
    )
    return e, tmp_path


def _run(e, audio, **kw):
    return subprocess.run(
        ["bash", WRAPPER, str(audio)], env=e, capture_output=True, text=True, **kw
    )


def test_success_writes_log_and_symlink(env):
    e, tmp = env
    audio = tmp / "meeting.m4a"
    audio.write_bytes(b"")
    r = _run(e, audio)
    assert r.returncode == 0, r.stderr
    assert (tmp / "meeting.txt").exists()
    # the log is written AFTER the transcript; success must still be reported
    assert "3 words transcribed" in r.stderr
    logs = list((tmp / "state" / "hinglish-transcriber" / "logs").iterdir())
    assert len(logs) == 1
    assert os.path.realpath(tmp / ".transcriber-log.txt") == str(logs[0])
    # flock: the lock FILE persists by design; only the start marker is cleaned up
    assert not list((tmp / "state" / "hinglish-transcriber").glob(".started.*"))


def test_failure_returns_status_and_reports_error(env):
    e, tmp = env
    audio = tmp / "will-fail.m4a"
    audio.write_bytes(b"")
    r = _run(e, audio)
    assert r.returncode == 1
    assert "decoder exploded" in r.stderr  # surfaced, not swallowed by set -e


def test_config_args_are_prepended_with_tilde_expansion(env):
    e, tmp = env
    (tmp / "cfg" / "transcriber.args").write_text(
        "# defaults\n--prompt\n~/p.txt   # inline comment\n\n--option\nnum_beams=5\n"
    )
    audio = tmp / "a.m4a"
    audio.write_bytes(b"")
    assert _run(e, audio).returncode == 0
    log = (tmp / ".transcriber-log.txt").read_text()
    assert f"ARGS: --prompt {tmp}/p.txt --option num_beams=5 {audio}" in log


def test_parallel_drops_are_serialised(env):
    e, tmp = env
    e["HT_SLEEP"] = "1.5"
    files = [tmp / f"f{i}.m4a" for i in range(2)]
    for f in files:
        f.write_bytes(b"")
    t0 = time.time()
    procs = [subprocess.Popen(["bash", WRAPPER, str(f)], env=e) for f in files]
    assert all(p.wait(timeout=30) == 0 for p in procs)
    assert time.time() - t0 >= 3.0  # ran one after the other, not concurrently
    assert all((tmp / f"f{i}.txt").exists() for i in range(2))


HOLD_LOCK = (
    "use Fcntl qw(:flock); open(my $f, '>>', shift) or die; "
    'flock($f, LOCK_EX) or die; print STDOUT "held\\n"; $|=1; sleep 60'
)


def test_lock_is_released_when_holder_dies(env):
    """Kernel lock: a crashed holder can never leave a stale lock behind."""
    e, tmp = env
    lockfile = tmp / "state" / "hinglish-transcriber" / "run.lock"
    lockfile.parent.mkdir(parents=True)
    holder = subprocess.Popen(
        ["perl", "-e", HOLD_LOCK, str(lockfile)], stdout=subprocess.PIPE, text=True
    )
    assert holder.stdout.readline().strip() == "held"
    audio = tmp / "a.m4a"
    audio.write_bytes(b"")
    w = subprocess.Popen(
        ["bash", WRAPPER, str(audio)], env=e, stderr=subprocess.PIPE, text=True
    )
    time.sleep(2)
    assert w.poll() is None  # queued behind the live holder
    holder.kill()  # simulate a crash: no cleanup code runs
    holder.wait()
    assert w.wait(timeout=20) == 0
    assert "Queued" in w.stderr.read()


def test_stale_transcript_is_not_reported_as_new(env):
    e, tmp = env
    audio = tmp / "nooutput.m4a"
    audio.write_bytes(b"")
    stale = tmp / "nooutput.txt"
    stale.write_text("old words")
    old = time.time() - 3600
    os.utime(stale, (old, old))
    e["HT_FAKE_NO_OUTPUT"] = "1"
    r = _run(e, audio)
    assert r.returncode == 0
    assert stale.read_text() == "old words"  # untouched …
    assert "no transcript was written" in r.stderr  # … and not claimed as new


def test_engine_inherits_lock_and_exit_status(env):
    """The engine process itself holds the lock (no helper in between)."""
    e, tmp = env
    e["HT_SLEEP"] = "3"
    audio = tmp / "slow.m4a"
    audio.write_bytes(b"")
    lockfile = tmp / "state" / "hinglish-transcriber" / "run.lock"
    w = subprocess.Popen(["bash", WRAPPER, str(audio)], env=e)
    time.sleep(1.5)
    probe = "use Fcntl qw(:flock); open(my $f, '>>', shift) or die; exit(flock($f, LOCK_EX|LOCK_NB) ? 0 : 1)"
    assert subprocess.run(["perl", "-e", probe, str(lockfile)]).returncode == 1  # held
    assert w.wait(timeout=20) == 0
    assert (
        subprocess.run(["perl", "-e", probe, str(lockfile)]).returncode == 0
    )  # released
    fail = tmp / "will-fail.m4a"
    fail.write_bytes(b"")
    e["HT_SLEEP"] = "0"
    assert _run(e, fail).returncode == 1  # exit status passes straight through exec


def test_unattended_failure_notifies_without_modal_dialog(env):
    e, tmp = env
    e["HT_UNATTENDED"] = "1"
    audio = tmp / "will-fail.m4a"
    audio.write_bytes(b"")
    r = _run(e, audio)
    assert r.returncode == 1
    assert "Failed" in r.stderr  # notification
    assert "Transcription failed" not in r.stderr  # no blocking alert


def test_broken_installation_is_repaired_and_the_file_retried(env):
    e, tmp = env
    marker = tmp / "repaired"
    installer = tmp / "install.sh"
    installer.write_text(
        f'#!/bin/bash\necho "$*" >> "{tmp}/installer-calls"\n: > "{marker}"\n'
    )
    installer.chmod(0o755)
    broken = tmp / "flaky-python"  # fails with an import error until "repaired"
    broken.write_text(
        "#!/bin/bash\n"
        f'if [ ! -e "{marker}" ]; then echo "ModuleNotFoundError: No module named torch"; exit 1; fi\n'
        f'exec "{tmp}/fakepy" "$@"\n'
    )
    broken.chmod(0o755)
    e.update(PYTHON=str(broken), HT_INSTALLER=str(installer))
    audio = tmp / "meeting.m4a"
    audio.write_bytes(b"")
    r = _run(e, audio)
    assert r.returncode == 0, r.stderr
    assert (tmp / "installer-calls").read_text().strip() == "repair --non-interactive"
    assert (tmp / "meeting.txt").exists() and "Repairing" in r.stderr


def test_ordinary_failures_do_not_trigger_repair(env):
    e, tmp = env
    installer = tmp / "install.sh"
    installer.write_text(f'#!/bin/bash\n: > "{tmp}/installer-called"\n')
    installer.chmod(0o755)
    e["HT_INSTALLER"] = str(installer)
    audio = tmp / "will-fail.m4a"  # fake python fails with "decoder exploded"
    audio.write_bytes(b"")
    assert _run(e, audio).returncode == 1
    assert not (tmp / "installer-called").exists()


def test_missing_interpreter_goes_straight_to_self_heal(env):
    e, tmp = env
    python = tmp / "venv-python"  # missing until the "repair" creates it
    installer = tmp / "install.sh"
    installer.write_text(
        f'#!/bin/bash\necho "$*" >> "{tmp}/installer-calls"\n'
        f'cp "{tmp}/fakepy" "{python}" && chmod +x "{python}"\n'
    )
    e.update(PYTHON=str(python), HT_INSTALLER=str(installer))
    audio = tmp / "meeting.m4a"
    audio.write_bytes(b"")
    r = _run(e, audio)
    assert r.returncode == 0, r.stderr
    assert (tmp / "installer-calls").read_text().strip() == "repair --non-interactive"
    assert (tmp / "meeting.txt").exists()


def test_self_heal_runs_at_most_once_an_hour(env):
    e, tmp = env
    installer = tmp / "install.sh"
    installer.write_text(
        f'#!/bin/bash\necho x >> "{tmp}/installer-calls"\n'
    )  # repairs nothing
    e.update(PYTHON=str(tmp / "missing-python"), HT_INSTALLER=str(installer))
    for name in ("a.m4a", "b.m4a"):
        (tmp / name).write_bytes(b"")
        assert _run(e, tmp / name).returncode != 0
    assert (tmp / "installer-calls").read_text().count("x") == 1


def test_installed_copy_uses_its_own_install_not_home(env, tmp_path):
    e, tmp = env
    app = tmp_path / "Some Install"  # an install that is NOT under $HOME
    cur = app / "current"
    (cur / "scripts").mkdir(parents=True)
    import shutil

    shutil.copy(WRAPPER, cur / "scripts" / "transcribe-wrapper.sh")
    (cur / ".installed").write_text("")
    (cur / "transcribe.py").write_text("")
    venv_py = app / "venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text(
        f'#!/bin/bash\necho "VENV-PY" >> "{tmp}/which-python"\nexec "{tmp}/fakepy" "$@"\n'
    )
    venv_py.chmod(0o755)
    e.pop("PYTHON")  # no override: the wrapper must pick the install's own venv
    audio = tmp / "a.m4a"
    audio.write_bytes(b"")
    r = subprocess.run(
        ["bash", str(cur / "scripts" / "transcribe-wrapper.sh"), str(audio)],
        env=e, capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert (tmp / "which-python").read_text().strip() == "VENV-PY"
