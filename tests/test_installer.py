"""Tests for installer/install.sh — the real script against a fake uv/Python in a
sandboxed HOME (no downloads, no launchd, never touches a real installation)."""

import hashlib
import os
import subprocess
import sys
import tarfile

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS installer")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTALL = os.path.join(ROOT, "installer", "install.sh")
GUI_STEPS = "app watcher voicememos healthcheck selftest"

FAKE_UV = r"""#!/bin/bash
echo "uv $*" >> "$FAKE_CALLS"
case "$1" in
  --version) echo "uv 0.13.13" ;;
  python) exit 0 ;;
  venv)
    dir="${@: -1}"; mkdir -p "$dir/bin"
    cat > "$dir/bin/python" <<'PY'
#!/bin/bash
VENV="$(cd "$(dirname "$0")/.." && pwd)"
case "${1:-}" in *transcribe.py)
  [ -s "$2" ] || exit 1  # the self-test recording must really exist
  echo "hello this is a test" > "$4"; exit 0 ;;
esac
code="${2:-}"
case "$code" in
  *sys.version_info*) exit 0 ;;
  *"import torch"*) [ -e "$VENV/.pkgs" ] ;;
  *local_files_only*) [ -e "$VENV/.model" ] ;;
  *snapshot_download*) : > "$VENV/.model" ;;
esac
PY
    chmod +x "$dir/bin/python" ;;
  pip)
    [ -n "${FAKE_PIP_FAIL:-}" ] && exit 1
    py=""; prev=""
    for a in "$@"; do [ "$prev" = "--python" ] && py="$a"; prev="$a"; done
    : > "$(dirname "$(dirname "$py")")/.pkgs" ;;
esac
"""


@pytest.fixture
def env(tmp_path):
    pkg = tmp_path / "uvpkg" / "uv-aarch64-apple-darwin"
    pkg.mkdir(parents=True)
    (pkg / "uv").write_text(FAKE_UV)
    (pkg / "uv").chmod(0o755)
    tgz = tmp_path / "uv.tgz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(pkg, arcname="uv-aarch64-apple-darwin")
    home = tmp_path / "home"
    home.mkdir()
    e = dict(
        os.environ,
        HOME=str(home),
        HT_UV_URL=f"file://{tgz}",
        HT_UV_SHA256=hashlib.sha256(tgz.read_bytes()).hexdigest(),
        HT_MIN_FREE_GB="0",
        HT_RETRY_DELAY="0",
        HT_SKIP_STEPS=GUI_STEPS,
        HT_NO_GUI="1",
        HT_LABEL_PREFIX="test.hinglish-transcriber",
        FAKE_CALLS=str(tmp_path / "calls"),
    )
    for k in ("XDG_STATE_HOME", "HINGLISH_CONFIG_DIR", "HT_APP_HOME", "HT_LOG_DIR"):
        e.pop(k, None)
    app_home = home / "Library" / "Application Support" / "Hinglish Transcriber"
    return e, tmp_path, app_home


def _inst(e, *args):
    return subprocess.run(
        ["bash", INSTALL, *args], env=e, capture_output=True, text=True, timeout=120
    )


def _log(app_home):
    return (
        app_home.parent.parent / "Logs" / "Hinglish Transcriber" / "install.log"
    ).read_text()


def test_fresh_install_then_rerun_changes_nothing(env):
    e, tmp, app = env
    r = _inst(e, "install", "--skip-model")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (app / "bin" / "uv").exists() and (app / "venv" / ".pkgs").exists()
    cur = app / "current"
    assert (
        cur.is_symlink()
        and (cur / ".installed").exists()
        and (cur / ".manifest").exists()
    )
    assert (
        os.readlink(cur)
        == "releases/" + open(os.path.join(ROOT, "VERSION")).read().strip()
    )
    assert not (cur / "tests").exists() and not (cur / ".git").exists()
    before = _log(app).count("applying")
    r = _inst(e, "install", "--skip-model")
    assert r.returncode == 0 and _log(app).count("applying") == before  # nothing redone


def test_bad_checksum_download_is_never_installed(env):
    e, tmp, app = env
    e["HT_UV_SHA256"] = "0" * 64
    r = _inst(e, "install", "--skip-model")
    assert r.returncode == 1 and "security check" in r.stderr
    assert (
        not (app / "bin" / "uv").exists()
        and not (app / "downloads" / "uv.tgz").exists()
    )


def test_failed_install_resumes_where_it_stopped(env):
    e, tmp, app = env
    e["FAKE_PIP_FAIL"] = "1"
    r = _inst(e, "install", "--skip-model")
    assert r.returncode == 1 and "speech-recognition software" in r.stderr
    del e["FAKE_PIP_FAIL"]
    calls_before = (tmp / "calls").read_text().count("uv venv")
    r = _inst(e, "install", "--skip-model")
    assert r.returncode == 0, r.stderr
    assert (tmp / "calls").read_text().count(
        "uv venv"
    ) == calls_before  # python not redone


def test_doctor_detects_and_repair_fixes_broken_packages_and_model(env):
    e, tmp, app = env
    assert _inst(e, "install").returncode == 0  # model step uses the fake python
    (app / "venv" / ".pkgs").unlink()
    (app / "venv" / ".model").unlink()
    r = _inst(e, "doctor")
    assert r.returncode == 1 and "BROKEN  Installing speech-recognition" in r.stdout
    assert "BROKEN  Downloading the Hinglish speech model" in r.stdout
    assert _inst(e, "repair").returncode == 0
    assert _inst(e, "doctor").returncode == 0


def test_damaged_app_files_are_detected_and_restored_from_the_source(env):
    e, tmp, app = env
    assert _inst(e, "install", "--skip-model").returncode == 0
    victim = app / "current" / "engine.py"
    victim.write_text("# damaged\n")
    assert _inst(e, "doctor", "--skip-model").returncode == 1
    assert _inst(e, "repair", "--skip-model").returncode == 0
    assert victim.read_text() == open(os.path.join(ROOT, "engine.py")).read()
    # Repairing from the damaged copy itself cannot work: say so clearly.
    victim.write_text("# damaged\n")
    e["HT_REPO"] = "invalid/does-not-exist"
    r = _inst(e, "repair", "--skip-model", "--source", str(app / "current"))
    assert r.returncode == 1 and "damaged" in r.stderr


def test_update_switches_atomically_and_keeps_one_rollback(env):
    e, tmp, app = env
    src = tmp / "src"
    subprocess.run(["cp", "-R", ROOT, str(src)], check=True)
    for ver in ("7.0.0", "7.1.0", "7.2.0"):
        (src / "VERSION").write_text(ver + "\n")
        assert _inst(e, "install", "--skip-model", "--source", str(src)).returncode == 0
        assert os.readlink(app / "current") == f"releases/{ver}"
    kept = sorted(
        p.name for p in (app / "releases").iterdir() if not p.name.startswith(".")
    )
    assert kept == ["7.1.0", "7.2.0"]


def test_uninstall_removes_the_app_but_never_recordings(env):
    e, tmp, app = env
    assert _inst(e, "install", "--skip-model").returncode == 0
    rec = tmp / "home" / "Hinglish Transcriber" / "meeting.m4a"
    rec.parent.mkdir(parents=True)
    rec.write_bytes(b"audio")
    r = _inst(e, "uninstall")
    assert r.returncode == 0 and "not touched" in r.stdout
    assert not app.exists() and rec.exists()


def test_read_only_commands_have_no_side_effects(env):
    e, tmp, app = env
    assert _inst(e, "steps").stdout.splitlines()[0].startswith("preflight\t")
    assert _inst(e, "where").stdout.strip() == str(
        tmp / "home" / "Hinglish Transcriber"
    )
    assert not (tmp / "home" / "Library").exists()


def test_only_one_installer_runs_at_a_time(env):
    e, tmp, app = env
    app.mkdir(parents=True)
    holder = subprocess.Popen(
        ["perl", "-MFcntl=:flock", "-e",
         "open(my $f, '>>', shift) or die; flock($f, LOCK_EX) or die; $|=1; print qq(held\n); sleep 60",
         str(app / ".install.lock")],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert holder.stdout.readline().strip() == "held"
        r = _inst(e, "install", "--skip-model")
        assert r.returncode == 75 and "already running" in r.stderr
    finally:
        holder.kill()
        holder.wait()
    assert _inst(e, "install", "--skip-model").returncode == 0  # released on exit


def test_step_mode_reports_only_the_plain_english_reason(env):
    e, tmp, app = env
    e["HT_UV_SHA256"] = "0" * 64
    r = _inst(e, "step", "uv")
    assert r.returncode == 1
    assert (
        r.stderr.strip()
        == "The downloaded Python manager failed its security check. Please try again."
    )


def test_app_step_builds_a_droplet_pointing_at_the_installed_launcher(env):
    e, tmp, app = env
    apps = tmp / "Applications"
    e.update(
        HT_APPS_DIR=str(apps), HT_SKIP_STEPS="watcher voicememos healthcheck selftest"
    )
    assert _inst(e, "install", "--skip-model").returncode == 0
    droplet = apps / "Hinglish Transcriber.app"
    script = subprocess.run(
        ["osadecompile", str(droplet / "Contents/Resources/Scripts/main.scpt")],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    assert str(app / "current" / "scripts" / "transcribe-wrapper.sh") in script
    assert "on open theFiles" in script
    before = _log(app).count("step app: applying")
    assert _inst(e, "install", "--skip-model").returncode == 0
    assert _log(app).count("step app: applying") == before  # not rebuilt when fine


def test_selftest_records_speech_and_transcribes_it(env):
    e, tmp, app = env
    e["HT_SKIP_STEPS"] = "app watcher voicememos healthcheck"  # selftest RUNS
    r = _inst(e, "install")
    assert r.returncode == 0, r.stdout + r.stderr  # fake python demands a real .aiff
    assert (app / "selftest.ok").exists()


def test_repair_keeps_going_past_a_broken_part(env):
    e, tmp, app = env
    assert _inst(e, "install").returncode == 0
    (app / "venv" / ".pkgs").unlink()
    (app / "venv" / ".model").unlink()
    e["FAKE_PIP_FAIL"] = "1"  # packages can't be fixed right now…
    r = _inst(e, "repair")
    assert r.returncode == 1
    assert (app / "venv" / ".model").exists()  # …but the model step still ran


def test_uninstall_all_only_deletes_app_specific_folders(env):
    e, tmp, app = env
    assert _inst(e, "install", "--skip-model").returncode == 0
    shared = tmp / "home" / ".config"  # a misconfigured, shared folder
    (shared / "other-app").mkdir(parents=True)
    e["HINGLISH_CONFIG_DIR"] = str(shared)
    assert _inst(e, "uninstall", "--all").returncode == 0
    assert (shared / "other-app").exists()


def test_background_repair_stays_out_while_the_installer_app_runs(env):
    e, tmp, app = env
    assert _inst(e, "install", "--skip-model").returncode == 0
    (app / "venv" / ".pkgs").unlink()
    assert _inst(e, "session-begin").returncode == 0
    assert _inst(e, "repair", "--non-interactive").returncode == 0
    assert not (app / "venv" / ".pkgs").exists()  # untouched: the app is mid-install
    assert _inst(e, "session-end").returncode == 0
    assert _inst(e, "repair", "--non-interactive").returncode == 0
    assert (app / "venv" / ".pkgs").exists()


def test_damaged_install_with_no_pristine_source_explains_what_to_do(env):
    e, tmp, app = env
    assert _inst(e, "install", "--skip-model").returncode == 0
    (app / "current" / "engine.py").write_text("# damaged\n")
    e["HT_REPO"] = "invalid/does-not-exist"  # the release download fails
    r = _inst(e, "repair", "--skip-model", "--source", str(app / "current"))
    assert r.returncode == 1 and "choose Repair" in r.stderr


def test_upgrade_keeps_an_existing_voice_memos_import(env):
    e, tmp, app = env
    cfg = tmp / "home" / ".config" / "hinglish-transcriber"
    cfg.mkdir(parents=True)
    vm = (
        tmp
        / "home"
        / "Library/Group Containers/group.com.apple.VoiceMemos.shared/Recordings"
    )
    (cfg / "watch.conf").write_text(f"import_from={vm}\n")
    assert _inst(e, "install", "--skip-model").returncode == 0
    assert "voice_memos=yes" in (app / "choices").read_text()


def _fake_release(tmp, version_dir_name, mutate=None):
    """A local 'GitHub tag archive' served via file://, optionally tampered."""
    src = tmp / "tagsrc" / version_dir_name
    subprocess.run(["mkdir", "-p", str(src.parent)], check=True)
    subprocess.run(["cp", "-R", ROOT, str(src)], check=True)
    if mutate:
        mutate(src)
    tgz = tmp / "tag.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(src, arcname=version_dir_name)
    return tgz


def test_damaged_install_is_restored_only_from_verified_identical_files(
    env, monkeypatch
):
    e, tmp, app = env
    assert _inst(e, "install", "--skip-model").returncode == 0
    victim = app / "current" / "engine.py"
    original = victim.read_text()
    victim.write_text("# damaged\n")
    # Serve the 'tag archive' locally by pointing curl at a file:// mirror.
    tgz = _fake_release(tmp, "hinglish-transcriber-6.0.0")
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    (bin_dir / "curl").write_text(
        f'#!/bin/bash\nout=""; prev=""\nfor a in "$@"; do [ "$prev" = "-o" ] && out="$a"; prev="$a"; done\ncp "{tgz}" "$out"\n'
    )
    (bin_dir / "curl").chmod(0o755)
    e["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
    scratch = tmp / "scratch"
    scratch.mkdir()
    e["TMPDIR"] = str(scratch)
    r = _inst(e, "repair", "--skip-model", "--source", str(app / "current"))
    assert r.returncode == 0, r.stderr
    assert victim.read_text() == original
    assert list(scratch.iterdir()) == []  # the download is cleaned up


def test_restore_refuses_a_tampered_release(env):
    e, tmp, app = env
    assert _inst(e, "install", "--skip-model").returncode == 0
    (app / "current" / "engine.py").write_text("# damaged\n")
    tgz = _fake_release(
        tmp,
        "hinglish-transcriber-6.0.0",
        lambda s: (s / "engine.py").write_text("evil\n"),
    )
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    (bin_dir / "curl").write_text(
        f'#!/bin/bash\nout=""; prev=""\nfor a in "$@"; do [ "$prev" = "-o" ] && out="$a"; prev="$a"; done\ncp "{tgz}" "$out"\n'
    )
    (bin_dir / "curl").chmod(0o755)
    e["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
    scratch = tmp / "scratch"
    scratch.mkdir()
    e["TMPDIR"] = str(scratch)
    r = _inst(e, "repair", "--skip-model", "--source", str(app / "current"))
    assert r.returncode == 1 and "choose Repair" in r.stderr
    assert (app / "current" / "engine.py").read_text() == "# damaged\n"  # not replaced
    assert list(scratch.iterdir()) == []  # cleaned up on refusal too


def test_bootstrap_cleans_up_and_exits_zero(tmp_path):
    fake_install = tmp_path / "pkg" / "repo-6.0.0" / "installer"
    fake_install.mkdir(parents=True)
    (fake_install / "install.sh").write_text('#!/bin/bash\necho "ran install $*"\n')
    tgz = tmp_path / "src.tgz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(tmp_path / "pkg" / "repo-6.0.0", arcname="repo-6.0.0")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "curl").write_text(f'#!/bin/bash\ncat "{tgz}"\n')
    (bin_dir / "curl").chmod(0o755)
    e = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        HT_REF="v6.0.0",
        TMPDIR=str(tmp_path / "t"),
    )
    (tmp_path / "t").mkdir()
    r = subprocess.run([
        "bash", os.path.join(ROOT, "installer", "bootstrap.sh")], env=e, capture_output=True, timeout=60
    )  # fmt: skip
    out, err = r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
    assert r.returncode == 0, (out, err, r.stdout[:200])
    assert "ran install install" in out, (out, err)
    assert list((tmp_path / "t").iterdir()) == []  # temp folder removed
