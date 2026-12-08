"""Static checks for the shell scripts (any platform)."""

import glob
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = sorted(
    glob.glob(os.path.join(ROOT, "installer", "*.sh"))
    + glob.glob(os.path.join(ROOT, "scripts", "*.sh"))
)


def test_no_unbraced_variable_before_non_ascii():
    # bash 3.2 (macOS) can read UTF-8 bytes as part of a variable name, so
    # "$ref…" becomes an unbound variable "ref\xe2" under `set -u`. Use ${ref}.
    pat = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*(?=[^\x00-\x7f])")
    bad = [
        f"{os.path.relpath(f, ROOT)}:{n}"
        for f in SCRIPTS
        for n, line in enumerate(open(f, encoding="utf-8"), 1)
        if pat.search(line)
    ]
    assert not bad, bad


def test_scripts_found():
    assert len(SCRIPTS) >= 5
