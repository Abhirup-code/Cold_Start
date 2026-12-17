"""The shell scripts, checked for the things a reader cannot see at a glance."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("*.sh"))


def test_there_are_scripts_to_check():
    assert SCRIPTS


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_it_parses(script):
    subprocess.run(["bash", "-n", str(script)], check=True)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_it_is_executable(script):
    assert script.stat().st_mode & 0o111, "git tracks the bit; losing it breaks CI"


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_it_stops_on_an_error_and_on_an_unset_variable(script):
    """Without -u, a typo in a variable name becomes an empty string and the script
    carries on doing something subtly different."""
    text = script.read_text(encoding="utf-8")
    assert "set -euo pipefail" in text


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_it_says_what_it_is_for(script):
    """Every one of these gets read by somebody at a bad moment."""
    lines = script.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("#!"), "needs a shebang"
    assert lines[1].startswith("#") and len(lines[1]) > 10, "needs a sentence saying why"


class TestImageSize:
    script = ROOT / "scripts" / "image-size.sh"

    def test_a_missing_image_says_how_to_build_it(self):
        done = subprocess.run(
            ["bash", str(self.script)],
            env={"PATH": "/usr/bin:/bin", "IMAGE": "cold-start-absent:test"},
            capture_output=True,
            text=True,
        )
        assert done.returncode == 2
        assert "docker build" in done.stderr

    def test_the_budget_can_be_overridden_without_editing_the_file(self):
        assert 'BUDGET_MB="${BUDGET_MB:-' in self.script.read_text(encoding="utf-8")

    def test_the_budget_is_marked_as_unmeasured_until_somebody_builds_it(self):
        """A number nobody has seen must not read like a number somebody has."""
        assert "NOT MEASURED YET" in self.script.read_text(encoding="utf-8")
