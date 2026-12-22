"""The README, checked against the code it describes.

A README is the part of a project that rots first, because nothing fails when it stops
being true. These are the claims worth holding to the code: the environment variables it
documents, the endpoints it lists, and above all that it does not quote a number nobody
has measured.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cold_start.api import create_app, fake_stack
from cold_start.config import Settings

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")

#: The same text with runs of whitespace flattened. Prose wraps at 100 columns, and a
#: phrase assertion that breaks when a sentence rewraps tests the line breaks, not the
#: claim.
FLAT = " ".join(README.split())

#: Variables named in the table, pulled out rather than hard-coded, so adding a row
#: without wiring it up fails here.
DOCUMENTED = set(re.findall(r"^\| `([A-Z_]+)` \|", README, re.MULTILINE))


def test_the_table_is_not_empty():
    """Guards the regex itself: a formatting change that matched nothing would make
    every test below pass vacuously."""
    assert len(DOCUMENTED) >= 8


@pytest.mark.parametrize("name", sorted(DOCUMENTED))
def test_every_documented_variable_is_read(name):
    """A variable in the README that the code ignores is a lie somebody will act on."""
    before = Settings.from_env({})
    after = Settings.from_env({name: _other_value(name, before)})
    assert after != before, f"{name} is documented but changes nothing"


def _other_value(name: str, current: Settings) -> str:
    """Some value for this variable that differs from the default."""
    field = name.lower()
    now = getattr(current, {"collection": "collection"}.get(field, field), None)
    if isinstance(now, bool):
        return "false" if now else "true"
    if isinstance(now, bool):
        return "false" if now else "true"
    if isinstance(now, int):
        return str(now + 7)
    if isinstance(now, float):
        return str(now + 7.0)
    return f"{now}-changed"


def test_every_variable_the_code_reads_is_documented():
    """The other direction: an undocumented setting is one nobody will find."""
    source = (ROOT / "cold_start" / "config.py").read_text(encoding="utf-8")
    read = set(re.findall(r'source\.get\("([A-Z_]+)"', source))
    assert read <= DOCUMENTED, f"undocumented: {sorted(read - DOCUMENTED)}"


def test_every_documented_endpoint_exists():
    paths = {route.path for route in create_app(fake_stack(), auto_ingest=False).routes}
    for path in re.findall(r"`(?:GET|POST) (/[a-z]+)", README):
        assert path in paths, f"{path} is documented and not routed"


def test_every_endpoint_is_documented():
    app = create_app(fake_stack(), auto_ingest=False)
    ours = {r.path for r in app.routes if not r.path.startswith(("/openapi", "/docs", "/redoc"))}
    for path in ours:
        assert path in README, f"{path} exists and is undocumented"


class TestItDoesNotQuoteNumbersNobodyMeasured:
    """The whole project is a claim about start-up time. Putting a plausible figure in
    the table would be the one dishonesty that matters here, and it is the easiest thing
    in the world to do by accident."""

    def test_the_numbers_section_says_they_are_not_measured(self):
        assert "have been measured yet" in FLAT

    def test_no_time_is_quoted_in_the_numbers_table(self):
        table = README.split("## Numbers", 1)[1].split("## Configuration", 1)[0]
        rows = [line for line in table.splitlines() if line.startswith("| cold")]
        assert rows, "the table moved; this test needs updating with it"
        for row in rows:
            assert not re.search(r"\d+\s*(s\b|sec|ms|min)", row), f"quoted a time: {row}"

    def test_the_image_size_is_marked_as_a_budget_not_a_measurement(self):
        assert "budget 300 MB" in README
        assert "reasoned ceiling rather than an observed one" in FLAT

    def test_it_points_at_the_script_that_produces_the_numbers(self):
        assert "scripts/measure.sh" in FLAT


class TestItAdmitsWhatIsNotChecked:
    def test_it_says_ci_does_not_check_answer_quality(self):
        assert "does not check answer quality" in FLAT

    def test_it_flags_the_unverified_image_tag(self):
        assert "unverified" in FLAT
        assert "manifest unknown" in FLAT


def test_the_measurements_can_be_committed():
    """docs/plan.md wants them beside the README. The ignore file said they were
    committed on purpose, and then ignored them on the next line."""
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "measurements.txt" not in ignored
