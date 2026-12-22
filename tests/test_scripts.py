"""The shell scripts, checked for the things a reader cannot see at a glance."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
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


class TestMeasure:
    """The cold-start number is this project's one claim, and the easiest thing to
    quote dishonestly. These are about the definition, not the plumbing."""

    script = ROOT / "scripts" / "measure.sh"
    text = (ROOT / "scripts" / "measure.sh").read_text(encoding="utf-8")

    def test_a_bad_mode_is_refused_rather_than_guessed(self):
        done = subprocess.run(
            ["bash", str(self.script), "sideways"], capture_output=True, text=True
        )
        assert done.returncode == 2
        assert "cold|warm" in done.stderr

    def test_cold_removes_the_volumes_and_warm_does_not(self):
        """Without this, a cold run measures a warm one and the number is meaningless."""
        assert "down -v" in self.text
        cold, warm = self.text.split('if [ "$MODE" = cold ]', 1)[1].split("else", 1)
        assert "-v" in cold
        assert "-v" not in warm.split("fi", 1)[0]

    def test_the_finish_line_is_an_answer_with_a_source(self):
        """Not compose reporting healthy. The stack is healthy before the index exists,
        so stopping the clock there would quote a number nobody experiences."""
        assert "/ask" in self.text
        assert "sources" in self.text

    def test_it_uses_a_clock_that_cannot_go_backwards(self):
        """date +%s is whole seconds and lies if NTP steps the clock mid-run."""
        assert "time.monotonic" in self.text
        # The comment explains why date +%s is not used, so look for actual use.
        code = [ln for ln in self.text.splitlines() if not ln.lstrip().startswith("#")]
        assert not any("date +%s" in ln for ln in code)

    def test_it_gives_up_rather_than_hanging(self):
        assert "TIMEOUT_S" in self.text
        assert "gave up after" in self.text

    def test_giving_up_prints_something_to_debug_with(self):
        assert "compose logs" in self.text
        assert "healthz" in self.text

    def test_a_degraded_answer_is_not_reported_as_a_cold_start(self):
        """Answering on the fallback embedder is the time to a bad answer. Quoting it
        as the cold-start time is the exact dishonesty this script exists to prevent."""
        assert "degraded" in self.text
        assert "exit 3" in self.text, "a degraded run must not exit 0"

    def test_it_records_the_run_rather_than_only_printing_it(self):
        """So the README can cite a measurement instead of a recollection."""
        assert "measurements.txt" in self.text
        assert "tee -a" in self.text

    def test_it_records_what_it_ran_on(self):
        assert "uname" in self.text
        assert "date -u" in self.text

    def test_it_checks_for_its_tools_before_starting_anything(self):
        assert "command -v" in self.text


class TestMeasureRecordsMemory:
    """docs/plan.md phase 5 asks for cold start, warm start and resident memory. The
    script recorded the two times and nothing about memory, and memory is the number
    that decides whether this runs on a laptop beside an IDE, which is the premise."""

    text = (ROOT / "scripts" / "measure.sh").read_text(encoding="utf-8")

    def test_it_measures_memory_at_all(self):
        assert "docker stats" in self.text

    def test_it_does_not_leave_the_containers_running_to_do_it(self):
        assert "--no-stream" in self.text, "docker stats without --no-stream never returns"

    def test_it_records_a_total_as_well_as_the_per_service_lines(self):
        assert "resident:" in self.text
        assert "across all three services" in self.text

    def test_the_total_is_written_to_the_file_with_the_times(self):
        block = self.text.split("} | tee -a", 1)[0]
        assert "resident:" in block, "memory is printed outside the block that is recorded"

    @pytest.mark.parametrize(
        ("sample", "expected"),
        [
            ("142.3MiB / 7.67GiB\n", "142"),
            ("1.21GiB / 7.67GiB\n", "1239"),
            ("512KiB / 7.67GiB\n", "0"),
            ("142.3MiB / 7.67GiB\n1.21GiB / 7.67GiB\n", "1381"),
            # 142.3 + 1239.04 rounds once at the end, not per line.
            ("142.3MiB / 7.67GiB\n1.21GiB / 7.67GiB\n512KiB / 7.67GiB\n", "1382"),
            ("", "0"),
            ("garbage\n", "0"),
        ],
    )
    def test_the_unit_arithmetic(self, sample, expected):
        """The parser lifted out of the script and run on docker stats shaped input,
        since the script itself cannot run here without a daemon."""
        code = textwrap.dedent("""
            import re, sys
            units = {"B": 1 / 1048576, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024}
            total = 0.0
            for line in sys.stdin:
                found = re.match(r"\\s*([0-9.]+)\\s*([KMG]i?B)", line)
                if found:
                    total += float(found.group(1)) * units.get(found.group(2), 0)
            print(f"{total:.0f}")
        """)
        done = subprocess.run(
            [sys.executable, "-c", code], input=sample, capture_output=True, text=True, check=True
        )
        assert done.stdout.strip() == expected

    def test_the_parser_in_the_script_matches_the_one_tested(self):
        """So the test above cannot drift away from what the script actually runs."""
        assert '"B": 1 / 1048576' in self.text or "'B': 1 / 1048576" in self.text
        assert "KiB" in self.text and "GiB" in self.text


class TestMeasureActuallyRuns:
    """The tests above read the script. These run it, against a docker that does nothing
    and an app that answers, because reading it did not notice that it could never end."""

    script = ROOT / "scripts" / "measure.sh"

    @pytest.fixture
    def asked(self):
        """The questions a stand-in app received, and the URL it is listening on."""
        questions = []

        class App(BaseHTTPRequestHandler):
            def _send(self, status, body):
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_GET(self):
                self._send(200, {"ready": True})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("content-length", 0)))
                if not raw:
                    self._send(422, {"detail": "no body"})
                    return
                questions.append(json.loads(raw)["question"])
                self._send(200, {"answer": "yes", "sources": [{"cite": "a.md"}]})

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), App)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield questions, f"http://127.0.0.1:{server.server_port}"
        server.shutdown()
        server.server_close()
        thread.join()

    def run(self, tmp_path, url, **extra):
        docker = tmp_path / "docker"
        docker.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        docker.chmod(0o755)
        env = {k: v for k, v in os.environ.items() if k != "QUESTION"}
        env |= {
            "PATH": f"{tmp_path}:{env['PATH']}",
            "URL": url,
            "TIMEOUT_S": "3",
            "OUT": str(tmp_path / "out.txt"),
            **extra,
        }
        return subprocess.run(
            ["bash", str(self.script), "warm"], env=env, capture_output=True, text=True
        )

    def test_it_finishes_when_the_stack_answers(self, asked, tmp_path):
        """QUESTION was a shell variable that was never exported, and the line that built
        the request read it from the environment. Every request went out empty."""
        questions, url = asked
        done = self.run(tmp_path, url)
        assert done.returncode == 0, done.stderr
        assert questions == ["How do I index a folder?"]
        assert "total:" in (tmp_path / "out.txt").read_text(encoding="utf-8")

    def test_a_question_with_quotes_in_it_survives(self, asked, tmp_path):
        questions, url = asked
        awkward = 'what does "up" mean, and what\'s $HOME?'
        assert self.run(tmp_path, url, QUESTION=awkward).returncode == 0
        assert questions == [awkward]

    def test_a_question_gets_as_long_as_the_app_gives_the_model(self):
        """At 10 seconds, a machine that needs 12 to answer never records a run."""
        from cold_start.providers import OllamaGenerator

        text = self.script.read_text(encoding="utf-8")
        allowed = int(text.split("ASK_TIMEOUT_S:-", 1)[1].split("}", 1)[0])
        assert allowed >= OllamaGenerator("http://o", "m").timeout
        assert '-m "$ASK_TIMEOUT_S"' in text
