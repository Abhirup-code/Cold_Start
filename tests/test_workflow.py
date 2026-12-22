"""Properties of the CI workflow.

A workflow is the one file here that cannot be run locally, so the things that matter
about it are asserted rather than tried: which job can write, what has to pass first,
and that a pull request cannot reach the step that publishes under this repository's
name.
"""

from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
CI = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
TEXT = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
JOBS = CI["jobs"]


def test_the_workflow_parses_and_has_its_jobs():
    assert {"test", "scripts", "image", "compose", "publish"} <= set(JOBS)


def test_the_default_permission_is_read_only():
    """So a job that needs more has to say so, where it is visible."""
    assert CI["permissions"] == {"contents": "read"}


class TestPublishing:
    job = JOBS["publish"]

    def test_only_this_job_can_write_a_package(self):
        for name, body in JOBS.items():
            writes = body.get("permissions", {}).get("packages")
            assert (writes == "write") == (name == "publish"), name

    def test_a_pull_request_cannot_publish(self):
        """A fork's pull request reaching this job would publish unreviewed code under
        this repository's name."""
        assert "github.event_name == 'push'" in self.job["if"]

    def test_only_main_publishes(self):
        assert "github.ref == 'refs/heads/main'" in self.job["if"]

    def test_it_waits_for_everything_that_could_say_the_image_is_broken(self):
        assert set(self.job["needs"]) == {"test", "scripts", "image", "compose"}

    def test_the_size_budget_applies_to_what_is_published(self):
        steps = " ".join(s.get("run", "") for s in self.job["steps"])
        assert "image-size.sh" in steps

    def test_the_repository_name_is_lowercased(self):
        """GHCR rejects an uppercase path, and this repository's name has capitals."""
        steps = " ".join(s.get("run", "") for s in self.job["steps"])
        assert "tr '[:upper:]' '[:lower:]'" in steps

    def test_the_image_says_where_it_came_from(self):
        steps = " ".join(s.get("run", "") for s in self.job["steps"])
        assert "org.opencontainers.image.source" in steps
        assert "org.opencontainers.image.revision" in steps

    def test_it_publishes_an_immutable_tag_as_well_as_latest(self):
        steps = " ".join(s.get("run", "") for s in self.job["steps"])
        assert "github.sha" in steps
        assert ":latest" in steps

    def test_the_token_is_not_echoed_into_the_log(self):
        steps = " ".join(s.get("run", "") for s in self.job["steps"])
        assert "--password-stdin" in steps


class TestEveryActionIsPinned:
    """A moving tag on a third-party action is a supply chain hole: the SHA is what says
    which code ran."""

    @staticmethod
    def uses():
        for job in JOBS.values():
            for step in job.get("steps", []):
                if "uses" in step:
                    yield step["uses"]

    def test_there_are_some_to_check(self):
        assert list(self.uses())

    def test_each_one_is_a_sha(self):
        for ref in self.uses():
            _, _, version = ref.partition("@")
            assert len(version) == 40 and all(c in "0123456789abcdef" for c in version), ref


def test_the_smoke_test_does_not_expect_an_answer_from_a_model_it_left_out():
    """The compose job runs without a chat model and used to demand a 200 from /ask,
    which nothing in that stack could give."""
    runs = [s.get("run", "") for s in JOBS["compose"]["steps"]]
    asks = [r for r in runs if "/ask" in r]
    assert len(asks) == 1
    assert '"$status" = 503' in asks[0]
    assert any("/search" in r and "sources" in r for r in runs), "retrieval is still checked"
