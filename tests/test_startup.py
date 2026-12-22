"""Choosing an embedder, and refusing to be quiet about a bad one.

The failure this guards against is the quiet one: the stack comes up on a first boot
before the weights have downloaded, falls back to the hash embedder, and answers
everything with a straight face. The answers are near-random and look exactly like good
ones. Every test here is about the saying-so, not the falling-back.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest

from cold_start.providers import HashEmbedder, ModelUnavailable, OllamaEmbedder
from cold_start.startup import Choice, EmbedderUnavailable, select_embedder


class FakeClock:
    """Time that only moves when the code under test sleeps, so no test waits."""

    def __init__(self) -> None:
        self.t = 0.0
        self.slept: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.t += seconds


@pytest.fixture
def clock():
    return FakeClock()


def _never(monkeypatch, exc: ModelUnavailable | None = None):
    failure = exc or ModelUnavailable("model 'x' not found")

    def boom(self, texts):
        raise failure

    monkeypatch.setattr(OllamaEmbedder, "embed", boom)


def _after(monkeypatch, n: int):
    """Succeed on the nth probe, fail before it."""
    calls = {"n": 0}

    def maybe(self, texts):
        calls["n"] += 1
        if calls["n"] < n:
            raise ModelUnavailable("still pulling")
        return [[0.0] * 8 for _ in texts]

    monkeypatch.setattr(OllamaEmbedder, "embed", maybe)
    return calls


class TestItWaits:
    def test_a_model_that_is_ready_is_used_immediately(self, monkeypatch, clock):
        _after(monkeypatch, 1)
        got = select_embedder("http://o", "m", sleep=clock.sleep, now=clock.now)
        assert isinstance(got.embedder, OllamaEmbedder)
        assert got.degraded is False
        assert clock.slept == [], "nothing to wait for"

    def test_a_model_that_arrives_late_is_still_used(self, monkeypatch, clock):
        calls = _after(monkeypatch, 4)
        got = select_embedder(
            "http://o", "m", wait_s=60, every_s=2, sleep=clock.sleep, now=clock.now
        )
        assert got.degraded is False
        assert calls["n"] == 4
        assert clock.slept == [2, 2, 2]

    def test_it_gives_up_at_the_deadline_rather_than_forever(self, monkeypatch, clock):
        _never(monkeypatch)
        got = select_embedder(
            "http://o", "m", wait_s=10, every_s=2, sleep=clock.sleep, now=clock.now
        )
        assert got.degraded is True
        assert sum(clock.slept) <= 10, "must not sleep past the deadline"

    def test_a_zero_wait_still_probes_once(self, monkeypatch, clock):
        """Otherwise a ready model is reported degraded, which is its own lie."""
        calls = _after(monkeypatch, 1)
        got = select_embedder("http://o", "m", wait_s=0, sleep=clock.sleep, now=clock.now)
        assert calls["n"] == 1
        assert got.degraded is False


class TestItSaysSo:
    def test_the_fallback_is_the_hash_embedder(self, monkeypatch, clock):
        _never(monkeypatch)
        got = select_embedder("http://o", "m", wait_s=0, sleep=clock.sleep, now=clock.now)
        assert isinstance(got.embedder, HashEmbedder)

    def test_the_warning_says_the_answers_are_not_to_be_trusted(self, monkeypatch, clock):
        _never(monkeypatch)
        got = select_embedder("http://o", "m", wait_s=0, sleep=clock.sleep, now=clock.now)
        assert got.warning is not None
        assert "not an embedding model" in got.warning
        assert "should not be trusted" in got.warning

    def test_the_warning_says_how_to_fix_it(self, monkeypatch, clock):
        _never(monkeypatch)
        got = select_embedder(
            "http://o", "nomic-embed-text:v1.5", wait_s=0, sleep=clock.sleep, now=clock.now
        )
        assert "ollama pull nomic-embed-text:v1.5" in got.warning

    def test_the_warning_says_to_restart_afterwards(self, monkeypatch, clock):
        """The embedder is chosen once, at start-up. Somebody who only pulled the model
        would see the same warning afterwards and conclude the pull had not worked."""
        _never(monkeypatch)
        got = select_embedder("http://o", "m", wait_s=0, sleep=clock.sleep, now=clock.now)
        assert "docker compose restart app" in got.warning

    def test_the_warning_keeps_the_last_real_error(self, monkeypatch, clock):
        _never(monkeypatch, ModelUnavailable("connection refused"))
        got = select_embedder("http://o", "m", wait_s=0, sleep=clock.sleep, now=clock.now)
        assert "connection refused" in got.warning

    def test_a_working_embedder_has_no_warning_to_add(self, monkeypatch, clock):
        _after(monkeypatch, 1)
        got = select_embedder("http://o", "m", sleep=clock.sleep, now=clock.now)
        assert got.warning is None

    def test_giving_up_is_logged_at_warning_level(self, monkeypatch, clock, caplog):
        """info is for the waiting. Running wrong is not an info-level fact."""
        _never(monkeypatch)
        with caplog.at_level(logging.INFO, logger="cold_start.startup"):
            select_embedder("http://o", "m", wait_s=0, sleep=clock.sleep, now=clock.now)
        loud = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(loud) == 1
        assert "DEGRADED" in loud[0].getMessage()


def test_a_choice_is_frozen():
    """Nothing gets to clear the warning after the fact."""
    choice = Choice(embedder=HashEmbedder(), degraded=True, reason="because")
    with pytest.raises(dataclasses.FrozenInstanceError):
        choice.degraded = False


class TestFallbackCanBeRefused:
    """ALLOW_HASH_FALLBACK=false means somebody would rather have no service than a
    confidently wrong one. Overruling that with a hash embedder is the worst of both."""

    def test_it_raises_instead_of_degrading(self, monkeypatch, clock):
        _never(monkeypatch)
        with pytest.raises(EmbedderUnavailable):
            select_embedder(
                "http://o", "m", allow_fallback=False, wait_s=0, sleep=clock.sleep, now=clock.now
            )

    def test_the_error_still_says_how_to_fix_it(self, monkeypatch, clock):
        _never(monkeypatch)
        with pytest.raises(EmbedderUnavailable, match="ollama pull m"):
            select_embedder(
                "http://o", "m", allow_fallback=False, wait_s=0, sleep=clock.sleep, now=clock.now
            )

    def test_it_still_waits_before_giving_up(self, monkeypatch, clock):
        """Refusing to fall back is not a reason to refuse to wait for the pull."""
        calls = _after(monkeypatch, 3)
        got = select_embedder(
            "http://o",
            "m",
            allow_fallback=False,
            wait_s=60,
            every_s=2,
            sleep=clock.sleep,
            now=clock.now,
        )
        assert got.degraded is False
        assert calls["n"] == 3

    def test_it_is_logged_at_error_level(self, monkeypatch, clock, caplog):
        _never(monkeypatch)
        with (
            caplog.at_level(logging.INFO, logger="cold_start.startup"),
            pytest.raises(EmbedderUnavailable),
        ):
            select_embedder(
                "http://o", "m", allow_fallback=False, wait_s=0, sleep=clock.sleep, now=clock.now
            )
        assert [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_the_app_passes_the_setting_through(monkeypatch, clock):
    """The bug this guards: startup grew a flag and build_stack kept ignoring it, so
    ALLOW_HASH_FALLBACK=false silently did nothing."""
    from cold_start.api import build_stack
    from cold_start.config import Settings

    _never(monkeypatch)
    with pytest.raises(EmbedderUnavailable):
        build_stack(Settings(corpus="corpus", allow_hash_fallback=False, pull_wait_s=0))


def test_the_wait_is_read_at_call_time_not_at_import_time(monkeypatch, clock):
    """A default argument binds when the function is defined. Had these stayed
    defaults, overriding PULL_WAIT_S in a deployment, or patching it in a test, would
    be ignored and the call would wait the original three minutes."""
    _never(monkeypatch)
    monkeypatch.setattr("cold_start.config.PULL_WAIT_S", 0.0)
    got = select_embedder("http://o", "m", sleep=clock.sleep, now=clock.now)
    assert got.degraded is True
    assert clock.slept == []


def test_the_default_wait_has_one_source_of_truth():
    """It was a default argument here and a field default in Settings. Overriding one
    did nothing, and a test that patched the other waited the full three minutes."""
    from cold_start import config

    assert config.Settings().pull_wait_s == config.PULL_WAIT_S
    assert not hasattr(__import__("cold_start.startup", fromlist=["x"]), "PULL_WAIT_S")
