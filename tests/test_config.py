"""Settings. The defaults are compose service names, so the container needs no env at all."""

from __future__ import annotations

import pytest

from cold_start.config import Settings


def test_the_defaults_are_the_compose_service_names():
    settings = Settings.from_env({})
    assert settings.qdrant_url == "http://qdrant:6333"
    assert settings.ollama_url == "http://ollama:11434"


def test_every_setting_can_be_overridden():
    settings = Settings.from_env(
        {
            "QDRANT_URL": "http://localhost:6333",
            "OLLAMA_URL": "http://localhost:11434",
            "COLLECTION": "mine",
            "EMBED_MODEL": "other-embed",
            "CHAT_MODEL": "other-chat",
            "CORPUS": "./docs",
            "TOP_K": "9",
        }
    )
    assert settings.qdrant_url == "http://localhost:6333"
    assert settings.collection == "mine"
    assert settings.embed_model == "other-embed"
    assert settings.chat_model == "other-chat"
    assert settings.corpus == "./docs"
    assert settings.top_k == 9


def test_an_empty_value_is_treated_as_unset():
    """Compose passes an empty string for a variable the host does not have."""
    assert Settings.from_env({"TOP_K": ""}).top_k == Settings.top_k


def test_every_setting_treats_empty_as_unset():
    """An empty model name or URL is never what anybody meant."""
    names = ["QDRANT_URL", "OLLAMA_URL", "COLLECTION", "EMBED_MODEL", "CHAT_MODEL", "CORPUS"]
    assert Settings.from_env(dict.fromkeys(names, "")) == Settings()


@pytest.mark.parametrize("bad", ["foor", "four", "4.5", "-"])
def test_a_typo_in_a_number_is_refused_rather_than_ignored(bad):
    """Falling back silently means the setting did nothing and nobody finds out."""
    with pytest.raises(ValueError, match="TOP_K must be a whole number"):
        Settings.from_env({"TOP_K": bad})


@pytest.mark.parametrize("bad", ["0", "-3"])
def test_a_number_below_one_is_refused(bad):
    with pytest.raises(ValueError, match="TOP_K must be 1 or more"):
        Settings.from_env({"TOP_K": bad})


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on"])
def test_the_fallback_flag_reads_the_usual_true_words(raw):
    assert Settings.from_env({"ALLOW_HASH_FALLBACK": raw}).allow_hash_fallback is True


@pytest.mark.parametrize("raw", ["0", "false", "no", "off", "OFF"])
def test_the_usual_false_words_turn_it_off(raw):
    assert Settings.from_env({"ALLOW_HASH_FALLBACK": raw}).allow_hash_fallback is False


@pytest.mark.parametrize("name", ["ALLOW_HASH_FALLBACK", "AUTO_INGEST"])
def test_a_typo_in_a_flag_is_refused_like_a_typo_in_a_number(name):
    with pytest.raises(ValueError, match=f"{name} must be true or false"):
        Settings.from_env({name: "ture"})


def test_the_models_are_pinned_by_tag():
    """A floating tag means search quietly gets worse rather than anything breaking."""
    assert ":" in Settings.embed_model
    assert ":" in Settings.chat_model


def test_settings_are_frozen():
    """Settings are read once at start; a stack that can rewrite them mid-run is a
    stack whose behaviour does not match what /healthz reported."""
    from dataclasses import FrozenInstanceError

    with pytest.raises(FrozenInstanceError):
        Settings().top_k = 10


class TestPullWait:
    def test_it_defaults_to_minutes_for_a_first_pull(self):
        assert Settings.from_env({}).pull_wait_s == 180.0

    def test_zero_is_allowed_and_means_probe_once(self):
        """CI sets this. Nothing is going to arrive there and waiting is dead time."""
        assert Settings.from_env({"PULL_WAIT_S": "0"}).pull_wait_s == 0.0

    def test_an_empty_value_falls_back_rather_than_erroring(self):
        assert Settings.from_env({"PULL_WAIT_S": ""}).pull_wait_s == 180.0

    def test_nonsense_is_refused_loudly(self):
        with pytest.raises(ValueError, match="PULL_WAIT_S"):
            Settings.from_env({"PULL_WAIT_S": "soon"})

    def test_negative_is_refused_rather_than_treated_as_zero(self):
        """It is always a mistake, and quietly clamping it hides the mistake."""
        with pytest.raises(ValueError, match="must not be negative"):
            Settings.from_env({"PULL_WAIT_S": "-5"})

    @pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "1e999"])
    def test_a_wait_that_never_ends_is_refused(self, raw):
        """float() takes all of these, and the deadline they make is never reached."""
        with pytest.raises(ValueError, match="finite"):
            Settings.from_env({"PULL_WAIT_S": raw})
