"""Properties of compose.yaml.

`docker compose up` returning should mean the stack can answer a question. That is not
what it means by default, and the things that make it mean that (health checks that
exercise the service, depends_on conditions, a volume for the model weights) are all
one careless edit from being gone. These hold them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]


def test_it_is_valid_yaml_with_the_three_services():
    assert set(SERVICES) == {"app", "qdrant", "ollama"}


@pytest.mark.parametrize("service", ["qdrant", "ollama"])
def test_every_dependency_is_pinned(service):
    """An unpinned vector database is a storage format that can change under an
    existing volume between one up and the next."""
    tag = SERVICES[service]["image"].rsplit(":", 1)[-1]
    assert tag not in {"latest", ""}, SERVICES[service]["image"]
    assert any(ch.isdigit() for ch in tag), tag


@pytest.mark.parametrize("service", ["qdrant", "ollama"])
def test_every_dependency_has_a_health_check(service):
    assert "healthcheck" in SERVICES[service]


@pytest.mark.parametrize("service", ["qdrant", "ollama"])
def test_each_health_check_gives_the_service_time_to_start(service):
    """Without a start period the first few probes fail and count against retries."""
    assert "start_period" in SERVICES[service]["healthcheck"]


@pytest.mark.parametrize("service", ["qdrant", "ollama"])
def test_each_health_check_eventually_gives_up(service):
    assert int(SERVICES[service]["healthcheck"]["retries"]) > 0


def test_the_ollama_check_asks_it_to_do_something():
    """Ready means the server answers, not that the port is open."""
    assert "ollama list" in SERVICES["ollama"]["healthcheck"]["test"][-1]


def test_the_qdrant_check_does_not_need_a_tool_the_image_lacks():
    """The qdrant image ships no curl and no wget, so a curl check never passes."""
    probe = SERVICES["qdrant"]["healthcheck"]["test"][-1]
    assert "curl" not in probe
    assert "wget" not in probe


def test_the_app_waits_for_both_of_them_to_be_healthy():
    """Not just started. depends_on without a condition waits for a process, which is
    why up finishes and the first request still fails."""
    waits = SERVICES["app"]["depends_on"]
    assert set(waits) == {"qdrant", "ollama"}
    assert all(w["condition"] == "service_healthy" for w in waits.values())


def test_the_model_weights_live_in_a_named_volume():
    """The entire reason a second start takes seconds instead of pulling two gigabytes."""
    assert "ollama-models:/root/.ollama" in SERVICES["ollama"]["volumes"]
    assert "ollama-models" in COMPOSE["volumes"]


def test_qdrant_keeps_its_storage_too():
    assert "qdrant-data:/qdrant/storage" in SERVICES["qdrant"]["volumes"]
    assert "qdrant-data" in COMPOSE["volumes"]


def test_the_corpus_is_mounted_read_only():
    """A bug that edits the documents it answers from is a bad afternoon."""
    assert any(v.endswith(":ro") for v in SERVICES["app"]["volumes"])


def test_the_app_is_told_where_its_dependencies_are_by_service_name():
    env = SERVICES["app"]["environment"]
    assert env["QDRANT_URL"] == "http://qdrant:6333"
    assert env["OLLAMA_URL"] == "http://ollama:11434"


def test_the_app_builds_the_runtime_stage_not_the_build_stage():
    assert SERVICES["app"]["build"]["target"] == "runtime"


def test_only_the_app_is_published_to_the_host():
    """Qdrant and Ollama have no authentication. Publishing them puts an open vector
    database and an open model server on the network the laptop is on."""
    assert "ports" in SERVICES["app"]
    assert "ports" not in SERVICES["qdrant"]
    assert "ports" not in SERVICES["ollama"]


def test_the_unverified_tag_is_marked_as_unverified():
    """It was taken from release notes, not from the registry's tag list."""
    text = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "UNVERIFIED TAG" in text
    assert "manifest unknown" in text, "say what the failure looks like"
