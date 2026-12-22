"""Properties of compose.yaml.

`docker compose up` returning should mean the stack can answer a question. That is not
what it means by default, and the things that make it mean that (health checks that
exercise the service, depends_on conditions, a volume for the model weights) are all
one careless edit from being gone. These hold them.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]


class ComposeLoader(yaml.SafeLoader):
    """Safe YAML that also knows compose's !override, which means replace, not merge."""


ComposeLoader.add_constructor(
    "!override", lambda loader, node: loader.construct_mapping(node, deep=True)
)
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]


def test_it_is_valid_yaml_with_the_services_it_should_have():
    assert set(SERVICES) == {"app", "qdrant", "ollama", "models"}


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
    assert waits["qdrant"]["condition"] == "service_healthy"
    assert waits["ollama"]["condition"] == "service_healthy"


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


@pytest.mark.parametrize(
    "name",
    [
        "COLLECTION",
        "EMBED_MODEL",
        "CHAT_MODEL",
        "TOP_K",
        "AUTO_INGEST",
        "PULL_WAIT_S",
        "ALLOW_HASH_FALLBACK",
    ],
)
def test_a_setting_on_the_host_reaches_the_app(name):
    """The README lists these as settings, and compose is how it says to run this."""
    assert SERVICES["app"]["environment"][name] == f"${{{name}:-}}"


def test_the_app_builds_the_runtime_stage_not_the_build_stage():
    assert SERVICES["app"]["build"]["target"] == "runtime"


def test_only_the_app_is_published_to_the_host():
    """Qdrant and Ollama have no authentication. Publishing them puts an open vector
    database and an open model server on the network the laptop is on."""
    assert "ports" in SERVICES["app"]
    assert "ports" not in SERVICES["qdrant"]
    assert "ports" not in SERVICES["ollama"]


def test_the_app_is_published_to_this_machine_only():
    """The API has no authentication either, and Docker's port rules go around most
    host firewalls."""
    assert all(str(p).startswith("127.0.0.1:") for p in SERVICES["app"]["ports"])


def test_the_unverified_tag_is_marked_as_unverified():
    """It was taken from release notes, not from the registry's tag list."""
    text = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "UNVERIFIED TAG" in text
    assert "manifest unknown" in text, "say what the failure looks like"


class TestTheModelsAreDownloaded:
    """Nothing used to pull them. The app waited three minutes for weights that were not
    coming, fell back to the hash embedder, and had no chat model to answer with."""

    MODELS = SERVICES["models"]

    def _run(self, tmp_path, have: str):
        """Run the service's own command against a stand-in ollama that logs its calls."""
        log = tmp_path / "calls"
        log.write_text("", encoding="utf-8")
        fake = tmp_path / "ollama"
        fake.write_text(
            f'#!/bin/sh\necho "$1 $2" >> {log}\n'
            f'[ "$1" = show ] && {{ case " {have} " in *" $2 "*) exit 0;; esac; exit 1; }}\n'
            '[ "$2" != broken ]\n',
            encoding="utf-8",
        )
        fake.chmod(0o755)
        script = self.MODELS["command"][0].replace("$$", "$")

        def run(embed="embed", chat="chat"):
            env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "EMBED_MODEL": embed, "CHAT_MODEL": chat}
            done = subprocess.run(["/bin/sh", "-c", script], env=env)
            pulls = [c for c in log.read_text(encoding="utf-8").splitlines() if "pull" in c]
            return done.returncode, pulls

        return run

    def test_the_app_waits_for_the_download_to_finish(self):
        wait = SERVICES["app"]["depends_on"]["models"]["condition"]
        assert wait == "service_completed_successfully"

    def test_it_pulls_both(self, tmp_path):
        assert self._run(tmp_path, have="")() == (0, ["pull embed", "pull chat"])

    def test_a_second_start_does_not_need_the_internet(self, tmp_path):
        assert self._run(tmp_path, have="embed chat")() == (0, [])

    def test_a_failed_download_fails_the_service(self, tmp_path):
        """A loop returns its last command's status, so without the exit a failed first
        pull followed by a good second one would count as success."""
        code, pulls = self._run(tmp_path, have="")(embed="broken")
        assert code != 0
        assert pulls == ["pull broken"]

    def test_it_pulls_the_models_the_app_asks_for(self):
        from cold_start.config import CHAT_MODEL, EMBED_MODEL

        env = self.MODELS["environment"]
        assert env["EMBED_MODEL"] == f"${{EMBED_MODEL:-{EMBED_MODEL}}}"
        assert env["CHAT_MODEL"] == f"${{CHAT_MODEL:-{CHAT_MODEL}}}"

    def test_it_is_the_same_ollama_as_the_server(self):
        assert self.MODELS["image"] == SERVICES["ollama"]["image"]


class TestCIOverride:
    """The smoke test runs without Ollama. That is a deliberate narrowing of what CI
    proves, and the narrowing has to stay visible or somebody will read a green tick as
    meaning the answers were checked."""

    OVERRIDE = yaml.load(
        (ROOT / "compose.ci.yaml").read_text(encoding="utf-8"), Loader=ComposeLoader
    )
    TEXT = (ROOT / "compose.ci.yaml").read_text(encoding="utf-8")

    def test_it_drops_the_ollama_dependency(self):
        """Naming services on the command line is not enough: depends_on pulls Ollama
        in regardless, which is the entire thing being avoided."""
        assert set(self.OVERRIDE["services"]["app"]["depends_on"]) == {"qdrant"}

    def test_it_still_waits_for_qdrant(self):
        """Qdrant is real in CI, so the race it prevents is real too."""
        waits = self.OVERRIDE["services"]["app"]["depends_on"]["qdrant"]
        assert waits["condition"] == "service_healthy"

    def test_it_does_not_wait_for_a_model_that_is_never_coming(self):
        assert self.OVERRIDE["services"]["app"]["environment"]["PULL_WAIT_S"] == "0"

    def test_it_says_what_the_smoke_test_does_not_prove(self):
        assert "does not prove" in self.TEXT
        assert "measure.sh" in self.TEXT, "point at the thing that does check it"

    def test_it_overrides_rather_than_redefining_the_stack(self):
        """A second full copy of the stack would drift from the first one silently."""
        assert set(self.OVERRIDE["services"]) == {"app"}
        assert "image" not in self.OVERRIDE["services"]["app"]
        assert "volumes" not in self.OVERRIDE

    @pytest.mark.skipif(shutil.which("docker") is None, reason="needs the docker client")
    def test_compose_itself_agrees_that_ollama_is_gone(self):
        """Reading the override file alone said the edge was dropped. Compose, asked to
        merge the two files, said it was not. No daemon is needed to ask."""
        done = subprocess.run(
            [
                "docker",
                "compose",
                "-f",
                "compose.yaml",
                "-f",
                "compose.ci.yaml",
                "config",
                "--format",
                "json",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if "is not a docker command" in done.stderr or "unknown shorthand" in done.stderr:
            pytest.skip("docker is here without the compose plugin")
        assert done.returncode == 0, done.stderr
        merged = json.loads(done.stdout)
        assert set(merged["services"]["app"]["depends_on"]) == {"qdrant"}
