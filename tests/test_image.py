"""Properties of the Dockerfile, checked by reading it.

Building the image is the compose job's business. These are the decisions that are easy
to undo by accident six months from now and expensive to notice: the USER line going
missing, the base image drifting to a floating tag, the build toolchain leaking into
the runtime stage. A test holds each of them in place and says why it is there.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
IGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()


def directives(name: str) -> list[str]:
    """Every argument of one instruction, with line continuations joined up."""
    joined = DOCKERFILE.replace("\\\n", " ")
    return [
        line[len(name) :].strip()
        for line in joined.splitlines()
        if line.strip().upper().startswith(name + " ")
    ]


def test_the_build_has_two_stages():
    """One to compile wheels, one to ship. Without the split, the final image carries
    pip's cache and whatever gcc pulled in."""
    assert len(directives("FROM")) == 2


def test_the_runtime_stage_copies_only_the_finished_virtualenv():
    copies = [d for d in directives("COPY") if d.startswith("--from=")]
    assert copies == ["--from=build /venv /venv"]


def test_both_stages_are_pinned_to_a_point_release():
    """slim moves. An image that rebuilds differently next week cannot be measured."""
    for stage in directives("FROM"):
        image = stage.split(" AS ")[0].strip()
        assert re.fullmatch(r"python:3\.\d+\.\d+-slim-\w+", image), image


def test_both_stages_use_the_same_base():
    first, second = (d.split(" AS ")[0].strip() for d in directives("FROM"))
    assert first == second, "a venv built on one base and run on another is a gamble"


def test_it_does_not_run_as_root():
    """A container running as root is one escape away from root on the host."""
    assert directives("USER") == ["10001:10001"]


def test_the_user_line_comes_after_everything_that_needs_to_write():
    body = DOCKERFILE[DOCKERFILE.index("FROM python", DOCKERFILE.index("AS build")) :]
    after_user = body[body.index("USER ") :]
    assert "RUN " not in after_user, "a RUN after USER would need the app user to write"


def test_the_uid_is_fixed_rather_than_assigned():
    """A mounted corpus needs predictable ownership, not whatever the base picks."""
    assert "--uid 10001" in DOCKERFILE
    assert "--gid 10001" in DOCKERFILE


def test_the_app_user_cannot_log_in():
    assert "--shell /usr/sbin/nologin" in DOCKERFILE


def test_requirements_are_installed_before_the_source_is_copied():
    """Otherwise editing one Python file re-installs every dependency."""
    lines = DOCKERFILE.splitlines()
    install = next(n for n, line in enumerate(lines) if "pip install -r requirements.txt" in line)
    source = next(n for n, line in enumerate(lines) if line.startswith("COPY cold_start"))
    assert install < source


def test_pip_writes_no_cache_into_a_layer():
    assert "PIP_NO_CACHE_DIR=1" in DOCKERFILE


def test_the_command_uses_the_factory():
    """Importing cold_start.api must not build a stack and reach for Qdrant."""
    command = directives("CMD")[0]
    assert "--factory" in command
    assert "cold_start.api:create_app" in command


def test_it_listens_on_every_interface_inside_the_container():
    """127.0.0.1 inside a container is reachable only from inside it."""
    assert "0.0.0.0" in directives("CMD")[0]


def test_there_is_a_healthcheck_and_it_asks_the_app_not_the_port():
    check = directives("HEALTHCHECK")[0]
    assert "/healthz" in check
    assert "--start-period" in check, "without one, a slow first start counts as failures"


def test_the_healthcheck_gives_up_eventually_rather_than_never():
    assert re.search(r"--retries=\d+", directives("HEALTHCHECK")[0])


def test_the_container_is_not_called_unhealthy_while_it_is_still_waiting():
    """The factory blocks for up to PULL_WAIT_S before the port opens."""
    from cold_start.config import PULL_WAIT_S

    start = re.search(r"--start-period=(\d+)s", directives("HEALTHCHECK")[0])
    assert int(start.group(1)) > PULL_WAIT_S


@pytest.mark.parametrize("heavy", [".git", ".venv", "tests", "__pycache__", "docs"])
def test_the_build_context_leaves_the_heavy_things_behind(heavy):
    """The whole context goes to the daemon before any layer is built."""
    assert heavy in IGNORE


@pytest.mark.parametrize("needed", ["corpus", "README.md", "requirements.txt", "pyproject.toml"])
def test_what_the_build_copies_is_still_in_the_context(needed):
    """An ignore rule that hides a file the Dockerfile copies fails the build."""
    assert needed not in IGNORE
