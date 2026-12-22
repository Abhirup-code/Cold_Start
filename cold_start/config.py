"""Settings, read from the environment once.

Defaults are the compose service names, so the container needs no environment at all to
work. Running outside compose means pointing two URLs at localhost, which is the only
difference between the two ways of starting this.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

#: How long start-up waits for the embedding model to finish downloading before giving
#: up and running degraded. Lives here, with the other defaults, so there is one source
#: of truth: when this was also a default argument in startup.py, overriding one of them
#: silently had no effect and a test that patched the other sat waiting three minutes.
PULL_WAIT_S = 180.0

#: Gap between probes while waiting. Short enough to start promptly once the pull lands,
#: long enough not to hammer a server that is busy downloading.
PROBE_EVERY_S = 2.0

# Small, fast, and it fits in a laptop's memory alongside the chat model. Pinned by tag
# rather than left floating, because "the embedding model changed under us" shows up as
# search quietly getting worse rather than as anything breaking.
EMBED_MODEL = "nomic-embed-text:v1.5"
CHAT_MODEL = "llama3.2:1b"


@dataclass(frozen=True)
class Settings:
    qdrant_url: str = "http://qdrant:6333"
    ollama_url: str = "http://ollama:11434"
    collection: str = "docs"
    embed_model: str = EMBED_MODEL
    chat_model: str = CHAT_MODEL
    corpus: str = "/app/corpus"
    top_k: int = 4
    # The stack answers with HashEmbedder until the real model has downloaded, so a
    # fresh machine is useful in seconds rather than minutes. It finds only near-identical
    # text, so it is a way to prove the wiring, not a way to answer questions.
    allow_hash_fallback: bool = True
    # Index the bundled corpus on start-up. The project's claim is that one command
    # gives you something you can ask questions of, and an empty index does not. It is
    # cheap on a restart because chunks already stored are not embedded again.
    auto_ingest: bool = True
    # How long start-up waits for the embedding model to finish downloading before
    # giving up and running degraded. Configurable because the right answer differs by
    # an order of magnitude: minutes on a laptop pulling weights for the first time,
    # zero in CI where nothing is going to arrive and waiting is pure dead time.
    pull_wait_s: float = PULL_WAIT_S

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        source = os.environ if env is None else env
        return cls(
            qdrant_url=source.get("QDRANT_URL") or cls.qdrant_url,
            ollama_url=source.get("OLLAMA_URL") or cls.ollama_url,
            collection=source.get("COLLECTION") or cls.collection,
            embed_model=source.get("EMBED_MODEL") or cls.embed_model,
            chat_model=source.get("CHAT_MODEL") or cls.chat_model,
            corpus=source.get("CORPUS") or cls.corpus,
            top_k=_positive(source.get("TOP_K"), cls.top_k, "TOP_K"),
            allow_hash_fallback=_flag(
                source.get("ALLOW_HASH_FALLBACK"), cls.allow_hash_fallback, "ALLOW_HASH_FALLBACK"
            ),
            auto_ingest=_flag(source.get("AUTO_INGEST"), cls.auto_ingest, "AUTO_INGEST"),
            pull_wait_s=_seconds(source.get("PULL_WAIT_S"), cls.pull_wait_s, "PULL_WAIT_S"),
        )


def _positive(raw: str | None, fallback: int, name: str) -> int:
    """A count from the environment, or a clear complaint.

    Falling back to the default on a typo would mean TOP_K=foor silently retrieving four
    chunks and nobody finding out why their setting did nothing.
    """
    if raw is None or raw == "":
        return fallback
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a whole number, not {raw!r}") from None
    if value < 1:
        raise ValueError(f"{name} must be 1 or more, not {value}")
    return value


def _flag(raw: str | None, fallback: bool, name: str) -> bool:
    """A yes or no from the environment, or a clear complaint.

    Anything unrecognised used to mean no, so AUTO_INGEST=ture turned indexing off and
    left an empty index with nothing to explain it.
    """
    if raw is None or raw == "":
        return fallback
    word = raw.strip().lower()
    if word in {"1", "true", "yes", "on"}:
        return True
    if word in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false, not {raw!r}")


def _seconds(raw: str | None, fallback: float, name: str) -> float:
    """A duration from the environment, or a clear complaint.

    Zero is allowed and meaningful: probe once, do not wait. Negative is not, because it
    is always a mistake and silently treating it as zero hides the mistake.
    """
    if raw is None or raw == "":
        return fallback
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    # float() accepts these. Nothing is ever later than a deadline of nan or infinity, so
    # start-up would wait for the model forever.
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {raw!r}")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value
