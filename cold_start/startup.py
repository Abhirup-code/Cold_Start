"""Deciding what the app is actually able to do, and saying so.

On a first `up` the model weights are not downloaded yet. Ollama answers, so its health
check passes, but asking it to embed fails until the pull finishes. Two bad options and
one good one:

  - 503 every request until the model exists. Honest, and the project's whole claim is
    that one command gets you a working stack, so it fails the claim.
  - Fall back to the hash embedder and answer anyway. Fast, and a lie: the hash embedder
    is not an embedding model, retrieval is near-random, and the answers come back
    looking exactly like good ones.

So: fall back, and refuse to be quiet about it. Degraded is a state the app reports in
/healthz, on every /ask response, and in the log at warning level. Somebody who hits the
API before the pull finishes gets answers plus the reason they are bad.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from cold_start.providers import Embedder, HashEmbedder, ModelUnavailable, OllamaEmbedder

log = logging.getLogger("cold_start.startup")

#: How long to wait for a model pull before giving up and running degraded. A first pull
#: of nomic-embed-text is a few hundred megabytes, so this is generous on a slow line and
#: still bounded: the app comes up either way.
PULL_WAIT_S = 180.0

#: Gap between probes. Short enough to start promptly once the pull lands, long enough
#: not to hammer a server that is busy downloading.
PROBE_EVERY_S = 2.0


class EmbedderUnavailable(RuntimeError):
    """The real embedder never arrived and falling back was not allowed.

    Raised at start-up, before the app serves anything, so the container exits and
    restarts rather than sitting there answering badly. That is the right behaviour when
    somebody has said explicitly that they would rather have no service than a wrong one.
    """


@dataclass(frozen=True)
class Choice:
    """Which embedder the app got, and whether that is the one it wanted."""

    embedder: Embedder
    degraded: bool
    reason: str = ""

    @property
    def warning(self) -> str | None:
        """The sentence that goes on every answer while this is the state of things."""
        if not self.degraded:
            return None
        return (
            "Running on the fallback hash embedder, which is not an embedding model: "
            f"retrieval is close to random and answers should not be trusted. {self.reason}"
        )


def probe(embedder: Embedder) -> None:
    """Ask the embedder to do the smallest real piece of its job.

    Nothing short of this tells you anything. The server being up does not mean the
    model is pulled, and the model being listed does not mean it loads.
    """
    embedder.embed(["ready?"])


def select_embedder(
    url: str,
    model: str,
    *,
    allow_fallback: bool = True,
    wait_s: float | None = None,
    every_s: float | None = None,
    sleep=time.sleep,
    now=time.monotonic,
) -> Choice:
    """Wait for the real embedder, and fall back loudly if it never arrives.

    With allow_fallback false it raises instead. Somebody who sets that has decided they
    would rather have no service than a confidently wrong one, and quietly overruling
    them with a hash embedder would be the worst of both.
    """
    # Resolved here rather than as default arguments: a default is bound when the
    # function is defined, so a deployment that overrides PULL_WAIT_S, or a test that
    # patches it, would be silently ignored and wait the original three minutes.
    wait_s = PULL_WAIT_S if wait_s is None else wait_s
    every_s = PROBE_EVERY_S if every_s is None else every_s

    real = OllamaEmbedder(url, model)
    deadline = now() + wait_s
    last = ""
    attempts = 0

    while True:
        attempts += 1
        try:
            probe(real)
        except ModelUnavailable as exc:
            last = str(exc)
        else:
            if attempts > 1:
                log.info("embedder %s ready after %d probes", model, attempts)
            return Choice(embedder=real, degraded=False)

        if now() >= deadline:
            break
        log.info("waiting for %s: %s", model, last)
        sleep(every_s)

    reason = (
        f"Gave up waiting {wait_s:.0f}s for {model} at {url}. Last error: {last}. "
        f"Pull it with: docker compose exec ollama ollama pull {model}"
    )
    if not allow_fallback:
        log.error("no embedder: %s", reason)
        raise EmbedderUnavailable(reason)
    log.warning("DEGRADED: %s", reason)
    return Choice(embedder=HashEmbedder(), degraded=True, reason=reason)
