"""Where the models live, behind an interface thin enough to replace.

Two reasons this boundary exists and neither is tidiness.

The tests are the first. Every test in this repository runs in-process against
HashEmbedder and CannedGenerator, so the suite needs no Ollama, no model download and no
network, and it finishes in under a second. A test suite that needs a container running
is a test suite that gets skipped on the day it would have caught something.

The second is that Ollama is a choice, not the architecture. Swapping it for an API is
one class, and nothing above this file learns about it.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Protocol, runtime_checkable

import httpx

# Small enough to be cheap, large enough that unrelated text does not collide. Only
# HashEmbedder uses it; a real model states its own and the store follows that.
HASH_DIM = 256


@runtime_checkable
class Embedder(Protocol):
    """Turns text into vectors. Must return one vector per input, in order."""

    name: str

    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]:
        """The vector for a question, which some models embed differently from a page."""
        ...


@runtime_checkable
class Generator(Protocol):
    """Turns a prompt into an answer."""

    def generate(self, prompt: str) -> str: ...


class ModelUnavailable(RuntimeError):
    """Raised when the model service is not there or will not answer.

    Separate from httpx's own errors so the API layer can answer 503 for this and leave
    everything else as the 500 it is.
    """


class HashEmbedder:
    """Deterministic vectors from a hash. No model, no download, no network.

    This is not a weak embedding model, it is not an embedding model at all: it has no
    idea that "cold" and "chilly" are related, so retrieval through it only ever finds
    near-identical text. It exists so the wiring can be tested end to end without
    pulling gigabytes, and so `docker compose up` does something useful before the model
    has finished downloading. Never the default for answering real questions.
    """

    name = "hash"

    def __init__(self, dim: int = HASH_DIM) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def _one(self, text: str) -> list[float]:
        # Hash the words, not the string, so two documents sharing most of their words
        # land near each other. Still nothing like meaning, but enough that a search in
        # a smoke test returns the page it should.
        vector = [0.0] * self._dim
        for word in text.lower().split():
            digest = hashlib.sha256(word.encode()).digest()
            slot = struct.unpack(">I", digest[:4])[0] % self._dim
            vector[slot] += 1.0
        length = sum(v * v for v in vector) ** 0.5
        return [v / length for v in vector] if length else vector


class CannedGenerator:
    """Returns what it was given, for tests and for proving the wiring."""

    name = "canned"

    def __init__(self, answer: str = "") -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answer or f"[canned answer to {len(prompt)} characters of prompt]"


#: Models trained to be told what a text is for, as (document prefix, query prefix).
#: nomic-embed-text's model card requires these, and Ollama passes the input through as it
#: is. Leaving them off is not an error anywhere, only slightly worse search.
TASK_PREFIXES = {"nomic-embed-text": ("search_document: ", "search_query: ")}


class OllamaEmbedder:
    """Embeddings from a model running in the Ollama container."""

    def __init__(self, url: str, model: str, timeout: float = 60.0) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.name = model
        self.timeout = timeout
        self._dim: int | None = None
        # By name without the tag, so v1.5 and latest are treated alike.
        self._document, self._query = TASK_PREFIXES.get(model.split(":", 1)[0], ("", ""))

    @property
    def dim(self) -> int:
        """The model's own dimension, asked for once and remembered.

        Hardcoding a number here would mean every model change silently produced vectors
        the collection cannot hold, and the error would surface as bad search results
        rather than as a failure.
        """
        if self._dim is None:
            self._dim = len(self.embed(["dimension probe"])[0])
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self._document + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._query + text])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {"model": self.model, "input": texts}
        data = _post(f"{self.url}/api/embed", payload, self.timeout)
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ModelUnavailable(
                f"{self.model} returned {len(vectors or [])} vectors for {len(texts)} inputs"
            )
        return vectors


class OllamaGenerator:
    """Answers from a chat model running in the Ollama container."""

    def __init__(self, url: str, model: str, timeout: float = 120.0) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.name = model
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        data = _post(f"{self.url}/api/generate", payload, self.timeout)
        answer = data.get("response")
        if not isinstance(answer, str):
            raise ModelUnavailable(f"{self.model} returned no response field")
        return answer.strip()


def _post(url: str, payload: dict, timeout: float) -> dict:
    """One place for the call, so every failure to reach a model reads the same way."""
    try:
        response = httpx.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        raise ModelUnavailable(f"{url} answered {exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        # The ordinary case on a cold start: the container is up and the model is still
        # downloading. Worth saying so plainly rather than showing a connection error.
        raise ModelUnavailable(f"{url} is not answering yet ({type(exc).__name__})") from exc
    except ValueError as exc:
        raise ModelUnavailable(f"{url} answered with something that is not JSON") from exc
