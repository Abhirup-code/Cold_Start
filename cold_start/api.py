"""The HTTP surface.

Four endpoints. /healthz is the one compose waits on, so it has to mean something: it
reports ready only when the store will actually answer a query, not when the process has
started. A health check that returns 200 the moment uvicorn binds a port is why
`docker compose up` finishes and the first request still fails.

/search and /ask are deliberately separate. When an answer is wrong, the first question
is always whether retrieval found the right pages or the model wrote nonsense from the
right pages, and you can only tell those apart if you can see the chunks without the
model in the way.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from cold_start.chunk import Chunk
from cold_start.config import Settings
from cold_start.ingest import ingest, read_folder
from cold_start.providers import (
    Embedder,
    Generator,
    HashEmbedder,
    ModelUnavailable,
    OllamaGenerator,
)
from cold_start.startup import Choice, select_embedder
from cold_start.store import MemoryStore, QdrantStore, StoreUnavailable, VectorStore

log = logging.getLogger("cold_start.api")

PROMPT = """\
Answer the question using only the extracts below. If they do not contain the answer,
say so plainly rather than filling the gap. Cite the sources you used.

{context}

Question: {question}
Answer:"""


#: The most chunks one request may ask for. A larger answer is slower, costs more
#: context in the prompt, and past a point adds only noise to it.
MAX_TOP_K = 20


@dataclass
class Stack:
    """The three pieces the endpoints need, built once and handed to each request."""

    settings: Settings
    embedder: Embedder
    generator: Generator
    store: VectorStore
    #: Set when the embedder is the fallback. Carried here rather than recomputed,
    #: because the answer must not depend on which endpoint is asking.
    degraded: str | None = None

    def context(self, hits) -> str:
        return "\n\n".join(f"[{h.chunk.cite}]\n{h.chunk.text}" for h in hits)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=MAX_TOP_K)


class Source(BaseModel):
    cite: str
    source: str
    title: str
    text: str
    score: float

    @classmethod
    def of(cls, chunk: Chunk, score: float) -> Source:
        return cls(
            cite=chunk.cite,
            source=chunk.source,
            title=chunk.title,
            text=chunk.text,
            score=score,
        )


def collection_for(base: str, embedder: Embedder) -> str:
    """One collection per embedding model.

    Vectors from two models cannot be compared, even when they are the same length, and a
    chunk id says nothing about which model embedded it. Sharing one collection meant a
    first run on the fallback embedder left 256-wide vectors behind, the next run saw
    every id already stored and embedded nothing, and every search after that failed.
    """
    return f"{base}-{re.sub(r'[^a-z0-9]+', '-', embedder.name.lower()).strip('-')}"


def build_stack(settings: Settings, choice: Choice | None = None) -> Stack:
    """The real stack. Choosing the embedder is the one step that waits on the network:
    on a first boot the weights are still downloading, and this blocks until they land
    or until it gives up and says why."""
    choice = choice or select_embedder(
        settings.ollama_url,
        settings.embed_model,
        allow_fallback=settings.allow_hash_fallback,
        wait_s=settings.pull_wait_s,
    )
    return Stack(
        settings=settings,
        embedder=choice.embedder,
        generator=OllamaGenerator(settings.ollama_url, settings.chat_model),
        store=QdrantStore(
            settings.qdrant_url, collection_for(settings.collection, choice.embedder)
        ),
        degraded=choice.warning,
    )


def fake_stack(settings: Settings | None = None) -> Stack:
    """The same app with nothing outside the process. What the tests run against."""
    from cold_start.providers import CannedGenerator

    settings = settings or Settings(corpus="corpus")
    return Stack(
        settings=settings,
        embedder=HashEmbedder(),
        generator=CannedGenerator(),
        store=MemoryStore(),
    )


def current(request: Request) -> Stack:
    """The stack this app was built with.

    Module level, not a closure inside create_app. This file uses
    `from __future__ import annotations`, so every annotation is a string that FastAPI
    resolves against the module's globals: a dependency defined inside create_app is not
    in them, and FastAPI quietly falls back to treating the parameter as a query string
    field. Every endpoint then answers 422 asking for a "stack" query parameter.
    """
    return request.app.state.stack


def first_ingest(stack: Stack) -> None:
    """Index the bundled corpus once, at start-up, if it is not indexed already.

    Failures here are logged and swallowed on purpose. An unreachable store or a model
    that is still pulling must not stop the app from starting: /healthz reports the
    store, /ingest can be called by hand, and a container that refuses to boot because
    a dependency was slow is harder to debug than one that comes up and says what is
    wrong. A corpus folder that is not there is the same: say so, carry on.
    """
    try:
        report = ingest(read_folder(stack.settings.corpus), stack.embedder, stack.store, prune=True)
    except FileNotFoundError as exc:
        log.warning("no corpus to index: %s", exc)
    except (ModelUnavailable, StoreUnavailable) as exc:
        log.warning("could not index at start-up, /ingest still works: %s", exc)
    else:
        log.info("indexed %s", report)


def create_app(stack: Stack | None = None, auto_ingest: bool | None = None) -> FastAPI:
    stack = stack or build_stack(Settings.from_env())
    app = FastAPI(title="Cold Start", version="0.1.0")
    app.state.stack = stack

    wanted = stack.settings.auto_ingest if auto_ingest is None else auto_ingest
    if wanted:
        first_ingest(stack)

    @app.get("/healthz")
    def healthz(stack: Annotated[Stack, Depends(current)]) -> dict:
        """Ready means the store will answer, not that the process is running."""
        body = {
            "embedder": getattr(stack.embedder, "name", type(stack.embedder).__name__),
            "generator": getattr(stack.generator, "name", type(stack.generator).__name__),
        }
        try:
            body["chunks"] = stack.store.count()
        except StoreUnavailable as exc:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, f"store not ready: {exc}"
            ) from exc
        body["ready"] = True
        if stack.degraded:
            # Still 200: the app answers. "ready" and "correct" are different claims
            # and conflating them is how a degraded stack passes a smoke test.
            body["degraded"] = stack.degraded
        return body

    @app.post("/ingest")
    def ingest_corpus(stack: Annotated[Stack, Depends(current)]) -> dict:
        try:
            report = ingest(
                read_folder(stack.settings.corpus), stack.embedder, stack.store, prune=True
            )
        except FileNotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
        except (ModelUnavailable, StoreUnavailable) as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
        return dataclasses.asdict(report)

    @app.get("/search")
    def search(
        stack: Annotated[Stack, Depends(current)],
        q: str,
        # Same bounds as Ask.top_k. Untyped, k=0 fell through "k or top_k" and quietly
        # returned the default four, and k=-1 reached the store as a negative limit and
        # came back with everything but the last row. Both are nonsense answers to a
        # clear question, and the body of /ask has been validating this all along.
        k: Annotated[int | None, Query(ge=1, le=MAX_TOP_K)] = None,
    ) -> dict:
        """Retrieval on its own, so a wrong answer can be blamed on the right half."""
        hits = _retrieve(stack, q, k)
        found = {"query": q, "sources": [Source.of(h.chunk, h.score) for h in hits]}
        if stack.degraded:
            found["warning"] = stack.degraded
        return found

    @app.post("/ask")
    def ask(body: Ask, stack: Annotated[Stack, Depends(current)]) -> dict:
        hits = _retrieve(stack, body.question, body.top_k)
        if not hits:
            empty = {
                "question": body.question,
                "answer": "Nothing has been indexed yet, so there is nothing to answer from.",
                "sources": [],
            }
            if stack.degraded:
                empty["warning"] = stack.degraded
            return empty
        prompt = PROMPT.format(context=stack.context(hits), question=body.question)
        try:
            answer = stack.generator.generate(prompt)
        except ModelUnavailable as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
        out = {
            "question": body.question,
            "answer": answer,
            "sources": [Source.of(h.chunk, h.score) for h in hits],
        }
        if stack.degraded:
            out["warning"] = stack.degraded
        return out

    return app


def _retrieve(stack: Stack, query: str, k: int | None):
    text = query.strip()
    if not text:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "ask something")
    try:
        vector = stack.embedder.embed_query(text)
        return stack.store.search(vector, k or stack.settings.top_k)
    except (ModelUnavailable, StoreUnavailable) as exc:
        # Still starting is not a server fault, and answering 500 for it would have a
        # load balancer take the container out instead of waiting for it.
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc


# uvicorn cold_start.api:create_app --factory
# A factory rather than a module-level app, so importing this file does not build a
# stack: the tests import it constantly and none of them want Qdrant contacted.
