"""Where the vectors live.

Qdrant in the compose stack, a dictionary in the tests. The interface is three calls
because that is all retrieval needs, and a narrow interface is one you can hold both
implementations to with the same tests.

MemoryStore is not a toy: the test for "search returns the nearest chunk first" should
pass against both, and when it passes against one and not the other that difference is
the bug. Its cosine is the same arithmetic Qdrant does, written out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from cold_start.chunk import Chunk


@dataclass(frozen=True)
class Hit:
    """A chunk retrieval found, and how near it was."""

    chunk: Chunk
    score: float


@runtime_checkable
class VectorStore(Protocol):
    def ensure(self, dim: int) -> None:
        """Make the collection if it is not there. Safe to call on every start."""

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        """Store chunks by id, replacing any already there. Returns how many.

        Rejects a vector whose length is not the dimension ensure() declared. Qdrant
        refuses the write itself; the in-memory store has to be told to, or the two
        behave differently in exactly the situation the fake exists to rehearse.
        """

    def search(self, vector: list[float], limit: int) -> list[Hit]:
        """The nearest chunks, nearest first."""

    def count(self) -> int:
        """How many chunks are stored."""

    def known(self, chunk_ids: list[str]) -> set[str]:
        """Which of these ids are already stored.

        Chunk ids are content hashes, so an unchanged document produces the ids it
        produced last time and an upsert would just overwrite identical rows. The point
        of asking is not correctness, it is the embedding call: that is the slow,
        expensive step, and re-embedding a corpus that has not changed is the single
        biggest waste in a restart.
        """

    def prune(self, keep: set[str]) -> int:
        """Delete every chunk whose id is not in keep. Returns how many went."""


class StoreUnavailable(RuntimeError):
    """Raised when the vector database is not there or will not answer."""


class MemoryStore:
    """Vectors in a dictionary. Everything the tests need, none of the containers."""

    def __init__(self) -> None:
        self.vectors: dict[str, list[float]] = {}
        self.chunks: dict[str, Chunk] = {}
        self.dim: int | None = None

    def ensure(self, dim: int) -> None:
        self.dim = dim

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        if len(chunks) != len(vectors):
            raise StoreUnavailable(f"{len(chunks)} chunks against {len(vectors)} vectors")
        for chunk, vector in zip(chunks, vectors, strict=True):
            # Checked here rather than at search time. A vector of the wrong length used
            # to be stored happily, and the first sign of it was every later search
            # failing with "vector of 256 searched against vectors of 2": an error about
            # the query, pointing at the search, a long way from the write that caused
            # it. The store stays poisoned until something re-ingests.
            if self.dim is not None and len(vector) != self.dim:
                raise StoreUnavailable(
                    f"{chunk.cite}: vector of {len(vector)} for a store of {self.dim}. "
                    f"This usually means the embedding model changed without a reindex."
                )
            self.chunks[chunk.id] = chunk
            self.vectors[chunk.id] = vector
        return len(chunks)

    def search(self, vector: list[float], limit: int) -> list[Hit]:
        scored = [(_cosine(vector, v), key) for key, v in self.vectors.items()]
        # Sorted by score, then by id, so two chunks at the same distance come back in
        # the same order every run and a flapping test means something changed.
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [Hit(self.chunks[key], score) for score, key in scored[:limit]]

    def count(self) -> int:
        return len(self.chunks)

    def known(self, chunk_ids: list[str]) -> set[str]:
        return {cid for cid in chunk_ids if cid in self.chunks}

    def prune(self, keep: set[str]) -> int:
        gone = self.chunks.keys() - keep
        for cid in gone:
            del self.chunks[cid]
            del self.vectors[cid]
        return len(gone)


class QdrantStore:
    """The collection in the Qdrant container."""

    def __init__(self, url: str, collection: str) -> None:
        self.url = url
        self.collection = collection
        self._client = None

    @property
    def client(self):
        # Built on first use rather than in __init__, so constructing the app does not
        # need Qdrant to be up. The API can then start, report itself unready through
        # /healthz, and begin answering when the container arrives, which is the whole
        # point of a health check.
        if self._client is None:
            from qdrant_client import QdrantClient

            # check_compatibility=False for two reasons. It calls out to Qdrant on a
            # background thread the moment the client is built, which defeats building
            # it lazily, and when Qdrant is not up that thread raises where nothing can
            # catch it. The compose file pins the Qdrant image, so the version pair is
            # already decided here rather than discovered at runtime.
            self._client = QdrantClient(url=self.url, check_compatibility=False)
        return self._client

    def ensure(self, dim: int) -> None:
        from qdrant_client.models import Distance, VectorParams

        try:
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )
        except Exception as exc:  # qdrant-client raises several unrelated types
            raise StoreUnavailable(f"{self.url}: {exc}") from exc

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        from qdrant_client.models import PointStruct

        if len(chunks) != len(vectors):
            raise StoreUnavailable(f"{len(chunks)} chunks against {len(vectors)} vectors")
        if not chunks:
            return 0
        points = [
            PointStruct(
                id=_point_id(chunk.id),
                vector=vector,
                payload={
                    "chunk_id": chunk.id,
                    "source": chunk.source,
                    "title": chunk.title,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        try:
            self.client.upsert(collection_name=self.collection, points=points, wait=True)
        except Exception as exc:
            raise StoreUnavailable(f"{self.url}: {exc}") from exc
        return len(points)

    def known(self, chunk_ids: list[str]) -> set[str]:
        if not chunk_ids:
            return set()
        try:
            # Ask by point id rather than scrolling the collection: one small request
            # whether the store holds ten chunks or a million.
            found = self.client.retrieve(
                collection_name=self.collection,
                ids=[_point_id(cid) for cid in chunk_ids],
                with_payload=["chunk_id"],
                with_vectors=False,
            )
        except Exception as exc:
            # A collection that is not there yet is the normal first-run case: nothing
            # is known. Anything else means the store cannot be reached.
            text = str(exc).lower()
            if "not found" in text or "doesn't exist" in text or "does not exist" in text:
                return set()
            raise StoreUnavailable(f"{self.url}: {exc}") from exc
        return {
            point.payload["chunk_id"]
            for point in found
            if point.payload and "chunk_id" in point.payload
        }

    def prune(self, keep: set[str]) -> int:
        from qdrant_client.models import Filter, FilterSelector, HasIdCondition

        stale = Filter(must_not=[HasIdCondition(has_id=[_point_id(cid) for cid in sorted(keep)])])
        try:
            gone = self.client.count(self.collection, count_filter=stale, exact=True).count
            if gone:
                self.client.delete(self.collection, FilterSelector(filter=stale), wait=True)
        except Exception as exc:
            raise StoreUnavailable(f"{self.url}: {exc}") from exc
        return gone

    def search(self, vector: list[float], limit: int) -> list[Hit]:
        try:
            found = self.client.query_points(
                collection_name=self.collection, query=vector, limit=limit, with_payload=True
            ).points
        except Exception as exc:
            raise StoreUnavailable(f"{self.url}: {exc}") from exc
        return [
            Hit(
                Chunk(
                    id=point.payload["chunk_id"],
                    source=point.payload["source"],
                    title=point.payload["title"],
                    text=point.payload["text"],
                ),
                point.score,
            )
            for point in found
        ]

    def count(self) -> int:
        try:
            return self.client.count(collection_name=self.collection, exact=True).count
        except Exception as exc:
            raise StoreUnavailable(f"{self.url}: {exc}") from exc


def _point_id(chunk_id: str) -> str:
    """Qdrant takes a UUID or an unsigned integer, and a chunk id is 32 hex characters.

    Laying the hyphens of a UUID into those characters is a rename, not a hash: the same
    chunk id always gives the same point id, which is what makes a re-ingest replace the
    point rather than add a second copy of the paragraph.
    """
    return f"{chunk_id[:8]}-{chunk_id[8:12]}-{chunk_id[12:16]}-{chunk_id[16:20]}-{chunk_id[20:32]}"


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise StoreUnavailable(f"vector of {len(a)} searched against vectors of {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    size = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
    return dot / size if size else 0.0
