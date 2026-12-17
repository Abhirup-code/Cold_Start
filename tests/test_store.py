"""MemoryStore has to behave like Qdrant, or every test above it is testing a fiction."""

from __future__ import annotations

import pytest

from cold_start.chunk import Chunk
from cold_start.providers import HashEmbedder
from cold_start.store import Hit, MemoryStore, QdrantStore, StoreUnavailable, VectorStore, _point_id


def chunk(n: int, text: str) -> Chunk:
    return Chunk(id=f"{n:032x}", source="docs.md", title=f"T{n}", text=text)


@pytest.fixture
def store():
    s = MemoryStore()
    s.ensure(HashEmbedder().dim)
    return s


def fill(store, texts: list[str]) -> list[Chunk]:
    chunks = [chunk(n, t) for n, t in enumerate(texts)]
    store.upsert(chunks, HashEmbedder().embed(texts))
    return chunks


def test_it_satisfies_the_protocol():
    assert isinstance(MemoryStore(), VectorStore)
    assert isinstance(QdrantStore("http://qdrant:6333", "docs"), VectorStore)


def test_nothing_is_stored_to_begin_with(store):
    assert store.count() == 0
    assert store.search(HashEmbedder().embed(["anything"])[0], 5) == []


def test_what_went_in_can_be_counted(store):
    fill(store, ["docker compose up", "qdrant stores vectors", "ollama runs models"])
    assert store.count() == 3


def test_the_nearest_chunk_comes_back_first(store):
    fill(store, ["docker compose up starts the stack", "a recipe for lemon drizzle cake"])
    hits = store.search(HashEmbedder().embed(["docker compose up"])[0], 2)
    assert hits[0].chunk.text.startswith("docker compose up")


def test_hits_carry_their_score_and_it_falls_away(store):
    fill(store, ["docker compose up starts the stack", "a recipe for lemon drizzle cake"])
    hits = store.search(HashEmbedder().embed(["docker compose up"])[0], 2)
    assert isinstance(hits[0], Hit)
    assert hits[0].score > hits[1].score


def test_the_limit_is_respected(store):
    fill(store, [f"paragraph number {n} about docker" for n in range(10)])
    assert len(store.search(HashEmbedder().embed(["docker"])[0], 3)) == 3


def test_asking_for_more_than_exists_returns_what_exists(store):
    fill(store, ["only one thing in here"])
    assert len(store.search(HashEmbedder().embed(["thing"])[0], 50)) == 1


def test_storing_the_same_id_twice_replaces_rather_than_doubles(store):
    """Re-ingesting an edited page must not leave both versions to be retrieved."""
    store.upsert([chunk(1, "the original text")], HashEmbedder().embed(["the original text"]))
    store.upsert([chunk(1, "the corrected text")], HashEmbedder().embed(["the corrected text"]))
    assert store.count() == 1
    assert store.chunks[f"{1:032x}"].text == "the corrected text"


def test_ties_come_back_in_the_same_order_every_time(store):
    """Otherwise a test that passes today flaps tomorrow for no reason anyone can see."""
    fill(store, ["identical text here", "identical text here", "identical text here"])
    query = HashEmbedder().embed(["identical text here"])[0]
    assert [h.chunk.id for h in store.search(query, 3)] == [
        h.chunk.id for h in store.search(query, 3)
    ]


def test_more_chunks_than_vectors_is_an_error_not_a_silent_pairing(store):
    """Pairing by position means an off-by-one gives every chunk its neighbour's vector."""
    with pytest.raises(StoreUnavailable, match="2 chunks against 1 vectors"):
        store.upsert([chunk(1, "a"), chunk(2, "b")], [[0.0] * 256])


def test_storing_nothing_is_allowed_and_changes_nothing(store):
    assert store.upsert([], []) == 0
    assert store.count() == 0


def test_a_query_of_the_wrong_width_says_so(store):
    fill(store, ["something to search against"])
    with pytest.raises(StoreUnavailable, match="searched against"):
        store.search([0.1, 0.2, 0.3], 5)


def test_an_empty_query_vector_scores_zero_rather_than_dividing_by_zero():
    s = MemoryStore()
    s.ensure(3)
    s.upsert([chunk(1, "text")], [[0.0, 0.0, 0.0]])
    assert s.search([0.0, 0.0, 0.0], 1)[0].score == 0.0


class TestPointId:
    def test_it_is_a_uuid_qdrant_will_take(self):
        from uuid import UUID

        UUID(_point_id("0" * 32))

    def test_the_same_chunk_id_always_gives_the_same_point_id(self):
        """This is what makes a re-ingest replace the point instead of adding a copy."""
        assert _point_id("ab" * 16) == _point_id("ab" * 16)

    def test_different_chunk_ids_give_different_point_ids(self):
        assert _point_id("a" * 32) != _point_id("b" * 32)

    def test_every_character_of_the_chunk_id_survives(self):
        assert _point_id("0123456789abcdef" * 2).replace("-", "") == "0123456789abcdef" * 2


class TestQdrantStore:
    """The parts that do not need a container: construction, and how it fails."""

    def test_building_it_does_not_reach_for_qdrant(self):
        """The app has to start before its dependencies, or the health check is pointless."""
        QdrantStore("http://nowhere:6333", "docs")

    def test_an_unreachable_qdrant_raises_store_unavailable(self):
        store = QdrantStore("http://127.0.0.1:1", "docs")
        with pytest.raises(StoreUnavailable):
            store.ensure(8)

    def test_a_mismatched_upsert_is_caught_before_any_call(self):
        store = QdrantStore("http://127.0.0.1:1", "docs")
        with pytest.raises(StoreUnavailable, match="2 chunks against 1 vectors"):
            store.upsert([chunk(1, "a"), chunk(2, "b")], [[0.0]])

    def test_storing_nothing_does_not_call_qdrant_at_all(self):
        assert QdrantStore("http://127.0.0.1:1", "docs").upsert([], []) == 0


class TestKnown:
    def test_an_empty_question_asks_the_store_nothing(self):
        assert MemoryStore().known([]) == set()

    def test_it_reports_only_what_is_there(self, store):
        ids = [c.id for c in fill(store, ["one", "two", "three"])]
        assert store.known(ids) == set(ids)
        assert store.known([*ids, "absent"]) == set(ids)

    def test_an_empty_store_knows_nothing(self, store):
        assert store.known([f"{n:032x}" for n in range(3)]) == set()
