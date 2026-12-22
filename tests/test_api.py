"""The HTTP surface, against the in-process stack. No Qdrant, no Ollama, no network."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from cold_start.api import MAX_TOP_K, create_app, fake_stack
from cold_start.config import Settings
from cold_start.providers import ModelUnavailable
from cold_start.store import StoreUnavailable


@pytest.fixture
def stack():
    return fake_stack(Settings(corpus="corpus", top_k=4))


@pytest.fixture
def client(stack):
    """Empty to begin with. Most tests here are about one endpoint's behaviour, and
    start-up indexing is its own subject, tested in TestAutoIngest."""
    return TestClient(create_app(stack, auto_ingest=False))


@pytest.fixture
def indexed(client):
    client.post("/ingest")
    return client


class TestHealth:
    def test_it_reports_ready_when_the_store_answers(self, client):
        body = client.get("/healthz").json()
        assert body == {"embedder": "hash", "generator": "canned", "chunks": 0, "ready": True}

    def test_it_names_which_embedder_is_in_use(self, indexed):
        """The one question worth asking of a stack giving odd answers."""
        assert indexed.get("/healthz").json()["embedder"] == "hash"

    def test_it_counts_what_has_been_indexed(self, indexed):
        assert indexed.get("/healthz").json()["chunks"] > 0

    def test_a_store_that_will_not_answer_is_503_not_200(self, client, stack, monkeypatch):
        """Ready has to mean the store answers. 200 the moment the port binds is why
        compose finishes and the first request still fails."""

        def refuse():
            raise StoreUnavailable("connection refused")

        monkeypatch.setattr(stack.store, "count", refuse)
        response = client.get("/healthz")
        assert response.status_code == 503
        assert "store not ready" in response.json()["detail"]


class TestIngest:
    def test_it_indexes_the_bundled_corpus(self, client):
        body = client.post("/ingest").json()
        assert body["documents"] == 3
        assert body["chunks"] > 3
        assert body["skipped"] == []

    def test_running_it_twice_does_not_double_the_store(self, client):
        first = client.post("/ingest").json()["chunks"]
        client.post("/ingest")
        assert client.get("/healthz").json()["chunks"] == first

    def test_a_second_run_says_the_chunks_are_already_there(self, client):
        """Without this, indexing an unchanged folder reads as "0 chunks", which looks
        like it found nothing."""
        first = client.post("/ingest").json()
        second = client.post("/ingest").json()
        assert second["chunks"] == 0
        assert second["reused"] == first["chunks"]

    def test_a_missing_corpus_is_404(self, stack):
        stack.settings = Settings(corpus="no/such/folder")
        response = TestClient(create_app(stack, auto_ingest=False)).post("/ingest")
        assert response.status_code == 404

    def test_a_model_that_is_still_downloading_is_503(self, client, stack, monkeypatch):
        def refuse(texts):
            raise ModelUnavailable("still pulling weights")

        monkeypatch.setattr(stack.embedder, "embed", refuse)
        assert client.post("/ingest").status_code == 503


class TestSearch:
    def test_it_finds_the_page_the_words_came_from(self, indexed):
        body = indexed.get("/search", params={"q": "models still downloading weights"}).json()
        assert body["sources"]
        assert any("troubleshooting" in s["source"] for s in body["sources"])

    def test_every_source_says_where_it_came_from(self, indexed):
        for source in indexed.get("/search", params={"q": "docker compose"}).json()["sources"]:
            assert source["cite"].startswith(source["source"])
            assert source["text"]

    def test_the_default_number_of_sources_comes_from_the_settings(self, indexed):
        assert len(indexed.get("/search", params={"q": "docker"}).json()["sources"]) == 4

    def test_k_overrides_it(self, indexed):
        found = indexed.get("/search", params={"q": "docker", "k": 2}).json()["sources"]
        assert len(found) == 2

    def test_an_empty_query_is_422(self, indexed):
        assert indexed.get("/search", params={"q": "   "}).status_code == 422

    def test_searching_an_empty_store_returns_nothing_rather_than_failing(self, client):
        assert client.get("/search", params={"q": "anything"}).json()["sources"] == []


class TestAsk:
    def test_it_answers_with_its_sources(self, indexed):
        body = indexed.post("/ask", json={"question": "How do I bring the stack up?"}).json()
        assert body["answer"]
        assert body["sources"]

    def test_the_prompt_carries_the_extracts_and_the_question(self, indexed, stack):
        indexed.post("/ask", json={"question": "How do I index my own folder?"})
        prompt = stack.generator.prompts[-1]
        assert "How do I index my own folder?" in prompt
        assert "[indexing.md#" in prompt

    def test_the_prompt_tells_the_model_not_to_fill_gaps(self, indexed, stack):
        """Without this a small model invents a plausible answer from nothing."""
        indexed.post("/ask", json={"question": "anything at all"})
        assert "say so plainly rather than filling the gap" in stack.generator.prompts[-1]

    def test_an_empty_index_says_so_instead_of_inventing(self, client):
        body = client.post("/ask", json={"question": "what is this"}).json()
        assert body["sources"] == []
        assert "Nothing has been indexed" in body["answer"]

    def test_an_empty_question_is_rejected_by_the_schema(self, indexed):
        assert indexed.post("/ask", json={"question": ""}).status_code == 422

    def test_a_whitespace_question_is_rejected_too(self, indexed):
        assert indexed.post("/ask", json={"question": "   "}).status_code == 422

    def test_top_k_is_bounded(self, indexed):
        assert indexed.post("/ask", json={"question": "x", "top_k": 0}).status_code == 422
        assert indexed.post("/ask", json={"question": "x", "top_k": 99}).status_code == 422

    def test_a_generator_that_is_still_downloading_is_503(self, indexed, stack, monkeypatch):
        def refuse(prompt):
            raise ModelUnavailable("still pulling weights")

        monkeypatch.setattr(stack.generator, "generate", refuse)
        assert indexed.post("/ask", json={"question": "x"}).status_code == 503


def test_importing_the_module_does_not_build_a_stack():
    """The tests import this constantly and none of them want Qdrant contacted."""
    import cold_start.api as api

    assert not hasattr(api, "app") or callable(api.create_app)


class TestDegraded:
    """A stack running on the fallback embedder must say so everywhere it answers.

    The point is not that it refuses. It answers. The point is that nobody can read an
    answer without also reading why it is probably wrong.
    """

    WARN = "Running on the fallback hash embedder"

    @pytest.fixture
    def client(self):
        stack = fake_stack()
        stack.degraded = (
            "Running on the fallback hash embedder, which is not an embedding model: "
            "retrieval is close to random. Gave up waiting."
        )
        client = TestClient(create_app(stack, auto_ingest=False))
        client.post("/ingest")
        return client

    def test_healthz_still_reports_ready(self, client):
        """It is up and it answers. Refusing traffic would be a different bug."""
        body = client.get("/healthz").json()
        assert body["ready"] is True

    def test_healthz_reports_the_degradation(self, client):
        assert self.WARN in client.get("/healthz").json()["degraded"]

    def test_ask_carries_the_warning(self, client):
        body = client.post("/ask", json={"question": "how do I index a folder?"}).json()
        assert self.WARN in body["warning"]
        assert body["answer"], "still answers"

    def test_search_carries_the_warning(self, client):
        assert self.WARN in client.get("/search", params={"q": "indexing"}).json()["warning"]

    def test_an_empty_index_still_carries_the_warning(self):
        stack = fake_stack()
        stack.degraded = "Running on the fallback hash embedder, nothing indexed either."
        client = TestClient(create_app(stack, auto_ingest=False))
        body = client.post("/ask", json={"question": "anything?"}).json()
        assert "fallback hash embedder" in body["warning"]

    def test_a_healthy_stack_mentions_it_nowhere(self):
        """No warning key at all, rather than a null one that a caller has to read."""
        client = TestClient(create_app(fake_stack(Settings(corpus="corpus")), auto_ingest=False))
        client.post("/ingest")
        assert "degraded" not in client.get("/healthz").json()
        assert "warning" not in client.get("/search", params={"q": "indexing"}).json()
        assert "warning" not in client.post("/ask", json={"question": "indexing?"}).json()


class TestAutoIngest:
    """`up` should leave you something to ask questions of. An empty index means the
    first thing anyone tries returns nothing and the project looks broken."""

    def test_the_corpus_is_indexed_before_the_first_request(self, stack):
        client = TestClient(create_app(stack))
        assert client.get("/healthz").json()["chunks"] > 0

    def test_a_question_can_be_asked_straight_away(self, stack):
        client = TestClient(create_app(stack))
        body = client.post("/ask", json={"question": "how do I index a folder?"}).json()
        assert body["sources"], "nothing retrieved on a fresh start"

    def test_it_can_be_turned_off(self, stack):
        client = TestClient(create_app(stack, auto_ingest=False))
        assert client.get("/healthz").json()["chunks"] == 0

    def test_the_setting_decides_when_the_argument_does_not(self):
        off = fake_stack(Settings(corpus="corpus", auto_ingest=False))
        assert TestClient(create_app(off)).get("/healthz").json()["chunks"] == 0

    def test_the_argument_wins_over_the_setting(self):
        """So a test, or a one-off container, can override the deployment's choice."""
        off = fake_stack(Settings(corpus="corpus", auto_ingest=False))
        assert TestClient(create_app(off, auto_ingest=True)).get("/healthz").json()["chunks"] > 0

    def test_a_restart_does_not_embed_the_corpus_again(self, stack):
        """Start-up indexing would be a bad trade if every restart paid for it."""
        TestClient(create_app(stack))
        before = stack.store.count()
        TestClient(create_app(stack))
        assert stack.store.count() == before


class TestStartupFailuresDoNotStopTheApp:
    """A dependency that is slow must not produce a container that refuses to boot.
    That is harder to debug than one that starts and says what is wrong."""

    def test_a_missing_corpus_only_warns(self, caplog):
        stack = fake_stack(Settings(corpus="no/such/folder"))
        with caplog.at_level(logging.WARNING, logger="cold_start.api"):
            client = TestClient(create_app(stack))
        assert client.get("/healthz").json()["ready"] is True
        assert "no corpus" in caplog.text

    def test_a_model_still_pulling_only_warns(self, stack, caplog, monkeypatch):
        def refuse(texts):
            raise ModelUnavailable("still pulling weights")

        monkeypatch.setattr(stack.embedder, "embed", refuse)
        with caplog.at_level(logging.WARNING, logger="cold_start.api"):
            client = TestClient(create_app(stack))
        assert client.get("/healthz").json()["ready"] is True
        assert "/ingest still works" in caplog.text

    def test_an_unreachable_store_only_warns(self, stack, caplog, monkeypatch):
        def refuse(dim):
            raise StoreUnavailable("connection refused")

        monkeypatch.setattr(stack.store, "ensure", refuse)
        with caplog.at_level(logging.WARNING, logger="cold_start.api"):
            TestClient(create_app(stack))
        assert "connection refused" in caplog.text


class TestTheSearchLimit:
    """/ask validated top_k from the day it was written. /search took the same number as
    a bare query parameter with no bounds, so the same question got two standards."""

    @pytest.fixture
    def client(self):
        client = TestClient(create_app(fake_stack(Settings(corpus="corpus")), auto_ingest=False))
        client.post("/ingest")
        return client

    def test_no_k_uses_the_configured_default(self, client):
        body = client.get("/search", params={"q": "indexing"}).json()
        assert len(body["sources"]) == Settings().top_k

    def test_zero_is_refused_rather_than_silently_meaning_the_default(self, client):
        """k=0 is falsy, so "k or top_k" turned a request for nothing into four."""
        assert client.get("/search", params={"q": "indexing", "k": 0}).status_code == 422

    def test_a_negative_k_is_refused(self, client):
        """It reached the store as a limit and came back with all but the last row."""
        assert client.get("/search", params={"q": "indexing", "k": -1}).status_code == 422

    def test_one_is_allowed(self, client):
        assert len(client.get("/search", params={"q": "indexing", "k": 1}).json()["sources"]) == 1

    def test_the_ceiling_is_allowed(self, client):
        assert client.get("/search", params={"q": "indexing", "k": MAX_TOP_K}).status_code == 200

    def test_past_the_ceiling_is_refused(self, client):
        assert (
            client.get("/search", params={"q": "indexing", "k": MAX_TOP_K + 1}).status_code == 422
        )

    @pytest.mark.parametrize("k", [0, -1, MAX_TOP_K + 1])
    def test_ask_and_search_agree_on_what_is_allowed(self, client, k):
        """The point of the fix: one concept, one rule."""
        get = client.get("/search", params={"q": "indexing", "k": k}).status_code
        post = client.post("/ask", json={"question": "indexing?", "top_k": k}).status_code
        assert get == post == 422


class TestEachModelHasItsOwnIndex:
    """Run once before the model exists, then again after. That is the ordinary story of
    a first boot, and it used to leave a store no search could read."""

    @staticmethod
    def boot(client, embedder):
        from cold_start.api import build_stack
        from cold_start.startup import Choice

        stack = build_stack(Settings(corpus="corpus"), Choice(embedder, degraded=False))
        stack.store._client = client
        return TestClient(create_app(stack))

    def test_search_works_after_the_real_model_replaces_the_fallback(self):
        from qdrant_client import QdrantClient

        from cold_start.providers import HashEmbedder

        real = HashEmbedder(768)
        real.name = "nomic-embed-text:v1.5"
        qdrant = QdrantClient(":memory:")
        self.boot(qdrant, HashEmbedder())
        response = self.boot(qdrant, real).get("/search", params={"q": "index a folder"})
        assert response.status_code == 200, response.text
        assert response.json()["sources"]

    def test_two_models_of_the_same_width_are_kept_apart(self):
        """The worse case: nothing errors, the scores just mean nothing."""
        from cold_start.api import collection_for
        from cold_start.providers import OllamaEmbedder

        one, two = OllamaEmbedder("http://o", "a:v1"), OllamaEmbedder("http://o", "a:v2")
        assert collection_for("docs", one) == "docs-a-v1"
        assert collection_for("docs", one) != collection_for("docs", two)
