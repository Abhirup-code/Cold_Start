"""The boundary that lets every other test run without a model or a network."""

from __future__ import annotations

import json

import httpx
import pytest

from cold_start.providers import (
    CannedGenerator,
    Embedder,
    Generator,
    HashEmbedder,
    ModelUnavailable,
    OllamaEmbedder,
    OllamaGenerator,
)


def route(handler):
    """An httpx transport standing in for the Ollama container."""
    return httpx.MockTransport(handler)


@pytest.fixture
def served(monkeypatch):
    def install(handler):
        transport = route(handler)

        def post(url, json, timeout):  # noqa: A002 - matches httpx.post's signature
            with httpx.Client(transport=transport) as client:
                return client.post(url, json=json, timeout=timeout)

        monkeypatch.setattr(httpx, "post", post)

    return install


class TestHashEmbedder:
    def test_it_satisfies_the_protocol(self):
        assert isinstance(HashEmbedder(), Embedder)

    def test_one_vector_per_input_in_order(self):
        vectors = HashEmbedder().embed(["alpha", "beta", "alpha"])
        assert len(vectors) == 3
        assert vectors[0] == vectors[2]
        assert vectors[0] != vectors[1]

    def test_every_vector_has_the_stated_dimension(self):
        embedder = HashEmbedder(dim=64)
        assert embedder.dim == 64
        assert all(len(v) == 64 for v in embedder.embed(["a", "b b b"]))

    def test_it_is_deterministic_across_instances(self):
        assert HashEmbedder().embed(["same text"]) == HashEmbedder().embed(["same text"])

    def test_shared_words_pull_two_texts_together(self):
        """Not meaning, but enough that a smoke test finds the page it should."""
        embedder = HashEmbedder()
        same, near, far = embedder.embed(
            ["docker compose up", "docker compose down", "unrelated kitchen recipe"]
        )
        assert _dot(same, near) > _dot(same, far)

    def test_empty_text_gives_a_zero_vector_rather_than_dividing_by_zero(self):
        assert HashEmbedder().embed([""]) == [[0.0] * HashEmbedder().dim]

    def test_no_inputs_gives_no_vectors(self):
        assert HashEmbedder().embed([]) == []


class TestCannedGenerator:
    def test_it_satisfies_the_protocol(self):
        assert isinstance(CannedGenerator(), Generator)

    def test_it_returns_what_it_was_given(self):
        assert CannedGenerator("the answer").generate("anything") == "the answer"

    def test_it_records_the_prompts_so_a_test_can_read_them(self):
        generator = CannedGenerator()
        generator.generate("first")
        generator.generate("second")
        assert generator.prompts == ["first", "second"]


class TestOllamaEmbedder:
    def test_it_sends_the_model_and_the_texts(self, served):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

        served(handler)
        vectors = OllamaEmbedder("http://ollama:11434", "nomic").embed(["a", "b"])
        assert seen == {"model": "nomic", "input": ["a", "b"]}
        assert vectors == [[0.1, 0.2], [0.3, 0.4]]

    def test_the_dimension_comes_from_the_model_and_is_asked_for_once(self, served):
        calls = []

        def handler(request):
            calls.append(request)
            return httpx.Response(200, json={"embeddings": [[0.0] * 768]})

        served(handler)
        embedder = OllamaEmbedder("http://ollama:11434", "nomic")
        assert embedder.dim == 768
        assert embedder.dim == 768
        assert len(calls) == 1, "the probe should not run on every call"

    def test_no_inputs_does_not_call_the_model_at_all(self, served):
        served(lambda request: pytest.fail("should not have been called"))
        assert OllamaEmbedder("http://ollama:11434", "nomic").embed([]) == []

    def test_a_short_answer_is_an_error_rather_than_a_silent_mismatch(self, served):
        """Fewer vectors than texts would pair chunks with other chunks' vectors."""
        served(lambda request: httpx.Response(200, json={"embeddings": [[0.1]]}))
        with pytest.raises(ModelUnavailable, match="1 vectors for 2 inputs"):
            OllamaEmbedder("http://ollama:11434", "nomic").embed(["a", "b"])

    def test_a_trailing_slash_in_the_url_does_not_double_up(self, served):
        seen = {}

        def handler(request):
            seen["url"] = str(request.url)
            return httpx.Response(200, json={"embeddings": [[0.1]]})

        served(handler)
        OllamaEmbedder("http://ollama:11434/", "nomic").embed(["a"])
        assert seen["url"] == "http://ollama:11434/api/embed"


class TestOllamaGenerator:
    def test_it_returns_the_response_field(self, served):
        served(lambda request: httpx.Response(200, json={"response": "  an answer  "}))
        assert OllamaGenerator("http://ollama:11434", "llama").generate("q") == "an answer"

    def test_it_does_not_ask_for_a_stream(self, served):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return httpx.Response(200, json={"response": "ok"})

        served(handler)
        OllamaGenerator("http://ollama:11434", "llama").generate("q")
        assert seen["stream"] is False

    def test_a_missing_response_field_is_an_error(self, served):
        served(lambda request: httpx.Response(200, json={"done": True}))
        with pytest.raises(ModelUnavailable, match="no response field"):
            OllamaGenerator("http://ollama:11434", "llama").generate("q")


class TestFailures:
    """A cold start spends its first minutes with the container up and the model
    still downloading, so these are the ordinary path, not the exceptional one."""

    def test_a_refused_connection_says_the_model_is_not_answering_yet(self, served):
        def handler(request):
            raise httpx.ConnectError("connection refused")

        served(handler)
        with pytest.raises(ModelUnavailable, match="not answering yet"):
            OllamaEmbedder("http://ollama:11434", "nomic").embed(["a"])

    def test_a_timeout_reads_the_same_way(self, served):
        def handler(request):
            raise httpx.ReadTimeout("too slow")

        served(handler)
        with pytest.raises(ModelUnavailable, match="not answering yet"):
            OllamaGenerator("http://ollama:11434", "llama").generate("q")

    def test_an_error_status_names_the_code(self, served):
        served(lambda request: httpx.Response(404, json={"error": "model not found"}))
        with pytest.raises(ModelUnavailable, match="answered 404"):
            OllamaGenerator("http://ollama:11434", "llama").generate("q")

    def test_a_body_that_is_not_json_says_so(self, served):
        served(lambda request: httpx.Response(200, text="<html>proxy error</html>"))
        with pytest.raises(ModelUnavailable, match="not JSON"):
            OllamaEmbedder("http://ollama:11434", "nomic").embed(["a"])


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class TestTaskPrefixes:
    """nomic-embed-text is trained on texts that begin by saying what they are for."""

    @pytest.fixture
    def sent(self, monkeypatch):
        inputs = []

        def post(url, payload, timeout):
            inputs.extend(payload["input"])
            return {"embeddings": [[1.0, 0.0] for _ in payload["input"]]}

        monkeypatch.setattr("cold_start.providers._post", post)
        return inputs

    def test_a_page_and_a_question_are_marked_differently(self, sent):
        embedder = OllamaEmbedder("http://o", "nomic-embed-text:v1.5")
        embedder.embed(["a page"])
        embedder.embed_query("a question")
        assert sent == ["search_document: a page", "search_query: a question"]

    def test_a_model_that_does_not_want_them_does_not_get_them(self, sent):
        embedder = OllamaEmbedder("http://o", "all-minilm:l6-v2")
        embedder.embed(["a page"])
        embedder.embed_query("a question")
        assert sent == ["a page", "a question"]

    def test_the_api_embeds_a_question_as_a_question(self):
        from cold_start.api import _retrieve, fake_stack

        asked = []
        stack = fake_stack()
        stack.embedder.embed_query = lambda text: asked.append(text) or [0.0] * 256
        _retrieve(stack, "how?", None)
        assert asked == ["how?"]
