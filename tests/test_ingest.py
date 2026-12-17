"""Getting documents in. Folder and sitemap, both without touching a real service."""

from __future__ import annotations

import httpx
import pytest

from cold_start.ingest import Report, ingest, read_folder, read_sitemap, strip_html
from cold_start.providers import HashEmbedder, ModelUnavailable
from cold_start.store import MemoryStore


@pytest.fixture
def store():
    return MemoryStore()


class TestReadFolder:
    def test_it_reads_the_bundled_corpus(self):
        found = dict(read_folder("corpus"))
        assert set(found) == {"getting-started.md", "indexing.md", "troubleshooting.md"}

    def test_the_order_is_stable(self):
        assert [s for s, _ in read_folder("corpus")] == [s for s, _ in read_folder("corpus")]

    def test_it_reaches_into_subfolders(self, tmp_path):
        (tmp_path / "deep").mkdir()
        (tmp_path / "deep" / "page.md").write_text("# Deep\n\nSome text.", encoding="utf-8")
        assert [s for s, _ in read_folder(tmp_path)] == ["deep/page.md"]

    def test_sources_are_relative_so_citations_do_not_leak_a_container_path(self, tmp_path):
        (tmp_path / "page.md").write_text("# T\n\nText.", encoding="utf-8")
        assert [s for s, _ in read_folder(tmp_path)] == ["page.md"]

    def test_it_ignores_everything_that_is_not_markdown(self, tmp_path):
        (tmp_path / "notes.txt").write_text("not markdown", encoding="utf-8")
        (tmp_path / "page.md").write_text("# T\n\nText.", encoding="utf-8")
        assert [s for s, _ in read_folder(tmp_path)] == ["page.md"]

    def test_an_enormous_file_is_skipped_rather_than_taking_the_run_down(self, tmp_path):
        (tmp_path / "huge.md").write_text("x" * 2_000_001, encoding="utf-8")
        (tmp_path / "fine.md").write_text("# T\n\nText.", encoding="utf-8")
        assert [s for s, _ in read_folder(tmp_path)] == ["fine.md"]

    def test_a_missing_folder_says_which_one(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="is not a folder"):
            list(read_folder(tmp_path / "nope"))

    def test_bad_bytes_do_not_stop_the_read(self, tmp_path):
        (tmp_path / "odd.md").write_bytes(b"# T\n\nCaf\xe9 text that is long enough here.")
        assert len(list(read_folder(tmp_path))) == 1


class TestStripHtml:
    def test_tags_go_and_text_stays(self):
        assert strip_html("<p>Hello <b>there</b></p>") == "Hello there"

    def test_script_and_style_contents_go_entirely(self):
        """To a regex their contents are text, and to a reader they are noise."""
        html = "<style>.a{color:red}</style><p>Real text</p><script>var x=1;</script>"
        assert strip_html(html) == "Real text"

    def test_it_is_case_insensitive_about_those_tags(self):
        assert "alert" not in strip_html("<SCRIPT>alert(1)</SCRIPT><p>Text</p>")

    def test_the_common_entities_are_turned_back(self):
        html = "<p>Tom &amp; Jerry &lt;3 &quot;quotes&quot;</p>"
        assert strip_html(html) == 'Tom & Jerry <3 "quotes"'

    def test_runs_of_blank_lines_collapse(self):
        assert "\n\n\n" not in strip_html("<p>a</p>\n\n\n\n\n<p>b</p>")


class TestReadSitemap:
    def served(self, monkeypatch, handler):
        transport = httpx.MockTransport(handler)
        original = httpx.Client

        def client(**kwargs):
            kwargs.pop("follow_redirects", None)
            return original(transport=transport, **kwargs)

        monkeypatch.setattr(httpx, "Client", client)

    def test_it_follows_the_locations_a_sitemap_lists(self, monkeypatch):
        def handler(request):
            if request.url.path == "/sitemap.xml":
                return httpx.Response(
                    200,
                    text="<urlset><url><loc>https://d.test/a</loc></url>"
                    "<url><loc>https://d.test/b</loc></url></urlset>",
                )
            return httpx.Response(200, text=f"<h1>Page {request.url.path}</h1>")

        self.served(monkeypatch, handler)
        found = list(read_sitemap("https://d.test/sitemap.xml"))
        assert [url for url, _ in found] == ["https://d.test/a", "https://d.test/b"]
        assert found[0][1] == "Page /a"

    def test_the_limit_is_obeyed(self, monkeypatch):
        locs = "".join(f"<url><loc>https://d.test/{n}</loc></url>" for n in range(100))

        def handler(request):
            if "sitemap" in request.url.path:
                return httpx.Response(200, text=f"<urlset>{locs}</urlset>")
            return httpx.Response(200, text="<p>text</p>")

        self.served(monkeypatch, handler)
        assert len(list(read_sitemap("https://d.test/sitemap.xml", limit=5))) == 5

    def test_one_dead_page_does_not_abandon_the_rest(self, monkeypatch):
        def handler(request):
            if "sitemap" in request.url.path:
                return httpx.Response(
                    200,
                    text="<urlset><url><loc>https://d.test/gone</loc></url>"
                    "<url><loc>https://d.test/ok</loc></url></urlset>",
                )
            if request.url.path == "/gone":
                return httpx.Response(404, text="missing")
            return httpx.Response(200, text="<p>fine</p>")

        self.served(monkeypatch, handler)
        found = [url for url, _ in read_sitemap("https://d.test/sitemap.xml")]
        assert found == ["https://d.test/ok"]


class TestIngest:
    def test_it_reports_what_it_did(self, store):
        report = ingest(read_folder("corpus"), HashEmbedder(), store)
        assert report.documents == 3
        assert report.chunks == store.count() > 3
        assert report.skipped == []

    def test_the_collection_is_made_before_anything_is_stored(self, store):
        ingest(read_folder("corpus"), HashEmbedder(dim=64), store)
        assert store.dim == 64

    def test_an_empty_document_is_reported_as_skipped_not_silently_dropped(self, store):
        report = ingest(iter([("blank.md", "   \n\n ")]), HashEmbedder(), store)
        assert report.skipped == ["blank.md"]
        assert report.chunks == 0

    def test_it_batches_rather_than_calling_once_per_chunk(self, store):
        """One call per chunk spends a cold start in round trips."""
        calls = []

        class Counting(HashEmbedder):
            def embed(self, texts):
                calls.append(len(texts))
                return super().embed(texts)

        ingest(read_folder("corpus"), Counting(), store, batch=4)
        assert max(calls) == 4
        assert len(calls) < store.count()

    def test_a_model_that_goes_away_mid_run_raises_rather_than_half_indexing(self, store):
        """Half an index answers confidently from whichever pages came first."""

        class Flaky(HashEmbedder):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def embed(self, texts):
                self.calls += 1
                if self.calls > 1:
                    raise ModelUnavailable("gone")
                return super().embed(texts)

        with pytest.raises(ModelUnavailable):
            ingest(read_folder("corpus"), Flaky(), store, batch=2)

    def test_running_it_twice_over_unchanged_documents_changes_nothing(self, store):
        ingest(read_folder("corpus"), HashEmbedder(), store)
        before = store.count()
        ingest(read_folder("corpus"), HashEmbedder(), store)
        assert store.count() == before


class TestReport:
    def test_it_reads_as_a_sentence(self):
        assert str(Report(documents=3, chunks=12, skipped=[])) == "12 chunks from 3 documents"

    def test_skipped_documents_are_mentioned(self):
        assert str(Report(3, 12, ["a.md"])) == "12 chunks from 3 documents, 1 skipped"


class CountingEmbedder:
    """A HashEmbedder that remembers how much work it was asked to do."""

    name = "counting"

    def __init__(self) -> None:
        from cold_start.providers import HashEmbedder

        self.inner = HashEmbedder()
        self.texts = 0
        self.calls = 0

    @property
    def dim(self) -> int:
        return self.inner.dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.texts += len(texts)
        return self.inner.embed(texts)


class TestItDoesNotEmbedTwice:
    """Embedding is the slow, expensive step. A restart on an unchanged corpus should
    cost nothing, and the ids are content hashes, so it safely can."""

    def test_a_second_run_embeds_nothing(self):
        store, embedder = MemoryStore(), CountingEmbedder()
        first = ingest(read_folder("corpus"), embedder, store)
        after_first = embedder.texts
        assert after_first > 0

        second = ingest(read_folder("corpus"), embedder, store)
        assert embedder.texts == after_first, "re-embedded an unchanged corpus"
        assert second.chunks == 0
        assert second.reused == first.chunks

    def test_the_store_still_holds_everything_after_a_second_run(self):
        store, embedder = MemoryStore(), CountingEmbedder()
        first = ingest(read_folder("corpus"), embedder, store)
        ingest(read_folder("corpus"), embedder, store)
        assert store.count() == first.chunks

    def test_a_changed_document_is_embedded_again(self):
        """Editing text changes its hash, so the new chunk is not known."""
        store, embedder = MemoryStore(), CountingEmbedder()
        ingest([("a.md", "# One\n\nOriginal body text here.")], embedder, store)
        before = embedder.texts
        ingest([("a.md", "# One\n\nRewritten body text here.")], embedder, store)
        assert embedder.texts > before

    def test_a_new_document_alongside_old_ones_embeds_only_itself(self):
        store, embedder = MemoryStore(), CountingEmbedder()
        docs = [("a.md", "# A\n\nBody of A."), ("b.md", "# B\n\nBody of B.")]
        ingest(docs, embedder, store)
        before = embedder.texts
        report = ingest([*docs, ("c.md", "# C\n\nBody of C.")], embedder, store)
        assert embedder.texts == before + 1, "should embed c.md and nothing else"
        assert report.reused == 2

    def test_reindex_embeds_everything_again(self):
        """What you want after changing the embedding model: the ids are unchanged and
        the vectors are now wrong."""
        store, embedder = MemoryStore(), CountingEmbedder()
        ingest(read_folder("corpus"), embedder, store)
        before = embedder.texts
        report = ingest(read_folder("corpus"), embedder, store, reindex=True)
        assert embedder.texts == before * 2
        assert report.reused == 0
        assert report.chunks > 0

    def test_the_report_says_what_was_reused(self):
        store, embedder = MemoryStore(), CountingEmbedder()
        ingest(read_folder("corpus"), embedder, store)
        assert "already indexed" in str(ingest(read_folder("corpus"), embedder, store))

    def test_a_first_run_says_nothing_about_reuse(self):
        store, embedder = MemoryStore(), CountingEmbedder()
        assert "already indexed" not in str(ingest(read_folder("corpus"), embedder, store))
