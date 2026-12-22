"""Getting documents into the store.

Two sources. A folder of Markdown, which is what ships with the repository and what
makes `docker compose up` useful with no network. And a sitemap, which is how you point
it at a real documentation site without this file knowing anything about that site.

Embedding happens in batches because one HTTP call per chunk spends most of a cold start
in round trips, and because a model asked for fifty vectors at once answers in roughly
the time it takes to answer for one.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import httpx

from cold_start.chunk import Chunk, split
from cold_start.providers import Embedder, ModelUnavailable
from cold_start.store import VectorStore

log = logging.getLogger("cold_start.ingest")

BATCH = 32
# Enough for a documentation page and small enough that one enormous file cannot take
# the ingest down with it.
MAX_BYTES = 2_000_000
TAG = re.compile(r"<[^>]+>")
SCRIPT = re.compile(r"<(script|style)\b.*?</\1>", re.DOTALL | re.IGNORECASE)
LOC = re.compile(r"<loc>\s*(.*?)\s*</loc>", re.DOTALL | re.IGNORECASE)
BLANK = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class Report:
    """What an ingest did, in the numbers worth printing."""

    documents: int
    chunks: int
    skipped: list[str]
    #: Chunks already in the store, so not embedded again. On an unchanged corpus this
    #: is every chunk and the restart costs nothing.
    reused: int = 0
    #: Chunks deleted because the text they came from has been edited or removed.
    removed: int = 0

    def __str__(self) -> str:
        line = f"{self.chunks} chunks from {self.documents} documents"
        if self.reused:
            line = f"{line}, {self.reused} already indexed"
        if self.removed:
            line = f"{line}, {self.removed} out of date and removed"
        return f"{line}, {len(self.skipped)} skipped" if self.skipped else line


def read_folder(folder: str | Path) -> Iterator[tuple[str, str]]:
    """(source, text) for every Markdown file under a folder, in a stable order."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder")
    for path in sorted(root.rglob("*.md")):
        source = str(path.relative_to(root))
        if path.stat().st_size > MAX_BYTES:
            # Handed on empty rather than dropped, so ingest lists it as skipped. A page
            # that vanishes without a word is one somebody spends an evening looking for.
            log.warning("%s is over %d bytes, not indexed", source, MAX_BYTES)
            yield source, ""
            continue
        yield source, path.read_text(encoding="utf-8", errors="replace")


def strip_html(html: str) -> str:
    """The readable text of a page, near enough for retrieval.

    Not a parser. Script and style go first because their contents are text to a regex
    and noise to a reader, then tags go, then runs of blank lines collapse. A real
    documentation site would deserve a real parser; this has to work without one more
    dependency in the image.
    """
    text = SCRIPT.sub(" ", html)
    text = TAG.sub(" ", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<")
    text = text.replace("&gt;", ">").replace("&quot;", '"').replace("&#39;", "'")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return BLANK.sub("\n\n", "\n".join(lines)).strip()


def read_sitemap(url: str, limit: int = 50, timeout: float = 30.0) -> Iterator[tuple[str, str]]:
    """(source, text) for the pages a sitemap lists, up to a limit.

    The limit is there on purpose. Pointing this at a large site without one downloads
    for an hour and fills the disk, and the first fifty pages are enough to show the
    thing works.
    """
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        index = client.get(url)
        index.raise_for_status()
        for page_url in LOC.findall(index.text)[:limit]:
            try:
                page = client.get(page_url)
                page.raise_for_status()
            except httpx.HTTPError:
                # One page being down is not a reason to abandon the other forty-nine.
                continue
            yield page_url, strip_html(page.text)


def ingest(
    documents: Iterator[tuple[str, str]],
    embedder: Embedder,
    store: VectorStore,
    batch: int = BATCH,
    reindex: bool = False,
    prune: bool = False,
) -> Report:
    """Chunk, embed and store. Returns what it did.

    By default chunks already in the store are not embedded again. Ids are content
    hashes, so this is safe: a chunk whose id is present has the same text it had, and
    editing a document changes its ids. Pass reindex to embed everything regardless,
    which is what you want after changing the embedding model, since the vectors are
    then wrong while the ids are unchanged.

    Pass prune when the documents are the whole corpus, and chunks that are no longer in
    it are deleted. Off by default, because a partial list of documents would take
    everything it does not mention with it.
    """
    store.ensure(embedder.dim)
    chunks: list[Chunk] = []
    seen = 0
    skipped: list[str] = []
    for source, text in documents:
        seen += 1
        found = split(text, source)
        if not found:
            skipped.append(source)
            continue
        chunks.extend(found)

    current = {c.id for c in chunks}

    reused = 0
    if not reindex and chunks:
        have = store.known([c.id for c in chunks])
        if have:
            reused = len(have)
            chunks = [c for c in chunks if c.id not in have]

    stored = 0
    for start in range(0, len(chunks), batch):
        window = chunks[start : start + batch]
        try:
            vectors = embedder.embed([c.text for c in window])
        except ModelUnavailable:
            # Half an index is worse than none: search would answer confidently from
            # whichever pages happened to come first. Let it fail and be run again.
            raise
        stored += store.upsert(window, vectors)
    # Last, so that a model failing part way through leaves the old text searchable.
    removed = store.prune(current) if prune else 0
    return Report(documents=seen, chunks=stored, skipped=skipped, reused=reused, removed=removed)
