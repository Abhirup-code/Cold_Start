"""Turning a document into the pieces that get embedded.

A chunk is what retrieval returns and what the model is asked to answer from, so the
useful size is "one idea with enough around it to stand alone". Splitting on headings
gets that for documentation, because the person who wrote the page already decided
where one idea ended. Splitting every N characters does not, and it is how you end up
quoting half a sentence to someone at the wrong moment.

Long sections still have to be cut, because an embedding model has a context limit and
a 4,000 word page embedded whole is a vector that means nothing in particular. Those
cuts land on paragraph boundaries where there is one and on whitespace otherwise, never
mid-word, and consecutive pieces overlap so a sentence spanning a cut is still whole in
one of them.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

# Markdown ATX headings only. Setext underlines are rare in documentation and treating a
# row of dashes as a heading would split tables down the middle.
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$", re.MULTILINE)
PARAGRAPH = re.compile(r"\n\s*\n")
# Fenced code blocks, ``` or ~~~, with whatever language tag follows the opening fence.
# Documentation is full of shell examples, and a commented line in one begins with # in
# exactly the way an ATX heading does.
# Up to three spaces of indent, and no backtick after a backtick fence, are Markdown's own
# rules: the second is what tells a fence from ```inline code``` at the start of a line.
FENCE = re.compile(r"^ {0,3}(?P<fence>`{3,}(?=[^`\n]*$)|~{3,})(?P<info>[^\n]*)$", re.MULTILINE)

# Big enough to hold a worked example, small enough that a sentence of it still matters
# to the vector. Characters rather than tokens: it is the unit the splitter can see, and
# a limit measured in the wrong unit with a safety margin beats a precise one that needs
# the tokenizer loaded to apply.
MAX_CHARS = 1200
OVERLAP = 150
# Below this a piece is not an idea, it is a stray heading or a one-line footer. Merging
# it into its neighbour beats storing a vector that matches everything weakly.
MIN_CHARS = 60


@dataclass(frozen=True)
class Chunk:
    """A piece of a document, with enough about where it came from to cite it."""

    id: str
    source: str
    title: str
    text: str

    @property
    def cite(self) -> str:
        return f"{self.source}#{self.title}" if self.title else self.source


def chunk_id(source: str, index: int, text: str) -> str:
    """Stable across runs for the same text, so re-ingesting replaces rather than doubles.

    The text is in the hash on purpose: edit a page and its chunks get new ids, which is
    what tells the store that the old ones are gone rather than leaving both versions in
    there to be retrieved against each other.
    """
    digest = hashlib.sha256(f"{source}\x00{index}\x00{text}".encode()).hexdigest()
    return digest[:32]


def _fenced(text: str) -> list[tuple[int, int]]:
    """The spans covered by fenced code blocks, so headings inside them can be ignored.

    An unterminated fence runs to the end of the document, which is what a Markdown
    renderer does with one and is the safer reading here: better to keep a tail of a page
    whole than to split it on something that is not a heading.

    A fence is closed by the same character, at least as many of them, and nothing else on
    the line. That is how a page about Markdown shows a ``` block inside a ```` one.
    """
    spans = []
    opener = None
    for mark in FENCE.finditer(text):
        if opener is None:
            opener = mark
        elif (
            mark.group("fence").startswith(opener.group("fence")) and not mark.group("info").strip()
        ):
            spans.append((opener.start(), mark.end()))
            opener = None
    if opener is not None:
        spans.append((opener.start(), len(text)))
    return spans


def _sections(text: str) -> list[tuple[str, str]]:
    """(title, body) per heading. Text before the first heading keeps an empty title."""
    # A line like "# pull the model" inside a ```bash block is a comment, not a heading.
    # Treating it as one split the block in half, lost the line itself, and invented a
    # section titled "pull the model". Shell examples in documentation are full of them.
    spans = _fenced(text)
    marks = [
        m
        for m in HEADING.finditer(text)
        if not any(start <= m.start() < end for start, end in spans)
    ]
    if not marks:
        body = text.strip()
        return [("", body)] if body else []
    found = []
    lead = text[: marks[0].start()].strip()
    if lead:
        found.append(("", lead))
    for n, mark in enumerate(marks):
        end = marks[n + 1].start() if n + 1 < len(marks) else len(text)
        body = text[mark.end() : end].strip()
        if body:
            found.append((mark.group(2), body))
    return found


def _cut(body: str, limit: int = MAX_CHARS, overlap: int = OVERLAP) -> list[str]:
    """Cut a long section at the latest paragraph break that fits, else at whitespace."""
    if len(body) <= limit:
        return [body]
    pieces = []
    start = 0
    while start < len(body):
        if len(body) - start <= limit:
            pieces.append(body[start:].strip())
            break
        window = body[start : start + limit]
        # The cut has to be past the overlap, or the next window starts before this one
        # did and the loop crawls forward a character at a time. A section whose only
        # paragraph break sits near its start used to do exactly that: the break was the
        # last one that fit, the cut landed at 17 characters, start advanced by 1, and a
        # 2,000 character section came out as 19 slivers of 17, 16, 15 characters instead
        # of two chunks. Every one of them was a vector near nothing in particular.
        floor = min(overlap + 1, limit)
        breaks = [m.start() for m in PARAGRAPH.finditer(window) if m.start() > floor]
        cut = breaks[-1] if breaks else window.rfind(" ", floor)
        # No break and no space past the floor: one very long run of characters, which
        # has to be cut mid-word or the function never returns.
        if cut <= floor:
            cut = limit
        pieces.append(body[start : start + cut].strip())
        end = start + cut
        start = _word_start(body, end - overlap, end)
    return [p for p in pieces if p]


def _word_start(body: str, at: int, end: int) -> int:
    """The first start of a word from `at` on, or `at` when there is none before `end`.

    The overlap is counted in characters, so stepping back by it lands inside a word more
    often than not, and the next chunk used to begin with the tail of one.
    """
    if body[at - 1].isspace():
        return at
    for here in range(at, end):
        if body[here].isspace():
            return here + 1
    return at


def split(text: str, source: str) -> list[Chunk]:
    """The chunks of one document, in the order they appear in it."""
    chunks: list[Chunk] = []
    for title, body in _sections(text):
        for piece in _cut(body):
            # Merging a short piece into the one before it only makes sense inside a
            # section. Across a heading it moved one section's text under the previous
            # section's title, and cite is built from that title, so the answer pointed
            # at the wrong heading: a short "Troubleshooting" section was quoted and
            # cited as "Installing". A short section stands on its own instead, which is
            # a weak vector but an honest citation.
            mergeable = chunks and chunks[-1].title == title and len(piece) < MIN_CHARS
            if mergeable:
                last = chunks[-1]
                merged = f"{last.text}\n\n{piece}"
                chunks[-1] = Chunk(
                    chunk_id(source, len(chunks) - 1, merged), source, last.title, merged
                )
                continue
            chunks.append(Chunk(chunk_id(source, len(chunks), piece), source, title, piece))
    return chunks
