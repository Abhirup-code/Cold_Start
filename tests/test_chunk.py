"""The chunker decides what retrieval can ever return, so it gets the closest attention."""

from __future__ import annotations

import pytest

from cold_start.chunk import MAX_CHARS, MIN_CHARS, OVERLAP, _cut, chunk_id, split

PAGE = """\
Intro text before any heading at all, long enough that it is worth keeping on its own.

# Installing

Run the installer and wait for it to finish. It takes about a minute on a laptop.

## Troubleshooting

If it stops at ninety per cent, the disk is full. Clear some space and run it again.
"""


def test_a_page_splits_on_its_headings():
    chunks = split(PAGE, "install.md")
    assert [c.title for c in chunks] == ["", "Installing", "Troubleshooting"]


def test_text_before_the_first_heading_is_kept():
    assert split(PAGE, "install.md")[0].text.startswith("Intro text")


def test_a_page_with_no_headings_is_one_chunk():
    chunks = split("Just a paragraph of text, with nothing structural about it.", "flat.md")
    assert len(chunks) == 1
    assert chunks[0].title == ""


def test_an_empty_page_produces_nothing():
    assert split("", "empty.md") == []
    assert split("   \n\n  ", "blank.md") == []


def test_a_heading_with_no_body_is_dropped():
    """A bare heading is a vector that means nothing and matches weakly everywhere."""
    assert split("# Heading\n\n# Another\n\nReal text goes here, enough of it.", "x.md") == split(
        "# Another\n\nReal text goes here, enough of it.", "x.md"
    )


def test_a_chunk_knows_where_it_came_from():
    chunk = split(PAGE, "install.md")[1]
    assert chunk.source == "install.md"
    assert chunk.cite == "install.md#Installing"


def test_a_chunk_with_no_heading_cites_just_the_file():
    assert split("Some text with no heading above it at all.", "flat.md")[0].cite == "flat.md"


def test_a_long_section_is_cut_up():
    body = "\n\n".join(f"Paragraph number {n} with some words in it." for n in range(200))
    chunks = split(f"# Big\n\n{body}", "big.md")
    assert len(chunks) > 1
    assert all(len(c.text) <= MAX_CHARS for c in chunks)


def test_cuts_land_between_paragraphs_when_they_can():
    body = "\n\n".join(f"Paragraph number {n} with some words in it." for n in range(200))
    for chunk in split(f"# Big\n\n{body}", "big.md"):
        assert chunk.text == chunk.text.strip()
        assert not chunk.text.endswith(("Paragrap", "numbe"))


def test_consecutive_pieces_overlap_so_a_sentence_across_a_cut_survives():
    body = " ".join(f"word{n}" for n in range(1200))
    chunks = split(f"# Run-on\n\n{body}", "run.md")
    assert len(chunks) > 1
    first_tail = set(chunks[0].text.split()[-10:])
    assert first_tail & set(chunks[1].text.split()), "nothing carried over the cut"


def test_one_enormous_word_still_terminates():
    """No break anywhere means the cut has to land mid-word, or the loop never ends."""
    chunks = split("# Wall\n\n" + "x" * (MAX_CHARS * 3), "wall.md")
    assert len(chunks) >= 3
    assert all(c.text for c in chunks)


def test_a_scrap_joins_the_piece_before_it_rather_than_standing_alone():
    """Inside one section. This used to use a scrap under its own "## Tiny" heading and
    assert it was absorbed, which is the bug fixed alongside this: cite comes from the
    title, so absorbing it filed the text under the heading above."""
    page = "# Real\n\n" + "A proper paragraph with real content in it. " * 3 + "\n\nok"
    chunks = split(page, "scrap.md")
    assert all(len(c.text) >= MIN_CHARS for c in chunks)
    assert "ok" in chunks[-1].text
    assert all(c.title == "Real" for c in chunks)


def test_a_scrap_under_its_own_heading_keeps_that_heading():
    page = "# Real\n\n" + "A proper paragraph with real content in it. " * 3 + "\n\n## Tiny\n\nok"
    chunks = split(page, "scrap.md")
    assert chunks[-1].title == "Tiny"
    assert chunks[-1].cite == "scrap.md#Tiny"
    assert "ok" not in chunks[0].text


def test_a_scrap_at_the_very_start_is_kept_because_there_is_nothing_to_join():
    chunks = split("# T\n\nshort", "scrap.md")
    assert len(chunks) == 1
    assert chunks[0].text == "short"


def test_ids_are_stable_across_runs():
    assert [c.id for c in split(PAGE, "install.md")] == [c.id for c in split(PAGE, "install.md")]


def test_editing_a_page_changes_the_ids_of_what_changed():
    """Re-ingesting has to replace the old chunks, not store both versions."""
    before = split(PAGE, "install.md")
    after = split(PAGE.replace("ninety per cent", "fifty per cent"), "install.md")
    assert before[-1].id != after[-1].id
    assert before[0].id == after[0].id


def test_the_same_text_in_two_files_gets_different_ids():
    assert chunk_id("a.md", 0, "same") != chunk_id("b.md", 0, "same")


def test_setext_underlines_are_not_treated_as_headings():
    """A row of dashes under a table row would otherwise split the table in half."""
    table = "| a | b |\n| --- | --- |\n| 1 | 2 |\n\nAnd a sentence after it to pad this out."
    assert len(split(table, "t.md")) == 1


@pytest.mark.parametrize("hashes", ["#", "##", "######"])
def test_headings_of_every_depth_are_found(hashes):
    page = f"{hashes} Title\n\nSome body text that is long enough to survive the merge rule."
    assert split(page, "d.md")[0].title == "Title"


def test_seven_hashes_is_not_a_heading():
    page = "####### Not a heading\n\nBody text long enough to stand on its own as a chunk."
    assert split(page, "d.md")[0].title == ""


def test_closing_hashes_are_stripped_from_the_title():
    page = "## Title ##\n\nBody text long enough to stand on its own as a chunk here."
    assert split(page, "d.md")[0].title == "Title"


def test_the_overlap_is_smaller_than_the_limit():
    """Otherwise a cut moves backwards and the splitter never reaches the end."""
    assert 0 < OVERLAP < MAX_CHARS


class TestCuttingMakesProgress:
    """A cut has to land past the overlap, or the next window starts before this one did.

    The break chosen is the last one that fits, so a section whose only paragraph break
    sits near its start used to cut at 17 characters and advance by one: a 2,000 character
    section came back as 19 slivers of 17, 16, 15 characters, each a vector near nothing.
    """

    def test_a_break_near_the_start_does_not_shred_the_section(self):
        body = "Short intro here.\n\n" + ("word " * 400)
        pieces = _cut(body)
        assert len(pieces) <= 3, [len(p) for p in pieces]
        assert all(len(p) > OVERLAP for p in pieces), [len(p) for p in pieces]

    @pytest.mark.parametrize("lead", [5, 17, 60, 149, 151, 400])
    def test_wherever_that_break_falls(self, lead):
        body = ("x" * lead) + "\n\n" + ("word " * 400)
        pieces = _cut(body)
        assert len(pieces) <= 3, f"lead {lead}: {[len(p) for p in pieces]}"

    def test_every_piece_is_within_the_limit(self):
        body = "Tiny.\n\n" + ("word " * 1000)
        assert all(len(p) <= MAX_CHARS for p in _cut(body))

    def test_the_whole_body_is_still_covered(self):
        """Progress must not come at the cost of dropping text."""
        body = "Lead.\n\n" + " ".join(f"w{n}" for n in range(900))
        joined = " ".join(_cut(body))
        for word in ("w0", "w450", "w899"):
            assert word in joined

    def test_consecutive_pieces_still_overlap(self):
        body = "Lead.\n\n" + " ".join(f"w{n}" for n in range(900))
        pieces = _cut(body)
        assert len(pieces) >= 2
        assert sum(len(p) for p in pieces) > len(body), "no overlap left at all"

    def test_a_run_with_no_break_at_all_still_terminates(self):
        assert [len(p) for p in _cut("x" * 3000)] == [1200, 1200, 900]

    def test_ordinary_prose_is_unchanged_in_shape(self):
        body = ("para body here. " * 40 + "\n\n") * 4
        pieces = _cut(body)
        assert 3 <= len(pieces) <= 5
        assert all(200 < len(p) <= MAX_CHARS for p in pieces)


class TestMergingStaysInsideItsSection:
    """cite is built from the chunk's title, so a merge across a heading does not just
    group text oddly, it attributes it to the wrong part of the document. An answer then
    quotes one section and points the reader at another."""

    DOC = "# Installing\n\n" + ("install step. " * 20) + "\n\n# Troubleshooting\n\nRestart it.\n"

    def test_a_short_section_is_not_swallowed_by_the_previous_one(self):
        titles = [c.title for c in split(self.DOC, "doc.md")]
        assert titles == ["Installing", "Troubleshooting"]

    def test_its_text_is_not_filed_under_the_wrong_heading(self):
        first = split(self.DOC, "doc.md")[0]
        assert "Restart it." not in first.text

    def test_it_is_cited_as_itself(self):
        short = split(self.DOC, "doc.md")[-1]
        assert short.cite == "doc.md#Troubleshooting"
        assert short.text == "Restart it."

    def test_a_short_piece_inside_one_section_still_merges(self):
        """The behaviour that was wanted: a stray line joins the piece before it."""
        body = "# Only\n\n" + ("word " * 400) + "\n\nok.\n"
        chunks = split(body, "doc.md")
        assert all(c.title == "Only" for c in chunks)
        assert chunks[-1].text.endswith("ok.")
        assert len(chunks[-1].text) > MIN_CHARS

    def test_several_short_sections_each_keep_their_own_title(self):
        doc = "".join(f"# S{n}\n\nShort {n}.\n\n" for n in range(4))
        assert [c.title for c in split(doc, "d.md")] == ["S0", "S1", "S2", "S3"]

    def test_the_lead_before_any_heading_is_not_merged_into_a_section(self):
        doc = "Lead line.\n\n# First\n\nShort.\n"
        chunks = split(doc, "d.md")
        assert [c.title for c in chunks] == ["", "First"]
        assert chunks[0].cite == "d.md"


class TestHeadingsInsideCodeFences:
    """A commented line in a shell example starts with # in exactly the way an ATX
    heading does. Treating it as one split the block in half, dropped the line itself,
    and invented a section named after the comment. Documentation is mostly shell
    examples, so this fired on the kind of page this project exists to index."""

    DOC = (
        "# Install\n\nRun this:\n\n```bash\n# pull the model\n"
        "ollama pull nomic-embed-text\n```\n\nThen start it.\n"
    )

    def test_the_comment_is_not_a_heading(self):
        assert [c.title for c in split(self.DOC, "i.md")] == ["Install"]

    def test_the_comment_line_survives(self):
        assert "# pull the model" in split(self.DOC, "i.md")[0].text

    def test_the_block_is_not_cut_in_half(self):
        text = split(self.DOC, "i.md")[0].text
        assert text.count("```") == 2

    def test_tilde_fences_count_too(self):
        doc = "# T\n\n~~~sh\n# a comment\necho hi\n~~~\n\nAfter.\n"
        assert [c.title for c in split(doc, "t.md")] == ["T"]

    def test_a_heading_after_a_closed_fence_still_works(self):
        doc = "# One\n\n```\n# not a heading\n```\n\n# Two\n\nBody of two here.\n"
        assert [c.title for c in split(doc, "t.md")] == ["One", "Two"]

    def test_an_unterminated_fence_swallows_the_rest(self):
        """What a Markdown renderer does, and the safer reading: keep the tail whole
        rather than split it on something that is probably not a heading."""
        doc = "# One\n\nText here.\n\n```\n# still inside the block\n"
        assert [c.title for c in split(doc, "t.md")] == ["One"]

    def test_ordinary_headings_are_untouched(self):
        doc = "# A\n\nBody a.\n\n## B\n\nBody b.\n\n### C\n\nBody c.\n"
        assert [c.title for c in split(doc, "t.md")] == ["A", "B", "C"]

    def test_the_bundled_corpus_still_splits_sensibly(self):
        """The three pages that ship in the image contain shell examples."""
        from cold_start.ingest import read_folder

        for name, text in read_folder("corpus"):
            chunks = split(text, name)
            assert chunks, name
            for chunk in chunks:
                assert "```" not in chunk.title, f"{name}: fence became a title"
                assert not chunk.title.startswith(("ollama ", "docker ", "curl ")), chunk.title


class TestFencesInsideFences:
    """Any fence of the same character used to close the block, whatever its length, so
    the first line of a nested example ended the outer one."""

    def titles(self, text):
        return [c.title for c in split(text, "a.md")]

    def test_a_shorter_fence_does_not_close_a_longer_one(self):
        text = "# Real\n\n````md\n```bash\n# a comment\n```\n# another\n````\n\nAfter."
        assert self.titles(text) == ["Real"]

    def test_a_fence_with_a_language_opens_and_never_closes(self):
        text = "# Real\n\n```\n```bash\n# a comment\n```\n\nAfter."
        assert self.titles(text) == ["Real"]

    def test_a_longer_fence_does_close_a_shorter_one(self):
        text = "# One\n\n```\ncode\n`````\n\n# Two\n\nBody of two."
        assert self.titles(text) == ["One", "Two"]

    def test_an_indented_fence_counts(self):
        text = "# Real\n\n  ```bash\n# a comment\n  ```\n\nAfter."
        assert self.titles(text) == ["Real"]

    def test_inline_code_with_three_backticks_is_not_a_fence(self):
        text = "# One\n\n```inline``` starts this line.\n\n# Two\n\nBody of two."
        assert self.titles(text) == ["One", "Two"]


class TestAChunkStartsOnAWord:
    """The module says cuts are never mid-word. The ends were not. The starts were."""

    def test_every_piece_is_made_of_whole_words(self):
        words = [f"word{n:04d}" for n in range(600)]
        pieces = _cut(" ".join(words))
        assert len(pieces) > 2
        assert {w for p in pieces for w in p.split()} == set(words)

    def test_the_pieces_still_overlap(self):
        words = [f"word{n:04d}" for n in range(600)]
        pieces = _cut(" ".join(words))
        for one, two in zip(pieces, pieces[1:], strict=False):
            assert set(one.split()) & set(two.split())

    def test_text_with_no_spaces_still_finishes(self):
        """A mid-word start is the only kind there is here."""
        body = "".join(chr(97 + n % 26) for n in range(5000))
        pieces = _cut(body)
        assert pieces[0] == body[: len(pieces[0])]
        assert pieces[-1].endswith(body[-20:])
