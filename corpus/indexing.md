# Indexing documents

## The bundled corpus

The repository ships with these pages, indexed on the first start, so the stack has
something to answer about before you point it anywhere.

## Your own folder

Mount a folder of Markdown at `/app/corpus` and restart. Every `.md` file under it is
read, including the ones in subfolders. Files over two megabytes are skipped, because
one enormous file should not take the whole ingest down with it.

## A documentation site

Give the ingest command a sitemap URL and it reads the pages that sitemap lists, up to
fifty of them. The limit is deliberate: pointing it at a large site without one
downloads for an hour and fills the disk, and fifty pages is enough to show the thing
works.

The HTML is stripped with regular expressions rather than parsed. That is good enough
for retrieval and it keeps one more dependency out of the image.

## Re-indexing

Chunk ids hash the text of the chunk, so editing a page gives its chunks new ids and the
old ones are replaced rather than left behind. Running the ingest twice over unchanged
documents changes nothing.
