# Troubleshooting

## The first start is slow

It is downloading model weights. The embedding model is about three hundred megabytes
and the chat model about one and a half gigabytes. They go into a named volume, so this
happens once rather than on every start.

## Answers are nonsense and mention the wrong page

Check `/healthz`. If it says the embedder is `hash`, the real model has not finished
downloading and retrieval is matching on shared words rather than meaning. Wait for the
pull to finish and ingest again.

## Qdrant is unreachable

The app starts before Qdrant is ready on purpose, and reports itself unready until the
collection answers. If it never becomes ready, check that the Qdrant container is
healthy and that `QDRANT_URL` points at it.

## Out of memory

The chat model needs roughly two gigabytes of RAM. On a machine with eight or less,
close other containers first, or set `CHAT_MODEL` to something smaller.
