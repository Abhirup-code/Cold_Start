# Getting started

Cold Start brings up a documentation question-answering stack with one command. Nothing
to sign up for, no API key, and no account anywhere.

## What you need

Docker, and about four gigabytes of disk for the two models. No Python on the host: the
app runs in its own container and the models run in Ollama's.

## Bringing it up

Run `docker compose up`. The first start downloads the embedding model and the chat
model, which takes a few minutes on a normal connection. Every start after that reuses
the volume and takes seconds.

While the models are still arriving the app answers with the hash embedder, so you can
check the wiring works rather than watching a progress bar. It only finds text that is
nearly identical to what you asked, so treat anything it says as a sign of life and not
as an answer.

## Asking it something

Post a question to `/ask` and it answers from the documents it has indexed, with the
sources it used. `/search` returns the chunks without the model writing anything, which
is the honest way to see whether retrieval or generation is at fault when an answer is
wrong.
