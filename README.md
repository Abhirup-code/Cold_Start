# Cold Start

A documentation question-answering stack that comes up in one command, on your own
machine, with nothing to sign up for and no API key.

```
docker compose up
```

Or without building it, once CI has published one:

```
docker pull ghcr.io/abhirup-code/cold_start:latest
```

Three containers: this app, Qdrant for the vectors, Ollama for the embedding and chat
models. A fourth downloads the two models on the first run and exits. Three Markdown pages ship in the image and are indexed on start-up, so there is
something to ask as soon as `up` returns.

```
curl -X POST localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question": "How do I index a folder?"}'
```

## What this is actually about

The retrieval is the ordinary part. The subject is the packaging, and specifically the
gap between a project that starts and a project that works:

- `up` finishes when the stack can answer, not when three processes have started. Qdrant
  and Ollama have health checks that ask them to do their job, and the app waits for
  both, and for the models to be downloaded.
- A restart does not re-embed the corpus. Chunk ids are content hashes, so the store is
  asked what it already holds and only new or edited chunks are embedded.
- Model weights live in a named volume, so a second start does not pull gigabytes again.
- The image is built in two stages on a pinned slim base, runs as a non-root user, and
  CI fails when it grows past a stated budget.
- When the embedding model is missing anyway, the app searches on a fallback and says so
  on every response, in `/healthz` and in the log. It does not quietly give you bad
  answers that look like good ones.

## Numbers

**None of these have been measured yet.** This section exists so that the first person
to run it has somewhere to put the result, and so that nothing here can be mistaken for
a measurement that happened. Run:

```
./scripts/measure.sh cold    # removes the volumes first
./scripts/measure.sh warm    # keeps them
```

| | value |
|---|---|
| cold start, first ever run | not measured |
| warm start, volumes kept | not measured |
| resident memory, all three services | not measured |
| image size | not measured; budget 300 MB |

The script defines cold start as the time from before `docker compose up` to `/ask`
returning an answer with at least one source. Pulling images, pulling weights and
building the index all count, because that is what you wait through. It writes each run
to `measurements.txt` with the date and the machine, and it exits non-zero if the answer
came from the fallback embedder, because that would be the time to a bad answer.

The image size budget in `scripts/image-size.sh` is a reasoned ceiling rather than an
observed one, and it says so in the file. The first real build should replace it.

## Configuration

Environment variables, all optional. Set them in the shell or in a `.env` file next to
`compose.yaml`. The two URLs and `CORPUS` are fixed by compose, and only matter when
running the app outside it.

| variable | default | |
|---|---|---|
| `QDRANT_URL` | `http://qdrant:6333` | |
| `OLLAMA_URL` | `http://ollama:11434` | |
| `COLLECTION` | `docs` | the embedding model's name is added to this, so each model has its own index |
| `EMBED_MODEL` | `nomic-embed-text:v1.5` | |
| `CHAT_MODEL` | `llama3.2:1b` | |
| `CORPUS` | `/app/corpus` | folder of Markdown to index |
| `TOP_K` | `4` | chunks retrieved per question |
| `AUTO_INGEST` | `true` | index the corpus on start-up |
| `PULL_WAIT_S` | `180` | how long to wait for the model to download |
| `ALLOW_HASH_FALLBACK` | `true` | `false` exits rather than answering degraded |

## Endpoints

| | |
|---|---|
| `GET /healthz` | ready, chunk count, which embedder, and `degraded` if applicable |
| `POST /ingest` | index the corpus folder; reports new, reused, removed and skipped |
| `GET /search?q=&k=` | retrieval only, no model in the way; k is 1 to 20 |
| `POST /ask` | retrieval plus an answer, with sources |

`/search` and `/ask` are separate on purpose. When an answer is wrong the first question
is whether retrieval found the right pages or the model wrote nonsense from the right
ones, and you can only tell those apart by looking at the chunks without the model in
the way.

## Development

```
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && pytest -q
```

The tests run entirely in-process: no Qdrant, no Ollama, no network. The containers are
exercised by the `compose` job in CI, which runs the app against a real Qdrant but
without Ollama, for the reasons in `compose.ci.yaml`. That job proves the image runs and
the wiring holds. It does not check answer quality, and nothing claims it does.

## Caveats

- The Ollama image tag in `compose.yaml` is marked unverified: it was taken from release
  notes rather than from the registry, so `manifest unknown` on a first `up` is that
  line. The file says how to check it.
- The hash fallback is not an embedding model. It exists to prove the wiring on a
  machine that has not downloaded anything yet.
- `read_sitemap` caps at 50 pages. Pointing it at a large site without a cap downloads
  for an hour.
