# Cold Start

A documentation question-answering stack that comes up in one command, on your own
machine, with nothing to sign up for and no API key.

```
docker compose up
```

That brings up three containers: this app, Qdrant for the vectors, and Ollama for the
embedding and chat models. Ask it something about the documents it has indexed and it
answers from them, with the sources it used.

## Why it exists

The retrieval is the ordinary part. What this repository is actually about is the
packaging: a multi-stage build on a slim base with an image size budget that CI
enforces, the model weights cached in a volume so a restart does not pull gigabytes
again, health checks that mean `up` finishes when the stack is genuinely ready, and a
measured cold start rather than a claimed one.

The numbers in this README come from `scripts/measure.sh` and are committed with the
output they came from, so you can check them rather than take them.

## Status

Being built. See the plan in `docs/plan.md`.
