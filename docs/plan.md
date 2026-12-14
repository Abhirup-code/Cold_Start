# Plan

Five phases. Each one ends with something that runs and something that proves it runs.

## 1. The app

FastAPI over Qdrant and Ollama: ingest documents, search them, answer from them. A
provider boundary (`cold_start/providers.py`, `cold_start/store.py`) so every test runs
in-process with no Qdrant, no Ollama and no network. A test suite that needs a container
is a test suite nobody runs.

## 2. The image

Multi-stage build on `python:3.13-slim`, non-root user, no build toolchain in the final
layer. CI fails the build when the image grows past a stated budget, so the number in
the README cannot quietly stop being true.

## 3. The model cache

Ollama's weights in a named volume. A cold start pulls them once; every start after that
does not. Measured both ways rather than asserted.

## 4. Compose

App, Qdrant and Ollama with health checks that mean something, and dependency ordering
so `docker compose up` returning is the same thing as the stack being ready to answer.

## 5. The numbers

`scripts/measure.sh` records cold start, warm start and resident memory. Output committed
alongside the README claims. Then publish the image to GHCR, which is free for public
repositories.
