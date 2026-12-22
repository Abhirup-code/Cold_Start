#!/usr/bin/env bash
# Measures how long this stack takes to become useful, from nothing to a real answer.
#
# "Cold start" is the whole point of the project and it is also the easiest number to
# quote dishonestly, so this script defines it rather than leaving it to prose. The
# clock starts before `compose up` and stops when /ask returns an answer with at least
# one source. Everything in between counts: pulling images, pulling model weights,
# building the index. That is the number a person experiences.
#
# A warm run is the same measurement with the volumes kept, which is the number that
# matters afterwards. Both get printed because quoting only one of them is the
# dishonesty this is meant to avoid.
#
#   ./scripts/measure.sh cold   # docker compose down -v first. Minutes.
#   ./scripts/measure.sh warm   # keep the volumes. Seconds.
#
# Writes the numbers to measurements.txt so the README can cite a run rather than a
# recollection.

set -euo pipefail

MODE="${1:-warm}"
URL="${URL:-http://localhost:8000}"
QUESTION="${QUESTION:-How do I index a folder?}"
TIMEOUT_S="${TIMEOUT_S:-900}"
OUT="${OUT:-measurements.txt}"
# How long one question may take. This was 10 seconds, and a small model on a laptop CPU
# can need longer than that for a first answer, when its weights are still loading from
# disk. Giving up early does not cancel the work either: the next attempt queues behind
# the one that was abandoned. Matches the app's own limit on a generation.
ASK_TIMEOUT_S="${ASK_TIMEOUT_S:-120}"

case "$MODE" in
cold | warm) ;;
*)
  echo "usage: $0 [cold|warm]" >&2
  exit 2
  ;;
esac

for tool in docker curl python3; do
  command -v "$tool" >/dev/null || {
    echo "need $tool on PATH" >&2
    exit 2
  }
done

# A stale stack would make a cold run meaningless and a warm run wrong, so both start
# from a known state. Only cold removes the volumes, which is the difference.
if [ "$MODE" = cold ]; then
  docker compose down -v --remove-orphans >/dev/null 2>&1 || true
else
  docker compose down --remove-orphans >/dev/null 2>&1 || true
fi

# Seconds with decimals, from a clock that cannot go backwards. `date +%s` would be
# whole seconds and would lie if NTP stepped the clock mid-run.
now() { python3 -c 'import time; print(f"{time.monotonic():.3f}")'; }

started=$(now)
docker compose up -d --wait >/dev/null
up_at=$(now)

# The stack can report healthy before the index exists, so healthy is not the finish
# line. An answer with a source is.
answered=""
while :; do
  elapsed=$(python3 -c "print(f'{$(now) - $started:.1f}')")
  over=$(python3 -c "print(int($elapsed > $TIMEOUT_S))")
  if [ "$over" = 1 ]; then
    echo "gave up after ${elapsed}s" >&2
    echo "--- last healthz ---" >&2
    curl -fsS "$URL/healthz" >&2 2>/dev/null || echo "(no answer)" >&2
    docker compose logs --tail 40 >&2
    exit 1
  fi

  body=$(curl -fsS -m "$ASK_TIMEOUT_S" -X POST "$URL/ask" \
    -H 'content-type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"question": sys.argv[1]}))' "$QUESTION")" \
    2>/dev/null) || body=""

  if [ -n "$body" ] && python3 -c "
import json, sys
body = json.loads(sys.argv[1])
sys.exit(0 if body.get('sources') else 1)
" "$body" 2>/dev/null; then
    answered=$(now)
    break
  fi
  sleep 1
done

# docs/plan.md phase 5 asks for resident memory alongside the two times, and the script
# only ever recorded the times. Memory is the number that decides whether this runs on a
# laptop next to an IDE, which is the whole premise, so quoting start-up time without it
# answers half the question.
memory=$(docker compose ps -q 2>/dev/null | while read -r id; do
  [ -n "$id" ] || continue
  docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' "$id" 2>/dev/null
done)
total_mb=$(docker compose ps -q 2>/dev/null | while read -r id; do
  [ -n "$id" ] || continue
  docker stats --no-stream --format '{{.MemUsage}}' "$id" 2>/dev/null
done | python3 -c "
import re, sys
units = {'B': 1 / 1048576, 'KiB': 1 / 1024, 'MiB': 1, 'GiB': 1024}
total = 0.0
for line in sys.stdin:
    found = re.match(r'\s*([0-9.]+)\s*([KMG]i?B)', line)
    if found:
        total += float(found.group(1)) * units.get(found.group(2), 0)
print(f'{total:.0f}')
")

total=$(python3 -c "print(f'{$answered - $started:.1f}')")
to_up=$(python3 -c "print(f'{$up_at - $started:.1f}')")
to_answer=$(python3 -c "print(f'{$answered - $up_at:.1f}')")
degraded=$(curl -fsS "$URL/healthz" | python3 -c "
import json, sys
print('yes' if 'degraded' in json.load(sys.stdin) else 'no')
")

{
  echo "mode:          $MODE"
  echo "date:          $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host:          $(uname -sm)"
  echo "compose up:    ${to_up}s"
  echo "up to answer:  ${to_answer}s"
  echo "total:         ${total}s"
  echo "degraded:      $degraded"
  echo "resident:      ${total_mb:-unknown} MB across all three services"
  printf '%s\n' "$memory" | sed 's/^/  /'
  echo
} | tee -a "$OUT"

if [ "$degraded" = yes ]; then
  echo "NOTE: answered on the fallback embedder, so this is the time to a bad answer." >&2
  echo "      The honest cold-start number is a run that ends with degraded: no." >&2
  exit 3
fi
