#!/usr/bin/env bash
# Report the image size, and fail when it is over budget.
#
# The budget is the point. A number in a README decays the moment somebody adds a
# dependency, and nobody notices until the image is 900 MB and the claim is a lie. CI
# runs this on every pull request, so the size is a thing that has to be argued for
# rather than a thing that drifts.
#
# Raising the budget is allowed. Raising it in the same commit that explains why is the
# whole mechanism.
set -euo pipefail

IMAGE="${IMAGE:-cold-start:local}"
# NOT MEASURED YET. 300 is a starting ceiling, reasoned rather than observed: the slim
# base unpacks to roughly 125 MB and the four runtime dependencies are perhaps 80 MB of
# that again, grpcio inside qdrant-client being most of it. The first real build should
# replace this with the number it saw plus a little headroom, and say so here. Until
# then this catches a runaway, not a regression.
BUDGET_MB="${BUDGET_MB:-300}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "No image called $IMAGE. Build it first:" >&2
  echo "  docker build -t $IMAGE ." >&2
  exit 2
fi

bytes=$(docker image inspect "$IMAGE" --format '{{.Size}}')
# Mebibytes, the unit docker images prints, so the two agree.
mb=$(( bytes / 1024 / 1024 ))

printf '%s is %s MB (budget %s MB)\n' "$IMAGE" "$mb" "$BUDGET_MB"

if [ "$mb" -gt "$BUDGET_MB" ]; then
  cat >&2 <<EOF

Over budget by $(( mb - BUDGET_MB )) MB.

Look at the layers before raising the number:
  docker history --no-trunc --format '{{.Size}}\t{{.CreatedBy}}' $IMAGE | sort -h | tail

If the growth is genuinely needed, raise BUDGET_MB in this script in the same commit
that adds the weight, and say in the message what the weight buys.
EOF
  exit 1
fi
