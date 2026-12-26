#!/usr/bin/env bash
# Find the number of calls in flight that a server handles best.
#
#   scripts/sweep.sh MODEL NAME HARDWARE SERVER
#
# Each setting makes the same calls: one prompt over every run. Start the server with prefix
# caching off, or later settings are served from the cache of earlier ones.
set -euo pipefail
model=$1 name=$2 hardware=$3 server=$4
root=${OUT:-results}
for c in ${SWEEP:-16 32 64 128 256}; do
  uv run judge-eval run --model "$model" --runs "${VERIFIED:-data/runs/runs.jsonl}" \
    --modes pointwise-rubric --prompts plain --concurrency "$c" --bootstrap 100 \
    --hardware "$hardware" --server "$server" --out "$root/sweep-$name/$c" | grep "^- speed"
done
