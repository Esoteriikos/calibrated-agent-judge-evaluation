#!/usr/bin/env bash
# Judge both benchmarks with the model a local server is serving, then compare and catalogue.
#
#   scripts/judge_all.sh MODEL NAME HARDWARE SERVER
#
# Results go to results/NAME and results/NAME-rebench. Run it again to continue after a stop.
# CONCURRENCY (default 64) sets the calls in flight. AGAINST names an earlier judge's results,
# to see whether the two judges fail on the same runs.
set -euo pipefail
model=$1 name=$2 hardware=$3 server=$4
root=${OUT:-results}
verified=${VERIFIED:-data/runs/runs.jsonl}
rebench=${REBENCH:-data/rebench/runs.jsonl}

judge() {
  uv run judge-eval run --model "$model" --runs "$1" --out "$2" \
    --concurrency "${CONCURRENCY:-64}" --hardware "$hardware" --server "$server"
}
judge "$verified" "$root/$name"
judge "$rebench" "$root/$name-rebench"

uv run judge-eval compare --out "$root/$name" --fit-on "$root/$name-rebench"
uv run judge-eval compare --out "$root/$name-rebench" --fit-on "$root/$name"

if [ -n "${AGAINST:-}" ]; then
  uv run judge-eval failures --out "$root/$name" --against "$root/$AGAINST"
  uv run judge-eval failures --out "$root/$name-rebench" --against "$root/$AGAINST-rebench"
else
  uv run judge-eval failures --out "$root/$name"
  uv run judge-eval failures --out "$root/$name-rebench"
fi
