# GPU runbook

The commands that run LLM judges on both benchmarks, in order, with the files each one writes. Run them on Linux from the
repo root. An interrupted command continues when it is given again.

## Hardware

| Model | Weights | GPUs |
|---|---|---|
| Qwen/Qwen2.5-Coder-32B-Instruct, Apache-2.0 | 65 GB in bfloat16 | two with 80 GB |
| microsoft/phi-4, MIT | 29 GB in bfloat16 | one with 80 GB, or two with 48 GB |

The 32B model needs the second card for the requests in flight.

## 1. Install and fetch (about 520 MB of downloads)

```
git clone https://github.com/Esoteriikos/calibrated-agent-judge-evaluation
cd calibrated-agent-judge-evaluation
uv sync --extra rebench
uv run judge-eval fetch --instances 500
uv run judge-eval fetch --source rebench --instances 500 --out data/rebench/runs.jsonl
```

Expect 1,450 runs with 962 resolved, then 1,980 runs with 212 resolved.

## 2. Serve the first judge

```
uv tool install vllm
vllm serve Qwen/Qwen2.5-Coder-32B-Instruct --max-model-len 16384 --tensor-parallel-size 2 --no-enable-prefix-caching
```

The longest prompt is 19,049 characters, which fits in 16,384 tokens with room to spare.

## 3. Find the best number of calls in flight

```
scripts/sweep.sh Qwen/Qwen2.5-Coder-32B-Instruct qwen2.5-coder-32b "2x A100 80GB" "vLLM $(vllm --version)"
```

1,450 calls for each of five settings. It prints the calls per second of each one and writes
`results/sweep-qwen2.5-coder-32b/N/run.json` for N calls in flight. Use the fastest as `CONCURRENCY` below.

## 4. First judge on both benchmarks

```
CONCURRENCY=64 scripts/judge_all.sh Qwen/Qwen2.5-Coder-32B-Instruct qwen2.5-coder-32b "2x A100 80GB" "vLLM $(vllm --version)"
```

Writes `results/qwen2.5-coder-32b` and `results/qwen2.5-coder-32b-rebench`. Each folder gets
`report.md`, `choices.md` and `failures.md`, with a JSON file for each.

| Benchmark | Calls | Characters of prompt |
|---|---|---|
| SWE-bench Verified | 10,326 | 96 million |
| SWE-agent | 13,380 | 116 million |

The run time is the number of calls divided by the rate from step 3. At 5 calls per second, for
example, the two take 34 and 45 minutes.

## 5. Second judge

Stop the first server, then:

```
vllm serve microsoft/phi-4 --max-model-len 16384 --no-enable-prefix-caching
AGAINST=qwen2.5-coder-32b CONCURRENCY=64 scripts/judge_all.sh microsoft/phi-4 phi-4 "1x A100 80GB" "vLLM $(vllm --version)"
```

Writes `results/phi-4` and `results/phi-4-rebench`. `failures.md` then also says how often both judges are wrong on the same
run. The number of calls is the same as in step 4.

## 6. Publish

| Result | File | Section |
|---|---|---|
| Stated confidence, token probability, temperature, isotonic | `results/NAME/report.md` | pointwise-rubric, held-out issues |
| Order learned within issues | `results/NAME/choices.md` | pointwise-rubric, methods |
| The same on the SWE-agent runs | `results/NAME-rebench/` | the same sections |

Add the results folders and a README table row for each measured judge, then open a pull request.
Hardware, server version and commit are in each `run.json`.
