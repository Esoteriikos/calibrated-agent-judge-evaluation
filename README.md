# calibrated-agent-judge-evaluation

Measures how often an LLM judge ranks coding-agent runs differently from their test results, and which kinds of calibration fix it.

It covers 3,430 public agent runs on 1,000 issues from two benchmarks. Each run has a known outcome: the issue's tests passed or they did not. The judge reads the issue, the agent's steps and the final patch, and its answer is compared with that outcome.

## Quickstart

Install [uv](https://docs.astral.sh/uv/), then score the patch heuristic on the 35 runs in `data/sample`:

```
uv sync
uv run judge-eval run --judge heuristic --out results/sample-heuristic
```

This prints the report and writes `report.md`, `metrics.json`, `judgments.jsonl`, `run.json` and two plots to the results folder. Two more commands work on the same folder:

```
uv run judge-eval compare --out results/sample-heuristic
uv run judge-eval failures --out results/sample-heuristic
```

`compare` tests each design choice on issues its calibration never saw. `failures` shows which kinds of runs the judge gets wrong and lists its most confident mistakes.

To judge with a model, start any OpenAI-compatible server and name the model it serves:

```
vllm serve Qwen/Qwen2.5-Coder-32B-Instruct --max-model-len 16384 --tensor-parallel-size 2
uv run judge-eval run --model Qwen/Qwen2.5-Coder-32B-Instruct --out results/sample-qwen32b
```

For a hosted provider, copy `.env.example` to `.env`, fill it in, and use `uv run --env-file .env judge-eval ...`. An interrupted run continues when the same command is given again.

## Results

**The baseline without a model.** These results are for the patch heuristic, which judges a run by its patch and its exit status. It was measured on 1,450 SWE-bench Verified runs by three agents and 1,980 SWE-agent runs with Llama 3 models. Brackets are 95% intervals over issues.

- **It sets the bar a judge has to clear.** On SWE-bench Verified, with runs by three agents, knowing only which agent made a run misranks 23% [17%, 29%] of the pairs of a resolved and an unresolved run. A judge adds information about the run itself only below that.
- **On SWE-bench Verified, learning the order within issues ranks better than a plain regression.** With the same inputs, misranking falls from 59% [51%, 66%] to 34% [28%, 40%].
- **An offset repairs overconfidence that a temperature leaves in place.** Next to a temperature alone, confidence error falls from 0.16 to 0.05 on SWE-bench Verified and from 0.25 to 0.06 on the SWE-agent runs.
- **It pins down where a judge is fooled.** On the SWE-agent runs, the heuristic accepts 76% [71%, 80%] of near misses, failed patches at the same lines as the reference, against 44% of the other failed runs.

**The client keeps up with the server.** With 256 calls in flight against a stand-in server that runs no model and replies after one second, it makes 242 calls per second, 94% of the most possible, on a 4-core GitHub Actions runner ([data](results/client-load/github-actions-ubuntu.json)).

Full tables: [choices](results/heuristic/choices.md) and [failures](results/heuristic/failures.md) on SWE-bench Verified, [choices](results/heuristic-rebench/choices.md) and [failures](results/heuristic-rebench/failures.md) on the SWE-agent runs.

The heuristic's own scores, before any calibration, on the held-out half of the issues, pointwise with a rubric. Lower is better for misranking and confidence error. It runs no model, so the numbers are the same on any hardware.

| Runs | Judge | Accuracy | Misranking | Confidence error | Commit |
|---|---|---|---|---|---|
| SWE-bench Verified | Patch heuristic, no model | 0.692 [0.644, 0.743] | 0.418 [0.321, 0.520] | 0.173 [0.135, 0.220] | b88eea9 |
| SWE-agent | Patch heuristic, no model | 0.554 [0.510, 0.594] | 0.288 [0.194, 0.400] | 0.239 [0.209, 0.272] | b88eea9 |

To reproduce the baseline, get the runs:

```
uv sync --extra rebench
uv run judge-eval fetch --instances 500
uv run judge-eval fetch --source rebench --instances 500 --out data/rebench/runs.jsonl
```

Then judge, compare and catalogue them:

```
uv run judge-eval run --judge heuristic --runs data/runs/runs.jsonl --out results/heuristic
uv run judge-eval run --judge heuristic --runs data/rebench/runs.jsonl --out results/heuristic-rebench
uv run judge-eval compare --out results/heuristic --fit-on results/heuristic-rebench
uv run judge-eval compare --out results/heuristic-rebench --fit-on results/heuristic
uv run judge-eval failures --out results/heuristic
uv run judge-eval failures --out results/heuristic-rebench
```

The [GPU runbook](docs/gpu-runbook.md) has the server and judge commands for Qwen2.5-Coder-32B and phi-4 on the same runs.

## Design

**The problem.** A judge can be confident and wrong, and a single accuracy number hides it. Three things are measured instead:

- **Misranking.** Among pairs of a resolved and an unresolved run of the same issue, how often the judge prefers the unresolved one. This is the error that matters when a judge is used to compare agents.
- **Confidence error.** The gap between the judge's confidence and how often it is right.
- **Sampling error.** Every number has a 95% bootstrap interval.

**Modes.** Pointwise with a rubric, pointwise with the reference patch and test names, and pairwise with each pair shown in both orders. Three prompts are tried in each.

**Two kinds of confidence.** The judge states a number, and the server returns the probability of its verdict token. The baseline takes the stated number at face value. Calibration uses the token probability when the server returns it.

**Calibration that can change the order.** A temperature or an offset keeps the order of runs. To rank better, the tool also learns from differences between runs of the same issue, using the judge's score and what can be read off the run: patch size, files edited, steps, whether the code was run at the end. Difficulty is shared by runs of one issue, so it cancels.

**Choices made:**

- **A run keeps going.** Failed calls are retried, then listed and skipped. Every judgment is on disk as soon as it arrives, and the same command picks up where the last one stopped.
- **The bootstrap resamples issues, not runs.** Runs of one issue are correlated, and resampling runs would make the intervals too narrow.
- **Methods are compared on the same resamples.** The report gives an interval on each method's change against the baseline, because two overlapping intervals do not settle the question.
- **The split hashes the issue id.** Adding issues never moves an existing one between halves.
- **Labels come from the evaluation score.** The loader accepts only a definite 0 or 1. 325 labels over seven models were checked against the official results and all matched.
- **Patches are whole.** Hunk headers show when an agent printed only the start of its patch, and the last whole diff is used instead.

**Rejected:**

- **Resampling the judge many times for a confidence.** It multiplies the cost, and the token probability already gives one.
- **Fine-tuning a judge.** It needs far more labelled runs than a calibration map.

The [write-up](docs/writeup.md) covers the question, the reasoning and the measured results in full.

## Licence

Code: [MIT](LICENSE). The runs are downloaded from their publishers: [swebench-verified-trajectories](https://huggingface.co/datasets/tarsur385/swebench-verified-trajectories) (MIT), [SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) and [SWE-bench-extra](https://huggingface.co/datasets/nebius/SWE-bench-extra) (both CC-BY-4.0, Nebius). The sample in `data/sample` has [its own notice](data/sample/README.md).

## Resume names

LoopSmith Agent Evaluation Foundry
