# calibrated-agent-judge-evaluation

Measures how often an LLM judge ranks coding-agent runs differently from their test results, and whether calibrating the judge's confidence fixes it.

The runs are public [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) attempts at SWE-bench Verified issues. Each one has a known outcome: the issue's tests passed or they did not. The judge reads the issue, the agent's steps and the final patch, and its answer is compared with that outcome.

## Quickstart

Install [uv](https://docs.astral.sh/uv/), then score the patch heuristic on the 35 runs in `data/sample`:

```
uv sync
uv run judge-eval run --judge heuristic --out results/sample-heuristic
```

This prints the report and writes `report.md`, `metrics.json`, `judgments.jsonl`, `run.json` and two plots to the results folder. The sample covers 12 issues and shows every part of the report. The full set below covers 500.

To judge with a model, start any OpenAI-compatible server and name the model it serves:

```
vllm serve Qwen/Qwen2.5-Coder-32B-Instruct --max-model-len 16384
uv run judge-eval run --model Qwen/Qwen2.5-Coder-32B-Instruct --out results/sample-qwen32b
```

For a hosted provider, copy `.env.example` to `.env`, fill it in, and use `uv run --env-file .env judge-eval ...`. An interrupted run continues when the same command is given again.

## Results

Data: 1,450 runs by three agents on all 500 issues. The agents' outcomes differ on 140 issues, which gives 271 pairs of a resolved and an unresolved run. Labels are the official test results, and every patch is recovered whole.

```
uv run judge-eval fetch --instances 500
```

Numbers go in from the held-out table of each `report.md`.

| Method | Accuracy | Misranking | Confidence ECE | Hardware | Commit | Command |
|---|---|---|---|---|---|---|
| Patch heuristic | | | | | | A |
| Judge, plain prompt, stated confidence (baseline) | | | | | | B |
| Judge, plain prompt, token probability | | | | | | B |
| Judge, plain prompt, temperature | | | | | | B |
| Judge, plain prompt, isotonic | | | | | | B |
| Judge, chosen prompt, temperature | | | | | | B |
| Judge, chosen prompt, isotonic | | | | | | B |

Command A:

```
uv run judge-eval run --judge heuristic --runs data/runs/runs.jsonl --out results/heuristic
```

Command B, with the vLLM server above running.

```
uv run judge-eval run --model Qwen/Qwen2.5-Coder-32B-Instruct --runs data/runs/runs.jsonl --concurrency 64 --hardware "GPU name and count" --server "vLLM version" --out results/qwen2.5-coder-32b
```

## Design

**The problem.** A judge can be confident and wrong, and a single accuracy number hides it. Three things are measured instead:

- **Misranking.** Among pairs of a resolved and an unresolved run of the same issue, how often the judge prefers the unresolved one. This is the error that matters when a judge is used to compare agents.
- **Calibration error.** The gap between the judge's confidence and how often it is right.
- **Sampling error.** Every number has a 95% bootstrap interval.

**Modes.** Pointwise with a rubric, pointwise with the reference patch and test names, and pairwise with each pair shown in both orders. Three prompts are tried in each.

**Two kinds of confidence.** The judge states a number, and the server returns the probability of its verdict token. The baseline takes the stated number at face value, and a verdict without a number counts as certain. The report says how many replies left it out. Calibration uses the token probability when the server returns it.

**Calibration.** Temperature scaling, isotonic regression, and choosing the prompt that agrees best with the outcomes. All three see only the training half of the issues. Every reported number comes from the other half.

**Choices made:**

- **A run keeps going.** Failed calls are retried, then listed and skipped. Every judgment is on disk as soon as it arrives, and the same command picks up where the last one stopped.
- **The bootstrap resamples issues, not runs.** Runs of one issue are correlated, and resampling runs would make the intervals too narrow.
- **Methods are compared on the same resamples.** The report gives an interval on each method's change against the baseline, because two overlapping intervals do not settle the question.
- **The split hashes the issue id.** Adding issues never moves an existing one between halves.
- **Labels come from the evaluation score, not the `resolved` flag.** The dataset flags every gemini-3-pro run as resolved although its score is "unknown". The loader refuses such runs.

**Rejected:**

- **Resampling the judge many times for a confidence.** It multiplies the cost, and the token probability already gives one.
- **Fine-tuning a judge.** It needs far more labelled runs than a calibration map with one parameter.

The [write-up](docs/writeup.md) covers the question, the reasoning and the trade-offs in full.

## Licence

Code: see [LICENSE](LICENSE). Data sources and their licences are listed in [data/sample/README.md](data/sample/README.md).

## Resume names

LoopSmith Agent Evaluation Foundry
