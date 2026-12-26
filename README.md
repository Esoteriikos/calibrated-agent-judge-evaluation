# calibrated-agent-judge-evaluation

Measures how often an LLM judge ranks coding-agent runs differently from their test results, and whether calibrating the judge's confidence fixes it.

The runs are public [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) attempts at SWE-bench Verified issues. Each one has a known outcome: the issue's tests passed or they did not. The judge reads the issue, the agent's steps and the final patch, and its answer is compared with that outcome.

## Quickstart

Install [uv](https://docs.astral.sh/uv/), then score the patch heuristic on the 36 runs in `data/sample`:

```
uv sync
uv run judge-eval run --judge heuristic --out results/sample-heuristic
```

This prints the report and writes `report.md`, `metrics.json`, `judgments.jsonl`, `run.json` and two plots to the results folder. The sample shows how the tool works. It has only 12 issues, so its intervals are too wide to conclude anything.

To judge with a model, start any OpenAI-compatible server and name the model it serves:

```
vllm serve Qwen/Qwen2.5-Coder-32B-Instruct --max-model-len 16384
uv run judge-eval run --model Qwen/Qwen2.5-Coder-32B-Instruct --out results/sample-qwen32b
```

For a hosted provider, copy `.env.example` to `.env`, fill it in, and use `uv run --env-file .env judge-eval ...`. An interrupted run continues when the same command is given again.

## Results

Data: 1,500 runs, three agents on all 500 issues. The agents' outcomes differ on 150 issues, which gives 300 pairs of a resolved and an unresolved run.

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

Command B, with the vLLM server above running. It makes about 9,900 calls: three modes and three prompts.

```
uv run judge-eval run --model Qwen/Qwen2.5-Coder-32B-Instruct --runs data/runs/runs.jsonl --concurrency 64 --hardware "GPU name and count" --server "vLLM version" --out results/qwen2.5-coder-32b
```

## Design

**The problem.** A judge can be confident and wrong, and a single accuracy number hides it. Three things are measured instead:

- **Misranking.** Among pairs of a resolved and an unresolved run of the same issue, how often the judge prefers the unresolved one. This is the error that matters when a judge is used to compare agents.
- **Calibration error.** The gap between the judge's confidence and how often it is right.
- **Sampling error.** Every number has a 95% bootstrap interval.

**Modes.** Pointwise with a rubric, pointwise with the reference patch and test names, and pairwise with the two runs in random order. Three prompts are tried in each.

**Two kinds of confidence.** The judge states a number, and the server returns the probability of its verdict token. The baseline takes the stated number at face value, and a verdict without a number counts as certain. The report says how many replies left it out. Calibration uses the token probability when the server returns it.

**Calibration.** Temperature scaling, isotonic regression, and choosing the prompt that agrees best with the outcomes. All three see only the training half of the issues. Every reported number comes from the other half.

**Choices made:**

- **The bootstrap resamples issues, not runs.** Runs of one issue are correlated, and resampling runs would make the intervals too narrow.
- **Methods are compared on the same resamples.** The report gives an interval on each method's change against the baseline, because two overlapping intervals do not settle the question.
- **The split hashes the issue id.** Adding issues never moves an existing one between halves.
- **Labels come from the evaluation score, not the `resolved` flag.** The dataset flags every gemini-3-pro run as resolved although its score is "unknown". The loader refuses such runs.

**Rejected:**

- **Resampling the judge many times for a confidence.** It multiplies the cost, and the token probability already gives one.
- **Fine-tuning a judge.** It needs far more labelled runs than a calibration map with one parameter.

## Limits

- **Temperature scaling cannot fix ranking.** It keeps every verdict and the order of all scores, so only calibration error can improve.
- **Isotonic regression can make ranking worse.** It gives a range of scores the same value, and tied runs count as half misranked.
- **Pairwise calibration ignores position.** A judge that favours whichever run is shown first keeps that habit.
- **The judge sees an excerpt.** At most 12 steps are shown, half from each end, and long outputs and patches are cut. The limits are options and are saved with the results.
- **The patch is recovered from the run.** The dataset leaves the submission field empty, so the last diff the agent printed is used. It can differ from what was submitted.
- **One benchmark, one agent framework.** The issues are public Python projects, and a judge model may have seen their fixes in training.

## Resume names

LoopSmith Agent Evaluation Foundry
