# Plan: calibrated-agent-judge-evaluation

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** LLM judges calibrated on SWE-bench traces, bootstrap confidence intervals, misranking rate

**Resume names:** LoopSmith Agent Evaluation Foundry

## The question

Teams increasingly grade coding-agent runs with an LLM judge instead of running the
tests. How often does such a judge rank agent runs differently from the ground truth,
and can calibration fix it?

Ground truth here is the SWE-bench Verified test result for each agent run (resolved or
not). The judge sees the problem statement, the agent's steps and its final patch, and
must say whether the run resolved the issue, how confident it is, or which of two runs
is better.

## The baseline

A single zero-shot judge prompt, pointwise: "here is the issue, the trajectory and the
patch; did it fix the issue? answer PASS or FAIL and a confidence". Its reported
confidence is taken at face value. This is what most people ship first.

A second, non-LLM baseline is kept so the LLM judge is never compared against nothing:
a heuristic judge that predicts "resolved" when the agent submitted a non-empty patch
that touches a source file, with confidence from patch size. It costs nothing and sets
the floor an LLM judge has to beat.

## The hard problem

Judges are confident and wrong. A single accuracy number hides three things:

1. **Sampling error.** 100 trajectories give an accuracy with a wide interval. Every
   number needs a confidence interval, and the interval must resample instances, not
   runs, because several runs of the same issue are correlated.
2. **Miscalibration.** A judge that says "90% confident" and is right 60% of the time
   cannot be used to decide when to trust it. Confidence must be checked against actual
   accuracy (calibration curve, expected calibration error) and corrected.
3. **Misranking.** The use that matters is comparing runs: which agent, which prompt,
   which model did better on this issue. The misranking rate is the fraction of
   (resolved, unresolved) pairs on the same issue where the judge scores the failing run
   at least as high as the passing one. Accuracy can look fine while misranking is high.

Calibration is fitted on a training half of the instances and reported on the held-out
half only, split by instance id, so a run of an issue never informs the calibration
applied to another run of the same issue.

## Design

### Data

- Instances: SWE-bench Verified (`princeton-nlp/SWE-bench_Verified` on Hugging Face),
  for problem statements, gold patches and the FAIL_TO_PASS test names used by the
  reference mode.
- Trajectories: `tarsur385/swebench-verified-trajectories` on Hugging Face, MIT licence.
  mini-swe-agent runs of 10 models on all 500 Verified instances, each file carrying
  `info.resolved` from the official evaluation. Having several models on the same
  instance is what makes pairwise comparison and misranking well defined.
- Files are downloaded on demand into `data/cache/` (gitignored). A small trimmed sample
  (a few instances, two models) is committed under `data/sample/` so the quickstart and
  tests run offline; the MIT licence allows this and the source is recorded there.
- Trajectories are long (tens of thousands of characters). The judge sees a rendering
  capped in size: the problem statement, the first and last steps with command and
  observation truncated, and the final patch. Caps are flags and recorded in results.

### Judges

One interface, three back ends:

- `openai`: any OpenAI-compatible chat endpoint (base URL, model, key from environment).
  Works with llama.cpp `llama-server`, vLLM, Ollama and hosted providers. Requests token
  log probabilities so the verdict token gives a real probability, not only a verbal one.
- `heuristic`: the non-LLM baseline above.
- `scripted`: a judge whose answers are fixed by a seed, a target accuracy and a
  confidence bias. Used by the tests on a synthetic set with known answers, so expected
  metrics are known exactly.

Three modes:

- pointwise with rubric: PASS or FAIL plus confidence, from problem, steps and patch.
- pointwise with reference: the same plus the gold patch and FAIL_TO_PASS tests.
- pairwise: two runs of the same instance, which resolved it. Order is randomised per
  pair with a fixed seed to expose position bias.

### Scoring

- Agreement with ground truth (accuracy), Brier score, misranking rate.
- 95% confidence intervals from a cluster bootstrap over instances (1000 resamples).
- Calibration curve in 10 equal-width bins and expected calibration error (ECE).
- Every metric is reported on the full set, the training half and the held-out half.

### Calibration methods

- Temperature scaling: one scalar on the judge's logit (log p(PASS) - log p(FAIL)) fitted
  by minimising negative log likelihood on the training half. Needs log probabilities;
  without them the verbal confidence is converted to a logit and this is said in the report.
- Isotonic regression on the judge's score, fitted with pool-adjacent-violators on the
  training half. Monotone, so it never changes the ranking within the training set.
- Prompt variant selection: several rubric phrasings are run; the one with the best
  training agreement is chosen and its held-out agreement is reported next to the
  baseline prompt.

Rejected: Platt scaling (isotonic covers the same ground with fewer assumptions once
there are 50+ points), fine-tuning a judge (out of scope at this level, and would
need many more labelled runs), and sampling the judge several times for a confidence
estimate (multiplies cost by the sample count; kept as a later option).

### Report

`results/<name>/` holds `judgments.jsonl` (every judge call), `metrics.json`,
`report.md` (table with intervals, before and after calibration) and plots
(`calibration.png`, `metrics.png`). Every results folder records the command, the
model, the hardware and the commit hash.

## Levels

1. **Works**: `uv run judge-eval demo` runs the heuristic judge on the committed sample,
   scores it with intervals and calibration, and writes `results/demo/`. The OpenAI
   back end, the three modes, the calibration methods and the report exist and are
   tested with the scripted judge on a synthetic set. CI runs the tests.
2. **Measured**: a real judge (a small local model through llama.cpp on CPU is
   acceptable) on at least 100 trajectories. Baseline prompt versus calibrated, with
   intervals, in `results/` and the README. Heuristic baseline in the same table.
3. **Hard part**: the project's own calibration design, each choice shown to help on
   the held-out half (per-mode temperature, confidence from token probabilities versus
   verbal, pairwise position-bias correction, variance-aware prompt selection).
4. **Proven**: judge failure modes catalogued (long trajectories, empty patches,
   near-miss patches), limits stated, write-up.

## Done means

- Level 1: a stranger clones the repo, runs one command and gets a results table with
  intervals from the committed sample; tests pass in CI; README follows the standard
  layout with status `Level 1 of 4`.
- Level 2: a results table in the README where every number comes from a file in
  `results/` produced by a real judge on 100+ real trajectories, with the baseline and
  calibrated columns and their intervals, and a stated hardware and model.

## Decisions

- 2026-12-25: trajectory source is `tarsur385/swebench-verified-trajectories` (MIT).
  Rejected `swe-bench/experiments` (no licence file), `nebius/SWE-agent-trajectories`
  (CC-BY-4.0 but on SWE-rebench issues, not SWE-bench), the JetBrains and Together sets
  (no resolved labels or no licence).
- 2026-12-25: no scikit-learn or scipy. Isotonic regression and temperature fitting are
  short and written here, so the dependency list stays numpy, matplotlib, httpx and
  huggingface_hub.
- 2026-12-25: bootstrap resamples instances (clusters), not runs.
