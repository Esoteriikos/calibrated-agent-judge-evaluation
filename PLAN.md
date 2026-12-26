# Plan: calibrated-agent-judge-evaluation

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** LLM judges calibrated on SWE-bench traces, bootstrap confidence intervals, misranking rate

**Resume names:** LoopSmith Agent Evaluation Foundry

## Status

Level 1 of 4, reached 2026-12-26.

- [x] Level 1: `judge-eval run` judges, scores and reports in one command. Data, judges,
  calibration and report are covered by tests, and CI passes on Linux and Windows.
- [ ] Level 2: the README's command B has to be run on a GPU machine. The results table is
  empty until then, and no claim about LLM judges is made.
- [ ] Level 3
- [ ] Level 4

## The question

Teams grade coding-agent runs with an LLM judge instead of running the tests. How often does
such a judge rank agent runs differently from the ground truth, and can calibration fix it?

Ground truth is the SWE-bench Verified test result of each run, resolved or not.

## The baseline

One zero-shot prompt per run: did this patch fix the issue, PASS or FAIL, and how confident
are you? The stated confidence is taken at face value. This is what most people ship first.

A patch heuristic is the floor under it. It says PASS when a submitted patch touches a source
file. An LLM judge that cannot beat it adds nothing.

## The hard problem

Judges are confident and wrong, and one accuracy number hides three things:

1. **Sampling error.** Several runs of one issue are correlated, so the interval must
   resample issues.
2. **Miscalibration.** A judge that says 90% and is right 60% of the time cannot be used to
   decide when to trust it.
3. **Misranking.** Accuracy can look fine while the judge often prefers the failing run of
   two runs on the same issue.

Calibration is fitted on half of the issues and reported on the other half.

## Design

| Module | Job |
|---|---|
| `data.py` | Download trajectories and instances, recover the patch, refuse missing labels |
| `render.py`, `prompts.py` | Bounded view of a run, three prompts, three modes |
| `judges.py` | OpenAI-compatible client with token probabilities, patch heuristic |
| `evaluate.py` | Pairing, parallel calls, resume |
| `stats.py` | Metrics as per-issue sums, bootstrap, paired differences |
| `calibrate.py` | Split, temperature, isotonic, prompt choice |
| `scoring.py`, `report.py` | Fit on training issues, score held-out ones, write the folder |

## Levels

1. **Works**: one command judges a set of runs and writes a report with intervals and
   calibration.
2. **Measured**: a real judge on at least 100 runs, baseline prompt against calibrated, with
   intervals, next to the heuristic.
3. **Hard part**: each choice shown to help on held-out issues. Token probability against
   stated confidence, position bias corrected in pairwise mode, and calibration that improves
   ranking and not only calibration error, for example with features beyond the judge's score.
4. **Proven**: a catalogue of judge failures (long runs, partial patches, near misses), a
   second judge and a second benchmark, write-up.

## Done means

- Level 1: a stranger clones the repo, runs one command and gets a report from the sample.
- Level 2: every number in the README table comes from a file in `results/` made by a real
  judge on real runs, with hardware, server version and commit.

## Decisions

2026-12-25

- **Trajectories: `tarsur385/swebench-verified-trajectories`, MIT.** Ten models on the same 500
  issues, which pairing needs. Rejected: `swe-bench/experiments` (no licence file),
  `nebius/SWE-agent-trajectories` (other issues), the JetBrains set (no outcomes) and the
  Together set (no licence, one model).
- **No scikit-learn or scipy.** The two fits are short.

2026-12-26

- **`gemini-3-pro` is unusable.** Its runs carry the score "unknown" and `resolved: true`,
  including runs that stopped before the first step. The official file has no outcomes for it
  either. The loader reads the score and accepts only 0 or 1.
- **Other labels were checked.** 325 labels across seven models match the official per-issue
  results. `claude-opus-4.6` and `gpt-5.2-codex` were not compared.
- **Default agents: claude-4.5-haiku-high, gpt-5-mini, gpt-5.2-high.** All three were checked,
  and they fail often enough to give 300 mixed pairs. With 100 issues only 28 are mixed, too
  few for a useful interval on misranking, so the README uses all 500.
- **The bootstrap works on per-issue sums.** An issue drawn twice counts twice. Pairing its
  runs with their own copies would count it four times.
- **Isotonic predictions stay `1 / (n + 2)` away from 0 and 1.** Otherwise one pure block gives
  an infinite log loss on held-out rows. Apart from that margin the fit agrees with
  scikit-learn on 500 random problems.
- **Two calibration errors are reported.** One for the confidence in the verdict, one for the
  probability of "resolved". A judge that always says PASS shows up in the second.
- **An unreadable reply scores 0.5 and is counted.** Reading it as FAIL would credit the judge
  for answers it did not give.
- **One results folder holds one judge and one set of size limits.** The command refuses to
  mix them.
