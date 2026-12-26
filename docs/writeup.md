# Can a calibrated judge stand in for the tests?

## The question

Teams grade coding-agent runs with an LLM judge instead of running the tests. How often does
such a judge rank runs differently from the test results, and does calibrating its confidence
fix that?

## The design

The runs are public and already graded by their tests. The judge sees the issue, an excerpt of
the steps and the final patch. The excerpt has up to 12 steps, half from each end, and its size
limits are options that are saved with the results. The baseline is one prompt that asks for PASS
or FAIL and a confidence, taken at face value. A patch heuristic with no model is the floor under
it.

- **Three numbers, not one.** Accuracy hides a judge that is confident and wrong, so
  calibration error and misranking are reported next to it. Misranking is the share of pairs,
  one resolved and one unresolved run of the same issue, that the judge puts in the wrong order.
- **Intervals resample issues.** Runs of one issue succeed and fail together. Resampling runs
  would make the intervals too narrow.
- **Methods are compared on the same resamples.** Two overlapping intervals do not settle which
  of two methods is better. The interval on their difference does.
- **Nothing is scored by a fit that saw its issue.** The report splits the issues in half. The
  `compare` command uses five folds, so that all issues with mixed outcomes count.
- **Order is learned within issues.** A regression over all runs mostly learns which issues are
  hard: long patches fail more often because hard issues need long patches. That improves the
  probabilities and says nothing about which of two runs is better. A second fit learns only
  from differences between runs of the same issue, where difficulty cancels.

## What was rejected

- **Resampling the judge for a confidence.** It multiplies the cost, and the token probability
  already gives one.
- **Fine-tuning a judge.** It needs far more labelled runs than a calibration map.
- **Trusting the dataset's `resolved` flag.** It is true for every gemini-3-pro run, including
  runs that stopped before the first step, while the score says "unknown". The loader reads the
  score. 325 labels over seven models were compared with the official results and all matched.
- **Taking the last printed diff as the patch.** Agents often end by printing the first lines of
  their patch. That gave 98 of 1,500 patches cut short. Hunk headers now tell a partial diff
  from a whole one, and 50 runs that never show their final patch are left out.

## Measured results: the baseline without a model

The patch heuristic runs no model. It says PASS when a submitted patch edits a source file and is
surer for longer patches. It was measured on two sets of public runs:

- **Verified:** 1,450 runs by three agents on the 500 SWE-bench Verified issues, from
  `tarsur385/swebench-verified-trajectories`.
- **SWE-agent:** 1,980 SWE-agent runs with Llama 3 models on 500 issues from 335 repositories, from
  `nebius/SWE-agent-trajectories`.

The numbers are at commit b88eea9, with 95% intervals over issues. Full tables:
[Verified](../results/heuristic/choices.md), [SWE-agent](../results/heuristic-rebench/choices.md).

| Method, cross-fitted by issue | Misranking, Verified | Misranking, SWE-agent |
|---|---|---|
| Patch heuristic | 0.461 [0.388, 0.536] | 0.350 [0.280, 0.431] |
| Run features, plain regression | 0.594 [0.515, 0.670] | 0.268 [0.197, 0.343] |
| Heuristic and features, order learned within issues | 0.339 [0.277, 0.403] | 0.280 [0.213, 0.354] |
| Agent's name only | 0.229 [0.169, 0.287] | 0.520 [0.491, 0.552] |

- **The agent's name is a baseline of its own.** On Verified the three agents differ in skill, and
  naming the better one misranks 23% of pairs. That is the figure a judge has to beat there.
- **The SWE-agent runs isolate the run itself.** 224 of their 250 pairs are two runs of the same
  model, so the name says nothing. The order learned within issues misranks 0.240 [0.154, 0.315]
  less than the name does.
- **On Verified, learning within issues ranks better than a plain regression on the same inputs.**
  Misranking falls by 0.247 [0.133, 0.365]. The plain regression learns that long patches fail,
  which is about the issue and not the run.
- **An offset does what a temperature cannot.** A judge that says PASS too often needs its scores
  moved, not stretched. Next to a temperature alone, the offset lowers confidence error by 0.115
  [0.074, 0.145] on Verified and by 0.192 [0.158, 0.221] on the SWE-agent runs.
- **The catalogue shows what fools the heuristic.** On the SWE-agent runs it accepts 76% of failed
  patches that edit the same lines as the reference and 69% of partial patches, against 44% and
  48% of the other failed runs.

### Client

A long run is thousands of calls, so the client is tested against a server that drops connections,
cuts replies short, returns errors or broken JSON, stalls, and dies. Load is measured on a 4-core
GitHub Actions runner with a server that replies after one second and runs no model
([data](../results/client-load/github-actions-ubuntu.json)).

| Calls in flight | One client per thread, calls per second | One shared client | Most possible |
|---|---|---|---|
| 64 | 61.3 | 61.3 | 64 |
| 128 | 122.3 | 120.5 | 128 |
| 256 | 241.7 | 219.2 | 256 |

The shared client falls behind because every request searches one connection pool under a lock.
