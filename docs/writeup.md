# Can a calibrated judge stand in for the tests?

## The question

Teams grade coding-agent runs with an LLM judge instead of running the tests. How often does
such a judge rank runs differently from the test results, and does calibrating its confidence
fix that?

## The design

The runs are public and already graded by their tests. The judge sees the issue, an excerpt of
the steps and the final patch. The baseline is one prompt that asks for PASS or FAIL and a
confidence, taken at face value. A patch heuristic with no model is the floor under it.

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

## Results so far

These use the patch heuristic, which says PASS when a submitted patch edits a source file and is
surer for longer patches. The judge rows are filled by the commands in the
[runbook](gpu-runbook.md). Data: 1,450 runs by three agents on the 500 SWE-bench Verified issues,
and 1,980 SWE-agent runs with Llama 3 models on 500 issues from 335 repositories. Tables:
[Verified](../results/heuristic/choices.md), [SWE-agent](../results/heuristic-rebench/choices.md).

| Method, cross-fitted by issue | Misranking, Verified | Misranking, SWE-agent |
|---|---|---|
| Patch heuristic | 0.461 [0.388, 0.536] | 0.350 [0.280, 0.431] |
| Run features, plain regression | 0.594 [0.515, 0.670] | 0.268 [0.197, 0.343] |
| Heuristic and features, order learned within issues | 0.339 [0.277, 0.403] | 0.280 [0.213, 0.354] |
| Agent's name only | 0.229 [0.169, 0.287] | 0.520 [0.491, 0.552] |

- **The agent's name is the baseline to beat on Verified.** The three agents differ in skill, so
  naming the better one ranks most pairs correctly. The learned order is worse than that by 0.111
  [0.047, 0.175]. Part of what it learned may be recognising the agent, since the three also
  differ in how many steps they take. On the SWE-agent runs, where most pairs are two runs of the
  same model, the name says nothing and the learned order is better by 0.240 [0.154, 0.315].
  Those runs are the cleaner test of a judge.
- **A plain regression ranks worse than a coin on Verified.** It learns that long patches fail, which
  is about the issue and not the run. Learning within issues lowers misranking by 0.247 [0.133,
  0.365]. On the SWE-agent runs the two are level.
- **An offset does what a temperature cannot.** A judge that says PASS too often needs its scores
  moved, not stretched. The offset lowers confidence error by 0.115 on Verified and 0.192 on the
  SWE-agent runs. The temperature alone changed nothing or made it slightly worse.
- **Near misses fool the heuristic.** On the SWE-agent runs it accepts 76% of failed patches that
  edit the same lines as the reference and 69% of partial patches, against 44% and 48% of the
  other failed runs. On Verified it accepts nearly everything, so there is nothing to tell apart.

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

### Model server

| Calls in flight | Calls per second | Hardware | Command |
|---|---|---|---|
| 16 to 256 | | | `scripts/sweep.sh`, step 3 of the runbook |

## Where it loses

- **Temperature scaling cannot fix ranking.** It keeps every verdict and the order of all
  scores, so only calibration error can improve.
- **Isotonic regression can make ranking worse.** It gives a range of scores the same value, and
  tied runs count as half misranked. On Verified it gave the heuristic's scores one value per fold.
- **The judge sees an excerpt.** At most 12 steps are shown, half from each end, and long outputs
  and patches are cut. The limits are options and are saved with the results.
- **The patch is recovered from the run.** The dataset leaves the submission field empty. The
  last whole diff the agent printed can differ from what was submitted.
- **Leaving out 50 runs is not neutral.** It depends on how an agent ends its run: 12, 17 and 21
  runs for the three agents.
- **Calibration does not travel.** Fitted on one benchmark and used on the other, every method has a
  much higher log loss, because 66% of runs are resolved on Verified and 11% on the SWE-agent
  runs. Fitted on two agents and used on the third it is also worse on Verified. A new setting
  needs its own labelled runs.
- **The learned order does not travel either.** Fitted on the SWE-agent runs it misranks 63% of the
  pairs on Verified. On Verified the run with more steps tends to be the better one, on the SWE-agent runs the
  one with fewer.
- **Accuracy misleads when outcomes are lopsided.** Isotonic calibration lifts the heuristic to 89% on
  the SWE-agent runs. Always answering FAIL scores the same.
- **The better order costs a little probability.** On Verified, learning within issues raises log loss
  by 0.025 against the plain regression. Its probabilities stay near the base rate.
- **The intervals are a little too narrow.** They cover which issues were drawn, not the refitting
  of the calibration. Changing how the folds are drawn moves the learned order's misranking on
  Verified between 0.34 and 0.38.
- **Many comparisons are made.** About one in 20 is called better or worse by chance.
- **A judge may have seen the fixes.** SWE-bench issues are public Python projects, and the
  fixes may be in the model's training data. The second benchmark covers other repositories, but
  its fixes are public too.
