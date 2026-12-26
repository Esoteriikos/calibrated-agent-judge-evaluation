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

## Where it loses

- **Temperature scaling cannot fix ranking.** It keeps every verdict and the order of all
  scores, so only calibration error can improve.
- **Isotonic regression can make ranking worse.** It gives a range of scores the same value, and
  tied runs count as half misranked.
- **The judge sees an excerpt.** At most 12 steps are shown, half from each end, and long outputs
  and patches are cut. The limits are options and are saved with the results.
- **The patch is recovered from the run.** The dataset leaves the submission field empty. The
  last whole diff the agent printed can differ from what was submitted.
- **Leaving out 50 runs is not neutral.** It depends on how an agent ends its run: 12, 17 and 21
  runs for the three agents.
- **A judge may have seen the fixes.** SWE-bench issues are public Python projects, and the
  fixes may be in the model's training data. The second benchmark covers other repositories, but
  its fixes are public too.
