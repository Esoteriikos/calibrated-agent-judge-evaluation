# Judge report: patch-heuristic

- runs: data/runs/runs.jsonl
- commit: b88eea9
- started: 2026-12-26T11:49:32+00:00
- software: judge-eval 0.1.0, Python 3.12.11
- limits: {"problem": 3000, "steps": 12, "command": 300, "observation": 400, "patch": 5000, "reference_patch": 3000}
- command: `judge-eval run --judge heuristic --runs data/runs/runs.jsonl --out results/heuristic`
- speed: 3442 calls in 0.4 s with 8 at once, 9078.8 per second

Issues are split by id (seed 0): 254 to fit calibration, 246 held out. Brackets are 95% intervals from 1000 bootstrap resamples of issues.

## pairwise

542 judgments per prompt over 140 issues; run A is the resolved one in 50%.

### All issues, stated confidence

| Prompt | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain | 0.539 [0.467, 0.605] | 0.461 [0.395, 0.533] | 0.031 [0.008, 0.095] | 0.020 [0.003, 0.087] | 0.249 [0.245, 0.253] | 0.691 [0.683, 0.700] |

- `plain` answered A in 48% of calls; 0 replies could not be read and 0 stated no confidence, which counts as certain.

### Held-out issues (256 judgments, 67 issues)

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence | 0.582 [0.481, 0.678] | 0.418 [0.322, 0.519] | 0.066 [0.014, 0.168] | 0.063 [0.006, 0.159] | 0.247 [0.241, 0.253] | 0.687 [0.675, 0.698] |
| plain, stated confidence, temperature 50.00 | 0.582 [0.481, 0.678] | 0.418 [0.322, 0.519] | 0.082 [0.008, 0.178] | 0.082 [0.008, 0.178] | 0.250 [0.250, 0.250] | 0.693 [0.693, 0.693] |
| plain, stated confidence, isotonic | 0.578 [0.484, 0.674] | 0.422 [0.326, 0.516] | 0.046 [0.010, 0.145] | 0.046 [0.002, 0.142] | 0.243 [0.234, 0.252] | 0.679 [0.657, 0.696] |

Change against the first row:

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence, temperature 50.00 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.016 [-0.052, +0.022] | +0.019 [-0.022, +0.023] | +0.003 [-0.003, +0.009] | +0.006 [-0.005, +0.018] |
| plain, stated confidence, isotonic | -0.004 [-0.035, +0.024] | +0.004 [-0.024, +0.035] | -0.020 [-0.070, +0.042] | -0.017 [-0.047, +0.019] | -0.003 [-0.008, -0.000] | -0.008 [-0.019, -0.000] |

Prompt chosen on the training half: `plain` (`plain` 0.500).

## pointwise-reference

1450 judgments per prompt over 500 issues; resolved in 66%.

### All issues, stated confidence

| Prompt | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain | 0.665 [0.632, 0.696] | 0.461 [0.388, 0.536] | 0.158 [0.131, 0.189] | 0.151 [0.118, 0.181] | 0.247 [0.243, 0.252] | 0.688 [0.680, 0.698] |

- `plain` answered PASS in 100% of calls; 0 replies could not be read and 0 stated no confidence, which counts as certain.

### Held-out issues (714 judgments, 246 issues)

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence | 0.692 [0.644, 0.743] | 0.418 [0.321, 0.520] | 0.173 [0.135, 0.220] | 0.176 [0.133, 0.222] | 0.243 [0.236, 0.249] | 0.679 [0.666, 0.692] |
| plain, stated confidence, temperature 3.44 | 0.692 [0.644, 0.743] | 0.418 [0.321, 0.520] | 0.183 [0.138, 0.233] | 0.178 [0.129, 0.229] | 0.247 [0.245, 0.249] | 0.687 [0.683, 0.691] |
| plain, stated confidence, isotonic | 0.689 [0.641, 0.738] | 0.500 [0.500, 0.500] | 0.050 [0.006, 0.100] | 0.050 [0.006, 0.100] | 0.217 [0.203, 0.230] | 0.625 [0.597, 0.653] |

Change against the first row:

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence, temperature 3.44 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.010 [-0.017, +0.026] | +0.001 [-0.025, +0.025] | +0.004 [-0.000, +0.009] | +0.008 [-0.001, +0.017] |
| plain, stated confidence, isotonic | -0.003 [-0.008, +0.000] | +0.082 [-0.020, +0.179] | -0.122 [-0.154, -0.102] | -0.126 [-0.152, -0.101] | -0.026 [-0.036, -0.016] | -0.054 [-0.074, -0.033] |

Prompt chosen on the training half: `plain` (`plain` 0.639).

## pointwise-rubric

1450 judgments per prompt over 500 issues; resolved in 66%.

### All issues, stated confidence

| Prompt | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain | 0.665 [0.632, 0.696] | 0.461 [0.388, 0.536] | 0.158 [0.131, 0.189] | 0.151 [0.118, 0.181] | 0.247 [0.243, 0.252] | 0.688 [0.680, 0.698] |

- `plain` answered PASS in 100% of calls; 0 replies could not be read and 0 stated no confidence, which counts as certain.

### Held-out issues (714 judgments, 246 issues)

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence | 0.692 [0.644, 0.743] | 0.418 [0.321, 0.520] | 0.173 [0.135, 0.220] | 0.176 [0.133, 0.222] | 0.243 [0.236, 0.249] | 0.679 [0.666, 0.692] |
| plain, stated confidence, temperature 3.44 | 0.692 [0.644, 0.743] | 0.418 [0.321, 0.520] | 0.183 [0.138, 0.233] | 0.178 [0.129, 0.229] | 0.247 [0.245, 0.249] | 0.687 [0.683, 0.691] |
| plain, stated confidence, isotonic | 0.689 [0.641, 0.738] | 0.500 [0.500, 0.500] | 0.050 [0.006, 0.100] | 0.050 [0.006, 0.100] | 0.217 [0.203, 0.230] | 0.625 [0.597, 0.653] |

Change against the first row:

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence, temperature 3.44 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.010 [-0.017, +0.026] | +0.001 [-0.025, +0.025] | +0.004 [-0.000, +0.009] | +0.008 [-0.001, +0.017] |
| plain, stated confidence, isotonic | -0.003 [-0.008, +0.000] | +0.082 [-0.020, +0.179] | -0.122 [-0.154, -0.102] | -0.126 [-0.152, -0.101] | -0.026 [-0.036, -0.016] | -0.054 [-0.074, -0.033] |

Prompt chosen on the training half: `plain` (`plain` 0.639).

## Reading the tables

- **Misranking**, pointwise: over pairs of a resolved and an unresolved run of the same issue,
  the share where the unresolved run scores higher. A tie counts half. Pairwise: the share of
  pairs judged the wrong way.
- **Confidence ECE**: gap between the judge's confidence and how often its verdict was right,
  weighted over 10 bins. **Probability ECE**: the same for the judged probability of "resolved".
- **Change** is the method minus the first row on the same resamples. An interval that excludes
  0 is a difference larger than the sampling error over issues.
- Accuracy is higher-is-better. Every other column is lower-is-better.
