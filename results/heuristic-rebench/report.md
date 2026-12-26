# Judge report: patch-heuristic

- runs: data/rebench/runs.jsonl
- commit: b88eea9
- started: 2026-12-26T11:49:32+00:00
- software: judge-eval 0.1.0, Python 3.12.11
- limits: {"problem": 3000, "steps": 12, "command": 300, "observation": 400, "patch": 5000, "reference_patch": 3000}
- command: `judge-eval run --judge heuristic --runs data/rebench/runs.jsonl --out results/heuristic-rebench`
- speed: 4460 calls in 0.5 s with 8 at once, 8763.26 per second

Issues are split by id (seed 0): 246 to fit calibration, 254 held out. Brackets are 95% intervals from 1000 bootstrap resamples of issues.

## pairwise

500 judgments per prompt over 72 issues; run A is the resolved one in 50%.

### All issues, stated confidence

| Prompt | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain | 0.650 [0.572, 0.727] | 0.350 [0.273, 0.428] | 0.056 [0.034, 0.129] | 0.055 [0.030, 0.122] | 0.191 [0.168, 0.214] | 0.558 [0.505, 0.610] |

- `plain` answered A in 47% of calls; 0 replies could not be read and 0 stated no confidence, which counts as certain.

### Held-out issues (226 judgments, 32 issues)

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence | 0.712 [0.600, 0.813] | 0.288 [0.187, 0.400] | 0.113 [0.058, 0.200] | 0.113 [0.055, 0.200] | 0.179 [0.150, 0.210] | 0.530 [0.464, 0.601] |
| plain, stated confidence, temperature 0.76 | 0.712 [0.600, 0.813] | 0.288 [0.187, 0.400] | 0.090 [0.041, 0.180] | 0.083 [0.036, 0.175] | 0.174 [0.142, 0.208] | 0.512 [0.434, 0.594] |
| plain, stated confidence, isotonic | 0.673 [0.598, 0.743] | 0.327 [0.257, 0.402] | 0.057 [0.021, 0.099] | 0.048 [0.020, 0.094] | 0.175 [0.144, 0.206] | 0.508 [0.435, 0.585] |

Change against the first row:

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence, temperature 0.76 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.023 [-0.030, -0.001] | -0.030 [-0.042, -0.009] | -0.005 [-0.009, +0.000] | -0.018 [-0.031, -0.004] |
| plain, stated confidence, isotonic | -0.040 [-0.119, +0.044] | +0.040 [-0.044, +0.119] | -0.056 [-0.137, -0.023] | -0.065 [-0.140, -0.018] | -0.004 [-0.009, +0.001] | -0.021 [-0.033, -0.008] |

Prompt chosen on the training half: `plain` (`plain` 0.599).

## pointwise-reference

1980 judgments per prompt over 500 issues; resolved in 11%.

### All issues, stated confidence

| Prompt | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain | 0.524 [0.495, 0.553] | 0.350 [0.280, 0.431] | 0.255 [0.232, 0.277] | 0.259 [0.236, 0.280] | 0.183 [0.173, 0.192] | 0.528 [0.504, 0.552] |

- `plain` answered PASS in 57% of calls; 0 replies could not be read and 0 stated no confidence, which counts as certain.

### Held-out issues (1003 judgments, 254 issues)

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence | 0.554 [0.510, 0.594] | 0.288 [0.194, 0.400] | 0.239 [0.209, 0.272] | 0.242 [0.211, 0.275] | 0.173 [0.160, 0.187] | 0.505 [0.473, 0.538] |
| plain, stated confidence, temperature 1.02 | 0.554 [0.510, 0.594] | 0.288 [0.194, 0.400] | 0.237 [0.206, 0.270] | 0.244 [0.213, 0.276] | 0.173 [0.160, 0.186] | 0.506 [0.474, 0.538] |
| plain, stated confidence, isotonic | 0.891 [0.858, 0.922] | 0.319 [0.250, 0.385] | 0.013 [0.003, 0.045] | 0.013 [0.003, 0.045] | 0.091 [0.069, 0.115] | 0.304 [0.244, 0.372] |

Change against the first row:

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence, temperature 1.02 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.002 [-0.007, +0.001] | +0.001 [+0.001, +0.001] | -0.000 [-0.000, +0.000] | +0.001 [+0.000, +0.001] |
| plain, stated confidence, isotonic | +0.337 [+0.280, +0.400] | +0.031 [-0.052, +0.118] | -0.226 [-0.258, -0.166] | -0.229 [-0.260, -0.169] | -0.082 [-0.105, -0.061] | -0.201 [-0.257, -0.142] |

Prompt chosen on the training half: `plain` (`plain` 0.492).

## pointwise-rubric

1980 judgments per prompt over 500 issues; resolved in 11%.

### All issues, stated confidence

| Prompt | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain | 0.524 [0.495, 0.553] | 0.350 [0.280, 0.431] | 0.255 [0.232, 0.277] | 0.259 [0.236, 0.280] | 0.183 [0.173, 0.192] | 0.528 [0.504, 0.552] |

- `plain` answered PASS in 57% of calls; 0 replies could not be read and 0 stated no confidence, which counts as certain.

### Held-out issues (1003 judgments, 254 issues)

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence | 0.554 [0.510, 0.594] | 0.288 [0.194, 0.400] | 0.239 [0.209, 0.272] | 0.242 [0.211, 0.275] | 0.173 [0.160, 0.187] | 0.505 [0.473, 0.538] |
| plain, stated confidence, temperature 1.02 | 0.554 [0.510, 0.594] | 0.288 [0.194, 0.400] | 0.237 [0.206, 0.270] | 0.244 [0.213, 0.276] | 0.173 [0.160, 0.186] | 0.506 [0.474, 0.538] |
| plain, stated confidence, isotonic | 0.891 [0.858, 0.922] | 0.319 [0.250, 0.385] | 0.013 [0.003, 0.045] | 0.013 [0.003, 0.045] | 0.091 [0.069, 0.115] | 0.304 [0.244, 0.372] |

Change against the first row:

| Method | Accuracy | Misranking | Confidence ECE | Probability ECE | Brier | Log loss |
|---|---|---|---|---|---|---|
| plain, stated confidence, temperature 1.02 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.002 [-0.007, +0.001] | +0.001 [+0.001, +0.001] | -0.000 [-0.000, +0.000] | +0.001 [+0.000, +0.001] |
| plain, stated confidence, isotonic | +0.337 [+0.280, +0.400] | +0.031 [-0.052, +0.118] | -0.226 [-0.258, -0.166] | -0.229 [-0.260, -0.169] | -0.082 [-0.105, -0.061] | -0.201 [-0.257, -0.142] |

Prompt chosen on the training half: `plain` (`plain` 0.492).

## Reading the tables

- **Misranking**, pointwise: over pairs of a resolved and an unresolved run of the same issue,
  the share where the unresolved run scores higher. A tie counts half. Pairwise: the share of
  pairs judged the wrong way.
- **Confidence ECE**: gap between the judge's confidence and how often its verdict was right,
  weighted over 10 bins. **Probability ECE**: the same for the judged probability of "resolved".
- **Change** is the method minus the first row on the same resamples. An interval that excludes
  0 is a difference larger than the sampling error over issues.
- Accuracy is higher-is-better. Every other column is lower-is-better.
