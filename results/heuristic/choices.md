# Design choices: patch-heuristic

- command: `judge-eval compare --out results/heuristic --fit-on results/heuristic-rebench`
- 5-fold cross-fitting by issue, 95% intervals from 1000 bootstrap resamples of issues
- lower is better in every column

## pairwise

271 pairs on 140 issues.

| Method | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| one order, uncalibrated | 0.691 [0.683, 0.700] | 0.031 [0.008, 0.095] | 0.461 [0.395, 0.533] |
| one order, temperature | 0.703 [0.688, 0.719] | 0.051 [0.026, 0.123] | 0.461 [0.395, 0.533] |
| one order, slope and offset | 0.710 [0.692, 0.728] | 0.059 [0.031, 0.136] | 0.513 [0.442, 0.584] |
| both orders averaged, temperature | 0.703 [0.688, 0.719] | 0.051 [0.026, 0.123] | 0.461 [0.395, 0.533] |
| difference of two single-run scores | 0.702 [0.688, 0.716] | 0.050 [0.021, 0.118] | 0.461 [0.395, 0.533] |

| Choice | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| Temperature instead of nothing | +0.012 [+0.002, +0.023] worse | +0.021 [-0.002, +0.058] unclear | +0.000 [+0.000, +0.000] same |
| An offset for position bias | +0.007 [-0.002, +0.016] unclear | +0.007 [-0.070, +0.081] unclear | +0.052 [-0.021, +0.129] unclear |
| Asking in both orders | -0.000 [-0.000, +0.000] same | +0.000 [-0.000, +0.000] same | +0.000 [+0.000, +0.000] same |
| Comparing two runs in one prompt | +0.002 [-0.002, +0.006] unclear | +0.002 [-0.018, +0.026] unclear | +0.000 [+0.000, +0.000] same |

## pointwise-reference

1450 runs on 500 issues.

| Method | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| judge, uncalibrated | 0.688 [0.680, 0.698] | 0.158 [0.131, 0.189] | 0.461 [0.388, 0.536] |
| judge, temperature | 0.691 [0.684, 0.700] | 0.161 [0.135, 0.195] | 0.461 [0.388, 0.536] |
| judge, slope and offset | 0.629 [0.604, 0.656] | 0.046 [0.026, 0.076] | 0.539 [0.464, 0.612] |
| judge, isotonic | 0.640 [0.618, 0.663] | 0.001 [0.000, 0.036] | 0.500 [0.500, 0.500] |
| run features only | 0.615 [0.589, 0.644] | 0.024 [0.019, 0.055] | 0.594 [0.515, 0.670] |
| judge and run features | 0.616 [0.590, 0.645] | 0.027 [0.019, 0.057] | 0.587 [0.511, 0.660] |
| judge and run features, order learned within issues | 0.641 [0.619, 0.663] | 0.005 [0.003, 0.040] | 0.339 [0.277, 0.403] |
| agent's name only | 0.630 [0.607, 0.654] | 0.005 [0.006, 0.040] | 0.229 [0.169, 0.287] |
| judge, slope and offset, fitted without this agent | 0.653 [0.625, 0.684] | 0.028 [0.022, 0.064] | n/a |
| run features only, fitted without this agent | 0.694 [0.657, 0.734] | 0.084 [0.079, 0.119] | n/a |
| judge and run features, fitted without this agent | 0.695 [0.657, 0.735] | 0.092 [0.081, 0.123] | n/a |
| judge and run features, order learned within issues, fitted without this agent | 0.678 [0.648, 0.707] | 0.113 [0.104, 0.137] | n/a |
| judge, slope and offset, fitted on the other benchmark | 1.314 [1.258, 1.371] | 0.511 [0.479, 0.544] | 0.461 [0.388, 0.536] |
| run features only, fitted on the other benchmark | 1.216 [1.164, 1.269] | 0.486 [0.455, 0.516] | 0.616 [0.547, 0.683] |
| judge and run features, fitted on the other benchmark | 1.215 [1.164, 1.268] | 0.486 [0.455, 0.516] | 0.616 [0.547, 0.683] |
| judge and run features, order learned within issues, fitted on the other benchmark | 1.276 [1.219, 1.329] | 0.503 [0.472, 0.534] | 0.631 [0.568, 0.695] |

| Choice | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| Temperature instead of nothing | +0.003 [+0.000, +0.005] worse | +0.003 [-0.014, +0.018] unclear | +0.000 [+0.000, +0.000] same |
| An offset next to the temperature | -0.063 [-0.086, -0.036] better | -0.115 [-0.145, -0.074] better | +0.077 [-0.072, +0.224] unclear |
| Isotonic instead of a line | +0.011 [-0.001, +0.024] unclear | -0.045 [-0.066, -0.008] better | -0.039 [-0.112, +0.036] unclear |
| Run features next to the judge | -0.013 [-0.027, -0.001] better | -0.019 [-0.040, +0.017] unclear | +0.048 [-0.016, +0.110] unclear |
| The judge next to run features | +0.001 [-0.000, +0.002] unclear | +0.002 [-0.007, +0.012] unclear | -0.007 [-0.023, +0.005] unclear |
| Learning the order within issues | +0.025 [+0.010, +0.041] worse | -0.022 [-0.045, +0.004] unclear | -0.247 [-0.365, -0.133] better |
| The within-issue order, not the judge alone | -0.048 [-0.064, -0.030] better | -0.153 [-0.176, -0.099] better | -0.122 [-0.212, -0.025] better |
| The within-issue order, not the agent's name | +0.011 [+0.006, +0.017] worse | +0.000 [-0.018, +0.008] unclear | +0.111 [+0.047, +0.175] worse |
| Moving to an agent it never saw: judge, slope and offset | +0.025 [+0.019, +0.031] worse | -0.018 [-0.042, +0.024] unclear | n/a not compared |
| Moving to an agent it never saw: run features only | +0.080 [+0.066, +0.094] worse | +0.060 [+0.038, +0.087] worse | n/a not compared |
| Moving to an agent it never saw: judge and run features | +0.079 [+0.066, +0.094] worse | +0.066 [+0.039, +0.088] worse | n/a not compared |
| Moving to an agent it never saw: judge and run features, order learned within issues | +0.037 [+0.028, +0.048] worse | +0.108 [+0.081, +0.124] worse | n/a not compared |
| Moving from another benchmark: judge, slope and offset | +0.685 [+0.600, +0.767] worse | +0.465 [+0.417, +0.499] worse | -0.077 [-0.224, +0.072] unclear |
| Moving from another benchmark: run features only | +0.601 [+0.527, +0.672] worse | +0.461 [+0.407, +0.486] worse | +0.022 [-0.021, +0.065] unclear |
| Moving from another benchmark: judge and run features | +0.600 [+0.526, +0.671] worse | +0.459 [+0.405, +0.484] worse | +0.030 [-0.013, +0.073] unclear |
| Moving from another benchmark: judge and run features, order learned within issues | +0.635 [+0.558, +0.709] worse | +0.498 [+0.435, +0.506] worse | +0.292 [+0.182, +0.407] worse |

The judge alone has slope -0.36 per standard deviation.
It is negative: this judge scores failed runs higher, so a fit reverses it.

Weight of one standard deviation of each input, fitted on all issues:

| Input | Over all runs | Within issues |
|---|---|---|
| judge | +0.04 | +0.01 |
| has a patch | +0.00 | +0.00 |
| edits source files | +0.21 | +0.00 |
| log changed lines | -0.46 | +0.22 |
| log files changed | -0.10 | -0.20 |
| edits tests too | +0.06 | +0.03 |
| submitted | +0.00 | +0.00 |
| log steps | -0.21 | +0.43 |
| ran code late | +0.09 | +0.26 |

## pointwise-rubric

1450 runs on 500 issues.

| Method | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| judge, uncalibrated | 0.688 [0.680, 0.698] | 0.158 [0.131, 0.189] | 0.461 [0.388, 0.536] |
| judge, temperature | 0.691 [0.684, 0.700] | 0.161 [0.135, 0.195] | 0.461 [0.388, 0.536] |
| judge, slope and offset | 0.629 [0.604, 0.656] | 0.046 [0.026, 0.076] | 0.539 [0.464, 0.612] |
| judge, isotonic | 0.640 [0.618, 0.663] | 0.001 [0.000, 0.036] | 0.500 [0.500, 0.500] |
| run features only | 0.615 [0.589, 0.644] | 0.024 [0.019, 0.055] | 0.594 [0.515, 0.670] |
| judge and run features | 0.616 [0.590, 0.645] | 0.027 [0.019, 0.057] | 0.587 [0.511, 0.660] |
| judge and run features, order learned within issues | 0.641 [0.619, 0.663] | 0.005 [0.003, 0.040] | 0.339 [0.277, 0.403] |
| agent's name only | 0.630 [0.607, 0.654] | 0.005 [0.006, 0.040] | 0.229 [0.169, 0.287] |
| judge, slope and offset, fitted without this agent | 0.653 [0.625, 0.684] | 0.028 [0.022, 0.064] | n/a |
| run features only, fitted without this agent | 0.694 [0.657, 0.734] | 0.084 [0.079, 0.119] | n/a |
| judge and run features, fitted without this agent | 0.695 [0.657, 0.735] | 0.092 [0.081, 0.123] | n/a |
| judge and run features, order learned within issues, fitted without this agent | 0.678 [0.648, 0.707] | 0.113 [0.104, 0.137] | n/a |
| judge, slope and offset, fitted on the other benchmark | 1.314 [1.258, 1.371] | 0.511 [0.479, 0.544] | 0.461 [0.388, 0.536] |
| run features only, fitted on the other benchmark | 1.216 [1.164, 1.269] | 0.486 [0.455, 0.516] | 0.616 [0.547, 0.683] |
| judge and run features, fitted on the other benchmark | 1.215 [1.164, 1.268] | 0.486 [0.455, 0.516] | 0.616 [0.547, 0.683] |
| judge and run features, order learned within issues, fitted on the other benchmark | 1.276 [1.219, 1.329] | 0.503 [0.472, 0.534] | 0.631 [0.568, 0.695] |

| Choice | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| Temperature instead of nothing | +0.003 [+0.000, +0.005] worse | +0.003 [-0.014, +0.018] unclear | +0.000 [+0.000, +0.000] same |
| An offset next to the temperature | -0.063 [-0.086, -0.036] better | -0.115 [-0.145, -0.074] better | +0.077 [-0.072, +0.224] unclear |
| Isotonic instead of a line | +0.011 [-0.001, +0.024] unclear | -0.045 [-0.066, -0.008] better | -0.039 [-0.112, +0.036] unclear |
| Run features next to the judge | -0.013 [-0.027, -0.001] better | -0.019 [-0.040, +0.017] unclear | +0.048 [-0.016, +0.110] unclear |
| The judge next to run features | +0.001 [-0.000, +0.002] unclear | +0.002 [-0.007, +0.012] unclear | -0.007 [-0.023, +0.005] unclear |
| Learning the order within issues | +0.025 [+0.010, +0.041] worse | -0.022 [-0.045, +0.004] unclear | -0.247 [-0.365, -0.133] better |
| The within-issue order, not the judge alone | -0.048 [-0.064, -0.030] better | -0.153 [-0.176, -0.099] better | -0.122 [-0.212, -0.025] better |
| The within-issue order, not the agent's name | +0.011 [+0.006, +0.017] worse | +0.000 [-0.018, +0.008] unclear | +0.111 [+0.047, +0.175] worse |
| Moving to an agent it never saw: judge, slope and offset | +0.025 [+0.019, +0.031] worse | -0.018 [-0.042, +0.024] unclear | n/a not compared |
| Moving to an agent it never saw: run features only | +0.080 [+0.066, +0.094] worse | +0.060 [+0.038, +0.087] worse | n/a not compared |
| Moving to an agent it never saw: judge and run features | +0.079 [+0.066, +0.094] worse | +0.066 [+0.039, +0.088] worse | n/a not compared |
| Moving to an agent it never saw: judge and run features, order learned within issues | +0.037 [+0.028, +0.048] worse | +0.108 [+0.081, +0.124] worse | n/a not compared |
| Moving from another benchmark: judge, slope and offset | +0.685 [+0.600, +0.767] worse | +0.465 [+0.417, +0.499] worse | -0.077 [-0.224, +0.072] unclear |
| Moving from another benchmark: run features only | +0.601 [+0.527, +0.672] worse | +0.461 [+0.407, +0.486] worse | +0.022 [-0.021, +0.065] unclear |
| Moving from another benchmark: judge and run features | +0.600 [+0.526, +0.671] worse | +0.459 [+0.405, +0.484] worse | +0.030 [-0.013, +0.073] unclear |
| Moving from another benchmark: judge and run features, order learned within issues | +0.635 [+0.558, +0.709] worse | +0.498 [+0.435, +0.506] worse | +0.292 [+0.182, +0.407] worse |

The judge alone has slope -0.36 per standard deviation.
It is negative: this judge scores failed runs higher, so a fit reverses it.

Weight of one standard deviation of each input, fitted on all issues:

| Input | Over all runs | Within issues |
|---|---|---|
| judge | +0.04 | +0.01 |
| has a patch | +0.00 | +0.00 |
| edits source files | +0.21 | +0.00 |
| log changed lines | -0.46 | +0.22 |
| log files changed | -0.10 | -0.20 |
| edits tests too | +0.06 | +0.03 |
| submitted | +0.00 | +0.00 |
| log steps | -0.21 | +0.43 |
| ran code late | +0.09 | +0.26 |

A choice is better or worse when its interval excludes 0. About one comparison in 20
does so by chance. The intervals cover which issues were drawn, not the refitting of
the calibration on each resample. Resampling adds noise to every bin, so an interval on
calibration error can lie above its value.
