# Design choices: patch-heuristic

- command: `judge-eval compare --out results/heuristic-rebench --fit-on results/heuristic`
- 5-fold cross-fitting by issue, 95% intervals from 1000 bootstrap resamples of issues
- lower is better in every column

## pairwise

250 pairs on 72 issues.

| Method | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| one order, uncalibrated | 0.558 [0.505, 0.610] | 0.056 [0.034, 0.129] | 0.350 [0.273, 0.428] |
| one order, temperature | 0.548 [0.476, 0.623] | 0.043 [0.028, 0.117] | 0.350 [0.273, 0.428] |
| one order, slope and offset | 0.548 [0.474, 0.619] | 0.104 [0.066, 0.180] | 0.320 [0.244, 0.402] |
| both orders averaged, temperature | 0.548 [0.476, 0.623] | 0.043 [0.028, 0.117] | 0.350 [0.273, 0.428] |
| difference of two single-run scores | 0.565 [0.495, 0.644] | 0.047 [0.038, 0.127] | 0.350 [0.273, 0.428] |

| Choice | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| Temperature instead of nothing | -0.010 [-0.032, +0.016] unclear | -0.013 [-0.041, +0.031] unclear | +0.000 [+0.000, +0.000] same |
| An offset for position bias | -0.000 [-0.022, +0.022] unclear | +0.061 [-0.004, +0.119] unclear | -0.030 [-0.114, +0.056] unclear |
| Asking in both orders | +0.000 [-0.000, +0.000] same | +0.000 [-0.000, +0.000] same | +0.000 [+0.000, +0.000] same |
| Comparing two runs in one prompt | -0.017 [-0.050, +0.005] unclear | -0.004 [-0.046, +0.015] unclear | +0.000 [+0.000, +0.000] same |

## pointwise-reference

1980 runs on 500 issues.

| Method | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| judge, uncalibrated | 0.528 [0.504, 0.552] | 0.236 [0.213, 0.258] | 0.350 [0.280, 0.431] |
| judge, temperature | 0.529 [0.503, 0.554] | 0.250 [0.226, 0.271] | 0.350 [0.280, 0.431] |
| judge, slope and offset | 0.318 [0.276, 0.361] | 0.057 [0.042, 0.075] | 0.350 [0.280, 0.431] |
| judge, isotonic | 0.305 [0.264, 0.347] | 0.001 [0.002, 0.024] | 0.342 [0.293, 0.393] |
| run features only | 0.274 [0.237, 0.312] | 0.010 [0.012, 0.031] | 0.268 [0.197, 0.343] |
| judge and run features | 0.274 [0.237, 0.312] | 0.011 [0.012, 0.032] | 0.268 [0.197, 0.343] |
| judge and run features, order learned within issues | 0.281 [0.244, 0.319] | 0.025 [0.019, 0.045] | 0.280 [0.213, 0.354] |
| agent's name only | 0.345 [0.301, 0.393] | 0.039 [0.018, 0.062] | 0.520 [0.491, 0.552] |
| judge, slope and offset, fitted without this agent | 0.317 [0.277, 0.360] | 0.032 [0.020, 0.050] | n/a |
| run features only, fitted without this agent | 0.298 [0.254, 0.345] | 0.024 [0.020, 0.042] | n/a |
| judge and run features, fitted without this agent | 0.297 [0.253, 0.345] | 0.023 [0.020, 0.042] | n/a |
| judge and run features, order learned within issues, fitted without this agent | 0.348 [0.291, 0.414] | 0.025 [0.022, 0.046] | n/a |
| judge, slope and offset, fitted on the other benchmark | 2.475 [2.362, 2.590] | 0.672 [0.645, 0.697] | 0.650 [0.569, 0.720] |
| run features only, fitted on the other benchmark | 0.767 [0.732, 0.804] | 0.271 [0.241, 0.298] | 0.276 [0.207, 0.346] |
| judge and run features, fitted on the other benchmark | 0.718 [0.682, 0.755] | 0.203 [0.176, 0.232] | 0.268 [0.201, 0.336] |
| judge and run features, order learned within issues, fitted on the other benchmark | 1.002 [0.988, 1.016] | 0.551 [0.528, 0.571] | 0.492 [0.403, 0.586] |

| Choice | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| Temperature instead of nothing | +0.000 [-0.001, +0.002] unclear | +0.014 [+0.002, +0.027] worse | +0.000 [+0.000, +0.000] same |
| An offset next to the temperature | -0.211 [-0.249, -0.169] better | -0.192 [-0.221, -0.158] better | +0.000 [+0.000, +0.000] same |
| Isotonic instead of a line | -0.013 [-0.019, -0.008] better | -0.057 [-0.066, -0.028] better | -0.008 [-0.066, +0.047] unclear |
| Run features next to the judge | -0.044 [-0.061, -0.026] better | -0.046 [-0.054, -0.019] better | -0.082 [-0.181, +0.012] unclear |
| The judge next to run features | +0.000 [-0.000, +0.001] unclear | +0.001 [-0.003, +0.005] unclear | +0.000 [+0.000, +0.000] same |
| Learning the order within issues | +0.007 [+0.001, +0.014] worse | +0.014 [-0.005, +0.025] unclear | +0.012 [-0.035, +0.059] unclear |
| The within-issue order, not the judge alone | -0.247 [-0.283, -0.210] better | -0.211 [-0.232, -0.173] better | -0.070 [-0.160, +0.014] unclear |
| The within-issue order, not the agent's name | -0.064 [-0.084, -0.045] better | -0.014 [-0.033, +0.016] unclear | -0.240 [-0.315, -0.154] better |
| Moving to an agent it never saw: judge, slope and offset | -0.001 [-0.010, +0.008] unclear | -0.025 [-0.042, -0.006] better | n/a not compared |
| Moving to an agent it never saw: run features only | +0.024 [+0.010, +0.038] worse | +0.014 [-0.004, +0.023] unclear | n/a not compared |
| Moving to an agent it never saw: judge and run features | +0.024 [+0.009, +0.038] worse | +0.012 [-0.005, +0.022] unclear | n/a not compared |
| Moving to an agent it never saw: judge and run features, order learned within issues | +0.066 [+0.032, +0.108] worse | -0.001 [-0.015, +0.019] unclear | n/a not compared |
| Moving from another benchmark: judge, slope and offset | +2.157 [+2.017, +2.293] worse | +0.614 [+0.578, +0.649] worse | +0.300 [+0.137, +0.441] worse |
| Moving from another benchmark: run features only | +0.494 [+0.440, +0.545] worse | +0.261 [+0.219, +0.275] worse | +0.008 [-0.041, +0.049] unclear |
| Moving from another benchmark: judge and run features | +0.444 [+0.392, +0.495] worse | +0.192 [+0.150, +0.209] worse | +0.000 [-0.048, +0.038] unclear |
| Moving from another benchmark: judge and run features, order learned within issues | +0.721 [+0.670, +0.772] worse | +0.525 [+0.488, +0.545] worse | +0.212 [+0.097, +0.330] worse |

The judge alone has slope +0.84 per standard deviation.

Weight of one standard deviation of each input, fitted on all issues:

| Input | Over all runs | Within issues |
|---|---|---|
| judge | +0.18 | +0.34 |
| has a patch | +0.72 | +0.53 |
| edits source files | +1.38 | +0.79 |
| log changed lines | -0.56 | -0.26 |
| log files changed | -0.42 | -0.31 |
| edits tests too | +0.22 | +0.43 |
| submitted | +0.33 | +0.45 |
| log steps | -0.40 | -0.36 |
| ran code late | +0.84 | +0.53 |

## pointwise-rubric

1980 runs on 500 issues.

| Method | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| judge, uncalibrated | 0.528 [0.504, 0.552] | 0.236 [0.213, 0.258] | 0.350 [0.280, 0.431] |
| judge, temperature | 0.529 [0.503, 0.554] | 0.250 [0.226, 0.271] | 0.350 [0.280, 0.431] |
| judge, slope and offset | 0.318 [0.276, 0.361] | 0.057 [0.042, 0.075] | 0.350 [0.280, 0.431] |
| judge, isotonic | 0.305 [0.264, 0.347] | 0.001 [0.002, 0.024] | 0.342 [0.293, 0.393] |
| run features only | 0.274 [0.237, 0.312] | 0.010 [0.012, 0.031] | 0.268 [0.197, 0.343] |
| judge and run features | 0.274 [0.237, 0.312] | 0.011 [0.012, 0.032] | 0.268 [0.197, 0.343] |
| judge and run features, order learned within issues | 0.281 [0.244, 0.319] | 0.025 [0.019, 0.045] | 0.280 [0.213, 0.354] |
| agent's name only | 0.345 [0.301, 0.393] | 0.039 [0.018, 0.062] | 0.520 [0.491, 0.552] |
| judge, slope and offset, fitted without this agent | 0.317 [0.277, 0.360] | 0.032 [0.020, 0.050] | n/a |
| run features only, fitted without this agent | 0.298 [0.254, 0.345] | 0.024 [0.020, 0.042] | n/a |
| judge and run features, fitted without this agent | 0.297 [0.253, 0.345] | 0.023 [0.020, 0.042] | n/a |
| judge and run features, order learned within issues, fitted without this agent | 0.348 [0.291, 0.414] | 0.025 [0.022, 0.046] | n/a |
| judge, slope and offset, fitted on the other benchmark | 2.475 [2.362, 2.590] | 0.672 [0.645, 0.697] | 0.650 [0.569, 0.720] |
| run features only, fitted on the other benchmark | 0.767 [0.732, 0.804] | 0.271 [0.241, 0.298] | 0.276 [0.207, 0.346] |
| judge and run features, fitted on the other benchmark | 0.718 [0.682, 0.755] | 0.203 [0.176, 0.232] | 0.268 [0.201, 0.336] |
| judge and run features, order learned within issues, fitted on the other benchmark | 1.002 [0.988, 1.016] | 0.551 [0.528, 0.571] | 0.492 [0.403, 0.586] |

| Choice | Log loss | Confidence ECE | Misranking |
|---|---|---|---|
| Temperature instead of nothing | +0.000 [-0.001, +0.002] unclear | +0.014 [+0.002, +0.027] worse | +0.000 [+0.000, +0.000] same |
| An offset next to the temperature | -0.211 [-0.249, -0.169] better | -0.192 [-0.221, -0.158] better | +0.000 [+0.000, +0.000] same |
| Isotonic instead of a line | -0.013 [-0.019, -0.008] better | -0.057 [-0.066, -0.028] better | -0.008 [-0.066, +0.047] unclear |
| Run features next to the judge | -0.044 [-0.061, -0.026] better | -0.046 [-0.054, -0.019] better | -0.082 [-0.181, +0.012] unclear |
| The judge next to run features | +0.000 [-0.000, +0.001] unclear | +0.001 [-0.003, +0.005] unclear | +0.000 [+0.000, +0.000] same |
| Learning the order within issues | +0.007 [+0.001, +0.014] worse | +0.014 [-0.005, +0.025] unclear | +0.012 [-0.035, +0.059] unclear |
| The within-issue order, not the judge alone | -0.247 [-0.283, -0.210] better | -0.211 [-0.232, -0.173] better | -0.070 [-0.160, +0.014] unclear |
| The within-issue order, not the agent's name | -0.064 [-0.084, -0.045] better | -0.014 [-0.033, +0.016] unclear | -0.240 [-0.315, -0.154] better |
| Moving to an agent it never saw: judge, slope and offset | -0.001 [-0.010, +0.008] unclear | -0.025 [-0.042, -0.006] better | n/a not compared |
| Moving to an agent it never saw: run features only | +0.024 [+0.010, +0.038] worse | +0.014 [-0.004, +0.023] unclear | n/a not compared |
| Moving to an agent it never saw: judge and run features | +0.024 [+0.009, +0.038] worse | +0.012 [-0.005, +0.022] unclear | n/a not compared |
| Moving to an agent it never saw: judge and run features, order learned within issues | +0.066 [+0.032, +0.108] worse | -0.001 [-0.015, +0.019] unclear | n/a not compared |
| Moving from another benchmark: judge, slope and offset | +2.157 [+2.017, +2.293] worse | +0.614 [+0.578, +0.649] worse | +0.300 [+0.137, +0.441] worse |
| Moving from another benchmark: run features only | +0.494 [+0.440, +0.545] worse | +0.261 [+0.219, +0.275] worse | +0.008 [-0.041, +0.049] unclear |
| Moving from another benchmark: judge and run features | +0.444 [+0.392, +0.495] worse | +0.192 [+0.150, +0.209] worse | +0.000 [-0.048, +0.038] unclear |
| Moving from another benchmark: judge and run features, order learned within issues | +0.721 [+0.670, +0.772] worse | +0.525 [+0.488, +0.545] worse | +0.212 [+0.097, +0.330] worse |

The judge alone has slope +0.84 per standard deviation.

Weight of one standard deviation of each input, fitted on all issues:

| Input | Over all runs | Within issues |
|---|---|---|
| judge | +0.18 | +0.34 |
| has a patch | +0.72 | +0.53 |
| edits source files | +1.38 | +0.79 |
| log changed lines | -0.56 | -0.26 |
| log files changed | -0.42 | -0.31 |
| edits tests too | +0.22 | +0.43 |
| submitted | +0.33 | +0.45 |
| log steps | -0.40 | -0.36 |
| ran code late | +0.84 | +0.53 |

A choice is better or worse when its interval excludes 0. About one comparison in 20
does so by chance. The intervals cover which issues were drawn, not the refitting of
the calibration on each resample. Resampling adds noise to every bin, so an interval on
calibration error can lie above its value.
