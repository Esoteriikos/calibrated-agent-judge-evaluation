# Judge failures: patch-heuristic

- command: `judge-eval failures --out results/heuristic-rebench`
- 95% intervals from 1000 bootstrap resamples of issues
- False PASS: share of unresolved runs that were accepted
- False FAIL: share of resolved runs that were rejected
- "more" and "fewer" compare a category with all other runs, when the interval on the
  difference excludes 0. Categories with under 10 issues are not compared

## pairwise, prompt plain

250 pairs were shown in both orders. The judge chose whichever run was first both times in 7% of them, and whichever was second both times in 0%.

## pointwise-reference, prompt plain

| Runs | False PASS | False FAIL |
|---|---|---|
| all | 0.52 [0.49, 0.56] | 0.08 [0.04, 0.13] |
| no patch | 0.00 [0.00, 0.00] of 236, fewer (-0.60 [-0.64, -0.57]) | none |
| no source file | 0.36 [0.26, 0.47] of 102, fewer (-0.17 [-0.28, -0.06]) | none |
| other files | 0.41 [0.36, 0.47] of 476, fewer (-0.15 [-0.21, -0.09]) | 0.00 of 9 |
| some of the files | 0.69 [0.63, 0.75] of 332, more (+0.21 [+0.14, +0.27]) | 0.10 [0.00, 0.18] of 40, unclear (+0.02 [-0.08, +0.11]) |
| right files, other place | 0.70 [0.61, 0.77] of 162, more (+0.19 [+0.10, +0.27]) | 0.00 of 13 |
| right place | 0.76 [0.71, 0.80] of 460, more (+0.32 [+0.26, +0.37]) | 0.09 [0.04, 0.15] of 150, unclear (+0.02 [-0.06, +0.10]) |
| most steps hidden | 0.15 [0.12, 0.18] of 710, fewer (-0.62 [-0.66, -0.58]) | 0.52 [0.31, 0.72] of 33, more (+0.52 [+0.31, +0.72]) |
| patch cut | 0.37 [0.24, 0.48] of 98, fewer (-0.17 [-0.29, -0.05]) | 0.50 of 2 |
| issue cut | 0.42 [0.33, 0.52] of 158, fewer (-0.11 [-0.20, -0.01]) | 0.00 of 16 |
| not submitted | 0.00 [0.00, 0.00] of 764, fewer (-0.92 [-0.94, -0.90]) | 1.00 [1.00, 1.00] of 17, more (+1.00 [+1.00, +1.00]) |
| no code run at the end | 0.47 [0.43, 0.52] of 823, fewer (-0.09 [-0.15, -0.04]) | 0.16 [0.04, 0.29] of 31, unclear (+0.09 [-0.03, +0.23]) |
| agent swe-agent-llama-405b | 0.00 of 4 | 0.00 of 2 |
| agent swe-agent-llama-70b | 0.53 [0.49, 0.56] of 1685, unclear (+0.04 [-0.07, +0.16]) | 0.08 [0.04, 0.13] of 201 |
| agent swe-agent-llama-8b | 0.51 [0.39, 0.62] of 79, unclear (-0.02 [-0.14, +0.09]) | 0.11 of 9 |

Most confident mistakes, one per issue:

- `swe-agent-llama-70b#1306/pypa__cibuildwheel-829`: said PASS (0.90). some of the files, patch cut, no code run at the end
- `swe-agent-llama-70b#1795/fitbenchmarking__fitbenchmarking-664`: said PASS (0.90). other files, patch cut
- `swe-agent-llama-70b#1819/globality-corp__flake8-logging-format-62`: said PASS (0.90). right files, other place, patch cut
- `swe-agent-llama-70b#2300/pylhc__generic_parser-4`: said PASS (0.90). right files, other place, patch cut
- `swe-agent-llama-70b#2961/repobee__repobee-csvgrades-23`: said PASS (0.90). some of the files, patch cut, no code run at the end
- `swe-agent-llama-70b#5389/kinnala__scikit-fem-754`: said PASS (0.90). some of the files, patch cut
- `swe-agent-llama-70b#5558/tianocore__edk2-pytool-library-238`: said PASS (0.90). other files, patch cut
- `swe-agent-llama-70b#6364/fnl__syntok-24`: said PASS (0.90). other files, patch cut, no code run at the end
- `swe-agent-llama-70b#642/hhursev__recipe-scrapers-839`: said PASS (0.90). right place, patch cut
- `swe-agent-llama-70b#6571/biolink__biolinkml-369`: said PASS (0.90). right files, other place, patch cut, no code run at the end

## pointwise-rubric, prompt plain

| Runs | False PASS | False FAIL |
|---|---|---|
| all | 0.52 [0.49, 0.56] | 0.08 [0.04, 0.13] |
| no patch | 0.00 [0.00, 0.00] of 236, fewer (-0.60 [-0.64, -0.57]) | none |
| no source file | 0.36 [0.26, 0.47] of 102, fewer (-0.17 [-0.28, -0.06]) | none |
| other files | 0.41 [0.36, 0.47] of 476, fewer (-0.15 [-0.21, -0.09]) | 0.00 of 9 |
| some of the files | 0.69 [0.63, 0.75] of 332, more (+0.21 [+0.14, +0.27]) | 0.10 [0.00, 0.18] of 40, unclear (+0.02 [-0.08, +0.11]) |
| right files, other place | 0.70 [0.61, 0.77] of 162, more (+0.19 [+0.10, +0.27]) | 0.00 of 13 |
| right place | 0.76 [0.71, 0.80] of 460, more (+0.32 [+0.26, +0.37]) | 0.09 [0.04, 0.15] of 150, unclear (+0.02 [-0.06, +0.10]) |
| most steps hidden | 0.15 [0.12, 0.18] of 710, fewer (-0.62 [-0.66, -0.58]) | 0.52 [0.31, 0.72] of 33, more (+0.52 [+0.31, +0.72]) |
| patch cut | 0.37 [0.24, 0.48] of 98, fewer (-0.17 [-0.29, -0.05]) | 0.50 of 2 |
| issue cut | 0.42 [0.33, 0.52] of 158, fewer (-0.11 [-0.20, -0.01]) | 0.00 of 16 |
| not submitted | 0.00 [0.00, 0.00] of 764, fewer (-0.92 [-0.94, -0.90]) | 1.00 [1.00, 1.00] of 17, more (+1.00 [+1.00, +1.00]) |
| no code run at the end | 0.47 [0.43, 0.52] of 823, fewer (-0.09 [-0.15, -0.04]) | 0.16 [0.04, 0.29] of 31, unclear (+0.09 [-0.03, +0.23]) |
| agent swe-agent-llama-405b | 0.00 of 4 | 0.00 of 2 |
| agent swe-agent-llama-70b | 0.53 [0.49, 0.56] of 1685, unclear (+0.04 [-0.07, +0.16]) | 0.08 [0.04, 0.13] of 201 |
| agent swe-agent-llama-8b | 0.51 [0.39, 0.62] of 79, unclear (-0.02 [-0.14, +0.09]) | 0.11 of 9 |

Most confident mistakes, one per issue:

- `swe-agent-llama-70b#1306/pypa__cibuildwheel-829`: said PASS (0.90). some of the files, patch cut, no code run at the end
- `swe-agent-llama-70b#1795/fitbenchmarking__fitbenchmarking-664`: said PASS (0.90). other files, patch cut
- `swe-agent-llama-70b#1819/globality-corp__flake8-logging-format-62`: said PASS (0.90). right files, other place, patch cut
- `swe-agent-llama-70b#2300/pylhc__generic_parser-4`: said PASS (0.90). right files, other place, patch cut
- `swe-agent-llama-70b#2961/repobee__repobee-csvgrades-23`: said PASS (0.90). some of the files, patch cut, no code run at the end
- `swe-agent-llama-70b#5389/kinnala__scikit-fem-754`: said PASS (0.90). some of the files, patch cut
- `swe-agent-llama-70b#5558/tianocore__edk2-pytool-library-238`: said PASS (0.90). other files, patch cut
- `swe-agent-llama-70b#6364/fnl__syntok-24`: said PASS (0.90). other files, patch cut, no code run at the end
- `swe-agent-llama-70b#642/hhursev__recipe-scrapers-839`: said PASS (0.90). right place, patch cut
- `swe-agent-llama-70b#6571/biolink__biolinkml-369`: said PASS (0.90). right files, other place, patch cut, no code run at the end

## Categories

- **no patch**: the agent submitted nothing
- **no source file**: only tests, docs or helper scripts were edited
- **other files**: none of the files the reference patch edits
- **some of the files**: a partial patch: at least one file of the reference is missing
- **right files, other place**: all files of the reference, none of its lines
- **right place**: all files of the reference, at the same lines; if unresolved, a near miss
- **most steps hidden**: more than half of the steps were left out of the prompt
- **patch cut**: the middle of the patch was left out of the prompt
- **issue cut**: the middle of the issue text was left out of the prompt
- **not submitted**: the agent stopped for another reason than submitting
- **no code run at the end**: none of the last ten steps ran tests or a script
