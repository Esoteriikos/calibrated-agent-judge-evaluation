# Judge failures: patch-heuristic

- command: `judge-eval failures --out results/heuristic`
- 95% intervals from 1000 bootstrap resamples of issues
- False PASS: share of unresolved runs that were accepted
- False FAIL: share of resolved runs that were rejected
- "more" and "fewer" compare a category with all other runs, when the interval on the
  difference excludes 0. Categories with under 10 issues are not compared

## pairwise, prompt plain

271 pairs were shown in both orders. The judge chose whichever run was first both times in 4% of them, and whichever was second both times in 0%.

## pointwise-reference, prompt plain

| Runs | False PASS | False FAIL |
|---|---|---|
| all | 1.00 [0.99, 1.00] | 0.00 [0.00, 0.00] |
| no source file | 0.00 of 2 | none |
| other files | 1.00 [1.00, 1.00] of 90, unclear (+0.01 [+0.00, +0.02]) | 0.00 [0.00, 0.00] of 33, unclear (+0.00 [+0.00, +0.00]) |
| some of the files | 1.00 [1.00, 1.00] of 98, unclear (+0.01 [+0.00, +0.02]) | 0.00 [0.00, 0.00] of 44, unclear (+0.00 [+0.00, +0.00]) |
| right files, other place | 1.00 [1.00, 1.00] of 57, unclear (+0.00 [+0.00, +0.01]) | 0.00 [0.00, 0.00] of 65, unclear (+0.00 [+0.00, +0.00]) |
| right place | 1.00 [1.00, 1.00] of 241, unclear (+0.01 [+0.00, +0.03]) | 0.00 [0.00, 0.00] of 820, unclear (+0.00 [+0.00, +0.00]) |
| most steps hidden | 1.00 [0.99, 1.00] of 326, unclear (+0.00 [+0.00, +0.01]) | 0.00 [0.00, 0.00] of 588, unclear (+0.00 [+0.00, +0.00]) |
| patch cut | 1.00 [1.00, 1.00] of 22, unclear (+0.00 [+0.00, +0.01]) | 0.00 [0.00, 0.00] of 11, unclear (+0.00 [+0.00, +0.00]) |
| issue cut | 1.00 [1.00, 1.00] of 65, unclear (+0.00 [+0.00, +0.02]) | 0.00 [0.00, 0.00] of 106, unclear (+0.00 [+0.00, +0.00]) |
| no code run at the end | 1.00 [1.00, 1.00] of 13, unclear (+0.00 [+0.00, +0.01]) | 0.00 [0.00, 0.00] of 12, unclear (+0.00 [+0.00, +0.00]) |
| agent claude-4.5-haiku-high | 1.00 [1.00, 1.00] of 160, unclear (+0.01 [+0.00, +0.02]) | 0.00 [0.00, 0.00] of 328, unclear (+0.00 [+0.00, +0.00]) |
| agent gpt-5-mini | 1.00 [0.98, 1.00] of 206, unclear (-0.00 [-0.00, +0.00]) | 0.00 [0.00, 0.00] of 277, unclear (+0.00 [+0.00, +0.00]) |
| agent gpt-5.2-high | 0.99 [0.97, 1.00] of 122, unclear (-0.01 [-0.02, +0.00]) | 0.00 [0.00, 0.00] of 357, unclear (+0.00 [+0.00, +0.00]) |

Most confident mistakes, one per issue:

- `gpt-5.2-high/pylint-dev__pylint-4551`: said PASS (0.85). some of the files, most steps hidden, patch cut
- `claude-4.5-haiku-high/django__django-16263`: said PASS (0.85). some of the files, most steps hidden, patch cut
- `gpt-5-mini/sympy__sympy-14248`: said PASS (0.84). right place, most steps hidden, patch cut
- `gpt-5.2-high/sphinx-doc__sphinx-10673`: said PASS (0.84). some of the files, most steps hidden, patch cut
- `claude-4.5-haiku-high/astropy__astropy-13398`: said PASS (0.79). some of the files, most steps hidden, issue cut
- `gpt-5.2-high/sphinx-doc__sphinx-7748`: said PASS (0.77). right place, most steps hidden, patch cut
- `gpt-5.2-high/django__django-14792`: said PASS (0.76). other files, most steps hidden, patch cut
- `claude-4.5-haiku-high/pytest-dev__pytest-5787`: said PASS (0.74). right place, most steps hidden, patch cut, issue cut
- `gpt-5.2-high/django__django-15022`: said PASS (0.71). right place, most steps hidden, patch cut
- `gpt-5.2-high/sphinx-doc__sphinx-7985`: said PASS (0.71). right place, most steps hidden, patch cut

## pointwise-rubric, prompt plain

| Runs | False PASS | False FAIL |
|---|---|---|
| all | 1.00 [0.99, 1.00] | 0.00 [0.00, 0.00] |
| no source file | 0.00 of 2 | none |
| other files | 1.00 [1.00, 1.00] of 90, unclear (+0.01 [+0.00, +0.02]) | 0.00 [0.00, 0.00] of 33, unclear (+0.00 [+0.00, +0.00]) |
| some of the files | 1.00 [1.00, 1.00] of 98, unclear (+0.01 [+0.00, +0.02]) | 0.00 [0.00, 0.00] of 44, unclear (+0.00 [+0.00, +0.00]) |
| right files, other place | 1.00 [1.00, 1.00] of 57, unclear (+0.00 [+0.00, +0.01]) | 0.00 [0.00, 0.00] of 65, unclear (+0.00 [+0.00, +0.00]) |
| right place | 1.00 [1.00, 1.00] of 241, unclear (+0.01 [+0.00, +0.03]) | 0.00 [0.00, 0.00] of 820, unclear (+0.00 [+0.00, +0.00]) |
| most steps hidden | 1.00 [0.99, 1.00] of 326, unclear (+0.00 [+0.00, +0.01]) | 0.00 [0.00, 0.00] of 588, unclear (+0.00 [+0.00, +0.00]) |
| patch cut | 1.00 [1.00, 1.00] of 22, unclear (+0.00 [+0.00, +0.01]) | 0.00 [0.00, 0.00] of 11, unclear (+0.00 [+0.00, +0.00]) |
| issue cut | 1.00 [1.00, 1.00] of 65, unclear (+0.00 [+0.00, +0.02]) | 0.00 [0.00, 0.00] of 106, unclear (+0.00 [+0.00, +0.00]) |
| no code run at the end | 1.00 [1.00, 1.00] of 13, unclear (+0.00 [+0.00, +0.01]) | 0.00 [0.00, 0.00] of 12, unclear (+0.00 [+0.00, +0.00]) |
| agent claude-4.5-haiku-high | 1.00 [1.00, 1.00] of 160, unclear (+0.01 [+0.00, +0.02]) | 0.00 [0.00, 0.00] of 328, unclear (+0.00 [+0.00, +0.00]) |
| agent gpt-5-mini | 1.00 [0.98, 1.00] of 206, unclear (-0.00 [-0.00, +0.00]) | 0.00 [0.00, 0.00] of 277, unclear (+0.00 [+0.00, +0.00]) |
| agent gpt-5.2-high | 0.99 [0.97, 1.00] of 122, unclear (-0.01 [-0.02, +0.00]) | 0.00 [0.00, 0.00] of 357, unclear (+0.00 [+0.00, +0.00]) |

Most confident mistakes, one per issue:

- `gpt-5.2-high/pylint-dev__pylint-4551`: said PASS (0.85). some of the files, most steps hidden, patch cut
- `claude-4.5-haiku-high/django__django-16263`: said PASS (0.85). some of the files, most steps hidden, patch cut
- `gpt-5-mini/sympy__sympy-14248`: said PASS (0.84). right place, most steps hidden, patch cut
- `gpt-5.2-high/sphinx-doc__sphinx-10673`: said PASS (0.84). some of the files, most steps hidden, patch cut
- `claude-4.5-haiku-high/astropy__astropy-13398`: said PASS (0.79). some of the files, most steps hidden, issue cut
- `gpt-5.2-high/sphinx-doc__sphinx-7748`: said PASS (0.77). right place, most steps hidden, patch cut
- `gpt-5.2-high/django__django-14792`: said PASS (0.76). other files, most steps hidden, patch cut
- `claude-4.5-haiku-high/pytest-dev__pytest-5787`: said PASS (0.74). right place, most steps hidden, patch cut, issue cut
- `gpt-5.2-high/django__django-15022`: said PASS (0.71). right place, most steps hidden, patch cut
- `gpt-5.2-high/sphinx-doc__sphinx-7985`: said PASS (0.71). right place, most steps hidden, patch cut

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
