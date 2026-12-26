# Worth reporting upstream

## Wrong outcome flag for one model in `tarsur385/swebench-verified-trajectories`

Checked at revision `773748a7c1222e8a642a7059821498e14293562a`.

Every gemini-3-pro run has `info.resolved: true` while `info.scores.resolved` is `"unknown"`. That
includes runs that stopped before the first step. The official results file for the same
submission in `swe-bench/experiments` lists 0 resolved of 500. A user who reads the
flag gets a model with a perfect score.

Suggested fix: set `info.resolved` to null when the score is not 0 or 1, and say in the dataset card
that these runs were not evaluated.

A second request for the same dataset: `info.submission` is empty in the runs used here, so the
patch has to be recovered from the last diff the agent printed. In 50 of 1,500 runs it was never
printed in full. Filling the field would make the patch exact for everyone.
