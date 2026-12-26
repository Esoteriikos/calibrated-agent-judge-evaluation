from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from judge_eval.features import FEATURES, feature_vector, read_patch
from judge_eval.models import Step
from synthetic import make_runs

PATCH = """diff --git a/pkg/core.py b/pkg/core.py
--- a/pkg/core.py
+++ b/pkg/core.py
@@ -10,3 +10,4 @@ def f():
 keep
-old
+new
+--- not a header
@@ -50 +51,2 @@
 keep
+more
diff --git a/tests/test_core.py b/tests/test_core.py
new file mode 100644
--- /dev/null
+++ b/tests/test_core.py
@@ -0,0 +1 @@
+def test_f(): pass
"""


def _features(run) -> dict[str, float]:
    return dict(zip(FEATURES, feature_vector(run), strict=True))


def test_read_patch() -> None:
    shape = read_patch(PATCH)
    assert shape.files == ["pkg/core.py", "tests/test_core.py"]
    assert shape.source_files == ["pkg/core.py"]
    assert shape.changed_lines == 5
    assert shape.hunks["pkg/core.py"] == [(10, 12), (50, 50)]


def test_features_describe_the_run() -> None:
    run = dataclasses.replace(make_runs(1)[0][0], patch=PATCH)
    f = _features(run)
    assert (
        f["has a patch"] == f["edits source files"] == f["edits tests too"] == f["submitted"] == 1
    )
    assert f["log changed lines"] == pytest.approx(np.log(6)) and f["ran code late"] == 0
    f = _features(dataclasses.replace(run, patch="", steps=[Step("python -m pytest -q", "ok")]))
    assert f["has a patch"] == f["edits source files"] == 0 and f["ran code late"] == 1


def test_features_do_not_see_the_outcome() -> None:
    run = make_runs(1)[0][0]
    flipped = dataclasses.replace(run, resolved=not run.resolved)
    assert (feature_vector(run) == feature_vector(flipped)).all()
