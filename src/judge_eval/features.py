"""What can be read off a run without a model: the shape of its patch and of its steps."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .models import Run

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+")
TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*$|_test\.py$|(^|/)conftest\.py$")
SOURCE = re.compile(r"\.(py|pyx|pyi|c|cc|cpp|h|hpp|js|ts|go|rs|java|rb)$")
# A command that runs the code: a test runner, or Python on a file, module or snippet.
RUNS_CODE = re.compile(r"\b(pytest|tox|nosetests|runtests\.py|unittest)\b|\bpython[\d.]*\s+\S")


@dataclass
class PatchShape:
    """The files a diff touches, its size, and which old line ranges it edits."""

    files: list[str] = field(default_factory=list)
    changed_lines: int = 0
    hunks: dict[str, list[tuple[int, int]]] = field(default_factory=dict)

    @property
    def source_files(self) -> list[str]:
        return [f for f in self.files if SOURCE.search(f) and not TEST_PATH.search(f)]


def read_patch(patch: str) -> PatchShape:
    shape = PatchShape()
    name = ""
    in_hunk = False
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
            name = line.rsplit(" b/", 1)[-1].strip()
            if name not in shape.files:
                shape.files.append(name)
        elif m := HUNK.match(line):
            in_hunk = True
            start, length = int(m[1]), int(m[2] or 1)
            shape.hunks.setdefault(name, []).append((start, start + max(length, 1) - 1))
        elif in_hunk and line[:1] in ("+", "-"):
            shape.changed_lines += 1
    return shape


FEATURES = (
    "has a patch",
    "edits source files",
    "log changed lines",
    "log files changed",
    "edits tests too",
    "submitted",
    "log steps",
    "ran code late",
)


def ran_code_late(run: Run) -> bool:
    """Whether one of the last ten steps ran tests or a script."""
    return any(RUNS_CODE.search(s.command) for s in run.steps[-10:])


def feature_vector(run: Run) -> np.ndarray:
    """The values named in FEATURES. Nothing here looks at the outcome or the reference."""
    shape = read_patch(run.patch)
    source = shape.source_files
    return np.array(
        [
            float(bool(run.patch.strip())),
            float(bool(source)),
            math.log1p(shape.changed_lines),
            math.log1p(len(shape.files)),
            float(any(TEST_PATH.search(f) for f in shape.files) and bool(source)),
            float(run.exit_status.lower() == "submitted"),
            math.log1p(len(run.steps)),
            float(ran_code_late(run)),
        ]
    )
