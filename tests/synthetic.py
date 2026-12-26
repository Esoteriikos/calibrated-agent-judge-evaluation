"""Runs with random outcomes and a judge of known accuracy, so metrics are known in advance."""

from __future__ import annotations

import math
import random

from judge_eval.judges import Answer
from judge_eval.models import Instance, Run, Step

GOLD = (
    "diff --git a/src/compute.py b/src/compute.py\n--- a/src/compute.py\n+++ b/src/compute.py\n"
    "@@ -1,2 +1,2 @@\n def compute(x):\n-    return x * 2\n+    return x * 2 + 1\n"
)


def make_runs(
    n_instances: int, agents: int = 3, resolve_rate: float = 0.5, seed: int = 0
) -> tuple[list[Run], dict[str, Instance]]:
    rng = random.Random(seed)
    runs: list[Run] = []
    instances: dict[str, Instance] = {}
    for i in range(n_instances):
        inst = f"synthetic__repo-{i:04d}"
        problem = f"compute({i}) returns {2 * i}, expected {2 * i + 1}."
        instances[inst] = Instance(inst, "synthetic/repo", problem, GOLD, [f"tests/t.py::test_{i}"])
        for a in range(agents):
            resolved = rng.random() < resolve_rate
            runs.append(
                Run(
                    run_id=f"agent-{a}/{inst}",
                    instance_id=inst,
                    agent=f"agent-{a}",
                    resolved=resolved,
                    exit_status="Submitted",
                    problem=problem,
                    patch=GOLD if resolved else GOLD.replace("+ 1", "+ 2"),
                    steps=[Step("cat src/compute.py", "def compute(x):\n    return x * 2")],
                )
            )
    return runs, instances


class ScriptedJudge:
    """Right with probability ``accuracy``; states ``confidence`` whether right or wrong.

    With ``inflate`` it also returns a logit: the calibrated one times ``inflate``.
    """

    def __init__(
        self,
        accuracy: float | dict[str, float],
        confidence: float = 0.95,
        inflate: float | None = None,
        name: str = "scripted",
    ) -> None:
        self.accuracy, self.confidence, self.inflate = accuracy, confidence, inflate
        self.name = name
        self.calls = 0

    def _answer(self, key: str, variant: str, truth: bool, labels: tuple[str, str]) -> Answer:
        self.calls += 1
        acc = self.accuracy[variant] if isinstance(self.accuracy, dict) else self.accuracy
        says = truth == (random.Random(f"{variant}:{key}").random() < acc)
        logit = None
        if self.inflate is not None:
            logit = math.log(acc / (1 - acc)) * self.inflate * (1 if says else -1)
        return Answer(labels[0] if says else labels[1], self.confidence, "", 0, logit)

    def pointwise(self, run: Run, variant: str, instance: Instance | None) -> Answer:
        return self._answer(run.run_id, variant, run.resolved, ("PASS", "FAIL"))

    def pairwise(self, run_a: Run, run_b: Run, variant: str) -> Answer:
        return self._answer(run_a.run_id + run_b.run_id, variant, run_a.resolved, ("A", "B"))
