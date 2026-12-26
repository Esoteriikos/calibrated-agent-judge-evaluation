"""Data records shared by every module."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MODES = ("pointwise-rubric", "pointwise-reference", "pairwise")


@dataclass
class Step:
    """One agent action and what the environment answered."""

    command: str
    observation: str


@dataclass
class Run:
    """One agent trajectory on one SWE-bench instance with its known outcome."""

    run_id: str
    instance_id: str
    agent: str
    resolved: bool
    exit_status: str
    problem: str
    patch: str
    steps: list[Step] = field(default_factory=list)
    patch_source: str = "submission"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Run:
        steps = [Step(**s) for s in d.get("steps", [])]
        return cls(
            run_id=d["run_id"],
            instance_id=d["instance_id"],
            agent=d["agent"],
            resolved=bool(d["resolved"]),
            exit_status=d.get("exit_status", ""),
            problem=d.get("problem", ""),
            patch=d.get("patch", ""),
            steps=steps,
            patch_source=d.get("patch_source", "submission"),
        )


@dataclass
class Instance:
    """A SWE-bench instance: the reference a judge may be shown."""

    instance_id: str
    repo: str
    problem_statement: str
    gold_patch: str
    fail_to_pass: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Instance:
        return cls(
            instance_id=d["instance_id"],
            repo=d.get("repo", ""),
            problem_statement=d.get("problem_statement", ""),
            gold_patch=d.get("gold_patch", ""),
            fail_to_pass=list(d.get("fail_to_pass", [])),
        )


@dataclass
class Judgment:
    """One judge call, in the same shape for every mode.

    ``truth`` says whether the proposition is true. Pointwise, the proposition is "this run
    resolved the issue". Pairwise, it is "run A resolved it", where ``run_id`` is run A and
    ``pair_id`` is run B. ``verdict`` is None when the reply could not be read.
    """

    run_id: str
    instance_id: str
    mode: str
    variant: str
    judge: str
    truth: bool
    verdict: bool | None
    confidence: float | None = None
    logit: float | None = None
    pair_id: str | None = None
    raw: str = ""
    latency_s: float = 0.0
    prompt_chars: int = 0

    @property
    def key(self) -> tuple[str, str, str, str | None]:
        return (self.mode, self.variant, self.run_id, self.pair_id)

    @property
    def stated_score(self) -> float:
        """Probability of the proposition if the stated confidence is taken at face value.

        A verdict with no number counts as certain, which is how a bare PASS gets used. An
        unreadable reply is 0.5: it carries no information either way.
        """
        if self.verdict is None:
            return 0.5
        c = 1.0 if self.confidence is None else min(max(self.confidence, 0.5), 1.0)
        return c if self.verdict else 1.0 - c

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Judgment:
        return cls(**d)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_runs(path: Path) -> list[Run]:
    return [Run.from_dict(d) for d in read_jsonl(path)]


def load_instances(path: Path) -> dict[str, Instance]:
    return {d["instance_id"]: Instance.from_dict(d) for d in read_jsonl(path)}


def drop_torn_line(path: Path) -> bool:
    """Cut off a last line that was never finished, so that appending is safe again."""
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    with path.open("r+b") as f:
        f.truncate(data.rfind(b"\n") + 1)
    return True


def load_judgments(path: Path) -> list[Judgment]:
    return [Judgment.from_dict(d) for d in read_jsonl(path)]
