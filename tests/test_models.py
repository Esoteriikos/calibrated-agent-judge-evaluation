from __future__ import annotations

from pathlib import Path

import pytest

from judge_eval.models import Judgment, Run, Step, load_judgments, load_runs, write_jsonl


def test_runs_survive_a_round_trip(tmp_path: Path) -> None:
    run = Run("m/i", "i", "m", True, "Submitted", "caf\u00e9", "+x\n", [Step("ls", "a\nb")])
    write_jsonl(tmp_path / "runs.jsonl", [run.to_dict()])
    assert load_runs(tmp_path / "runs.jsonl") == [run]


@pytest.mark.parametrize(
    ("verdict", "confidence", "score"),
    [(True, 0.9, 0.9), (False, 0.9, 0.1), (True, None, 1.0), (False, 0.2, 0.5), (None, 0.9, 0.5)],
)
def test_stated_score(verdict: bool | None, confidence: float | None, score: float) -> None:
    j = Judgment("m/i", "i", "pairwise", "plain", "j", True, verdict, confidence, pair_id="n/i")
    assert j.stated_score == pytest.approx(score)


def test_judgments_survive_a_round_trip(tmp_path: Path) -> None:
    j = Judgment("m/i", "i", "pairwise", "plain", "j", True, None, logit=-1.5, pair_id="n/i")
    write_jsonl(tmp_path / "j.jsonl", [j.to_dict()])
    assert load_judgments(tmp_path / "j.jsonl") == [j]
