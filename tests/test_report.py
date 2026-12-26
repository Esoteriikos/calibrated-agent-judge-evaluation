from __future__ import annotations

import json
from pathlib import Path

import pytest

from judge_eval.cli import main
from judge_eval.evaluate import pointwise_tasks, run_tasks
from judge_eval.models import load_judgments, write_jsonl
from judge_eval.report import render_markdown
from judge_eval.scoring import score
from synthetic import ScriptedJudge, make_runs


def test_one_issue_is_scored_without_calibration() -> None:
    runs, _ = make_runs(1)
    judge = ScriptedJudge(0.7)
    metrics = score(run_tasks(judge, pointwise_tasks(judge, runs, ["plain"])).judgments, n_boot=10)
    assert "no calibration was fitted" in render_markdown(metrics, {})


def test_command_line_writes_a_complete_results_folder(tmp_path: Path) -> None:
    runs, instances = make_runs(30)
    write_jsonl(tmp_path / "runs.jsonl", [r.to_dict() for r in runs])
    write_jsonl(tmp_path / "instances.jsonl", [i.to_dict() for i in instances.values()])
    out = tmp_path / "res"
    args = [
        "run",
        "--runs",
        str(tmp_path / "runs.jsonl"),
        "--judge",
        "heuristic",
        "--out",
        str(out),
    ]
    assert main([*args, "--bootstrap", "50"]) == 0
    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert set(saved["modes"]) == {"pointwise-rubric", "pointwise-reference", "pairwise"}
    assert saved["provenance"]["limits"]["steps"] == 12
    assert saved["provenance"]["speed"][0]["calls"] == len(load_judgments(out / "judgments.jsonl"))
    assert all((out / f).stat().st_size for f in ("report.md", "calibration.png", "methods.png"))
    json.loads((out / "metrics.json").read_text(), parse_constant=pytest.fail)  # no NaN
    with pytest.raises(SystemExit, match="other size limits"):
        main([*args, "--max-steps", "4"])
    assert main(["score", "--out", str(out), "--bootstrap", "10"]) == 0
    more = ["--out", str(out), "--bootstrap", "10"]
    assert main(["compare", *more, "--fit-on", str(out)]) == 0
    assert main(["failures", *more, "--against", str(out)]) == 0
    for name in ("choices", "failures"):
        json.loads((out / f"{name}.json").read_text(), parse_constant=pytest.fail)
        assert "command: `judge-eval" in (out / f"{name}.md").read_text(encoding="utf-8")
