from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from judge_eval.data import MissingLabelError
from judge_eval.rebench import fetch_rebench, parse_row

PATCH = "\ndiff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"


def _row(instance: str = "o__r-1", target: object = True) -> dict:
    task = "We're solving this.\nISSUE:\nIt breaks.\nBadly.\n\nINSTRUCTIONS:\nNow, solve it."
    turns = [
        ("system", None),
        ("user", task),
        ("ai", "Look first.\n```\nls\n```"),
        ("user", "x.py"),
        ("ai", "Done.\n```\nsubmit\n```"),
    ]
    return {
        "instance_id": instance,
        "model_name": "llama",
        "target": target,
        "trajectory": [{"role": r, "text": t} for r, t in turns],
        "exit_status": "submitted",
        "generated_patch": PATCH,
    }


def test_parse_row() -> None:
    run = parse_row(_row(), 7)
    assert run.run_id == "llama#7/o__r-1" and run.resolved is True
    assert run.problem == "It breaks.\nBadly."
    assert [(s.command, s.observation) for s in run.steps] == [("ls", "x.py")]
    assert run.patch == PATCH.lstrip()
    with pytest.raises(MissingLabelError):
        parse_row(_row(target=None), 0)


def test_fetch_draws_the_same_runs_for_more_issues(tmp_path: Path) -> None:
    cache = tmp_path / "rebench"
    cache.mkdir()
    rows = [_row(f"o__r-{i}", target=k == 0) for i in range(30) for k in range(6)]
    pq.write_table(pa.Table.from_pylist(rows[:90]), cache / "runs-00.parquet")
    pq.write_table(pa.Table.from_pylist(rows[90:]), cache / "runs-05.parquet")
    issue = {"repo": "o/r", "problem_statement": "It breaks.", "patch": PATCH}
    issues = [issue | {"instance_id": f"o__r-{i}", "FAIL_TO_PASS": ["t::a"]} for i in range(29)]
    pq.write_table(pa.Table.from_pylist(issues), cache / "issues.parquet")

    few, _ = fetch_rebench(5, 4, tmp_path, shards=(0, 5))
    many, instances = fetch_rebench(20, 4, tmp_path, shards=(0, 5))
    assert len(few) == 20 and len(many) == 80 and len({r.run_id for r in many}) == 80
    assert {r.run_id for r in few} <= {r.run_id for r in many}
    assert instances[many[0].instance_id].fail_to_pass == ["t::a"]
    everything, _ = fetch_rebench(99, 6, tmp_path, shards=(0, 5))
    assert len({r.instance_id for r in everything}) == 29  # one issue has no reference data
    assert sum(r.resolved for r in everything) == 29
