from __future__ import annotations

from pathlib import Path

import pytest

from judge_eval.evaluate import make_pairs, pairwise_tasks, pointwise_tasks, run_tasks
from judge_eval.models import load_judgments
from synthetic import ScriptedJudge, make_runs


def test_pairs_have_one_resolved_run_in_either_position() -> None:
    runs, _ = make_runs(80)
    pairs = make_pairs(runs)
    assert all(p.run_a.resolved != p.run_b.resolved for p in pairs)
    assert all(p.run_a.instance_id == p.run_b.instance_id for p in pairs)
    assert 0.35 < sum(p.run_a.resolved for p in pairs) / len(pairs) < 0.65
    assert make_pairs(runs[:60]) == [p for p in pairs if p.instance_id < "synthetic__repo-0020"]
    one_each = make_pairs(runs, max_per_instance=1)
    assert len({p.instance_id for p in one_each}) == len(one_each)


def test_an_interrupted_run_continues_where_it_stopped(tmp_path: Path) -> None:
    runs, instances = make_runs(10)
    out = tmp_path / "judgments.jsonl"
    judge = ScriptedJudge(0.8)
    run_tasks(judge, pointwise_tasks(judge, runs[:12], ["plain"]), out)
    tasks = pointwise_tasks(judge, runs, ["plain", "checklist"])
    tasks += pointwise_tasks(judge, runs, ["plain"], instances)
    tasks += pairwise_tasks(judge, make_pairs(runs), ["plain"])
    done = run_tasks(judge, tasks, out, concurrency=4).judgments
    assert judge.calls == len(tasks) == len(done)
    assert {j.key for j in load_judgments(out)} == {j.key for j in done}
    assert len(run_tasks(judge, tasks, out).judgments) == judge.calls == len(tasks)


def test_a_bug_in_a_judge_is_not_hidden_and_keeps_the_judgments_already_made(
    tmp_path: Path,
) -> None:
    runs, _ = make_runs(4)
    out = tmp_path / "judgments.jsonl"

    class Breaks(ScriptedJudge):
        def pointwise(self, run, variant, instance):
            if self.calls == 5:
                raise RuntimeError("endpoint gone")
            return super().pointwise(run, variant, instance)

    judge = Breaks(0.8)
    with pytest.raises(RuntimeError, match="endpoint gone"):
        run_tasks(judge, pointwise_tasks(judge, runs, ["plain"]), out)
    assert len(load_judgments(out)) == 5


def test_two_judges_cannot_share_a_file(tmp_path: Path) -> None:
    runs, _ = make_runs(2)
    out = tmp_path / "judgments.jsonl"
    first, second = ScriptedJudge(0.8, name="one"), ScriptedJudge(0.8, name="two")
    run_tasks(first, pointwise_tasks(first, runs, ["plain"]), out)
    with pytest.raises(ValueError, match="another folder"):
        run_tasks(second, pointwise_tasks(second, runs, ["plain"]), out)
