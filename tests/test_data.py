from __future__ import annotations

import httpx
import pytest

from judge_eval import data
from judge_eval.data import MissingLabelError, parse_trajectory, trim_runs

DIFF = "diff --git a/pkg/a.py b/pkg/a.py\n--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1 +1 @@\n-x\n+y\n"


def _doc(score: object = 1, submission: str = "", *steps: tuple[str, str]) -> dict:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "<pr_description>\nThe bug.\n</pr_description>\nGo."},
    ]
    for command, output in steps or (("ls -la", "README.md"), ("git diff", DIFF)):
        call = {"function": "bash", "arguments": {"command": command}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append({"role": "tool", "content": output})
    return {
        "instance_id": "repo__name-1",
        "info": {
            "resolved": True,
            "scores": {"resolved": score},
            "exit_status": "Submitted",
            "submission": submission,
        },
        "messages": messages,
    }


def test_parse_reads_problem_steps_and_last_diff() -> None:
    run = parse_trajectory(_doc(), "m")
    assert (run.run_id, run.problem, run.resolved) == ("m/repo__name-1", "The bug.", True)
    assert [s.command for s in run.steps] == ["ls -la", "git diff"]
    assert run.patch == DIFF and run.patch_source == "trajectory"


def test_the_score_decides_the_label_and_an_unknown_score_is_refused() -> None:
    assert parse_trajectory(_doc(score=0), "m").resolved is False  # info.resolved says True
    for score in ("unknown", None):
        with pytest.raises(MissingLabelError):
            parse_trajectory(_doc(score=score), "m")


def test_submission_wins_and_output_wrappers_are_removed() -> None:
    assert parse_trajectory(_doc(1, DIFF), "m").patch_source == "submission"
    wrapped = f"<returncode>0</returncode>\n<output>\n{DIFF}</output>"
    assert parse_trajectory(_doc(1, "", ("git diff", wrapped)), "m").patch == DIFF


def test_a_diff_from_history_is_not_the_patch() -> None:
    old = DIFF.replace("+y", "+old")
    run = parse_trajectory(_doc(1, "", ("git diff", DIFF), ("git show HEAD~1", old)), "m")
    assert run.patch == DIFF


def test_two_commands_in_one_message_keep_their_own_outputs() -> None:
    doc = _doc()
    calls = [{"arguments": {"command": c}} for c in ("one", "two")]
    doc["messages"] += [
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "content": "1"},
        {"role": "tool", "content": "2"},
    ]
    steps = parse_trajectory(doc, "m").steps[-2:]
    assert [(s.command, s.observation) for s in steps] == [("one", "1"), ("two", "2")]


def test_trim_keeps_first_and_last_steps() -> None:
    run = parse_trajectory(_doc(1, "", *[(f"c{i}", "o" * 9000) for i in range(40)]), "m")
    short = trim_runs([run], max_steps=4)[0]
    assert [s.command for s in short.steps] == ["c0", "c1", "c38", "c39"]
    assert len(short.steps[0].observation) == 1200 and len(run.steps) == 40


def test_fetch_draws_shared_instances_and_uses_the_cache(tmp_path, monkeypatch) -> None:
    downloads: list[str] = []
    names = [f"{data.TRAJ_ROOT}/{m}/i{k}/i{k}.traj.json" for m in ("m1", "m2") for k in range(6)]
    names.append(f"{data.TRAJ_ROOT}/m1/only-m1/only-m1.traj.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if "/revision/" in request.url.path:
            return httpx.Response(200, json={"siblings": [{"rfilename": n} for n in names]})
        downloads.append(request.url.path)
        doc = _doc()
        doc["instance_id"] = request.url.path.split("/")[-2]
        return httpx.Response(200, json=doc)

    monkeypatch.setattr(
        data, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handler))
    )
    runs = data.fetch_runs(["m1", "m2"], 3, tmp_path)
    assert len(runs) == 6 and len({r.instance_id for r in runs}) == 3
    assert not any(r.instance_id == "only-m1" for r in runs)
    assert len(downloads) == 6
    assert data.fetch_runs(["m1", "m2"], 3, tmp_path) == runs and len(downloads) == 6
    with pytest.raises(SystemExit, match="no runs by m3"):
        data.fetch_runs(["m3"], 1, tmp_path)
