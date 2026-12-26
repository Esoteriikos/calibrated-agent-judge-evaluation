from __future__ import annotations

import dataclasses

import pytest

from judge_eval.failures import catalogue, patch_kind, render_catalogue, view_kinds
from judge_eval.models import Instance, Judgment, Step
from judge_eval.render import RenderLimits
from synthetic import make_runs


def _diff(*edits: tuple[str, int]) -> str:
    return "".join(
        f"diff --git a/{f} b/{f}\n--- a/{f}\n+++ b/{f}\n@@ -{at},2 +{at},2 @@\n a\n-b\n+c\n"
        for f, at in edits
    )


REFERENCE = Instance("i", "o/r", "", _diff(("a.py", 10), ("b.py", 50), ("tests/test_a.py", 1)), [])


@pytest.mark.parametrize(
    ("patch", "kind"),
    [
        ("", "no patch"),
        (_diff(("tests/test_a.py", 1), ("notes.md", 1)), "no source file"),
        (_diff(("c.py", 10)), "other files"),
        (_diff(("a.py", 10), ("c.py", 1)), "some of the files"),
        (_diff(("a.py", 90), ("b.py", 90)), "right files, other place"),
        (_diff(("a.py", 14), ("b.py", 90)), "right place"),
        (_diff(("a.py", 15), ("b.py", 90)), "right files, other place"),
    ],
)
def test_patch_kind(patch: str, kind: str) -> None:
    run = dataclasses.replace(make_runs(1)[0][0], patch=patch)
    assert patch_kind(run, REFERENCE) == kind


def test_view_kinds_follow_the_limits_the_judge_had() -> None:
    run = make_runs(1)[0][0]
    long = dataclasses.replace(run, steps=[Step("ls", "")] * 25, patch="x" * 101, exit_status="")
    assert view_kinds(long, RenderLimits(patch=100)) == [
        "most steps hidden",
        "patch cut",
        "not submitted",
        "no code run at the end",
    ]
    assert "most steps hidden" not in view_kinds(long, RenderLimits(steps=13))


def _judgment(run, verdict: bool | None, judge: str = "j", **kw) -> Judgment:
    fields = {"mode": "pointwise-rubric", "variant": "plain", "confidence": 0.9} | kw
    return Judgment(
        run_id=run.run_id,
        instance_id=run.instance_id,
        judge=judge,
        truth=run.resolved,
        verdict=verdict,
        **fields,
    )


def test_a_weakness_for_long_runs_is_found_and_nothing_else() -> None:
    runs, instances = make_runs(200)
    for i, r in enumerate(runs):
        r.steps = [Step("pytest", "ok")] * (40 if i % 2 else 5)
    # Accepts every long run and is right on every short one.
    js = [_judgment(r, r.resolved or len(r.steps) == 40) for r in runs]
    result = catalogue(js, runs, instances, RenderLimits(), n_boot=200)
    table = result["tables"][0]
    long = table["categories"]["most steps hidden"]
    assert long["false_pass"]["rate"]["value"] == 1 and long["false_pass"]["rest"] == 0
    assert long["false_pass"]["change"]["lo"] == 1
    assert long["false_fail"]["change"] == {"value": 0, "lo": 0, "hi": 0}
    for name, c in table["categories"].items():
        if name.startswith("agent"):
            assert c["false_pass"]["change"]["lo"] < 0 < c["false_pass"]["change"]["hi"]
    text = render_catalogue(result)
    row = next(line for line in text.splitlines() if line.startswith("| most steps hidden"))
    assert "more" in row and "Most confident mistakes" in text


def test_an_unreadable_reply_is_neither_pass_nor_fail() -> None:
    runs, instances = make_runs(20)
    table = catalogue([_judgment(r, None) for r in runs], runs, instances, RenderLimits())
    table = table["tables"][0]
    assert table["unreadable"] == 60 and table["worst"] == []
    assert table["all"]["false_pass"]["value"] == table["all"]["false_fail"]["value"] == 0


def test_the_most_confident_mistakes_come_first_and_once_per_issue() -> None:
    runs, instances = make_runs(3)
    js = [_judgment(r, not r.resolved, confidence=0.6 + 0.04 * i) for i, r in enumerate(runs)]
    result = catalogue(js, runs, instances, RenderLimits(), examples=2)
    assert [w["run_id"] for w in result["tables"][0]["worst"]] == [runs[8].run_id, runs[5].run_id]


def test_shared_mistakes_of_two_judges() -> None:
    runs, instances = make_runs(40)
    wrong = {r.run_id for r in runs[:30]}
    first = [_judgment(r, r.resolved != (r.run_id in wrong)) for r in runs]
    second = [_judgment(r, r.resolved != (r.run_id in wrong), "k") for r in runs]
    result = catalogue(first, runs, instances, RenderLimits(), against=second)
    a = result["tables"][0]["against"]
    assert a["judges"] == ["j", "k"] and a["both_wrong"] == 0.25
    assert a["both_wrong_if_independent"] == pytest.approx(0.0625)


def test_position_bias_is_counted_over_both_orders() -> None:
    runs, instances = make_runs(1, agents=4)
    a, b, c, d = runs
    js = [
        _judgment(x, v, mode="pairwise", pair_id=y.run_id)
        for x, y, v in [(a, b, True), (b, a, True), (c, d, True), (d, c, False), (a, c, True)]
    ]
    orders = catalogue(js, runs, instances, RenderLimits())["tables"][0]["orders"]
    assert orders == {"pairs": 2, "first_both_times": 0.5, "second_both_times": 0.0}
