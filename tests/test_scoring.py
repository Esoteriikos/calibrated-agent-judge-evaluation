from __future__ import annotations

import pytest

from judge_eval.evaluate import make_pairs, pairwise_tasks, pointwise_tasks, run_tasks
from judge_eval.models import Judgment
from judge_eval.scoring import score
from synthetic import ScriptedJudge, make_runs

ACCURACY = {"plain": 0.65, "checklist": 0.85}


def _judge_all(judge: ScriptedJudge, n: int = 300) -> list[Judgment]:
    runs, _ = make_runs(n)
    prompts = list(ACCURACY)
    tasks = pointwise_tasks(judge, runs, prompts)
    tasks += pairwise_tasks(judge, make_pairs(runs), prompts)
    return run_tasks(judge, tasks).judgments


@pytest.fixture(scope="module")
def metrics() -> dict:
    return score(_judge_all(ScriptedJudge(ACCURACY, confidence=0.95, inflate=3.0)), n_boot=300)


def _row(mode: dict, **want: str) -> dict:
    return next(r for r in mode["heldout"] if all(r[k] == v for k, v in want.items()))


@pytest.mark.parametrize("mode", ["pointwise-rubric", "pairwise"])
def test_known_accuracy_and_calibration_gap_are_recovered(metrics: dict, mode: str) -> None:
    base = metrics["modes"][mode]["prompts"]["plain"]["metrics"]
    # Tolerances are about four standard errors of the sample.
    assert base["accuracy"]["value"] == pytest.approx(0.65, abs=0.1)
    assert base["confidence_ece"]["value"] == pytest.approx(0.30, abs=0.1)  # says .95, is .65
    # Two independent verdicts at 65%: one-sided error 0.35, ties half in pointwise mode.
    assert base["misranking"]["value"] == pytest.approx(0.35, abs=0.1)


@pytest.mark.parametrize("mode", ["pointwise-rubric", "pairwise"])
def test_calibration_closes_the_gap_on_held_out_issues(metrics: dict, mode: str) -> None:
    m = metrics["modes"][mode]
    scaled = _row(m, prompt="plain", calibration="temperature")
    assert scaled["temperature"] == pytest.approx(3, rel=0.5)
    for kind in ("temperature", "isotonic"):
        row = _row(m, prompt="plain", calibration=kind)
        assert row["metrics"]["confidence_ece"]["value"] < 0.15
        assert row["change"]["confidence_ece"]["hi"] < 0
        assert row["change"]["log_loss"]["hi"] < 0
    # Dividing a logit by a constant cannot change a verdict or an order.
    assert scaled["change"]["accuracy"] == {"value": 0, "lo": 0, "hi": 0}
    assert scaled["change"]["misranking"]["value"] == 0


def test_the_better_prompt_is_chosen_on_training_issues(metrics: dict) -> None:
    m = metrics["modes"]["pointwise-rubric"]
    assert m["prompt_selection"]["chosen"] == "checklist"
    row = _row(m, prompt="checklist", confidence="stated", calibration="none")
    assert row["change"]["accuracy"]["lo"] > 0
    assert m["heldout_instances"] == metrics["split"]["heldout"]


def test_held_out_labels_never_reach_the_fit() -> None:
    js = _judge_all(ScriptedJudge(ACCURACY, inflate=3.0), n=60)
    before = score(js, n_boot=0)
    from judge_eval.calibrate import split_instances

    _, heldout = split_instances({j.instance_id for j in js})
    for j in js:
        if j.instance_id in heldout:
            j.truth = not j.truth
    after = score(js, n_boot=0)
    for mode in before["modes"]:
        a, b = before["modes"][mode], after["modes"][mode]
        assert a["prompt_selection"] == b["prompt_selection"]
        assert [r.get("temperature") for r in a["heldout"]] == [
            r.get("temperature") for r in b["heldout"]
        ]


def test_without_token_probabilities_the_stated_confidence_is_calibrated() -> None:
    m = score(_judge_all(ScriptedJudge(ACCURACY)), n_boot=100)["modes"]["pointwise-rubric"]
    assert {r["confidence"] for r in m["heldout"]} == {"stated"}
    row = _row(m, prompt="plain", calibration="temperature")
    assert row["metrics"]["confidence_ece"]["value"] < 0.15


def test_unreadable_replies_are_counted_and_missing_rows_are_dropped() -> None:
    js = _judge_all(ScriptedJudge(ACCURACY), n=30)
    first = next(j for j in js if j.mode == "pointwise-rubric" and j.variant == "plain")
    first.verdict = first.confidence = None
    second = next(j for j in js if j.key[:2] == first.key[:2] and j is not first)
    second.confidence = None
    lost = next(
        j
        for j in js
        if j.mode == "pointwise-rubric" and j.run_id not in (first.run_id, second.run_id)
    )
    js.remove(lost)
    m = score(js, n_boot=10)["modes"]["pointwise-rubric"]
    assert m["prompts"]["plain"]["unreadable"] == 1
    assert m["prompts"]["plain"]["no_confidence"] == 1
    assert m["rows"] == 89 and m["dropped_rows"] == 1
