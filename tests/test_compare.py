"""Comparisons on judges whose faults are known, so the right verdict is known too."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from judge_eval.calibrate import LogisticCalibrator, WithinIssueRanker, sigmoid
from judge_eval.compare import Method, Rows, compare, cross_fit, render_choices
from judge_eval.evaluate import both_orders, make_pairs, pairwise_tasks, pointwise_tasks, run_tasks
from judge_eval.judges import Answer
from judge_eval.models import Run
from judge_eval.stats import point_metrics
from synthetic import ScriptedJudge, make_runs


class LeaningJudge(ScriptedJudge):
    """Adds ``lean`` to every logit: too kind to single runs, partial to the run shown first."""

    lean = 1.5

    def _answer(self, key: str, variant: str, truth: bool, labels: tuple[str, str]) -> Answer:
        noise = random.Random(f"{variant}:{key}").gauss(0, 1)
        logit = (1.0 if truth else -1.0) + noise + self.lean
        stated = 0.95  # says the same whatever it sees
        return Answer(labels[0] if logit > 0 else labels[1], stated, "", 0, logit)


@pytest.fixture(scope="module")
def result() -> dict:
    runs, _ = make_runs(250)
    judge = LeaningJudge(0.5)
    tasks = pointwise_tasks(judge, runs, ["plain", "checklist"])
    tasks += pairwise_tasks(judge, both_orders(make_pairs(runs)), ["plain"])
    return compare(run_tasks(judge, tasks).judgments, runs, n_boot=200)


def _verdict(mode: dict, choice: str) -> dict:
    return next(c["verdict"] for c in mode["choices"] if c["choice"] == choice)


def test_the_faults_of_a_leaning_judge_are_found(result: dict) -> None:
    m = result["modes"]["pointwise-rubric"]
    token = _verdict(m, "Token probability instead of stated confidence")
    assert token["log_loss"] == token["misranking"] == "better"
    assert _verdict(m, "An offset next to the temperature")["log_loss"] == "better"
    assert _verdict(m, "Temperature instead of nothing")["misranking"] == "same"
    # The prompts err independently here, so their mean is a better signal.
    assert _verdict(m, "Averaging the prompts")["log_loss"] == "better"
    # The runs differ in nothing the features can see.
    assert _verdict(m, "Run features next to the judge")["log_loss"] != "better"
    assert _verdict(m, "The judge next to run features")["log_loss"] == "better"
    assert m["judge_slope"] > 0


def test_asking_in_both_orders_cancels_the_lean(result: dict) -> None:
    m = result["modes"]["pairwise"]
    assert _verdict(m, "Asking in both orders")["log_loss"] == "better"
    assert _verdict(m, "An offset for position bias")["log_loss"] == "better"


def test_the_report_names_every_method_and_choice(result: dict) -> None:
    text = render_choices(result)
    for m in result["modes"].values():
        assert all(f"| {name} |" in text for name in m["methods"])
        assert all(f"| {c['choice']} |" in text for c in m["choices"])


def test_scores_of_different_fits_are_not_ranked(result: dict) -> None:
    methods = result["modes"]["pointwise-rubric"]["methods"]
    moved = methods["judge, slope and offset, fitted without this agent"]
    assert moved["misranking"]["value"] is None and moved["log_loss"]["value"] is not None


def test_no_row_is_scored_by_a_fit_that_saw_its_issue(monkeypatch: pytest.MonkeyPatch) -> None:
    ids = np.repeat([f"i{k}" for k in range(40)], 3)
    rows = Rows(ids, np.arange(120) % 2 == 0, np.tile(["a", "b", "c"], 40), pairwise=False)
    number = np.arange(120, dtype=float)[:, None]
    seen: list[tuple[set, set]] = []

    def spy(x, y, issues):
        def predict(q):
            seen.append((set(x[:, 0].astype(int)), set(q[:, 0].astype(int))))
            return np.full(len(q), 0.5)

        return predict

    monkeypatch.setitem(__import__("judge_eval.compare").compare.FITS, "spy", spy)
    for leave_out_agent in (False, True):
        seen.clear()
        out = cross_fit(rows, Method(number, "spy"), rows.folds(5, 0), leave_out_agent)
        assert not np.isnan(out).any()
        for train, test in seen:
            assert not {ids[i] for i in train} & {ids[i] for i in test}
            if leave_out_agent:
                assert not {rows.agents[i] for i in train} & {rows.agents[i] for i in test}


def test_a_fit_from_another_set_is_applied_as_it_is() -> None:
    judge = LeaningJudge(0.5)
    here, there = make_runs(100)[0], make_runs(100, resolve_rate=0.1, seed=1)[0]

    def judged(runs: list[Run]):
        return run_tasks(judge, pointwise_tasks(judge, runs, ["plain"])).judgments, runs

    m = compare(*judged(here), fit_on=judged(there), n_boot=200)["modes"]["pointwise-rubric"]
    # Trained where few runs are resolved, it is too strict where half are.
    moved = _verdict(m, "Moving from another benchmark: judge, slope and offset")
    assert moved["log_loss"] == "worse" and moved["misranking"] == "same"


def test_a_better_agent_is_a_baseline_to_beat() -> None:
    runs, _ = make_runs(300)
    rng = random.Random(1)
    for r in runs:
        r.resolved = rng.random() < {"agent-0": 0.9, "agent-1": 0.5, "agent-2": 0.1}[r.agent]
    judge = ScriptedJudge(0.5, inflate=1.0)  # knows nothing
    js = run_tasks(judge, pointwise_tasks(judge, runs, ["plain"])).judgments
    methods = compare(js, runs, n_boot=100)["modes"]["pointwise-rubric"]["methods"]
    assert methods["agent's name only"]["misranking"]["hi"] < 0.3


def test_logistic_recovers_a_known_slope_and_offset() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(2, 3, 20000)
    fit = LogisticCalibrator().fit(x, rng.random(20000) < sigmoid(0.5 * x - 1))
    assert fit.weights[1] / fit.scale[0] == pytest.approx(0.5, abs=0.03)
    assert fit.predict(np.array([2.0]))[0] == pytest.approx(0.5, abs=0.02)
    # One outcome only: finite, and close to it.
    assert 0.99 < LogisticCalibrator().fit(x, np.ones(20000)).predict(x).min() < 1


def test_the_within_issue_ranker_is_not_fooled_by_hard_issues() -> None:
    """The input helps within an issue, but hard issues have more of it."""
    rng = np.random.default_rng(0)
    n = 1500
    issues = np.repeat(np.arange(n), 4)
    hardness = np.repeat(rng.normal(0, 3, n), 4)
    own = rng.normal(0, 1, 4 * n)
    truths = rng.random(4 * n) < sigmoid(own - 1.5 * hardness)
    x = own + hardness
    assert LogisticCalibrator().fit(x, truths).weights[1] < 0
    train = issues < n // 2
    ranker = WithinIssueRanker().fit(x[train], truths[train], issues[train])
    assert ranker.weights[0] > 0

    def misranking(scores: np.ndarray) -> float:
        return point_metrics(issues[~train], scores, truths[~train])["misranking"]

    plain = LogisticCalibrator().fit(x[train], truths[train]).predict(x[~train])
    assert misranking(plain) > 0.6  # worse than a coin: it learned difficulty, and backwards
    learned = ranker.predict(x[~train])
    assert misranking(learned) < 0.4
    assert learned.mean() == pytest.approx(truths[train].mean(), abs=0.02)


def test_the_within_issue_ranker_without_mixed_issues_falls_back_to_the_base_rate() -> None:
    x = np.random.default_rng(0).normal(size=(30, 2))
    truths = np.repeat([True, False, False], 10)
    fit = WithinIssueRanker().fit(x, truths, np.repeat([0, 1, 2], 10))
    assert fit.predict(x) == pytest.approx(np.full(30, 1 / 3), abs=0.01)
    assert math.isfinite(fit.predict(x)[0])
