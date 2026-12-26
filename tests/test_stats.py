from __future__ import annotations

import numpy as np
import pytest

from judge_eval.stats import (
    ClusterSums,
    bootstrap_difference,
    bootstrap_metrics,
    confidence_curve,
    point_metrics,
)


def test_perfect_judge() -> None:
    truths = np.array([True, False, True, False])
    m = point_metrics(np.array(["a", "a", "b", "b"]), truths.astype(float), truths)
    assert m["accuracy"] == 1 and m["misranking"] == 0
    assert m["ece"] == 0 and m["confidence_ece"] == 0 and m["brier"] == 0
    assert m["log_loss"] < 1e-4


def test_confident_and_wrong_judge_has_a_large_calibration_gap() -> None:
    truths = np.array([True] * 6 + [False] * 4)
    m = point_metrics(np.arange(10).astype(str), np.full(10, 0.9), truths)
    assert m["ece"] == pytest.approx(0.3) and m["confidence_ece"] == pytest.approx(0.3)


def test_the_two_calibration_errors_differ_on_a_one_sided_judge() -> None:
    # 0.8 on true rows and 0.2 on false ones is right every time but claims only 80%.
    truths = np.array([True, False] * 5)
    scores = np.where(truths, 0.8, 0.2)
    m = point_metrics(np.arange(10).astype(str), scores, truths)
    assert m["confidence_ece"] == pytest.approx(0.2)
    curve = [b for b in confidence_curve(scores, truths) if b.count]
    assert len(curve) == 1 and curve[0].frequency == 1 and curve[0].count == 10


def test_misranking_compares_only_runs_of_the_same_issue() -> None:
    ids = np.array(["i1", "i1", "i1", "i2", "i2", "i3"])
    truths = np.array([True, False, False, True, False, True])
    scores = np.array([0.9, 0.3, 0.2, 0.4, 0.8, 0.1])
    assert point_metrics(ids, scores, truths)["misranking"] == pytest.approx(1 / 3)


def test_misranking_tie_counts_half_and_no_pair_is_undefined() -> None:
    truths = np.array([True, False])
    half = np.array([0.7, 0.7])
    assert point_metrics(np.array(["i", "i"]), half, truths)["misranking"] == 0.5
    assert np.isnan(point_metrics(np.array(["i", "j"]), half, truths)["misranking"])


def test_a_score_of_one_half_earns_half_credit() -> None:
    m = point_metrics(np.array(["i", "j"]), np.array([0.5, 0.5]), np.array([True, False]))
    assert m["accuracy"] == 0.5


def test_pairwise_misranking_is_the_error_rate() -> None:
    truths = np.array([True, True, False, False])
    m = point_metrics(np.array(list("aabb")), np.array([0.9, 0.2, 0.1, 0.3]), truths, pairwise=True)
    assert m["misranking"] == pytest.approx(0.25) and m["accuracy"] == pytest.approx(0.75)


def test_instance_drawn_twice_counts_twice_not_four_times() -> None:
    # i1 has its one pair wrong, i2 its one pair right. Drawing i1 twice gives 2 of 3 wrong;
    # pairing copies of i1 with each other would give 4 of 5.
    ids = np.array(["i1", "i1", "i2", "i2"])
    truths = np.array([True, False, True, False])
    sums = ClusterSums.build(ids, np.array([0.1, 0.9, 0.9, 0.1]), truths, pairwise=False)
    assert sums.metrics(np.array([[2, 1]]))["misranking"][0] == pytest.approx(2 / 3)


def test_weighted_sums_match_recomputing_on_the_resampled_rows() -> None:
    rng = np.random.default_rng(0)
    ids = np.repeat([f"i{k}" for k in range(12)], 3)
    truths, scores = rng.random(36) < 0.5, rng.random(36)
    sums = ClusterSums.build(ids, scores, truths, pairwise=False)
    weights = rng.multinomial(12, np.full(12, 1 / 12))
    names = np.unique(ids)
    rows, copies = [], []
    for k, w in enumerate(weights):
        for c in range(w):
            rows += list(np.flatnonzero(ids == names[k]))
            copies += [f"{names[k]}#{c}"] * 3
    direct = point_metrics(np.array(copies), scores[rows], truths[rows])
    fast = sums.metrics(weights[None, :])
    for name, value in direct.items():
        assert fast[name][0] == pytest.approx(value), name


def test_interval_covers_the_true_accuracy_about_95_percent_of_the_time() -> None:
    rng = np.random.default_rng(1)
    covered = 0
    for trial in range(200):
        truths = rng.random(120) < 0.5
        right = rng.random(120) < 0.7
        scores = np.where(right == truths, 0.9, 0.1)
        ids = np.repeat(np.arange(60), 2).astype(str)
        iv = bootstrap_metrics(ids, scores, truths, n_boot=300, seed=trial)["accuracy"]
        covered += iv.lo <= 0.7 <= iv.hi
    assert 0.88 <= covered / 200 <= 0.99


def test_correlated_runs_widen_the_interval() -> None:
    rng = np.random.default_rng(2)
    right = np.repeat(rng.random(50) < 0.7, 4)  # all four runs of an issue go the same way
    truths = np.ones(200, dtype=bool)
    scores = np.where(right, 0.9, 0.1)
    by_issue = bootstrap_metrics(np.repeat(np.arange(50), 4).astype(str), scores, truths)
    by_run = bootstrap_metrics(np.arange(200).astype(str), scores, truths)

    def width(iv) -> float:
        return iv["accuracy"].hi - iv["accuracy"].lo

    assert width(by_issue) > 1.5 * width(by_run)


def test_paired_difference_is_zero_for_equal_scores_and_tighter_than_two_intervals() -> None:
    rng = np.random.default_rng(3)
    ids = np.arange(200).astype(str)
    truths = rng.random(200) < 0.5
    a = np.clip(np.where(truths, 0.65, 0.35) + rng.normal(0, 0.2, 200), 0, 1)
    same = bootstrap_difference(ids, a, a, truths)["brier"]
    assert same.value == same.lo == same.hi == 0
    b = np.clip(a + np.where(truths, 0.02, -0.02), 0, 1)
    diff = bootstrap_difference(ids, a, b, truths)["brier"]
    alone = bootstrap_metrics(ids, a, truths)["brier"]
    assert diff.hi < 0 and diff.hi - diff.lo < alone.hi - alone.lo


def test_single_instance_gives_a_value_without_an_interval() -> None:
    iv = bootstrap_metrics(np.array(["i", "i"]), np.array([0.9, 0.1]), np.array([True, False]))
    assert iv["accuracy"].value == 1 and iv["accuracy"].lo is None
    assert iv["accuracy"].fmt() == "1.000"
