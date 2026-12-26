from __future__ import annotations

import numpy as np
import pytest

from judge_eval.calibrate import (
    IsotonicRegressor,
    TemperatureScaler,
    select_variant,
    sigmoid,
    split_instances,
)


def test_split_is_disjoint_even_and_independent_of_the_other_instances() -> None:
    ids = [f"repo__x-{i}" for i in range(400)]
    train, heldout = split_instances(ids)
    assert not train & heldout and train | heldout == set(ids)
    assert 160 < len(train) < 240
    assert split_instances(ids[:50])[0] == train & set(ids[:50])
    assert split_instances(ids, seed=1)[0] != train


def test_temperature_recovers_a_known_inflation() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 1.5, 4000)
    truths = rng.random(4000) < sigmoid(logits)
    assert TemperatureScaler().fit(3 * logits, truths).temperature == pytest.approx(3, rel=0.12)


def test_temperature_is_one_when_every_outcome_is_the_same() -> None:
    assert TemperatureScaler().fit(np.array([1.0, 2.0]), np.array([True, True])).temperature == 1


def test_isotonic_is_monotone_and_never_certain() -> None:
    rng = np.random.default_rng(0)
    x = rng.random(300)
    fit = IsotonicRegressor().fit(x, rng.random(300) < x**2)
    p = fit.predict(np.linspace(0, 1, 101))
    assert np.all(np.diff(p) >= 0) and p[0] > 0 and p[-1] < 1
    assert abs(p[90] - 0.81) < 0.15


def test_isotonic_pools_violators() -> None:
    fit = IsotonicRegressor().fit(np.array([0.1, 0.5, 0.9]), np.array([1, 0, 0]))
    assert fit.predict(np.array([0.0, 0.5, 1.0])) == pytest.approx([1 / 3] * 3)


def test_isotonic_gives_each_training_score_its_block_mean() -> None:
    # A lone failure at the bottom must not drag down the wide block above it.
    x = np.concatenate([[0.500], np.linspace(0.505, 0.9, 99)])
    y = np.concatenate([[0], np.tile([1, 1, 0], 33)])
    fitted = IsotonicRegressor().fit(x, y).predict(x)
    assert fitted[1:] == pytest.approx(np.full(99, 66 / 99))
    assert fitted[0] == pytest.approx(1 / 102)


def test_isotonic_ignores_row_order_when_scores_repeat() -> None:
    x = np.array([0.6] * 4 + [0.9] * 4)
    y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    order = np.array([7, 3, 0, 5, 2, 6, 1, 4])
    a, b = IsotonicRegressor().fit(x, y), IsotonicRegressor().fit(x[order], y[order])
    assert a.predict(x) == pytest.approx(b.predict(x))
    assert a.predict(np.array([0.6, 0.9])) == pytest.approx([0.25, 0.75])


def test_variant_ties_go_to_the_baseline() -> None:
    assert select_variant({"plain": 0.7, "checklist": 0.7}) == "plain"
    assert select_variant({"plain": 0.6, "checklist": 0.7}) == "checklist"
