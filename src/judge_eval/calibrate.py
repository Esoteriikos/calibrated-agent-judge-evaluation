"""Calibration: temperature scaling, isotonic regression, prompt variant selection."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from .stats import EPS


def split_instances(instance_ids: list[str] | set[str], seed: int = 0) -> tuple[set[str], set[str]]:
    """Deterministic 50/50 split by instance id. Membership never depends on the set."""
    train: set[str] = set()
    heldout: set[str] = set()
    for inst in instance_ids:
        h = hashlib.sha256(f"{seed}:{inst}".encode()).digest()
        (train if h[0] % 2 == 0 else heldout).add(inst)
    return train, heldout


def logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(q / (1 - q))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def _nll(logits: np.ndarray, truths: np.ndarray, temperature: float) -> float:
    p = np.clip(sigmoid(logits / temperature), EPS, 1 - EPS)
    t = truths.astype(float)
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))


@dataclass
class TemperatureScaler:
    """One scalar divides the judge's logit. Fitted by golden-section search on NLL."""

    temperature: float = 1.0

    def fit(self, logits: np.ndarray, truths: np.ndarray) -> TemperatureScaler:
        logits = np.asarray(logits, dtype=float)
        truths = np.asarray(truths, dtype=bool)
        if len(logits) < 2 or truths.all() or (~truths).all():
            self.temperature = 1.0
            return self
        lo, hi = math.log(0.05), math.log(50.0)
        phi = (math.sqrt(5) - 1) / 2
        a, b = lo, hi
        c, d = b - phi * (b - a), a + phi * (b - a)
        fc, fd = _nll(logits, truths, math.exp(c)), _nll(logits, truths, math.exp(d))
        for _ in range(80):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = _nll(logits, truths, math.exp(c))
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = _nll(logits, truths, math.exp(d))
        self.temperature = math.exp((a + b) / 2)
        return self

    def predict(self, logits: np.ndarray) -> np.ndarray:
        return sigmoid(np.asarray(logits, dtype=float) / self.temperature)


@dataclass
class IsotonicRegressor:
    """Monotone fit by pool-adjacent-violators: flat within a block, linear between blocks.

    Rows with equal scores are pooled first, since judges repeat the same few confidence
    values and the fit must not depend on row order. Predictions stay ``1 / (n + 2)`` away
    from 0 and 1, so a pure block in a small training half never claims certainty.
    """

    xs: np.ndarray | None = None
    ys: np.ndarray | None = None

    def fit(self, scores: np.ndarray, truths: np.ndarray) -> IsotonicRegressor:
        x = np.asarray(scores, dtype=float)
        y = np.asarray(truths, dtype=float)
        if len(x) == 0:
            self.xs, self.ys = np.array([0.0, 1.0]), np.array([0.0, 1.0])
            return self
        ux, inv = np.unique(x, return_inverse=True)
        count = np.bincount(inv).astype(float)
        total = np.bincount(inv, weights=y)
        # Blocks are [sum of y, rows, distinct scores].
        blocks: list[list[float]] = []
        for yi, ci in zip(total, count, strict=True):
            blocks.append([yi, ci, 1])
            while (
                len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]
            ):
                top = blocks.pop()
                blocks[-1] = [u + v for u, v in zip(blocks[-1], top, strict=True)]
        margin = 1.0 / (len(x) + 2)
        means = np.clip([b[0] / b[1] for b in blocks], margin, 1 - margin)
        # Every training score keeps its block's mean. Interpolating between block centres
        # instead would pull scores inside a block towards the neighbouring one.
        self.xs, self.ys = ux, np.repeat(means, [int(b[2]) for b in blocks])
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        if self.xs is None or self.ys is None:
            raise RuntimeError("fit before predict")
        return np.interp(np.asarray(scores, dtype=float), self.xs, self.ys)


def select_variant(train_accuracy: dict[str, float], baseline: str = "plain") -> str:
    """The variant with the best training agreement; ties go to the baseline."""
    if not train_accuracy:
        return baseline
    best = max(train_accuracy.values())
    if baseline in train_accuracy and train_accuracy[baseline] >= best:
        return baseline
    return sorted(k for k, v in train_accuracy.items() if v >= best)[0]
