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


@dataclass
class LogisticCalibrator:
    """Logistic regression with a small L2 penalty on standardised inputs.

    With one input, the judge's logit, this is Platt scaling: a slope and an offset. The
    offset can correct a judge that says PASS too often, which a temperature cannot. With
    more inputs it can also change the order of runs.
    """

    penalty: float = 1.0
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    weights: np.ndarray | None = None  # offset first

    def _design(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        z = (x.reshape(len(x), -1) - self.mean) / self.scale
        return np.hstack([np.ones((len(z), 1)), z])

    def fit(self, x: np.ndarray, truths: np.ndarray) -> LogisticCalibrator:
        columns = np.asarray(x, dtype=float).reshape(len(x), -1)
        y = np.asarray(truths, dtype=float)
        self.mean = columns.mean(axis=0)
        spread = columns.std(axis=0)
        self.scale = np.where(spread > 1e-9, spread, 1.0)
        z = self._design(columns)
        # The offset is penalised only enough to stay finite when all outcomes are equal.
        ridge = np.diag([1e-3] + [self.penalty] * (z.shape[1] - 1))
        w = np.zeros(z.shape[1])

        def loss(v: np.ndarray) -> float:
            m = z @ v
            return float(np.logaddexp(0, m).sum() - y @ m + 0.5 * v @ ridge @ v)

        current = loss(w)
        for _ in range(100):
            p = sigmoid(z @ w)
            gradient = z.T @ (p - y) + ridge @ w
            curvature = (z * (p * (1 - p))[:, None]).T @ z + ridge
            step = np.linalg.solve(curvature, gradient)
            size = 1.0
            while loss(w - size * step) > current and size > 1e-6:
                size /= 2
            w = w - size * step
            previous, current = current, loss(w)
            if previous - current < 1e-9:
                break
        self.weights = w
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("fit before predict")
        return sigmoid(self._design(x) @ self.weights)


FLAT_SLOPE = 0.01


@dataclass
class WithinIssueRanker:
    """Learns the order from runs of the same issue, then a slope and offset on top.

    A plain regression over runs mostly learns which issues are hard: a long patch goes with
    failure because hard issues need long patches. That improves the probabilities and says
    nothing about which of two runs on one issue is better. Here the weights are fitted on
    differences between a resolved and an unresolved run of one issue, where whatever the
    two share cancels.
    """

    penalty: float = 1.0
    scale: np.ndarray | None = None
    weights: np.ndarray | None = None
    outer: LogisticCalibrator | None = None

    def fit(self, x: np.ndarray, truths: np.ndarray, issues: np.ndarray) -> WithinIssueRanker:
        columns = np.asarray(x, dtype=float).reshape(len(x), -1)
        truths = np.asarray(truths, dtype=bool)
        spread = columns.std(axis=0)
        self.scale = np.where(spread > 1e-9, spread, 1.0)
        z = columns / self.scale
        gaps: list[np.ndarray] = []
        shares: list[float] = []
        for issue in np.unique(issues):
            here = issues == issue
            good, bad = z[here & truths], z[here & ~truths]
            if len(good) and len(bad):
                gaps.append((good[:, None, :] - bad[None, :, :]).reshape(-1, z.shape[1]))
                # Each issue weighs as much as its number of independent comparisons.
                n = len(good) * len(bad)
                shares += [min(len(good), len(bad)) / n] * n
        self.weights = np.zeros(z.shape[1])
        if gaps:
            self.weights = self._solve(np.vstack(gaps), np.array(shares))
        self.outer = LogisticCalibrator(penalty=1e-3).fit(z @ self.weights, truths)
        if self.outer.weights[1] <= 0:
            # Over all runs the score can fall with success, because hard issues take more
            # work. That slope would reverse the order just learned. Keep the order, and let
            # the probabilities stay close to the base rate: the score says little about them.
            base = float(np.clip(truths.mean(), 1e-3, 1 - 1e-3))
            self.outer.weights = np.array([float(logit(base)), FLAT_SLOPE])
        return self

    def _solve(self, d: np.ndarray, share: np.ndarray) -> np.ndarray:
        """Newton steps for the penalised likelihood that every gap points the right way."""
        w = np.zeros(d.shape[1])
        ridge = self.penalty * np.eye(d.shape[1])

        def loss(v: np.ndarray) -> float:
            return float(share @ np.logaddexp(0, -d @ v) + 0.5 * v @ ridge @ v)

        current = loss(w)
        for _ in range(100):
            p = sigmoid(-d @ w)
            gradient = -d.T @ (share * p) + ridge @ w
            curvature = (d * (share * p * (1 - p))[:, None]).T @ d + ridge
            step = np.linalg.solve(curvature, gradient)
            size = 1.0
            while loss(w - size * step) > current and size > 1e-6:
                size /= 2
            w = w - size * step
            previous, current = current, loss(w)
            if previous - current < 1e-9:
                break
        return w

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None or self.outer is None:
            raise RuntimeError("fit before predict")
        columns = np.asarray(x, dtype=float).reshape(len(x), -1)
        return self.outer.predict(columns / self.scale @ self.weights)


def fold_of(instance_id: str, folds: int, seed: int = 0) -> int:
    """Which fold an issue belongs to. Depends on nothing but the id and the seed."""
    return (
        int.from_bytes(hashlib.sha256(f"fold:{seed}:{instance_id}".encode()).digest()[:4]) % folds
    )


def select_variant(train_accuracy: dict[str, float], baseline: str = "plain") -> str:
    """The variant with the best training agreement; ties go to the baseline."""
    if not train_accuracy:
        return baseline
    best = max(train_accuracy.values())
    if baseline in train_accuracy and train_accuracy[baseline] >= best:
        return baseline
    return sorted(k for k, v in train_accuracy.items() if v >= best)[0]
