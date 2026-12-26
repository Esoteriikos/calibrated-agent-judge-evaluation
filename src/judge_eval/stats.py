"""Agreement, misranking, calibration error and cluster-bootstrap intervals.

Every metric here is a function of per-instance sums. The bootstrap therefore never
re-reads the rows: it draws how often each instance appears, multiplies that by the
per-instance sums, and evaluates all resamples at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

EPS = 1e-6
BINS = 10
METRICS = ("accuracy", "misranking", "ece", "confidence_ece", "brier", "log_loss")


def correctness(scores: np.ndarray, truths: np.ndarray) -> np.ndarray:
    """1 where the judged side of 0.5 matches the truth, 0 where not, 0.5 at exactly 0.5."""
    scores = np.asarray(scores, dtype=float)
    hit = ((scores > 0.5) == np.asarray(truths, dtype=bool)).astype(float)
    return np.where(scores == 0.5, 0.5, hit)


def _bin_index(p: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(((p - lo) / (hi - lo) * BINS).astype(int), 0, BINS - 1)


@dataclass
class CalibrationBin:
    lo: float
    hi: float
    count: int
    mean_score: float | None
    frequency: float | None


def _curve(p: np.ndarray, outcome: np.ndarray, lo: float, hi: float) -> list[CalibrationBin]:
    edges = np.linspace(lo, hi, BINS + 1)
    which = _bin_index(p, lo, hi)
    out: list[CalibrationBin] = []
    for b in range(BINS):
        mask = which == b
        n = int(mask.sum())
        mean = float(p[mask].mean()) if n else None
        freq = float(outcome[mask].mean()) if n else None
        out.append(CalibrationBin(float(edges[b]), float(edges[b + 1]), n, mean, freq))
    return out


def calibration_curve(scores: np.ndarray, truths: np.ndarray) -> list[CalibrationBin]:
    """Judged probability of the proposition against how often it was true."""
    return _curve(np.asarray(scores, dtype=float), np.asarray(truths, dtype=float), 0.0, 1.0)


def confidence_curve(scores: np.ndarray, truths: np.ndarray) -> list[CalibrationBin]:
    """Judge confidence, max(p, 1 - p), against how often the verdict was right."""
    scores = np.asarray(scores, dtype=float)
    return _curve(np.maximum(scores, 1 - scores), correctness(scores, truths), 0.5, 1.0)


def _pair_counts(scores: np.ndarray, truths: np.ndarray) -> tuple[float, int]:
    """Misranked and total (true, false) pairs inside one instance; a tie counts half."""
    diff = scores[truths][:, None] - scores[~truths][None, :]
    return float((diff < 0).sum() + 0.5 * (diff == 0).sum()), int(diff.size)


@dataclass
class ClusterSums:
    """Per-instance sums from which every metric can be computed."""

    n: np.ndarray
    correct: np.ndarray
    sq_err: np.ndarray
    nll: np.ndarray
    gap: np.ndarray  # instance x bin: sum of (score - truth)
    conf_gap: np.ndarray  # instance x bin: sum of (confidence - correct)
    bad_pairs: np.ndarray
    pairs: np.ndarray

    @classmethod
    def build(
        cls, instance_ids: np.ndarray, scores: np.ndarray, truths: np.ndarray, pairwise: bool
    ) -> ClusterSums:
        """``pairwise`` rows are already pairs, so misranking is the share judged wrong."""
        scores = np.asarray(scores, dtype=float)
        truths = np.asarray(truths, dtype=bool)
        _, inv = np.unique(np.asarray(instance_ids), return_inverse=True)
        k = int(inv.max()) + 1 if len(inv) else 0
        t = truths.astype(float)
        right = correctness(scores, truths)
        conf = np.maximum(scores, 1 - scores)
        p = np.clip(scores, EPS, 1 - EPS)

        def per_instance(values: np.ndarray) -> np.ndarray:
            return np.bincount(inv, weights=values, minlength=k)

        gap = np.zeros((k, BINS))
        conf_gap = np.zeros((k, BINS))
        np.add.at(gap, (inv, _bin_index(scores, 0.0, 1.0)), scores - t)
        np.add.at(conf_gap, (inv, _bin_index(conf, 0.5, 1.0)), conf - right)
        n = per_instance(np.ones(len(scores)))
        if pairwise:
            bad, pairs = per_instance(1 - right), n.copy()
        else:
            counts = [_pair_counts(scores[inv == i], truths[inv == i]) for i in range(k)]
            bad = np.array([c[0] for c in counts])
            pairs = np.array([float(c[1]) for c in counts])
        return cls(
            n=n,
            correct=per_instance(right),
            sq_err=per_instance((scores - t) ** 2),
            nll=per_instance(-(t * np.log(p) + (1 - t) * np.log(1 - p))),
            gap=gap,
            conf_gap=conf_gap,
            bad_pairs=bad,
            pairs=pairs,
        )

    def metrics(self, weights: np.ndarray) -> dict[str, np.ndarray]:
        """Each metric for every row of ``weights`` (resamples x instances)."""
        w = np.atleast_2d(weights).astype(float)
        n = w @ self.n
        pairs = w @ self.pairs
        with np.errstate(divide="ignore", invalid="ignore"):
            return {
                "accuracy": (w @ self.correct) / n,
                "misranking": np.where(pairs > 0, (w @ self.bad_pairs) / pairs, np.nan),
                "ece": np.abs(w @ self.gap).sum(axis=1) / n,
                "confidence_ece": np.abs(w @ self.conf_gap).sum(axis=1) / n,
                "brier": (w @ self.sq_err) / n,
                "log_loss": (w @ self.nll) / n,
            }


def point_metrics(
    instance_ids: np.ndarray, scores: np.ndarray, truths: np.ndarray, pairwise: bool = False
) -> dict[str, float]:
    sums = ClusterSums.build(instance_ids, scores, truths, pairwise)
    values = sums.metrics(np.ones((1, len(sums.n))))
    return {name: float(v[0]) for name, v in values.items()}


@lru_cache(maxsize=4)
def resample_weights(n_instances: int, n_boot: int, seed: int) -> np.ndarray:
    """How often each instance is drawn in each resample (drawn with replacement)."""
    rng = np.random.default_rng(seed)
    p = np.full(n_instances, 1.0 / n_instances)
    return rng.multinomial(n_instances, p, size=n_boot)


@dataclass
class Interval:
    value: float | None
    lo: float | None
    hi: float | None

    def to_dict(self) -> dict[str, float | None]:
        return {"value": self.value, "lo": self.lo, "hi": self.hi}

    def fmt(self, digits: int = 3, sign: bool = False) -> str:
        if self.value is None:
            return "n/a"
        f = f"{'+' if sign else ''}.{digits}f"
        if self.lo is None or self.hi is None:
            return f"{self.value:{f}}"
        return f"{self.value:{f}} [{self.lo:{f}}, {self.hi:{f}}]"


def percentile_interval(value: float, draws: np.ndarray, level: float = 0.95) -> Interval:
    if np.isnan(value):
        return Interval(None, None, None)
    draws = draws[~np.isnan(draws)]
    if len(draws) == 0:
        return Interval(float(value), None, None)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(draws, [alpha, 1 - alpha])
    return Interval(float(value), float(lo), float(hi))


def bootstrap_metrics(
    instance_ids: np.ndarray,
    scores: np.ndarray,
    truths: np.ndarray,
    pairwise: bool = False,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Interval]:
    """Percentile intervals from resampling instances, never single runs.

    Runs of one issue are correlated, so they travel together. An instance drawn twice
    counts twice; its runs are never paired with their own copies.
    """
    sums = ClusterSums.build(instance_ids, scores, truths, pairwise)
    k = len(sums.n)
    point = sums.metrics(np.ones((1, k)))
    enough = k >= 2 and n_boot > 0
    draws = sums.metrics(resample_weights(k, n_boot, seed)) if enough else None
    return {
        m: percentile_interval(float(point[m][0]), draws[m] if draws else np.array([]))
        for m in METRICS
    }


def bootstrap_difference(
    instance_ids: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    truths: np.ndarray,
    pairwise: bool = False,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Interval]:
    """Interval on ``after - before`` for two score vectors over the same rows.

    Both are evaluated on the same resamples, so what they share cancels. This is the
    test of whether calibration helped; two overlapping intervals are not.
    """
    a = ClusterSums.build(instance_ids, before, truths, pairwise)
    b = ClusterSums.build(instance_ids, after, truths, pairwise)
    k = len(a.n)
    one = np.ones((1, k))
    pa, pb = a.metrics(one), b.metrics(one)
    enough = k >= 2 and n_boot > 0
    w = resample_weights(k, n_boot, seed) if enough else None
    da = a.metrics(w) if w is not None else None
    db = b.metrics(w) if w is not None else None
    return {
        m: percentile_interval(
            float(pb[m][0] - pa[m][0]), db[m] - da[m] if da and db else np.array([])
        )
        for m in METRICS
    }
