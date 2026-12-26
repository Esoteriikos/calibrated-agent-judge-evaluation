"""Test each design choice on issues that its calibration never saw.

Every method is cross-fitted: issues are split into folds, and each issue is scored by a fit
on the other folds. All issues then count as held out, which matters for misranking, since
only issues whose runs differ in outcome say anything about it. A choice is a pair of
methods that differ in one thing, compared on the same bootstrap resamples.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .calibrate import (
    IsotonicRegressor,
    LogisticCalibrator,
    TemperatureScaler,
    WithinIssueRanker,
    fold_of,
    logit,
    sigmoid,
)
from .features import FEATURES, feature_vector
from .models import Judgment, Run
from .stats import Interval, bootstrap_difference, bootstrap_metrics

BASE = "plain"
AGENT_ONLY = "agent's name only"
SHOWN = (
    ("log_loss", "Log loss"),
    ("confidence_ece", "Confidence ECE"),
    ("misranking", "Misranking"),
)
# A stated confidence of 1.0 is read as 0.99 when it becomes a logit. Without a bound, a
# judge that always says 1.0 would decide every fit by itself.
STATED_BOUND = 0.99


Predict = Callable[[np.ndarray], np.ndarray]


def _raw(x: np.ndarray, y: np.ndarray, issues: np.ndarray) -> Predict:
    return lambda q: sigmoid(q[:, 0])


def _temperature(x: np.ndarray, y: np.ndarray, issues: np.ndarray) -> Predict:
    fit = TemperatureScaler().fit(x[:, 0], y)
    return lambda q: fit.predict(q[:, 0])


def _isotonic(x: np.ndarray, y: np.ndarray, issues: np.ndarray) -> Predict:
    fit = IsotonicRegressor().fit(sigmoid(x[:, 0]), y)
    return lambda q: fit.predict(sigmoid(q[:, 0]))


def _logistic(x: np.ndarray, y: np.ndarray, issues: np.ndarray) -> Predict:
    return LogisticCalibrator().fit(x, y).predict


def _within_issue(x: np.ndarray, y: np.ndarray, issues: np.ndarray) -> Predict:
    return WithinIssueRanker().fit(x, y, issues).predict


FITS = {
    "none": _raw,
    "temperature": _temperature,
    "isotonic": _isotonic,
    "logistic": _logistic,
    "within issue": _within_issue,
}


@dataclass
class Method:
    """Inputs for every row and the way they are turned into a probability."""

    inputs: np.ndarray
    fit: str


@dataclass
class Rows:
    """One mode's judgments, one row per run (or per pair), and the methods over them."""

    instance_ids: np.ndarray
    truths: np.ndarray
    agents: np.ndarray
    pairwise: bool
    methods: dict[str, Method] = field(default_factory=dict)
    choices: list[tuple[str, str, str]] = field(default_factory=list)

    def folds(self, k: int, seed: int) -> np.ndarray:
        return np.array([fold_of(i, k, seed) for i in self.instance_ids])


def cross_fit(
    rows: Rows, m: Method, folds: np.ndarray, leave_out_agent: bool = False
) -> np.ndarray:
    """Probabilities where no row was scored by a fit that saw its issue (or its agent)."""
    out = np.full(len(rows.truths), np.nan)
    agents = np.unique(rows.agents) if leave_out_agent else [None]
    for f in np.unique(folds):
        for agent in agents:
            test = folds == f
            train = ~test
            if agent is not None:
                test = test & (rows.agents == agent)
                train = train & (rows.agents != agent)
            if test.any() and train.any():
                predict = FITS[m.fit](m.inputs[train], rows.truths[train], rows.instance_ids[train])
                out[test] = predict(m.inputs[test])
            elif test.any():
                raise ValueError("too few issues or agents to cross-fit")
    return out


def _stated(j: Judgment) -> float:
    return float(logit(np.clip(j.stated_score, 1 - STATED_BOUND, STATED_BOUND)))


def _signal(j: Judgment) -> float:
    """The judge's logit from its verdict token, or from the stated confidence."""
    return _stated(j) if j.logit is None else j.logit


def _by_prompt(js: list[Judgment]) -> tuple[list[dict[str, Judgment]], list[str]]:
    """Rows that every prompt has, each as {prompt: judgment}, and the prompts, base first."""
    prompts = sorted({j.variant for j in js}, key=lambda v: (v != BASE, v))
    table: dict[tuple[str, str | None], dict[str, Judgment]] = {}
    for j in js:
        table.setdefault((j.run_id, j.pair_id), {})[j.variant] = j
    full = [table[k] for k in sorted(table, key=str) if len(table[k]) == len(prompts)]
    return full, prompts


def pointwise_rows(js: list[Judgment], runs: dict[str, Run]) -> Rows:
    table, prompts = _by_prompt(js)
    base = [row[prompts[0]] for row in table]
    rows = Rows(
        instance_ids=np.array([j.instance_id for j in base]),
        truths=np.array([j.truth for j in base], dtype=bool),
        agents=np.array([runs[j.run_id].agent for j in base]),
        pairwise=False,
    )
    stated = np.array([[_stated(j)] for j in base])
    signal = np.array([[_signal(j)] for j in base])
    features = np.array([feature_vector(runs[j.run_id]) for j in base])
    m, c = rows.methods, rows.choices
    m["judge, uncalibrated"] = Method(signal, "none")
    m["judge, temperature"] = Method(signal, "temperature")
    m["judge, slope and offset"] = Method(signal, "logistic")
    m["judge, isotonic"] = Method(signal, "isotonic")
    if any(j.logit is not None for j in base):
        m["stated confidence, uncalibrated"] = Method(stated, "none")
        m["stated confidence, temperature"] = Method(stated, "temperature")
        c.append(
            (
                "Token probability instead of stated confidence",
                "stated confidence, temperature",
                "judge, temperature",
            )
        )
    c.append(("Temperature instead of nothing", "judge, uncalibrated", "judge, temperature"))
    c.append(("An offset next to the temperature", "judge, temperature", "judge, slope and offset"))
    c.append(("Isotonic instead of a line", "judge, slope and offset", "judge, isotonic"))
    if len(prompts) > 1:
        mean = np.array([[np.mean([_signal(row[v]) for v in prompts])] for row in table])
        name = f"mean of {len(prompts)} prompts, slope and offset"
        m[name] = Method(mean, "logistic")
        c.append(("Averaging the prompts", "judge, slope and offset", name))
    m["run features only"] = Method(features, "logistic")
    m["judge and run features"] = Method(np.hstack([signal, features]), "logistic")
    c.append(
        ("Run features next to the judge", "judge, slope and offset", "judge and run features")
    )
    c.append(("The judge next to run features", "run features only", "judge and run features"))
    ordered = "judge and run features, order learned within issues"
    m[ordered] = Method(np.hstack([signal, features]), "within issue")
    c.append(("Learning the order within issues", "judge and run features", ordered))
    c.append(("The within-issue order, not the judge alone", "judge, uncalibrated", ordered))
    names = np.unique(rows.agents)
    if len(names) > 1:
        # Agents differ in skill, so naming the agent already ranks runs better than chance.
        m[AGENT_ONLY] = Method((rows.agents[:, None] == names).astype(float), "logistic")
        c.append(("The within-issue order, not the agent's name", AGENT_ONLY, ordered))
    return rows


def pairwise_rows(js: list[Judgment], pointwise: list[Judgment]) -> Rows | None:
    """One row per pair, in an orientation fixed by the run ids, not by the outcome."""
    base = {(j.run_id, j.pair_id): j for j in js if j.variant == BASE}
    pairs = sorted({tuple(sorted(k, key=lambda r: (fold_of(str(r), 2), str(r)))) for k in base})
    both = [p for p in pairs if p in base and p[::-1] in base]
    use = both or [p if p in base else p[::-1] for p in pairs]
    if not use:
        return None
    first = [base[p] for p in use]
    rows = Rows(
        instance_ids=np.array([j.instance_id for j in first]),
        truths=np.array([j.truth for j in first], dtype=bool),
        agents=np.array(["" for _ in first]),
        pairwise=True,
    )
    shown_first = np.array([[_signal(j)] for j in first])
    m, c = rows.methods, rows.choices
    m["one order, uncalibrated"] = Method(shown_first, "none")
    m["one order, temperature"] = Method(shown_first, "temperature")
    m["one order, slope and offset"] = Method(shown_first, "logistic")
    c.append(
        ("Temperature instead of nothing", "one order, uncalibrated", "one order, temperature")
    )
    c.append(
        ("An offset for position bias", "one order, temperature", "one order, slope and offset")
    )
    best = "one order, temperature"
    if both:
        swapped = np.array([[_signal(base[p[::-1]])] for p in use])
        best = "both orders averaged, temperature"
        m[best] = Method((shown_first - swapped) / 2, "temperature")
        c.append(("Asking in both orders", "one order, temperature", best))
    single = {j.run_id: _signal(j) for j in pointwise if j.variant == BASE}
    if all(r in single for p in use for r in p):
        gap = np.array([[single[a] - single[b]] for a, b in use])
        m["difference of two single-run scores"] = Method(gap, "temperature")
        c.append(("Comparing two runs in one prompt", "difference of two single-run scores", best))
    return rows


def _verdict(iv: Interval) -> str:
    if iv.lo is None or iv.hi is None:
        return "not compared" if iv.value is None else "no interval"
    if max(abs(iv.lo), abs(iv.hi)) < 0.0005:
        return "same"
    if iv.hi < 0:
        return "better"
    return "worse" if iv.lo > 0 else "unclear"


def _compare_rows(
    rows: Rows, other: Rows | None, folds: int, n_boot: int, seed: int
) -> dict[str, Any]:
    assigned = rows.folds(folds, seed)
    scores = {name: cross_fit(rows, m, assigned) for name, m in rows.methods.items()}
    choices = list(rows.choices)
    fits = ("logistic", "within issue")
    fitted = [
        n
        for n, m in rows.methods.items()
        if m.fit in fits and not rows.pairwise and n != AGENT_ONLY
    ]
    unranked: set[str] = set()
    if not rows.pairwise and len(np.unique(rows.agents)) > 1:
        for name in fitted:
            moved = f"{name}, fitted without this agent"
            scores[moved] = cross_fit(rows, rows.methods[name], assigned, leave_out_agent=True)
            # Each agent gets its own fit here, with an offset that is low for good agents and
            # high for poor ones. Scores of different agents cannot be ranked against each other.
            unranked.add(moved)
            choices.append((f"Moving to an agent it never saw: {name}", name, moved))
    if other is not None:
        for name in fitted:
            if name in other.methods:
                m, o = rows.methods[name], other.methods[name]
                moved = f"{name}, fitted on the other benchmark"
                scores[moved] = FITS[m.fit](o.inputs, other.truths, other.instance_ids)(m.inputs)
                choices.append((f"Moving from another benchmark: {name}", name, moved))
    ids, truths = rows.instance_ids, rows.truths
    result: dict[str, Any] = {
        "rows": len(truths),
        "instances": len(np.unique(ids)),
        "true_share": float(truths.mean()),
        "methods": {
            name: {
                k: v.to_dict()
                for k, v in bootstrap_metrics(ids, p, truths, rows.pairwise, n_boot, seed).items()
            }
            for name, p in scores.items()
        },
        "choices": [],
    }
    nothing = Interval(None, None, None)
    for name in unranked:
        result["methods"][name]["misranking"] = nothing.to_dict()
    for question, a, b in choices:
        diff = bootstrap_difference(ids, scores[a], scores[b], truths, rows.pairwise, n_boot, seed)
        if b in unranked:
            diff["misranking"] = nothing
        result["choices"].append(
            {
                "choice": question,
                "from": a,
                "to": b,
                "change": {k: v.to_dict() for k, v in diff.items()},
                "verdict": {k: _verdict(diff[k]) for k, _ in SHOWN},
            }
        )
    if not rows.pairwise:
        alone = LogisticCalibrator().fit(rows.methods["judge, slope and offset"].inputs, truths)
        result["judge_slope"] = round(float(alone.weights[1]), 3)
        x = rows.methods["judge and run features"].inputs
        weights = {
            "over all runs": LogisticCalibrator().fit(x, truths).weights[1:],
            "within issues": WithinIssueRanker().fit(x, truths, ids).weights,
        }
        result["feature_weights"] = {
            how: dict(zip(("judge", *FEATURES), (round(float(v), 3) for v in w), strict=True))
            for how, w in weights.items()
        }
    return result


def compare(
    judgments: list[Judgment],
    runs: list[Run],
    fit_on: tuple[list[Judgment], list[Run]] | None = None,
    folds: int = 5,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """The content of ``choices.json``."""

    def split(js: list[Judgment]) -> dict[str, list[Judgment]]:
        out: dict[str, list[Judgment]] = {}
        for j in js:
            out.setdefault(j.mode, []).append(j)
        return out

    here = split(judgments)
    there = split(fit_on[0]) if fit_on else {}
    by_id = {r.run_id: r for r in runs}
    other_runs = {r.run_id: r for r in fit_on[1]} if fit_on else {}
    modes: dict[str, Any] = {}
    skipped: dict[str, int] = {}
    for mode in sorted(here):
        if mode == "pairwise":
            rows = pairwise_rows(here[mode], here.get("pointwise-rubric", []))
            other = None
        else:
            rows = pointwise_rows(here[mode], by_id)
            other = pointwise_rows(there[mode], other_runs) if mode in there else None
        if rows is None:
            continue
        issues = len(np.unique(rows.instance_ids))
        if issues < 2 * folds:
            skipped[mode] = issues
        else:
            modes[mode] = _compare_rows(rows, other, folds, n_boot, seed)
    return {
        "judge": judgments[0].judge,
        "folds": folds,
        "bootstrap": n_boot,
        "seed": seed,
        "modes": modes,
        "skipped": skipped,
    }


def render_choices(result: dict[str, Any]) -> str:
    head = " | ".join(title for _, title in SHOWN)
    lines = [
        f"# Design choices: {result['judge']}",
        "",
        f"- command: `{result.get('command', '')}`",
        f"- {result['folds']}-fold cross-fitting by issue, 95% intervals from "
        f"{result['bootstrap']} bootstrap resamples of issues",
        "- lower is better in every column",
        "",
    ]
    for mode, issues in result["skipped"].items():
        lines += [f"{mode} has {issues} issues, too few for {result['folds']} folds.", ""]
    for mode, m in result["modes"].items():
        unit = "pairs" if mode == "pairwise" else "runs"
        lines += [
            f"## {mode}",
            "",
            f"{m['rows']} {unit} on {m['instances']} issues.",
            "",
            f"| Method | {head} |",
            "|---" * (len(SHOWN) + 1) + "|",
        ]
        for name, metrics in m["methods"].items():
            cells = " | ".join(Interval(**metrics[k]).fmt() for k, _ in SHOWN)
            lines.append(f"| {name} | {cells} |")
        lines += ["", f"| Choice | {head} |", "|---" * (len(SHOWN) + 1) + "|"]
        for c in m["choices"]:
            cells = " | ".join(
                f"{Interval(**c['change'][k]).fmt(sign=True)} {c['verdict'][k]}" for k, _ in SHOWN
            )
            lines.append(f"| {c['choice']} | {cells} |")
        if "feature_weights" in m:
            slope = m["judge_slope"]
            lines += ["", f"The judge alone has slope {slope:+.2f} per standard deviation."]
            if slope < 0:
                lines.append(
                    "It is negative: this judge scores failed runs higher, so a fit reverses it."
                )
            over, within = m["feature_weights"].values()
            lines += [
                "",
                "Weight of one standard deviation of each input, fitted on all issues:",
                "",
                "| Input | Over all runs | Within issues |",
                "|---|---|---|",
            ]
            lines += [f"| {k} | {over[k]:+.2f} | {within[k]:+.2f} |" for k in over]
        lines.append("")
    lines += [
        "A choice is better or worse when its interval excludes 0. About one comparison in 20",
        "does so by chance. The intervals cover which issues were drawn, not the refitting of",
        "the calibration on each resample. Resampling adds noise to every bin, so an interval on",
        "calibration error can lie above its value.",
        "",
    ]
    return "\n".join(lines)
