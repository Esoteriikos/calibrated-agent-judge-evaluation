"""Where a judge goes wrong: error rates by kind of run, and its most confident mistakes.

Two rates are kept apart, since they have different costs and different causes. *False PASS*
is the share of unresolved runs the judge accepts; *false FAIL* the share of resolved runs it
rejects. Each is compared between the runs in a category and all others, on the same
bootstrap resamples of issues.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .features import PatchShape, ran_code_late, read_patch
from .models import Instance, Judgment, Run
from .render import RenderLimits
from .stats import Interval, percentile_interval, resample_weights

# Edits this many lines apart still count as the same place.
NEAR = 3
# Fewer issues than this on either side of a comparison give no usable interval.
MIN_ISSUES = 10

PATCH_KINDS = {
    "no patch": "the agent submitted nothing",
    "no source file": "only tests, docs or helper scripts were edited",
    "other files": "none of the files the reference patch edits",
    "some of the files": "a partial patch: at least one file of the reference is missing",
    "right files, other place": "all files of the reference, none of its lines",
    "right place": "all files of the reference, at the same lines; if unresolved, a near miss",
}
VIEW_KINDS = {
    "most steps hidden": "more than half of the steps were left out of the prompt",
    "patch cut": "the middle of the patch was left out of the prompt",
    "issue cut": "the middle of the issue text was left out of the prompt",
    "not submitted": "the agent stopped for another reason than submitting",
    "no code run at the end": "none of the last ten steps ran tests or a script",
}


def _near(a: PatchShape, b: PatchShape, files: set[str]) -> bool:
    return any(
        lo - NEAR <= end and start <= hi + NEAR
        for f in files
        for lo, hi in a.hunks.get(f, [])
        for start, end in b.hunks.get(f, [])
    )


def patch_kind(run: Run, instance: Instance) -> str:
    """Exactly one of PATCH_KINDS, from comparing the patch with the reference."""
    if not run.patch.strip():
        return "no patch"
    ours, reference = read_patch(run.patch), read_patch(instance.gold_patch)
    mine = set(ours.source_files)
    wanted = set(reference.source_files) or set(reference.files)
    if not mine and not set(ours.files) & wanted:
        return "no source file"
    found = set(ours.files) & wanted
    if not found:
        return "other files"
    if found != wanted:
        return "some of the files"
    return "right place" if _near(ours, reference, found) else "right files, other place"


def view_kinds(run: Run, limits: RenderLimits) -> list[str]:
    """Which of VIEW_KINDS hold. They can overlap."""
    checks = {
        "most steps hidden": len(run.steps) > 2 * limits.steps,
        "patch cut": len(run.patch.strip()) > limits.patch,
        "issue cut": len(run.problem.strip()) > limits.problem,
        "not submitted": run.exit_status.lower() != "submitted",
        "no code run at the end": not ran_code_late(run),
    }
    return [k for k, v in checks.items() if v]


@dataclass
class _Table:
    """Judgments of one mode and prompt, with what is needed to count errors."""

    issue: np.ndarray  # index of each row's issue
    truth: np.ndarray
    passed: np.ndarray
    failed: np.ndarray
    weights: np.ndarray  # resamples x issues

    def rate(self, error: str, mask: np.ndarray) -> tuple[Interval, np.ndarray, int, int]:
        """Rate, its draws, the number of rows and the number of issues behind it."""
        base, wrong = (
            (~self.truth, self.passed) if error == "false_pass" else (self.truth, self.failed)
        )
        rows = mask & base
        k = self.weights.shape[1]
        n = np.bincount(self.issue[rows], minlength=k).astype(float)
        bad = np.bincount(self.issue[rows & wrong], minlength=k).astype(float)
        issues = int((n > 0).sum())
        if not issues:
            return Interval(None, None, None), np.array([]), 0, 0
        with np.errstate(divide="ignore", invalid="ignore"):
            draws = (self.weights @ bad) / (self.weights @ n)
        value = float(bad.sum() / n.sum())
        if issues < MIN_ISSUES:
            return Interval(value, None, None), draws, int(n.sum()), issues
        return percentile_interval(value, draws), draws, int(n.sum()), issues


def _category(t: _Table, mask: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {"runs": int(mask.sum())}
    for error in ("false_pass", "false_fail"):
        here, draws, n, issues = t.rate(error, mask)
        rest, rest_draws, _, rest_issues = t.rate(error, ~mask)
        change = Interval(None, None, None)
        if min(issues, rest_issues) >= MIN_ISSUES:
            change = percentile_interval(here.value - rest.value, draws - rest_draws)
        out[error] = {
            "runs": n,
            "issues": issues,
            "rate": here.to_dict(),
            "rest": rest.value,
            "change": change.to_dict(),
        }
    return out


def _worst(js: list[Judgment], kinds: dict[str, list[str]], n: int) -> list[dict[str, Any]]:
    """The most confident wrong verdicts, at most one per issue."""
    wrong = [j for j in js if j.verdict is not None and j.verdict != j.truth]
    # The token logit breaks ties between the many replies that state the same confidence.
    wrong.sort(key=lambda j: (-abs(j.stated_score - 0.5), -abs(j.logit or 0), j.run_id))
    seen: set[str] = set()
    out = []
    for j in wrong:
        if j.instance_id in seen:
            continue
        seen.add(j.instance_id)
        out.append(
            {
                "run_id": j.run_id,
                "said": "PASS" if j.verdict else "FAIL",
                "confidence": j.confidence,
                "kinds": kinds[j.run_id],
                "reply": j.raw.strip()[:400],
            }
        )
        if len(out) == n:
            break
    return out


def _orders(js: list[Judgment]) -> dict[str, Any] | None:
    """How often a pair's answer depends on which run is shown first."""
    by_key = {(j.run_id, j.pair_id): j for j in js}
    both = [
        (j, by_key[(j.pair_id, j.run_id)])
        for j in js
        if str(j.run_id) < str(j.pair_id) and (j.pair_id, j.run_id) in by_key
    ]
    read = [(a, b) for a, b in both if a.verdict is not None and b.verdict is not None]
    if not read:
        return None
    first = sum(bool(a.verdict and b.verdict) for a, b in read)
    second = sum(not a.verdict and not b.verdict for a, b in read)
    return {
        "pairs": len(read),
        "first_both_times": first / len(read),
        "second_both_times": second / len(read),
    }


def _against(js: list[Judgment], other: list[Judgment], names: tuple[str, str]) -> dict[str, Any]:
    """Whether two judges fail on the same runs. Shared mistakes cannot be voted away."""
    theirs = {j.run_id: j for j in other}
    shared = [(j, theirs[j.run_id]) for j in js if j.run_id in theirs]
    a = np.array([j.verdict != j.truth for j, _ in shared], dtype=bool)
    b = np.array([o.verdict != o.truth for _, o in shared], dtype=bool)
    if not shared:
        return {}
    return {
        "judges": list(names),
        "runs": len(shared),
        "error": [float(a.mean()), float(b.mean())],
        "both_wrong": float((a & b).mean()),
        "both_wrong_if_independent": float(a.mean() * b.mean()),
    }


def catalogue(
    judgments: list[Judgment],
    runs: list[Run],
    instances: dict[str, Instance],
    limits: RenderLimits,
    against: list[Judgment] | None = None,
    examples: int = 10,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """The content of ``failures.json``."""
    by_id = {r.run_id: r for r in runs}
    judged = {j.run_id for j in judgments if j.mode != "pairwise"}
    kinds = {
        i: [patch_kind(by_id[i], instances[by_id[i].instance_id]), *view_kinds(by_id[i], limits)]
        for i in judged
    }
    agents = sorted({by_id[i].agent for i in judged})
    groups: dict[tuple[str, str], list[Judgment]] = defaultdict(list)
    for j in judgments:
        groups[(j.mode, j.variant)].append(j)
    others: dict[tuple[str, str], list[Judgment]] = defaultdict(list)
    for j in against or []:
        others[(j.mode, j.variant)].append(j)

    tables = []
    for (mode, variant), js in sorted(groups.items()):
        entry: dict[str, Any] = {"mode": mode, "prompt": variant}
        if mode == "pairwise":
            orders = _orders(js)
            if orders is None:
                continue
            entry["orders"] = orders
            tables.append(entry)
            continue
        names, issue = np.unique([j.instance_id for j in js], return_inverse=True)
        t = _Table(
            issue=issue,
            truth=np.array([j.truth for j in js], dtype=bool),
            passed=np.array([j.verdict is True for j in js]),
            failed=np.array([j.verdict is False for j in js]),
            weights=resample_weights(len(names), n_boot, seed),
        )
        entry["all"] = {
            e: t.rate(e, np.ones(len(js), dtype=bool))[0].to_dict()
            for e in ("false_pass", "false_fail")
        }
        entry["unreadable"] = sum(j.verdict is None for j in js)
        entry["categories"] = {}
        for kind in (*PATCH_KINDS, *VIEW_KINDS):
            mask = np.array([kind in kinds[j.run_id] for j in js])
            if mask.any():
                entry["categories"][kind] = _category(t, mask)
        if len(agents) > 1:
            for agent in agents:
                mask = np.array([by_id[j.run_id].agent == agent for j in js])
                entry["categories"][f"agent {agent}"] = _category(t, mask)
        entry["worst"] = _worst(js, kinds, examples)
        # A judge that ignores the prompt has only "plain", so it is compared with every prompt.
        rival = others.get((mode, variant)) or others.get((mode, "plain"))
        if rival:
            entry["against"] = _against(js, rival, (js[0].judge, rival[0].judge))
        tables.append(entry)
    return {
        "judge": judgments[0].judge,
        "limits": asdict(limits),
        "bootstrap": n_boot,
        "seed": seed,
        "tables": tables,
    }


def _cell(e: dict[str, Any]) -> str:
    if not e["runs"]:
        return "none"
    change = Interval(**e["change"])
    text = f"{Interval(**e['rate']).fmt(2)} of {e['runs']}"
    if change.value is None:
        return text
    mark = "more" if change.lo > 0 else "fewer" if change.hi < 0 else "unclear"
    return f"{text}, {mark} ({change.fmt(2, sign=True)})"


def render_catalogue(result: dict[str, Any]) -> str:
    lines = [
        f"# Judge failures: {result['judge']}",
        "",
        f"- command: `{result.get('command', '')}`",
        f"- 95% intervals from {result['bootstrap']} bootstrap resamples of issues",
        "- False PASS: share of unresolved runs that were accepted",
        "- False FAIL: share of resolved runs that were rejected",
        '- "more" and "fewer" compare a category with all other runs, when the interval on the',
        f"  difference excludes 0. Categories with under {MIN_ISSUES} issues are not compared",
        "",
    ]
    for t in result["tables"]:
        lines += [f"## {t['mode']}, prompt {t['prompt']}", ""]
        if "orders" in t:
            o = t["orders"]
            lines += [
                f"{o['pairs']} pairs were shown in both orders. The judge chose whichever run was "
                f"first both times in {o['first_both_times']:.0%} of them, and whichever was "
                f"second both times in {o['second_both_times']:.0%}.",
                "",
            ]
            continue
        lines += ["| Runs | False PASS | False FAIL |", "|---|---|---|"]
        whole = " | ".join(Interval(**t["all"][e]).fmt(2) for e in ("false_pass", "false_fail"))
        lines.append(f"| all | {whole} |")
        for name, c in t["categories"].items():
            lines.append(f"| {name} | {_cell(c['false_pass'])} | {_cell(c['false_fail'])} |")
        lines.append("")
        if t.get("against"):
            a = t["against"]
            lines += [
                f"On {a['runs']} shared runs, {a['judges'][0]} is wrong on {a['error'][0]:.1%} and "
                f"{a['judges'][1]} on {a['error'][1]:.1%}. Both are wrong on "
                f"{a['both_wrong']:.1%}; independent mistakes would give "
                f"{a['both_wrong_if_independent']:.1%}.",
                "",
            ]
        if t["worst"]:
            lines += ["Most confident mistakes, one per issue:", ""]
            for w in t["worst"]:
                sure = "no confidence" if w["confidence"] is None else f"{w['confidence']:.2f}"
                said = f"said {w['said']} ({sure})"
                lines.append(f"- `{w['run_id']}`: {said}. {', '.join(w['kinds'])}")
            lines.append("")
    lines += ["## Categories", ""]
    lines += [f"- **{k}**: {v}" for k, v in (PATCH_KINDS | VIEW_KINDS).items()]
    lines.append("")
    return "\n".join(lines)
