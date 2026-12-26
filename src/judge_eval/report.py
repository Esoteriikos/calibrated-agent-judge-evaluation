"""Write a results folder: metrics.json, report.md and two plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .stats import Interval

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = ("#257de0", "#f47230", "#00b894")
COLUMNS = (
    ("accuracy", "Accuracy"),
    ("misranking", "Misranking"),
    ("confidence_ece", "Confidence ECE"),
    ("ece", "Probability ECE"),
    ("brier", "Brier"),
    ("log_loss", "Log loss"),
)
NOTES = """\
- **Misranking**, pointwise: over pairs of a resolved and an unresolved run of the same issue,
  the share where the unresolved run scores higher. A tie counts half. Pairwise: the share of
  pairs judged the wrong way.
- **Confidence ECE**: gap between the judge's confidence and how often its verdict was right,
  weighted over 10 bins. **Probability ECE**: the same for the judged probability of "resolved".
- **Change** is the method minus the first row on the same resamples. An interval that excludes
  0 is a difference larger than the sampling error over issues.
- Accuracy is higher-is-better. Every other column is lower-is-better."""


def _cells(metrics: dict[str, Any], sign: bool = False) -> str:
    return " | ".join(Interval(**metrics[key]).fmt(sign=sign) for key, _ in COLUMNS)


def method_name(row: dict[str, Any]) -> str:
    name = f"{row['prompt']}, {row['confidence']} confidence"
    if row["calibration"] == "temperature":
        return f"{name}, temperature {row['temperature']:.2f}"
    return name if row["calibration"] == "none" else f"{name}, {row['calibration']}"


def _table(first: str, rows: list[tuple[str, str]]) -> list[str]:
    head = " | ".join([first] + [title for _, title in COLUMNS])
    return [f"| {head} |", "|---" * (len(COLUMNS) + 1) + "|"] + [f"| {a} | {b} |" for a, b in rows]


def render_markdown(metrics: dict[str, Any], provenance: dict[str, Any]) -> str:
    split = metrics["split"]
    lines = [f"# Judge report: {metrics['judge']}", ""]
    for key, value in provenance.items():
        if key == "commands":
            lines += [f"- command: `{c}`" for c in value]
        elif key == "speed":
            lines += [
                f"- speed: {s['calls']} calls in {s['seconds']} s with {s['concurrency']} at once, "
                f"{s['calls_per_second']} per second"
                for s in value
            ]
        elif value not in (None, "", {}):
            shown = json.dumps(value) if isinstance(value, dict) else value
            lines.append(f"- {key.replace('_', ' ')}: {shown}")
    lines += [
        "",
        f"Issues are split by id (seed {split['seed']}): {split['train']} to fit calibration, "
        f"{split['heldout']} held out. Brackets are 95% intervals from {metrics['bootstrap']} "
        "bootstrap resamples of issues.",
        "",
    ]
    for mode, m in metrics["modes"].items():
        share = "n/a" if m["true_share"] is None else f"{m['true_share']:.0%}"
        what = "run A is the resolved one" if mode == "pairwise" else "resolved"
        lines += [
            f"## {mode}",
            "",
            f"{m['rows']} judgments per prompt over {m['instances']} issues; {what} in {share}.",
            "",
            "### All issues, stated confidence",
            "",
        ]
        lines += _table("Prompt", [(v, _cells(p["metrics"])) for v, p in m["prompts"].items()])
        lines.append("")
        for v, p in m["prompts"].items():
            verdict = "A" if mode == "pairwise" else "PASS"
            lines.append(
                f"- `{v}` answered {verdict} in {p['said_true_share']:.0%} of calls; "
                f"{p['unreadable']} replies could not be read and {p['no_confidence']} stated no "
                "confidence, which counts as certain."
            )
        if m["dropped_rows"]:
            lines.append(f"- {m['dropped_rows']} judgments left out: not every prompt has them.")
        lines.append("")
        if not m["heldout"]:
            lines += ["Too few issues for a held-out half, so no calibration was fitted.", ""]
            continue
        lines += [
            f"### Held-out issues ({m['heldout_rows']} judgments, {m['heldout_instances']} issues)",
            "",
        ]
        lines += _table("Method", [(method_name(r), _cells(r["metrics"])) for r in m["heldout"]])
        lines += ["", "Change against the first row:", ""]
        lines += _table(
            "Method", [(method_name(r), _cells(r["change"], sign=True)) for r in m["heldout"][1:]]
        )
        sel = m["prompt_selection"]
        scores = ", ".join(f"`{k}` {v:.3f}" for k, v in sel["train_accuracy"].items())
        lines += ["", f"Prompt chosen on the training half: `{sel['chosen']}` ({scores}).", ""]
    return "\n".join([*lines, "## Reading the tables", "", NOTES, ""])


def _style(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.set_axisbelow(True)


def _plot_calibration(modes: dict[str, Any], path: Path) -> None:
    """Confidence against accuracy for the chosen prompt: stated, temperature, isotonic."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(4.4 * len(modes), 4.6), facecolor=SURFACE, layout="constrained")
    axes = fig.subplots(1, len(modes), squeeze=False)[0]
    for ax, (mode, m) in zip(axes, modes.items(), strict=True):
        _style(ax)
        ax.grid(color=GRID, linewidth=0.8)
        ax.plot([0.5, 1], [0.5, 1], color=MUTED, linewidth=1.5, dashes=(6, 4))
        ax.annotate("calibrated", (0.56, 0.58), color=MUTED, fontsize=8, rotation=27)
        prompt = m["prompt_selection"]["chosen"]
        wanted = (("none", "stated confidence"), ("temperature",) * 2, ("isotonic",) * 2)
        for color, (kind, label) in zip(SERIES, wanted, strict=True):
            row = next(
                r for r in m["heldout"] if r["prompt"] == prompt and r["calibration"] == kind
            )
            pts = [b for b in row["confidence_curve"] if b["count"]]
            ax.plot(
                [b["mean_score"] for b in pts],
                [b["frequency"] for b in pts],
                color=color,
                linewidth=2,
                marker="o",
                markersize=8,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
                label=label,
            )
        ax.set_xlim(0.49, 1.02)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("judge confidence", color=MUTED, fontsize=9)
        ax.set_title(f"{mode}, prompt {prompt}", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("share of verdicts that were right", color=MUTED, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, labelcolor=INK)
    fig.savefig(path, dpi=140)


def _plot_methods(modes: dict[str, Any], path: Path) -> None:
    """One row per method, one column per metric, dots with 95% intervals."""
    from matplotlib.figure import Figure

    shown = COLUMNS[:3]
    counts = [len(m["heldout"]) for m in modes.values()]
    fig = Figure(
        figsize=(11, 1.0 * len(modes) + 0.34 * sum(counts)), facecolor=SURFACE, layout="constrained"
    )
    grid = fig.subplots(
        len(modes), len(shown), squeeze=False, sharey="row", gridspec_kw={"height_ratios": counts}
    )
    for axes, (mode, m) in zip(grid, modes.items(), strict=True):
        rows = m["heldout"]
        for ax, (key, title) in zip(axes, shown, strict=True):
            _style(ax)
            ax.grid(axis="x", color=GRID, linewidth=0.8)
            for y, row in enumerate(rows):
                iv = row["metrics"][key]
                if iv["value"] is None:
                    continue
                if iv["lo"] is not None:
                    ax.plot([iv["lo"], iv["hi"]], [y, y], color=SERIES[0], linewidth=2)
                ax.plot(iv["value"], y, "o", color=SERIES[0], markersize=8, mec=SURFACE, mew=1.5)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.set_title(f"{mode}: {title.lower()}", color=INK, fontsize=10, loc="left")
        axes[0].set_yticks(range(len(rows)), [method_name(r) for r in rows])
    fig.savefig(path, dpi=140)


def write_results(metrics: dict[str, Any], provenance: dict[str, Any], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = [out / "metrics.json", out / "report.md"]
    payload = {"provenance": provenance, **metrics}
    written[0].write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    written[1].write_text(render_markdown(metrics, provenance), encoding="utf-8", newline="\n")
    modes = {k: m for k, m in metrics["modes"].items() if m["heldout"]}
    if modes:
        for name, draw in (("calibration", _plot_calibration), ("methods", _plot_methods)):
            written.append(out / f"{name}.png")
            draw(modes, written[-1])
    return written
