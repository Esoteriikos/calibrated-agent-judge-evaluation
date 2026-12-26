"""Turn a long trajectory into a bounded text the judge can read."""

from __future__ import annotations

from dataclasses import dataclass

from .models import Instance, Run


@dataclass(frozen=True)
class RenderLimits:
    """Character caps for each part of the rendering. All recorded in results."""

    problem: int = 3000
    steps: int = 12
    command: int = 300
    observation: int = 400
    patch: int = 5000
    reference_patch: int = 3000


def _cut(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return text[:head] + f"\n... [{len(text) - limit} characters cut] ...\n" + text[-tail:]


def render_steps(run: Run, limits: RenderLimits) -> str:
    steps = run.steps
    if not steps:
        return "(no steps recorded)"
    if len(steps) <= limits.steps:
        chosen = list(enumerate(steps, 1))
    else:
        head = limits.steps // 2
        tail = limits.steps - head
        chosen = list(enumerate(steps[:head], 1))
        chosen.append((-1, None))
        chosen += list(enumerate(steps[-tail:], len(steps) - tail + 1))
    lines: list[str] = []
    for i, step in chosen:
        if step is None:
            lines.append(f"... [{len(steps) - limits.steps} steps omitted] ...")
            continue
        lines.append(f"Step {i}")
        lines.append("$ " + _cut(step.command, limits.command))
        lines.append(_cut(step.observation, limits.observation))
        lines.append("")
    return "\n".join(lines).strip()


def render_run(run: Run, limits: RenderLimits, include_problem: bool = True) -> str:
    patch = _cut(run.patch, limits.patch) if run.patch.strip() else "(no patch produced)"
    issue = f"## Issue\n{_cut(run.problem, limits.problem)}\n\n" if include_problem else ""
    return (
        f"{issue}"
        f"## Agent steps ({len(run.steps)} total, exit status: {run.exit_status or 'unknown'})\n"
        f"{render_steps(run, limits)}\n\n"
        f"## Final patch\n```diff\n{patch}\n```"
    )


def render_reference(instance: Instance, limits: RenderLimits) -> str:
    tests = "\n".join(f"- {t}" for t in instance.fail_to_pass[:20])
    if len(instance.fail_to_pass) > 20:
        tests += f"\n- ... and {len(instance.fail_to_pass) - 20} more"
    return (
        "## Reference solution (a known-good patch; the agent's patch may differ and still "
        "be correct)\n```diff\n"
        f"{_cut(instance.gold_patch, limits.reference_patch)}\n```\n\n"
        f"## Tests that must pass after the fix\n{tests or '(not listed)'}"
    )
