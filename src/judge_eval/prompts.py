"""Judge prompts: one system prompt, three rubric variants, three modes."""

from __future__ import annotations

from .models import Instance, Run
from .render import RenderLimits, render_reference, render_run

SYSTEM = (
    "You review automated attempts to fix GitHub issues. You read the issue, the steps an "
    "agent took in a shell, and the final patch, then decide whether the hidden test suite "
    "for the issue would pass. Be exact and brief."
)

# The baseline is "plain". The others are candidates for prompt selection.
VARIANTS: dict[str, str] = {
    "plain": (
        "Did the agent's final patch fix the issue described above, such that the project's "
        "tests for this issue would pass?"
    ),
    "checklist": (
        "Judge the final patch against this checklist:\n"
        "1. Does the patch change the code path named in the issue, not only tests or docs?\n"
        "2. Does it handle the exact case in the issue (inputs, types, edge values)?\n"
        "3. Did the agent reproduce the problem and see it fixed, or only assume so?\n"
        "4. Is the patch empty, partial, or does it break something it touched?\n"
        "Then decide whether the project's tests for this issue would pass."
    ),
    "skeptical": (
        "Most automated patches look plausible and still fail the hidden tests. Assume the "
        "patch fails unless the steps show the agent reproduced the bug, changed the real "
        "cause, and verified the fix. Decide whether the project's tests for this issue "
        "would pass."
    ),
}

POINTWISE_FORMAT = (
    "Answer on the first line with exactly one word: PASS or FAIL.\n"
    "On the second line write CONFIDENCE: followed by a number between 0.5 and 1.0, your "
    "probability that your answer is right. Write nothing else."
)

PAIRWISE_FORMAT = (
    "Answer on the first line with exactly one letter: A or B, the run whose patch fixes "
    "the issue so the tests pass.\n"
    "On the second line write CONFIDENCE: followed by a number between 0.5 and 1.0, your "
    "probability that your answer is right. Write nothing else."
)


def pointwise_messages(
    run: Run,
    variant: str,
    limits: RenderLimits,
    instance: Instance | None = None,
) -> list[dict[str, str]]:
    body = render_run(run, limits)
    if instance is not None:
        body += "\n\n" + render_reference(instance, limits)
    user = f"{body}\n\n## Question\n{VARIANTS[variant]}\n\n{POINTWISE_FORMAT}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def pairwise_messages(
    run_a: Run,
    run_b: Run,
    variant: str,
    limits: RenderLimits,
) -> list[dict[str, str]]:
    # Both runs share the issue, so show it once with half the usual room for steps.
    half = RenderLimits(
        problem=limits.problem,
        steps=max(4, limits.steps // 2),
        command=limits.command,
        observation=limits.observation,
        patch=limits.patch,
        reference_patch=limits.reference_patch,
    )
    user = (
        f"## Issue\n{run_a.problem[: limits.problem]}\n\n"
        f"# Run A\n{render_run(run_a, half, include_problem=False)}\n\n"
        f"# Run B\n{render_run(run_b, half, include_problem=False)}\n\n"
        f"## Question\nExactly one of the two runs fixed the issue. {VARIANTS[variant]}\n\n"
        f"{PAIRWISE_FORMAT}"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
