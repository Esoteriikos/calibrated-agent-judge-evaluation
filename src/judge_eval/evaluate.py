"""Run a judge over runs or pairs. Work already in the output file is skipped."""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from .judges import Answer, Judge
from .models import Instance, Judgment, Run, load_judgments

Progress = Callable[[str], None]


@dataclass(frozen=True)
class Pair:
    """Two runs of one instance, exactly one of which resolved it."""

    instance_id: str
    run_a: Run
    run_b: Run


@dataclass(frozen=True)
class Task:
    """One judge call that has not been made yet."""

    run: Run
    other: Run | None
    mode: str
    variant: str
    call: Callable[[], Answer]


def make_pairs(runs: list[Run], seed: int = 0, max_per_instance: int | None = None) -> list[Pair]:
    """Every (resolved, unresolved) pair per instance. Which one is shown first is random."""
    by_inst: dict[str, list[Run]] = defaultdict(list)
    for r in runs:
        by_inst[r.instance_id].append(r)
    pairs: list[Pair] = []
    for inst in sorted(by_inst):
        # Seeded per instance, so adding instances leaves existing pairs as they were.
        rng = random.Random(f"{seed}:{inst}")
        good = [r for r in by_inst[inst] if r.resolved]
        bad = [r for r in by_inst[inst] if not r.resolved]
        combos = [(g, b) for g in good for b in bad]
        rng.shuffle(combos)
        for g, b in combos[:max_per_instance]:
            pairs.append(Pair(inst, g, b) if rng.random() < 0.5 else Pair(inst, b, g))
    return pairs


def pointwise_tasks(
    judge: Judge,
    runs: Iterable[Run],
    variants: list[str],
    instances: dict[str, Instance] | None = None,
) -> list[Task]:
    """Rubric mode, or reference mode when ``instances`` is given."""
    mode = "pointwise-rubric" if instances is None else "pointwise-reference"
    tasks: list[Task] = []
    for variant in variants:
        for run in runs:
            inst = None if instances is None else instances[run.instance_id]
            tasks.append(
                Task(
                    run,
                    None,
                    mode,
                    variant,
                    lambda r=run, v=variant, i=inst: judge.pointwise(r, v, i),
                )
            )
    return tasks


def pairwise_tasks(judge: Judge, pairs: Iterable[Pair], variants: list[str]) -> list[Task]:
    return [
        Task(p.run_a, p.run_b, "pairwise", v, lambda p=p, v=v: judge.pairwise(p.run_a, p.run_b, v))
        for v in variants
        for p in pairs
    ]


def run_tasks(
    judge: Judge,
    tasks: list[Task],
    out: Path | None = None,
    concurrency: int = 1,
    progress: Progress | None = None,
) -> list[Judgment]:
    """Make the calls, appending each judgment to ``out`` as soon as it arrives.

    A second call with the same ``out`` makes only the calls that are missing. One output
    file holds one judge: a different judge is refused, since scoring would blend the two.
    """
    results = load_judgments(out) if out is not None and out.exists() else []
    others = {j.judge for j in results} - {judge.name}
    if others:
        raise ValueError(f"{out} already holds judgments from {sorted(others)}; use another folder")
    done = {j.key for j in results}

    def execute(task: Task) -> Judgment:
        t0 = time.perf_counter()
        ans = task.call()
        return Judgment(
            run_id=task.run.run_id,
            instance_id=task.run.instance_id,
            mode=task.mode,
            variant=task.variant,
            judge=judge.name,
            truth=task.run.resolved,
            verdict=ans.positive,
            confidence=ans.confidence,
            logit=ans.logit,
            pair_id=task.other.run_id if task.other else None,
            raw=ans.raw,
            latency_s=round(time.perf_counter() - t0, 4),
            prompt_chars=ans.prompt_chars,
        )

    todo = [
        t
        for t in tasks
        if (t.mode, t.variant, t.run.run_id, t.other.run_id if t.other else None) not in done
    ]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
    sink = nullcontext() if out is None else out.open("a", encoding="utf-8", newline="\n")
    with sink as f, ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(execute, t) for t in todo]
        try:
            for i, future in enumerate(as_completed(futures), 1):
                j = future.result()
                results.append(j)
                if f is not None:
                    f.write(json.dumps(j.to_dict(), ensure_ascii=False) + "\n")
                    f.flush()
                if progress:
                    progress(f"{i}/{len(todo)} {j.mode} {j.variant} {j.run_id} {j.latency_s:.1f}s")
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return results
