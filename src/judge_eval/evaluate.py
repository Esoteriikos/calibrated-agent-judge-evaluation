"""Run a judge over runs or pairs. Work already in the output file is skipped."""

from __future__ import annotations

import json
import random
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from .judges import Answer, Judge, JudgeError
from .models import Instance, Judgment, Run, drop_torn_line, load_judgments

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

    @property
    def key(self) -> tuple[str, str, str, str | None]:
        """Matches ``Judgment.key``."""
        return (self.mode, self.variant, self.run.run_id, self.other.run_id if self.other else None)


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


def both_orders(pairs: Iterable[Pair]) -> list[Pair]:
    """Each pair as drawn and with the runs swapped, to measure and cancel position bias."""
    return [q for p in pairs for q in (p, Pair(p.instance_id, p.run_b, p.run_a))]


def pairwise_tasks(judge: Judge, pairs: Iterable[Pair], variants: list[str]) -> list[Task]:
    return [
        Task(p.run_a, p.run_b, "pairwise", v, lambda p=p, v=v: judge.pairwise(p.run_a, p.run_b, v))
        for v in variants
        for p in pairs
    ]


@dataclass
class Outcome:
    """All judgments on file, and the calls that failed. ``stopped`` means it gave up."""

    judgments: list[Judgment]
    failures: list[dict[str, str | None]]
    stopped: bool = False


def run_tasks(
    judge: Judge,
    tasks: list[Task],
    out: Path | None = None,
    concurrency: int = 1,
    progress: Progress | None = None,
    give_up_after: int = 10,
) -> Outcome:
    """Make the calls, appending each judgment to ``out`` as soon as it arrives.

    A second call with the same ``out`` makes only the calls that are missing. One output
    file holds one judge: a different judge is refused, since scoring would blend the two.

    A failed call is noted and the rest go on. After ``give_up_after`` failures in a row the
    endpoint is taken to be down and the calls not yet begun are left for the next run.
    """
    results: list[Judgment] = []
    if out is not None and out.exists():
        drop_torn_line(out)  # the process may have died while writing
        results = load_judgments(out)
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
            pair_id=task.key[3],
            raw=ans.raw,
            latency_s=round(time.perf_counter() - t0, 4),
            prompt_chars=ans.prompt_chars,
        )

    stop = threading.Event()
    lock = threading.Lock()
    in_a_row = 0

    def guarded(task: Task) -> Judgment | None:
        """Counted here, not where replies are collected, so a dead server gets few calls."""
        nonlocal in_a_row
        if stop.is_set():
            return None
        try:
            j = execute(task)
        except JudgeError:
            with lock:
                in_a_row += 1
                if in_a_row >= give_up_after:
                    stop.set()
            raise
        with lock:
            in_a_row = 0
        return j

    todo = [t for t in tasks if t.key not in done]
    outcome = Outcome(results, [])
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
    sink = nullcontext() if out is None else out.open("a", encoding="utf-8", newline="\n")
    with sink as f, ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = {pool.submit(guarded, t): t for t in todo}
        try:
            for i, future in enumerate(as_completed(futures), 1):
                task = futures[future]
                try:
                    j = future.result()
                except JudgeError as e:
                    names = ("mode", "prompt", "run_id", "pair_id")
                    outcome.failures.append(
                        dict(zip(names, task.key, strict=True)) | {"error": str(e)}
                    )
                    if progress:
                        progress(f"{i}/{len(todo)} {task.mode} {task.run.run_id} failed: {e}")
                    continue
                if j is None:
                    continue
                results.append(j)
                if f is not None:
                    f.write(json.dumps(j.to_dict(), ensure_ascii=False) + "\n")
                    f.flush()
                if progress:
                    progress(f"{i}/{len(todo)} {j.mode} {j.variant} {j.run_id} {j.latency_s:.1f}s")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    outcome.stopped = stop.is_set()
    return outcome
