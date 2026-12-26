"""A second source of runs: another agent framework on issues outside SWE-bench.

Trajectories: ``nebius/SWE-agent-trajectories`` (CC-BY-4.0), 80,036 SWE-agent runs with
Llama 3 models. Each has ``target``, whether the issue's tests passed, and the patch that was
evaluated. Issues: ``nebius/SWE-bench-extra`` (CC-BY-4.0).

The 12 trajectory shards are sorted by repository name, so a sample should take shards from
across the range. Needs pyarrow: ``uv sync --extra rebench``.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .data import MissingLabelError, _client, download
from .models import Instance, Run, Step

RUNS_REPO = "nebius/SWE-agent-trajectories"
RUNS_REVISION = "68195a1450865274106246d0d0296a1d6807b88e"
ISSUES_REPO = "nebius/SWE-bench-extra"
ISSUES_REVISION = "11dcbfb30e19552df2a2f8030bd764adc95c92a5"
SHARDS = 12

ISSUE_TEXT = re.compile(r"\nISSUE:\n(.*?)(?=\n+INSTRUCTIONS:|\Z)", re.DOTALL)
COMMAND = re.compile(r"```(?:\w+)?\n(.*?)```", re.DOTALL)


def parse_row(row: dict[str, Any], number: int) -> Run:
    """One table row as a Run. ``number`` tells apart runs of one model on one issue."""
    if not isinstance(row["target"], bool):
        raise MissingLabelError(f"{row['instance_id']}: target is {row['target']!r}")
    messages = [(m["role"], m["text"] or "") for m in row["trajectory"]]
    first = next((text for role, text in messages if role == "user"), "")
    issue = ISSUE_TEXT.search(first)
    steps: list[Step] = []
    command: str | None = None
    for role, text in messages:
        if role == "ai":
            blocks = COMMAND.findall(text)
            command = blocks[-1].strip() if blocks else text.strip()[:300]
        elif role == "user" and command is not None:
            steps.append(Step(command, text))
            command = None
    patch = (row["generated_patch"] or "").strip()
    return Run(
        run_id=f"{row['model_name']}#{number}/{row['instance_id']}",
        instance_id=row["instance_id"],
        agent=row["model_name"],
        resolved=row["target"],
        exit_status=row["exit_status"] or "",
        problem=issue.group(1).strip() if issue else first,
        patch=patch + "\n" if patch else "",
        steps=steps,
    )


def _shard(client: Any, number: int, cache: Path) -> Path:
    name = f"data/train-{number:05d}-of-{SHARDS:05d}.parquet"
    return download(client, RUNS_REPO, RUNS_REVISION, name, cache / f"runs-{number:02d}.parquet")


def fetch_rebench(
    n_instances: int,
    runs_per_issue: int,
    cache_dir: Path,
    shards: tuple[int, ...] = (0, 4, 8),
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[Run], dict[str, Instance]]:
    """Draw issues, then runs of each, by a seeded shuffle that never looks at outcomes."""
    try:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as e:
        raise SystemExit("this source needs pyarrow: uv sync --extra rebench") from e
    cache = cache_dir / "rebench"
    with _client() as client:
        name = "data/train-00000-of-00001.parquet"
        issues_file = download(client, ISSUES_REPO, ISSUES_REVISION, name, cache / "issues.parquet")
        files = {}
        for s in shards:
            files[s] = _shard(client, s, cache)
            if progress:
                progress(f"shard {s} ready")
    wanted_columns = ["instance_id", "repo", "problem_statement", "patch", "FAIL_TO_PASS"]
    issues = {
        r["instance_id"]: r for r in pq.read_table(issues_file, columns=wanted_columns).to_pylist()
    }

    where: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for s, path in files.items():
        ids = pq.read_table(path, columns=["instance_id"])["instance_id"].to_pylist()
        for i, inst in enumerate(ids):
            if inst in issues:
                where[inst].append((s, i))
    names = sorted(where)
    random.Random(seed).shuffle(names)
    rows: dict[int, list[int]] = defaultdict(list)
    for inst in names[:n_instances]:
        # Seeded per issue, so asking for more issues keeps the runs already drawn.
        picked = random.Random(f"{seed}:{inst}").sample(
            where[inst], min(runs_per_issue, len(where[inst]))
        )
        for s, i in picked:
            rows[s].append(i)

    runs: list[Run] = []
    for s, indices in rows.items():
        start = 0
        chosen = sorted(indices)
        for batch in pq.ParquetFile(files[s]).iter_batches(batch_size=256):
            here = [i - start for i in chosen if start <= i < start + batch.num_rows]
            if here:
                for i, row in zip(here, pc.take(batch, here).to_pylist(), strict=True):
                    runs.append(parse_row(row, number=start + i))
            start += batch.num_rows
        if progress:
            progress(f"{len(runs)} runs read")
    runs.sort(key=lambda r: (r.instance_id, r.run_id))
    used = {r.instance_id for r in runs}
    instances = {}
    for inst in sorted(used):
        row = issues[inst]
        tests = row["FAIL_TO_PASS"]
        instances[inst] = Instance(
            instance_id=inst,
            repo=row["repo"],
            problem_statement=row["problem_statement"] or "",
            gold_patch=row["patch"] or "",
            fail_to_pass=json.loads(tests) if isinstance(tests, str) else list(tests or []),
        )
    return runs, instances
