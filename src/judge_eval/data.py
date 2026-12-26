"""Fetch SWE-bench Verified instances and public agent trajectories with known outcomes.

Trajectories: ``tarsur385/swebench-verified-trajectories`` (MIT), mini-swe-agent runs of
ten models on the 500 Verified instances, each with the official evaluation result in
``info.scores.resolved``. One model, gemini-3-pro, was exported with the score "unknown"
and ``info.resolved`` set to true throughout, so the score is read and must be 0 or 1.
Where ``info.submission`` is empty the final patch is the last diff the agent printed, and
``Run.patch_source`` says "trajectory".

Instances: ``princeton-nlp/SWE-bench_Verified`` through the Hugging Face datasets server,
so no parquet reader is needed.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx

from .models import Instance, Run, Step, read_jsonl, write_jsonl

TRAJ_REPO = "tarsur385/swebench-verified-trajectories"
TRAJ_REVISION = "773748a7c1222e8a642a7059821498e14293562a"
TRAJ_ROOT = "swebench_verified_raw"
INSTANCE_DATASET = "princeton-nlp/SWE-bench_Verified"
ROWS_URL = "https://datasets-server.huggingface.co/rows"

# These print diffs of commits that were there before the agent started.
HISTORY = re.compile(r"\bgit\s+(?:show|log|blame)\b")
DIFF_START = re.compile(r"^diff --git ", re.MULTILINE)


def _get(client: httpx.Client, url: str, **params: Any) -> httpx.Response:
    """GET with retries for rate limits and dropped connections."""
    for attempt in range(6):
        try:
            r = client.get(url, params=params or None)
        except httpx.TransportError:
            if attempt == 5:
                raise
        else:
            if r.status_code != 429 and r.status_code < 500:
                return r.raise_for_status()
            if attempt == 5:
                r.raise_for_status()
        time.sleep(2.0**attempt)
    raise AssertionError("unreachable")


def _client() -> httpx.Client:
    return httpx.Client(timeout=60.0, follow_redirects=True)


def list_trajectory_files(client: httpx.Client) -> dict[str, dict[str, str]]:
    """{model: {instance_id: path in the dataset}} at the pinned revision."""
    url = f"https://huggingface.co/api/datasets/{TRAJ_REPO}/revision/{TRAJ_REVISION}"
    out: dict[str, dict[str, str]] = {}
    for item in _get(client, url).json()["siblings"]:
        parts = item["rfilename"].split("/")
        if len(parts) == 4 and parts[0] == TRAJ_ROOT and parts[3].endswith(".traj.json"):
            out.setdefault(parts[1], {})[parts[2]] = item["rfilename"]
    return out


def download(client: httpx.Client, repo: str, revision: str, name: str, local: Path) -> Path:
    """Fetch one dataset file unless it is there. A broken download leaves nothing behind."""
    if local.exists():
        return local
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_suffix(".part")
    part.write_bytes(_get(client, url).content)
    part.replace(local)
    return local


def download_trajectory(client: httpx.Client, path_in_repo: str, cache_dir: Path) -> Path:
    """Cached as ``<model>--<instance>.json``: short enough for Windows path limits."""
    _, model, instance, _ = path_in_repo.split("/")
    local = cache_dir / TRAJ_REVISION[:8] / f"{model}--{instance}.json"
    return download(client, TRAJ_REPO, TRAJ_REVISION, path_in_repo, local)


def _commands_of(message: dict[str, Any]) -> list[str]:
    """The shell commands of one agent message, or its text if it called no tool."""
    commands: list[str] = []
    for call in message.get("tool_calls") or []:
        args = call.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"command": args}
        if isinstance(args, dict) and args.get("command"):
            commands.append(str(args["command"]))
    if commands:
        return commands
    content = str(message.get("content") or "")
    block = re.search(r"```(?:\w+)?\n(.*?)```", content, re.DOTALL)
    return [block.group(1).strip() if block else content.strip()[:300]]


def _patch_from_observation(text: str) -> str:
    m = DIFF_START.search(text)
    if not m:
        return ""
    patch = text[m.start() :]
    # Strip trailing wrapper tags some agents print around command output.
    patch = re.sub(r"\n</output>.*$", "", patch, flags=re.DOTALL)
    return patch.strip() + "\n"


class MissingLabelError(ValueError):
    """The trajectory has no evaluation result, so it cannot serve as ground truth."""


def parse_trajectory(doc: dict[str, Any], model: str) -> Run:
    """Turn one mini-swe-agent ``.traj.json`` into a Run."""
    info = doc.get("info", {})
    outcome = (info.get("scores") or {}).get("resolved")
    if outcome not in (0, 1):
        raise MissingLabelError(
            f"{model} on {doc.get('instance_id')}: evaluation result is {outcome!r}, not 0 or 1"
        )
    messages = doc.get("messages", [])
    problem = ""
    for m in messages:
        if m.get("role") == "user":
            content = str(m.get("content") or "")
            pr = re.search(r"<pr_description>\s*(.*?)\s*</pr_description>", content, re.DOTALL)
            problem = pr.group(1) if pr else content
            break
    steps: list[Step] = []
    pending: list[str] = []
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            pending = _commands_of(m)
        elif role == "tool" and pending:
            steps.append(Step(pending.pop(0), str(m.get("content") or "")))
    patch = str(info.get("submission") or "").strip()
    source = "submission"
    if patch:
        patch += "\n"
    else:
        source = "trajectory"
        for step in reversed(steps):
            if HISTORY.search(step.command):
                continue
            patch = _patch_from_observation(step.observation)
            if patch:
                break
    instance_id = str(doc.get("instance_id") or "")
    return Run(
        run_id=f"{model}/{instance_id}",
        instance_id=instance_id,
        agent=model,
        resolved=bool(outcome),
        exit_status=str(info.get("exit_status") or ""),
        problem=problem,
        patch=patch,
        steps=steps,
        patch_source=source,
    )


def fetch_runs(
    models: list[str],
    n_instances: int,
    cache_dir: Path,
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
) -> list[Run]:
    """Download ``n_instances`` instances shared by all ``models`` and parse their runs.

    Instances are chosen by a seeded shuffle of the sorted shared ids, so the same seed
    gives the same sample on any machine.
    """
    with _client() as client:
        files = list_trajectory_files(client)
        missing = [m for m in models if m not in files]
        if missing:
            raise SystemExit(
                f"no runs by {', '.join(missing)}; choose from {', '.join(sorted(files))}"
            )
        shared = sorted(set.intersection(*(set(files[m]) for m in models)))
        random.Random(seed).shuffle(shared)
        wanted = [(files[m][inst], m) for inst in sorted(shared[:n_instances]) for m in models]
        with ThreadPoolExecutor(max_workers=8) as pool:
            paths = pool.map(lambda w: download_trajectory(client, w[0], cache_dir), wanted)
            runs: list[Run] = []
            for (_, model), path in zip(wanted, paths, strict=True):
                runs.append(parse_trajectory(json.loads(path.read_text(encoding="utf-8")), model))
                if progress and len(runs) % 50 == 0:
                    progress(f"{len(runs)}/{len(wanted)} trajectories")
    return runs


def fetch_instances(instance_ids: Iterable[str], cache_dir: Path) -> dict[str, Instance]:
    """Instances from SWE-bench Verified, cached in ``cache_dir/instances.jsonl``."""
    cache = cache_dir / "instances.jsonl"
    have: dict[str, Instance] = {}
    if cache.exists():
        have = {d["instance_id"]: Instance.from_dict(d) for d in read_jsonl(cache)}
    wanted = set(instance_ids)
    if wanted - set(have):
        with _client() as client:
            offset = 0
            while True:
                query = {"dataset": INSTANCE_DATASET, "config": "default", "split": "test"}
                data = _get(client, ROWS_URL, **query, offset=offset, length=100).json()
                rows = data.get("rows", [])
                for item in rows:
                    row = item["row"]
                    f2p = row.get("FAIL_TO_PASS") or "[]"
                    tests = json.loads(f2p) if isinstance(f2p, str) else list(f2p)
                    have[row["instance_id"]] = Instance(
                        instance_id=row["instance_id"],
                        repo=row.get("repo", ""),
                        problem_statement=row.get("problem_statement", ""),
                        gold_patch=row.get("patch", ""),
                        fail_to_pass=tests,
                    )
                offset += len(rows)
                if not rows or offset >= int(data.get("num_rows_total", 0)):
                    break
        write_jsonl(cache, [i.to_dict() for i in have.values()])
    return {k: v for k, v in have.items() if k in wanted}


def trim_runs(
    runs: list[Run], max_steps: int = 24, max_obs: int = 1200, max_patch: int = 12000
) -> list[Run]:
    """A smaller copy of each run for the committed sample: fewer steps, shorter outputs."""
    out: list[Run] = []
    for run in runs:
        steps = run.steps
        if len(steps) > max_steps:
            half = max_steps // 2
            steps = steps[:half] + steps[-half:]
        out.append(
            replace(
                run,
                problem=run.problem[:6000],
                patch=run.patch[:max_patch],
                steps=[Step(s.command[:600], s.observation[:max_obs]) for s in steps],
            )
        )
    return out
