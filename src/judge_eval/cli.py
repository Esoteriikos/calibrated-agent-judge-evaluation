"""Command line: fetch trajectories, run a judge over them, score the judgments."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .compare import compare, render_choices
from .data import (
    TRAJ_REPO,
    TRAJ_REVISION,
    MissingLabelError,
    fetch_instances,
    fetch_runs,
    trim_runs,
)
from .evaluate import (
    Progress,
    Task,
    both_orders,
    make_pairs,
    pairwise_tasks,
    pointwise_tasks,
    run_tasks,
)
from .failures import catalogue, render_catalogue
from .judges import HeuristicJudge, Judge, OpenAIJudge
from .models import MODES, Run, load_instances, load_judgments, load_runs, write_jsonl
from .prompts import VARIANTS
from .rebench import RUNS_REPO, RUNS_REVISION, fetch_rebench
from .render import RenderLimits
from .report import render_markdown, write_results
from .scoring import score

SAMPLE = Path("data/sample/runs.jsonl")


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _choices(value: str, allowed: tuple[str, ...]) -> list[str]:
    names = allowed if value == "all" else tuple(v.strip() for v in value.split(","))
    unknown = [n for n in names if n not in allowed]
    if unknown:
        raise SystemExit(f"unknown {', '.join(unknown)}; choose from {', '.join(allowed)} or all")
    return list(names)


def _commit() -> str:
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return out.stdout.strip()


def _record_run(out: Path, args: argparse.Namespace, judge: Judge, limits: RenderLimits) -> None:
    """Keep what produced the judgments next to them. A resumed run adds its command."""
    path = out / "run.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if old and old["limits"] != asdict(limits):
        raise SystemExit(f"{out} was run with other size limits: {old['limits']}")
    if old and old["runs"] != Path(args.runs).as_posix():
        raise SystemExit(f"{out} was run on {old['runs']}")
    command = "judge-eval " + subprocess.list2cmdline(args.argv)
    commands = old.get("commands", [])
    record = {
        "judge": judge.name,
        "runs": Path(args.runs).as_posix(),
        "hardware": args.hardware or old.get("hardware", ""),
        "server": args.server or old.get("server", ""),
        "commit": _commit(),
        "started": old.get("started") or datetime.now(UTC).isoformat(timespec="seconds"),
        "software": f"judge-eval {__version__}, Python {platform.python_version()}",
        "limits": asdict(limits),
        "commands": commands if command in commands else [*commands, command],
        "speed": old.get("speed", []),
    }
    out.mkdir(parents=True, exist_ok=True)
    _replace_json(path, record)


def _replace_json(path: Path, value: Any) -> None:
    """Write beside the file, then swap, so that a crash never leaves half a file."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")
    part.replace(path)


def _record_speed(out: Path, calls: int, seconds: float, concurrency: int) -> None:
    record = _record_of(out)
    rate = round(calls / seconds, 2)
    entry = {"calls": calls, "seconds": round(seconds, 1), "concurrency": concurrency}
    record["speed"].append(entry | {"calls_per_second": rate})
    _replace_json(out / "run.json", record)


def cmd_fetch(args: argparse.Namespace) -> int:
    cache, out = Path(args.cache), Path(args.out)
    try:
        if args.source == "rebench":
            shards = tuple(int(s) for s in args.shards.split(","))
            runs, instances = fetch_rebench(
                args.instances, args.runs_per_issue, cache, shards, args.seed, _say
            )
            source = f"{RUNS_REPO} at {RUNS_REVISION[:12]}"
        else:
            models = [m.strip() for m in args.models.split(",") if m.strip()]
            runs = fetch_runs(models, args.instances, cache, seed=args.seed, progress=_say)
            instances = fetch_instances({r.instance_id for r in runs}, cache)
            source = f"{TRAJ_REPO} at {TRAJ_REVISION[:12]}"
    except MissingLabelError as e:
        raise SystemExit(str(e)) from e
    if args.trim:
        runs = trim_runs(runs)
    write_jsonl(out, [r.to_dict() for r in runs])
    write_jsonl(out.with_name("instances.jsonl"), [i.to_dict() for i in instances.values()])
    pairs = make_pairs(runs)
    print(
        f"{len(runs)} runs of {len(instances)} issues, {sum(r.resolved for r in runs)} resolved, "
        f"{sum(not r.patch for r in runs)} without a patch -> {out}"
    )
    print(f"{len(pairs)} mixed pairs on {len({p.instance_id for p in pairs})} issues")
    print(f"source: {source}")
    return 0


def _tasks(args: argparse.Namespace, judge: Judge) -> list[Task]:
    runs = load_runs(Path(args.runs))
    variants = _choices(args.prompts, tuple(VARIANTS))
    tasks: list[Task] = []
    for mode in _choices(args.modes, MODES):
        if mode == "pairwise":
            pairs = make_pairs(runs, seed=args.seed, max_per_instance=args.max_pairs)
            tasks += pairwise_tasks(
                judge, pairs if args.one_order else both_orders(pairs), variants
            )
        elif mode == "pointwise-reference":
            instances = load_instances(Path(args.runs).with_name("instances.jsonl"))
            tasks += pointwise_tasks(judge, runs, variants, instances)
        else:
            tasks += pointwise_tasks(judge, runs, variants)
    return tasks


def cmd_run(args: argparse.Namespace) -> int:
    limits = RenderLimits(args.max_problem, args.max_steps, patch=args.max_patch)
    judge: Judge
    if args.judge == "heuristic":
        judge = HeuristicJudge()
        args.prompts = "plain"  # it reads the patch, not the prompt
    else:
        if not args.model:
            raise SystemExit("--model is required: the name the endpoint serves")
        judge = OpenAIJudge(
            args.model,
            base_url=args.base_url,
            limits=limits,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout,
            extra_body=json.loads(args.extra_body) if args.extra_body else None,
        )
    out = Path(args.out)
    tasks = _tasks(args, judge)
    _record_run(out, args, judge, limits)
    progress: Progress | None = _say if args.verbose else None
    path = out / "judgments.jsonl"
    before = len(load_judgments(path)) if path.exists() else 0
    t0 = time.perf_counter()
    outcome = run_tasks(judge, tasks, path, args.concurrency, progress)
    if (made := len(outcome.judgments) - before) > 0:
        _record_speed(out, made, time.perf_counter() - t0, args.concurrency)
    print(f"{len(outcome.judgments)} judgments by {judge.name} -> {path}")
    failed = out / "failed.json"
    failed.unlink(missing_ok=True)
    if outcome.failures:
        failed.write_text(
            json.dumps(outcome.failures, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        _say(f"{len(outcome.failures)} calls failed, listed in {failed}")
        _say(f"last error: {outcome.failures[-1]['error']}")
        _say("run the same command again to make the missing calls")
    if outcome.stopped:
        _say("stopped early: the endpoint kept failing")
        return 1
    return cmd_score(args)


def cmd_score(args: argparse.Namespace) -> int:
    out = Path(args.out)
    provenance: dict[str, Any] = {}
    if (out / "run.json").exists():
        provenance = json.loads((out / "run.json").read_text(encoding="utf-8"))
        provenance.pop("judge", None)
    if (out / "failed.json").exists():
        failed = json.loads((out / "failed.json").read_text(encoding="utf-8"))
        provenance["failed_calls"] = len(failed)
    metrics = score(load_judgments(out / "judgments.jsonl"), args.bootstrap, args.seed)
    written = write_results(metrics, provenance, out)
    print(render_markdown(metrics, provenance))
    print("wrote " + ", ".join(p.as_posix() for p in written))
    return 0


def _record_of(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "run.json").read_text(encoding="utf-8"))


def _runs_of(folder: Path) -> list[Run]:
    return load_runs(Path(_record_of(folder)["runs"]))


def _write_pair(out: Path, name: str, result: dict[str, Any], text: str) -> None:
    (out / f"{name}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (out / f"{name}.md").write_text(text, encoding="utf-8", newline="\n")


def cmd_failures(args: argparse.Namespace) -> int:
    out = Path(args.out)
    record = _record_of(out)
    against = load_judgments(Path(args.against) / "judgments.jsonl") if args.against else None
    result = catalogue(
        load_judgments(out / "judgments.jsonl"),
        _runs_of(out),
        load_instances(Path(record["runs"]).with_name("instances.jsonl")),
        RenderLimits(**record["limits"]),
        against=against,
        examples=args.examples,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    result = {"command": "judge-eval " + subprocess.list2cmdline(args.argv), **result}
    text = render_catalogue(result)
    _write_pair(out, "failures", result, text)
    print(text)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    out = Path(args.out)
    other = None
    if args.fit_on:
        folder = Path(args.fit_on)
        other = (load_judgments(folder / "judgments.jsonl"), _runs_of(folder))
    result = compare(
        load_judgments(out / "judgments.jsonl"),
        _runs_of(out),
        fit_on=other,
        folds=args.folds,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    result = {"command": "judge-eval " + subprocess.list2cmdline(args.argv), **result}
    text = render_choices(result)
    _write_pair(out, "choices", result, text)
    print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="judge-eval", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download agent runs with known outcomes")
    f.add_argument(
        "--source",
        choices=("verified", "rebench"),
        default="verified",
        help="verified: mini-swe-agent on SWE-bench Verified; rebench: SWE-agent on other issues",
    )
    f.add_argument("--models", default="claude-4.5-haiku-high,gpt-5-mini,gpt-5.2-high")
    f.add_argument("--instances", type=int, default=100, help="number of issues")
    f.add_argument("--runs-per-issue", type=int, default=4, help="rebench only")
    f.add_argument("--shards", default="0,4,8", help="rebench only, from 0 to 11")
    f.add_argument("--seed", type=int, default=0, help="which issues are drawn")
    f.add_argument("--cache", default="data/cache")
    f.add_argument("--out", default="data/runs/runs.jsonl")
    f.add_argument("--trim", action="store_true", help="shorten steps, for the committed sample")
    f.set_defaults(fn=cmd_fetch)

    scoring = argparse.ArgumentParser(add_help=False)
    scoring.add_argument("--out", required=True, help="results folder")
    scoring.add_argument("--bootstrap", type=int, default=1000)
    scoring.add_argument("--seed", type=int, default=0, help="split, pair order and bootstrap")

    r = sub.add_parser("run", parents=[scoring], help="judge the runs, then score")
    r.add_argument("--runs", default=str(SAMPLE))
    r.add_argument("--judge", choices=("openai", "heuristic"), default="openai")
    r.add_argument("--model", help="model name at the endpoint")
    r.add_argument("--base-url", help="default $JUDGE_BASE_URL, then a local vLLM server")
    r.add_argument("--modes", default="all", help="comma-separated: " + ", ".join(MODES))
    r.add_argument("--prompts", default="all", help="comma-separated: " + ", ".join(VARIANTS))
    r.add_argument("--concurrency", type=int, default=8, help="requests in flight")
    r.add_argument("--one-order", action="store_true", help="show each pair once, not swapped too")
    r.add_argument("--max-pairs", type=int, help="pairs per issue in pairwise mode")
    r.add_argument("--max-problem", type=int, default=3000, help="characters of the issue shown")
    r.add_argument("--max-steps", type=int, default=12, help="agent steps shown")
    r.add_argument("--max-patch", type=int, default=5000, help="characters of the patch shown")
    r.add_argument("--max-tokens", type=int, default=32, help="raise for reasoning models")
    r.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for one reply")
    r.add_argument("--extra-body", help="JSON merged into each request")
    r.add_argument("--hardware", help="recorded in the report, e.g. '1x A100 80GB'")
    r.add_argument("--server", help="recorded in the report, e.g. 'vLLM 0.10'")
    r.add_argument("-v", "--verbose", action="store_true")
    r.set_defaults(fn=cmd_run)

    c = sub.add_parser("compare", parents=[scoring], help="test each design choice")
    c.add_argument("--fit-on", help="another results folder: does its calibration carry over?")
    c.add_argument("--folds", type=int, default=5)
    c.set_defaults(fn=cmd_compare)

    x = sub.add_parser("failures", parents=[scoring], help="error rates by kind of run")
    x.add_argument("--against", help="another judge's results folder on the same runs")
    x.add_argument("--examples", type=int, default=10, help="confident mistakes to list")
    x.set_defaults(fn=cmd_failures)

    s = sub.add_parser("score", parents=[scoring], help="score a results folder again")
    s.set_defaults(fn=cmd_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    args.argv = argv
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
