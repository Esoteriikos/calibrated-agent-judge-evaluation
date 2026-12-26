"""Measure the client alone: how close it comes to the rate its concurrency allows.

A server in its own process answers every call after a fixed delay, so ``concurrency / delay``
is the best possible rate. The prompts are those of the sample runs. The gap to the best rate
is the cost of rendering, HTTP and writing results. Each rate is measured twice: with one
HTTP client per thread, as the judge does it, and with one client shared by all threads.

    uv run python tests/client_load.py --out results/client-load/NAME.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import httpx

from flaky_server import _Server
from judge_eval.evaluate import pointwise_tasks, run_tasks
from judge_eval.judges import OpenAIJudge
from judge_eval.models import load_runs

SAMPLE = Path(__file__).parent.parent / "data" / "sample" / "runs.jsonl"


def _serve(delay: float, port_out: multiprocessing.Queue) -> None:
    server = _Server(lambda n, body: ("reply", "PASS\nCONFIDENCE: 0.9", delay))
    port_out.put(server.url)
    server.serve_forever()


def measure(
    url: str, delay: float, concurrency: int, rounds: int, shared: bool
) -> dict[str, float | int | str]:
    judge = OpenAIJudge("m", url)
    if shared:
        no_limit = httpx.Limits(max_connections=None, max_keepalive_connections=None)
        client = httpx.Client(timeout=600, limits=no_limit)
        judge._local = SimpleNamespace(client=client)  # the same object for every thread
    tasks = pointwise_tasks(judge, load_runs(SAMPLE), ["plain"])
    calls = concurrency * rounds
    tasks = (tasks * (calls // len(tasks) + 1))[:calls]
    run_tasks(judge, tasks[:concurrency], concurrency=concurrency)  # open the connections
    with tempfile.TemporaryDirectory() as folder:
        t0 = time.perf_counter()
        outcome = run_tasks(judge, tasks, Path(folder) / "judgments.jsonl", concurrency)
        seconds = time.perf_counter() - t0
    assert len(outcome.judgments) == calls and not outcome.failures
    latency = sorted(j.latency_s for j in outcome.judgments)
    best = concurrency / delay
    return {
        "clients": "shared" if shared else "one per thread",
        "concurrency": concurrency,
        "calls": calls,
        "calls_per_second": round(calls / seconds, 1),
        "best_possible": best,
        "share_of_best": round(calls / seconds / best, 3),
        "latency_p50_s": round(statistics.median(latency), 3),
        "latency_p99_s": round(latency[int(0.99 * (calls - 1))], 3),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--delay", type=float, default=1.0, help="seconds the server takes to reply")
    p.add_argument("--rounds", type=int, default=8, help="calls per worker")
    p.add_argument("--concurrency", default="1,8,32,64,128,256")
    p.add_argument("--hardware", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    port: multiprocessing.Queue = multiprocessing.Queue()
    server = multiprocessing.Process(target=_serve, args=(args.delay, port), daemon=True)
    server.start()
    url = port.get(timeout=30)
    rows = []
    for shared in (False, True):
        for c in (int(x) for x in args.concurrency.split(",")):
            rows.append(measure(url, args.delay, c, args.rounds, shared))
            print(rows[-1], flush=True)
    server.terminate()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "what": "client only: the server replies after a fixed delay and runs no model",
        "hardware": args.hardware or f"{os.cpu_count()} cores, {platform.machine()}",
        "software": f"Python {platform.python_version()}, {platform.system()}",
        "commit": os.environ.get("GITHUB_SHA", ""),
        "server_delay_s": args.delay,
        "rows": rows,
    }
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
