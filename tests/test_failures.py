"""What happens when the judge's server, or this process, fails part of the way."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from flaky_server import serve
from judge_eval.cli import main
from judge_eval.evaluate import pointwise_tasks, run_tasks
from judge_eval.judges import JudgeError, OpenAIJudge
from judge_eval.models import load_judgments, write_jsonl
from synthetic import make_runs

OK = ("reply", "PASS\nCONFIDENCE: 0.9")


def _judge(url: str, **kw) -> OpenAIJudge:
    return OpenAIJudge("m", url, **{"backoff_s": 0.01, "timeout_s": 5} | kw)


@pytest.mark.parametrize(
    "failure",
    [
        ("status", 500),
        ("status", 503),
        ("status", 429),
        ("drop",),
        ("cut",),
        ("body", b"<html>bad gateway</html>"),
        ("body", b'{"choices": []}'),
        ("body", b'{"error": "loading model"}'),
    ],
    ids=str,
)
def test_a_passing_failure_is_retried(failure: tuple) -> None:
    run = make_runs(1)[0][0]
    with serve(lambda n, _: failure if n < 2 else OK) as server:
        answer = _judge(server.url).pointwise(run, "plain", None)
    assert answer.label == "PASS" and answer.logit == pytest.approx(1.5)
    assert server.requests == 3


def test_a_reply_that_never_comes_times_out() -> None:
    run = make_runs(1)[0][0]
    with serve(lambda n, _: (*OK, 3) if n == 0 else OK) as server:
        assert _judge(server.url, timeout_s=0.5).pointwise(run, "plain", None).label == "PASS"
        assert server.requests == 2


def test_the_wait_the_server_asks_for_is_kept() -> None:
    run = make_runs(1)[0][0]
    limited = ("status", 429, {"Retry-After": "1"})
    with serve(lambda n, _: limited if n == 0 else OK) as server:
        t0 = time.perf_counter()
        _judge(server.url).pointwise(run, "plain", None)
        assert time.perf_counter() - t0 >= 1


def test_a_server_that_is_not_there_is_reported() -> None:
    with serve(lambda n, _: OK) as server:
        url = server.url
    with pytest.raises(JudgeError, match="Connect"):
        _judge(url, retries=2).pointwise(make_runs(1)[0][0], "plain", None)


def test_one_bad_run_does_not_stop_the_others(tmp_path: Path) -> None:
    runs, _ = make_runs(20)
    runs[7].problem = "TOO LONG"

    def behaviour(_: int, body: dict) -> tuple:
        too_long = "TOO LONG" in body["messages"][1]["content"]
        return ("status", 400) if too_long else OK

    with serve(behaviour) as server:
        judge = _judge(server.url)
        out = tmp_path / "judgments.jsonl"
        outcome = run_tasks(judge, pointwise_tasks(judge, runs, ["plain"]), out, concurrency=8)
    assert not outcome.stopped and len(outcome.judgments) == 59
    assert [f["run_id"] for f in outcome.failures] == [runs[7].run_id]
    assert "HTTP 400" in outcome.failures[0]["error"]


def test_a_server_that_dies_stops_the_run_and_a_restart_finishes_it(tmp_path: Path) -> None:
    runs, _ = make_runs(40)
    write_jsonl(tmp_path / "runs.jsonl", [r.to_dict() for r in runs])
    out = tmp_path / "res"
    with serve(lambda n, _: OK if n < 50 else ("status", 401)) as server:
        args = ["run", "--runs", str(tmp_path / "runs.jsonl"), "--model", "m", "--prompts", "plain"]
        args += ["--modes", "pointwise-rubric", "--out", str(out), "--bootstrap", "10"]
        args += ["--concurrency", "4", "--base-url", server.url]
        assert main(args) == 1
        kept = load_judgments(out / "judgments.jsonl")
        assert len(kept) == 50 and not (out / "report.md").exists()
        assert len(json.loads((out / "failed.json").read_text())) >= 10
        # It gave up: ten failures in a row, one more call for each of the 3 other workers, and
        # up to nine failures before the last good reply came in and restarted the count.
        assert 60 <= server.requests <= 50 + 9 + 10 + 3

        server.behaviour = lambda n, _: OK
        before = server.requests
        assert main(args) == 0
        assert server.requests - before == 70
    after = load_judgments(out / "judgments.jsonl")
    assert len({j.key for j in after}) == len(after) == 120
    assert after[:50] == kept and not (out / "failed.json").exists()
    assert (out / "report.md").exists()


def test_a_slow_good_reply_is_kept_when_the_run_gives_up(tmp_path: Path) -> None:
    runs, _ = make_runs(20)
    with serve(lambda n, _: (*OK, 1.5) if n == 0 else ("status", 401)) as server:
        judge = _judge(server.url)
        tasks = pointwise_tasks(judge, runs, ["plain"])
        outcome = run_tasks(judge, tasks, tmp_path / "judgments.jsonl", concurrency=2)
    assert outcome.stopped and len(outcome.judgments) == 1
    assert len(load_judgments(tmp_path / "judgments.jsonl")) == 1


def test_a_line_cut_short_by_a_crash_is_judged_again(tmp_path: Path) -> None:
    runs, _ = make_runs(4)
    out = tmp_path / "judgments.jsonl"
    with serve(lambda n, _: OK) as server:
        judge = _judge(server.url)
        tasks = pointwise_tasks(judge, runs, ["plain"])
        run_tasks(judge, tasks, out)
        out.write_bytes(out.read_bytes()[:-40])
        assert len(run_tasks(judge, tasks, out).judgments) == 12
        assert server.requests == 13
    assert len(load_judgments(out)) == 12


def test_many_calls_at_once_are_each_made_once(tmp_path: Path) -> None:
    runs, _ = make_runs(200)
    out = tmp_path / "judgments.jsonl"
    together = threading.Barrier(128)

    def behaviour(n: int, _: dict) -> tuple:
        if n < 128:
            together.wait(timeout=60)  # passes only if 128 calls are open at the same time
        return OK

    with serve(behaviour) as server:
        judge = _judge(server.url, timeout_s=90)
        outcome = run_tasks(judge, pointwise_tasks(judge, runs, ["plain"]), out, concurrency=128)
        assert server.requests == 600 and server.peak == 128
    assert not outcome.failures
    assert len({j.key for j in load_judgments(out)}) == 600
