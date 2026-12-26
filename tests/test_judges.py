from __future__ import annotations

import json
import math

import httpx
import pytest

from judge_eval.judges import HeuristicJudge, OpenAIJudge, parse_answer, verdict_logit
from judge_eval.models import Run, Step
from judge_eval.render import RenderLimits, render_run
from synthetic import make_runs


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PASS\nCONFIDENCE: 0.9", ("PASS", 0.9)),
        ("**FAIL**\n**CONFIDENCE:** 0.65", ("FAIL", 0.65)),
        ("fail\nConfidence = 80%", ("FAIL", 0.8)),
        ("PASS", ("PASS", None)),
        ("<think>could FAIL on None</think>\nPASS\nCONFIDENCE: 0.7", ("PASS", 0.7)),
        ("<think>it would PASS if", (None, None)),
        ("I cannot tell.", (None, None)),
    ],
)
def test_parse_pointwise(text: str, expected: tuple) -> None:
    assert parse_answer(text, "PASS", "FAIL") == expected


@pytest.mark.parametrize(
    ("text", "label"),
    [("A\nCONFIDENCE: 0.8", "A"), ("**B**", "B"), ("Answer: Run B", "B"), ("A patch is", None)],
)
def test_parse_pairwise(text: str, label: str | None) -> None:
    assert parse_answer(text, "A", "B")[0] == label


def _token(token: str, **alternatives: float) -> dict:
    top = [{"token": t, "logprob": math.log(p)} for t, p in alternatives.items()]
    return {"token": token, "top_logprobs": top}


def test_logit_sums_spellings_and_skips_earlier_tokens() -> None:
    tokens = [_token("**", **{"**": 0.9}), _token("PASS", PASS=0.5, Pass=0.1, FAIL=0.3)]
    assert verdict_logit(tokens, "PASS", "FAIL") == pytest.approx(math.log(0.6 / 0.3))


def test_logit_handles_a_split_word_and_a_missing_alternative() -> None:
    tokens = [_token("FA", FA=0.9, The=0.01), _token("IL", IL=1.0)]
    assert verdict_logit(tokens, "FAIL", "PASS") == pytest.approx(math.log(0.9 / 0.01))
    assert verdict_logit([_token("The", The=0.9)], "PASS", "FAIL") is None


def test_logit_for_letters_does_not_match_longer_words() -> None:
    tokens = [_token("Answer", Answer=0.9), _token("A", A=0.6, B=0.2, Both=0.1)]
    assert verdict_logit(tokens, "A", "B") == pytest.approx(math.log(3))


def _judge(handler, **kw) -> OpenAIJudge:
    transport = httpx.MockTransport(handler)
    return OpenAIJudge("m", "http://judge/v1", transport=transport, backoff_s=0, **kw)


def _reply(text: str, tokens: list[dict] | None = None) -> httpx.Response:
    choice = {"message": {"content": text}, "logprobs": {"content": tokens} if tokens else None}
    return httpx.Response(200, json={"choices": [choice]})


def test_request_and_token_probability() -> None:
    runs, instances = make_runs(1)
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer k"
        seen.append(json.loads(request.content))
        return _reply("FAIL\nCONFIDENCE: 0.95", [_token("FAIL", FAIL=0.8, PASS=0.2)])

    judge = _judge(handler, api_key="k", extra_body={"seed": 1})
    ans = judge.pointwise(runs[0], "plain", instances[runs[0].instance_id])
    assert ans.label == "FAIL" and ans.confidence == 0.95
    assert ans.logit == pytest.approx(math.log(0.2 / 0.8))
    assert seen[0]["temperature"] == 0 and seen[0]["logprobs"] is True and seen[0]["seed"] == 1
    assert "Reference solution" in seen[0]["messages"][1]["content"]
    judge.pointwise(runs[0], "plain", None)
    assert "Reference solution" not in seen[1]["messages"][1]["content"]


def test_endpoint_without_logprobs_is_asked_again_without_them() -> None:
    runs, _ = make_runs(1)
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if "logprobs" in bodies[-1]:
            return httpx.Response(400, text="logprobs is not supported")
        return _reply("B\nCONFIDENCE: 0.8")

    judge = _judge(handler)
    ans = judge.pairwise(runs[0], runs[1], "plain")
    assert ans.label == "B" and ans.logit is None
    judge.pairwise(runs[0], runs[1], "plain")
    assert len(bodies) == 3  # the refusal is remembered


def test_server_errors_are_retried_and_client_errors_are_not() -> None:
    runs, _ = make_runs(1)
    codes = [503, 429, 200]
    judge = _judge(lambda _: _reply("PASS") if codes[0] == 200 else httpx.Response(codes.pop(0)))
    assert judge.pointwise(runs[0], "plain", None).label == "PASS"
    calls: list[int] = []

    def too_long(_: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, text="maximum context length exceeded")

    with pytest.raises(RuntimeError, match="maximum context length"):
        _judge(too_long).pointwise(runs[0], "plain", None)
    assert len(calls) == 1


def test_heuristic_wants_a_patch_to_source_code() -> None:
    def run(patch: str, status: str = "Submitted") -> Run:
        return Run("r", "i", "a", False, status, "p", patch)

    def diff(path: str) -> str:
        return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n+x\n"

    judge = HeuristicJudge()
    assert judge.pointwise(run(diff("pkg/x.py")), "plain", None).label == "PASS"
    for bad in (run(""), run(diff("tests/test_x.py")), run(diff("pkg/x.py"), "LimitsExceeded")):
        assert judge.pointwise(bad, "plain", None).label == "FAIL"
        assert judge.pairwise(run(diff("pkg/x.py")), bad, "plain").label == "A"


def test_rendering_is_bounded_and_hides_the_agent_and_the_outcome() -> None:
    steps = [Step("c" * 5000, "o" * 50000)] * 80
    run = Run("agent-z/i", "i", "agent-z", True, "Submitted", "p" * 90000, "+x\n" * 9000, steps)
    limits = RenderLimits()
    text = render_run(run, limits)
    shown = limits.problem + limits.patch + limits.steps * (limits.command + limits.observation)
    assert len(text) < shown + 2000
    assert "68 steps omitted" in text
    assert "agent-z" not in text and "resolved" not in text.lower()
