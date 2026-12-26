"""Judges: any model behind an OpenAI-compatible API, and a patch heuristic as the floor."""

from __future__ import annotations

import math
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .models import Instance, Run
from .prompts import pairwise_messages, pointwise_messages
from .render import RenderLimits

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
CONFIDENCE = re.compile(r"confidence\W*(\d+(?:\.\d+)?|\.\d+)", re.IGNORECASE)
PASS_FAIL = re.compile(r"\b(PASS|FAIL)\b", re.IGNORECASE)
# The letter must stand alone on its line, so the article in "A patch that..." is no answer.
A_OR_B = re.compile(r"^\W*(?:(?:run|answer)\W+)*([AB])\W*$", re.IGNORECASE | re.MULTILINE)
THINKING = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)


@dataclass
class Answer:
    """What a judge returns before it is turned into a Judgment.

    ``label`` is PASS/FAIL (pointwise), A/B (pairwise), or None when the reply could not be
    read. ``confidence`` is the number the judge stated. ``logit`` is
    log p(PASS) - log p(FAIL), or A against B, when the endpoint returns log probabilities.
    """

    label: str | None
    confidence: float | None
    raw: str
    prompt_chars: int = 0
    logit: float | None = None

    @property
    def positive(self) -> bool | None:
        return None if self.label is None else self.label in ("PASS", "A")


class Judge(Protocol):
    name: str

    def pointwise(self, run: Run, variant: str, instance: Instance | None) -> Answer: ...

    def pairwise(self, run_a: Run, run_b: Run, variant: str) -> Answer: ...


def parse_answer(text: str, positive: str, negative: str) -> tuple[str | None, float | None]:
    """The verdict word and the stated confidence, or (None, None) if there is no verdict."""
    text = THINKING.sub("", text)
    pattern = A_OR_B if (positive, negative) == ("A", "B") else PASS_FAIL
    m = pattern.search(text)
    if m is None:
        return None, None
    c = CONFIDENCE.search(text)
    conf = float(c.group(1)) if c else None
    if conf is not None and conf > 1.0:
        conf = conf / 100.0 if conf <= 100 else None
    return m.group(1).upper(), conf


def verdict_logit(tokens: list[dict[str, Any]], label: str, other: str) -> float | None:
    """log p(label) - log p(other) at the token where the reply states its verdict.

    Tokenizers may split a word, so a token counts for a label when it is a prefix of it.
    Spellings such as "PASS" and " Pass" are summed. If the other label is missing from the
    listed alternatives it gets the lowest listed value, the most it could have had.
    """

    def clean(token: dict[str, Any]) -> str:
        return re.sub(r"\W", "", str(token.get("token", ""))).upper()

    for tok in tokens:
        text = clean(tok)
        if not text or not label.startswith(text):
            continue
        top = tok.get("top_logprobs") or []
        if not top:
            return None
        mass = {label: 0.0, other: 0.0}
        for alt in top:
            alt_text = clean(alt)
            for want in mass:
                if alt_text and want.startswith(alt_text):
                    mass[want] += math.exp(float(alt["logprob"]))
        floor = math.exp(min(float(alt["logprob"]) for alt in top))
        return math.log(max(mass[label], 1e-30)) - math.log(max(mass[other] or floor, 1e-30))
    return None


class JudgeError(RuntimeError):
    """The endpoint gave no usable reply to one call."""


def _retry_after(r: httpx.Response) -> float:
    """Seconds the server asked for, at most a minute. Dates are ignored."""
    try:
        return min(max(float(r.headers.get("retry-after", 0)), 0.0), 60.0)
    except ValueError:
        return 0.0


class OpenAIJudge:
    """A model behind any OpenAI-compatible chat endpoint, such as vLLM or a hosted API."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        limits: RenderLimits | None = None,
        timeout_s: float = 600.0,
        max_tokens: int = 32,
        want_logprobs: bool = True,
        retries: int = 4,
        backoff_s: float = 2.0,
        extra_body: dict[str, Any] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.name = model
        self.base_url = (base_url or os.environ.get("JUDGE_BASE_URL") or DEFAULT_BASE_URL).rstrip(
            "/"
        )
        self.limits = limits or RenderLimits()
        self.max_tokens = max_tokens
        self.want_logprobs = want_logprobs
        self.retries = retries
        self.backoff_s = backoff_s
        self.extra_body = extra_body or {}
        key = api_key or os.environ.get("JUDGE_API_KEY")
        # Reading the certificates takes most of the time to build a client, so do it once.
        self._options: dict[str, Any] = {
            "timeout": httpx.Timeout(timeout_s, connect=30.0),
            "headers": {"Authorization": f"Bearer {key}"} if key else {},
            "transport": transport,
            "verify": httpx.create_ssl_context(),
        }
        self._local = threading.local()

    @property
    def _client(self) -> httpx.Client:
        """One client per thread. A shared pool is searched under a lock on every request,
        which with hundreds of open connections costs more than the calls themselves."""
        if not hasattr(self._local, "client"):
            self._local.client = httpx.Client(**self._options)
        return self._local.client

    def _chat(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """The first choice of the reply. Retries what may work the second time."""
        last = ""
        attempt = 0
        while attempt < self.retries:
            body: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
                **self.extra_body,
            }
            with_logprobs = self.want_logprobs
            if with_logprobs:
                body |= {"logprobs": True, "top_logprobs": 20}
            wait = 0.0
            try:
                r = self._client.post(f"{self.base_url}/chat/completions", json=body)
            except httpx.RequestError as e:
                last = f"{type(e).__name__}: {e}"
            else:
                if r.is_success:
                    try:
                        choice = r.json()["choices"][0]
                        choice["message"]["content"]
                        return choice
                    except (ValueError, KeyError, IndexError, TypeError):
                        last = f"malformed reply: {r.text[:200]!r}"
                else:
                    last = f"HTTP {r.status_code}: {r.text[:500]}"
                    wait = _retry_after(r)
                if r.status_code == 400 and with_logprobs and "logprob" in r.text.lower():
                    self.want_logprobs = False  # not offered here; use stated confidence
                    continue
                if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
                    break  # the same request would fail again
            attempt += 1
            if attempt < self.retries:
                time.sleep(max(wait, self.backoff_s * 2 ** (attempt - 1)))
        raise JudgeError(last)

    def _ask(self, messages: list[dict[str, str]], positive: str, negative: str) -> Answer:
        choice = self._chat(messages)
        text = choice["message"].get("content") or ""
        label, conf = parse_answer(text, positive, negative)
        logit = None
        # With visible reasoning the first matching token may be inside the reasoning.
        if label is not None and "<think>" not in text:
            tokens = (choice.get("logprobs") or {}).get("content") or []
            other = negative if label == positive else positive
            logit = verdict_logit(tokens, label, other)
            if logit is not None and label == negative:
                logit = -logit
        return Answer(label, conf, text, sum(len(m["content"]) for m in messages), logit)

    def pointwise(self, run: Run, variant: str, instance: Instance | None) -> Answer:
        return self._ask(pointwise_messages(run, variant, self.limits, instance), "PASS", "FAIL")

    def pairwise(self, run_a: Run, run_b: Run, variant: str) -> Answer:
        return self._ask(pairwise_messages(run_a, run_b, variant, self.limits), "A", "B")


_SOURCE_FILE = re.compile(r"^\+\+\+ b/(?!.*(?:^|/)tests?/)(?!.*test_)(\S+)", re.MULTILINE)


def heuristic_score(run: Run) -> float:
    """Probability that the run resolved, from surface features only.

    Submitted, non-empty patch touching a non-test file: 0.5 plus a little for size.
    Anything else: low.
    """
    if not run.patch.strip() or "diff --git" not in run.patch:
        return 0.05
    if run.exit_status and run.exit_status.lower() != "submitted":
        return 0.15
    if not _SOURCE_FILE.search(run.patch):
        return 0.2
    changed = sum(1 for line in run.patch.splitlines() if line.startswith(("+", "-")))
    return min(0.5 + changed / 400.0, 0.9)


class HeuristicJudge:
    """The non-LLM baseline: costs nothing, sets the floor an LLM judge must beat."""

    name = "patch-heuristic"

    def pointwise(self, run: Run, variant: str, instance: Instance | None) -> Answer:
        p = heuristic_score(run)
        label = "PASS" if p >= 0.5 else "FAIL"
        conf = p if p >= 0.5 else 1.0 - p
        return Answer(label, conf, f"p={p:.3f}")

    def pairwise(self, run_a: Run, run_b: Run, variant: str) -> Answer:
        pa, pb = heuristic_score(run_a), heuristic_score(run_b)
        p_a = 0.5 if pa == pb else pa / (pa + pb)
        label = "A" if p_a >= 0.5 else "B"
        return Answer(label, max(p_a, 1 - p_a), f"p={p_a:.3f}")
