"""Provider calls, metered per step.

Every billed HTTP request goes through `metered_create`, which records, per call:
step name, model, prompt / cached / completion / reasoning tokens, cost and wall time.
The harness wraps the *baseline* in the same meter (eval.py patches the SDK), so both
engines are counted by the same code.

Rate limits. A free-tier Groq key allows ~8k tokens/min. The meter throttles client-side
and retries 429s itself; time spent waiting for the quota is recorded separately and
subtracted from latency, because it measures the account tier, not the engine. Both
engines get the same treatment.
"""
from __future__ import annotations

import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent

# USD per 1M tokens: (input, cached input, output). Groq / OpenAI / Anthropic list prices
# at the time of writing - edit here if they change. None = unknown, cost not reported.
PRICES: dict[str, tuple[float, float, float] | None] = {
    "openai/gpt-oss-120b": (0.15, 0.075, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.0375, 0.30),
    "llama-3.3-70b-versatile": (0.59, 0.59, 0.79),
    "qwen/qwen3.8-27b": None,
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "claude-sonnet-5-5": (2.00, 0.20, 10.00),
    "claude-haiku-5-5": (0.10, 0.01, 0.50),
}
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def load_env() -> None:
    """Minimal .env loader (no dependency). Existing environment variables win."""
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$", line)
        if m and m.group(2) and m.group(1) not in os.environ:
            os.environ[m.group(1)] = m.group(2).strip("'\"")


def cost_usd(model: str, prompt: int, cached: int, completion: int) -> float | None:
    p = PRICES.get(model)
    if p is None:
        return None
    pin, pcached, pout = p
    return ((prompt - cached) * pin + cached * pcached + completion * pout) / 1e6


# ---------------------------------------------------------------------------- meter

class Meter:
    """Collects the provider calls and quota waits of one message."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.waited_s = 0.0


METER = Meter()


def new_meter() -> Meter:
    global METER
    METER = Meter()
    return METER


class _Throttle:
    """Sliding 60 s window over tokens and requests, so we wait *before* a 429."""

    def __init__(self) -> None:
        self.tpm = int(os.environ.get("TPM_LIMIT", "0") or 0)
        self.rpm = int(os.environ.get("RPM_LIMIT", "0") or 0)
        self.window: deque[tuple[float, int]] = deque()

    def wait(self, est_tokens: int) -> None:
        if not (self.tpm or self.rpm):
            return
        while True:
            now = time.monotonic()
            while self.window and now - self.window[0][0] > 60:
                self.window.popleft()
            used = sum(t for _, t in self.window)
            tok_ok = not self.tpm or used + est_tokens <= self.tpm * 0.9 or not self.window
            req_ok = not self.rpm or len(self.window) < self.rpm
            if tok_ok and req_ok:
                return
            pause = max(0.5, 60 - (now - self.window[0][0]) + 0.1)
            _sleep(min(pause, 5))

    def record(self, tokens: int) -> None:
        if self.tpm or self.rpm:
            self.window.append((time.monotonic(), tokens))


_THROTTLES: dict[str, _Throttle] = {}


def _sleep(seconds: float) -> None:
    METER.waited_s += seconds
    time.sleep(seconds)


def _retry_after(err) -> float:
    try:
        h = err.response.headers
        return float(h.get("retry-after") or 0) or 5.0
    except Exception:
        return 5.0


def metered_create(create_fn, step: str, **kwargs):
    """Call an OpenAI-compatible chat.completions.create and meter it."""
    import openai

    model = kwargs["model"]
    throttle = _THROTTLES.setdefault(model, _Throttle())
    est = sum(len(m.get("content") or "") for m in kwargs["messages"]) // 3 + 400
    for attempt in range(8):
        throttle.wait(est)
        t0 = time.perf_counter()
        try:
            resp = create_fn(**kwargs)
        except openai.RateLimitError as e:
            throttle.record(est)
            _sleep(min(_retry_after(e), 60))
            continue
        except (openai.APIConnectionError, openai.InternalServerError):
            if attempt >= 2:
                raise
            _sleep(2 ** attempt)
            continue
        ms = (time.perf_counter() - t0) * 1000
        u = resp.usage
        prompt = u.prompt_tokens if u else 0
        completion = u.completion_tokens if u else 0
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        reasoning = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
        throttle.record(prompt + completion)
        METER.calls.append({
            "step": step, "model": model, "prompt_tokens": prompt, "cached_tokens": cached,
            "completion_tokens": completion, "reasoning_tokens": reasoning,
            "cost_usd": cost_usd(model, prompt, cached, completion), "ms": round(ms, 1),
        })
        return resp
    raise RuntimeError(f"rate limited 8 times in a row on {model}")


# ---------------------------------------------------------------------------- client

class LLM:
    """One model behind an OpenAI-compatible API (Groq or OpenAI), or Anthropic."""

    def __init__(self, model: str | None = None, provider: str | None = None) -> None:
        load_env()
        self._client: Any
        self.provider = (provider or os.environ.get("PROVIDER") or self._guess()).lower()
        if self.provider == "anthropic":
            import anthropic

            self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5")
            self._client = anthropic.Anthropic()
            return
        from openai import OpenAI

        if self.provider == "groq":
            self.model = model or os.environ.get("ENGINE_MODEL") or "openai/gpt-oss-120b"
            self._client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=GROQ_BASE_URL, max_retries=0)
            os.environ.setdefault("TPM_LIMIT", "8000")
            os.environ.setdefault("RPM_LIMIT", "28")
        else:
            self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
            self._client = OpenAI(max_retries=0)

    @staticmethod
    def _guess() -> str:
        for key, name in (("GROQ_API_KEY", "groq"), ("OPENAI_API_KEY", "openai"), ("ANTHROPIC_API_KEY", "anthropic")):
            if os.environ.get(key):
                return name
        raise SystemExit("No provider key found: set GROQ_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY in .env")

    def chat(self, step: str, system: str, messages: list[dict], *, max_tokens: int = 700,
             json_mode: bool = True) -> str:
        if self.provider == "anthropic":
            return self._anthropic(step, system, messages, max_tokens)
        kwargs: dict = dict(model=self.model, temperature=0, max_tokens=max_tokens,
                            messages=[{"role": "system", "content": system}, *messages])
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if "gpt-oss" in self.model:
            # Reasoning tokens are billed as output and add latency; replies need little.
            kwargs["reasoning_effort"] = os.environ.get(f"REASONING_{step.upper()}", "low")
        elif "qwen" in self.model:
            # Keep thinking (the judge is far worse without it), but out of the content.
            kwargs["extra_body"] = {"reasoning_format": "hidden"}
        resp = metered_create(self._client.chat.completions.create, step, **kwargs)
        return (resp.choices[0].message.content or "").strip()

    def _anthropic(self, step: str, system: str, messages: list[dict], max_tokens: int) -> str:
        t0 = time.perf_counter()
        resp = self._client.messages.create(model=self.model, max_tokens=max_tokens, system=system, messages=messages)
        u = resp.usage
        cached = getattr(u, "cache_read_input_tokens", 0) or 0
        METER.calls.append({
            "step": step, "model": self.model, "prompt_tokens": u.input_tokens + cached, "cached_tokens": cached,
            "completion_tokens": u.output_tokens, "reasoning_tokens": 0,
            "cost_usd": cost_usd(self.model, u.input_tokens + cached, cached, u.output_tokens),
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        })
        return "".join(b.text for b in resp.content if b.type == "text").strip()
