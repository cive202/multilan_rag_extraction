"""Deterministic checks on a generated reply. No model calls.

"Never invent prices" has to be guaranteed in code, not requested in a prompt. Three checks:

  figures   Every number of 2+ digits and every clock time in the reply must appear in the
            retrieved context, the customer's message or the business profile, or be the
            sum / difference of two grounded figures that the reply itself states
            ("8,500 plus 500, so 9,000"; last entry 21:30 - 45 min = 20:45). A bare
            derived figure fails on purpose: allowing any sum of any two KB numbers would
            let most invented prices through. Devanagari digits are normalised first.
  evidence  An "answered" reply must cite at least one verbatim quote from the context, and
            every quote must really be there. This is what catches the dangerous failure: a
            confident "No, we don't have that" when the KB is simply silent. A "no" needs a
            line in the KB that says no.
  script    The reply must be in the script the customer used (Devanagari for Devanagari,
            Latin for English and romanized Nepali).
"""
from __future__ import annotations

import re

import language

_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_TIME = re.compile(r"\b(\d{1,2})[:.](\d{2})\b")
_NUM = re.compile(r"\d[\d,]*\d|\d")


def figures(text: str) -> tuple[set[str], set[int]]:
    """(clock times as HH:MM, integers with 2+ digits)."""
    t = text.translate(_DEVA_DIGITS)
    times = {f"{int(h):02d}:{m}" for h, m in _TIME.findall(t) if int(h) < 24}
    rest = _TIME.sub(" ", t)
    nums = {int(n.replace(",", "")) for n in _NUM.findall(rest) if len(n.replace(",", "")) >= 2}
    return times, nums


def _mins(t: str) -> int:
    h, m = t.split(":")
    return int(h) * 60 + int(m)


def ungrounded_figures(reply: str, *sources: str, derive: bool = True) -> list[str]:
    ok_times: set[str] = set()
    ok_nums: set[int] = set()
    for s in sources:
        t, n = figures(s)
        ok_times |= t
        ok_nums |= n
    # 12-hour renderings of KB times ("7:00 pm" for 19:00) are fine.
    ok_times |= {f"{(_mins(t) // 60) - 12:02d}:{t[3:]}" for t in ok_times if _mins(t) >= 13 * 60}
    times, nums = figures(reply)
    bad = []
    for t in sorted(times - ok_times):
        if not (derive and any(abs(_mins(k) - _mins(t)) == n for k in ok_times for n in ok_nums if n <= 120)):
            bad.append(t)
    grounded = nums & ok_nums
    for n in sorted(nums - ok_nums):
        if not (derive and any(a + b == n or abs(a - b) == n for a in grounded for b in grounded)):
            bad.append(f"{n:,}")
    return bad


def _norm(text: str) -> str:
    t = text.translate(_DEVA_DIGITS).lower()
    t = re.sub(r"[*_`|#>\-–—:;,.।!?()\[\]\"'“”‘’]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def missing_evidence(quotes: list[str], context: str) -> list[str]:
    """Quotes not found (after normalising punctuation/whitespace) in the context.

    A quote may elide with "..." (models shorten table rows); each fragment must then be
    present on its own.
    """
    ctx = _norm(context)
    missing = []
    for q in quotes:
        parts = [_norm(p) for p in re.split(r"\.\.\.|…", q)]
        if any(p and p not in ctx for p in parts):
            missing.append(q)
    return missing


def wrong_script(reply: str, required: str) -> bool:
    if required == "devanagari":
        return language.script_of(reply) != "devanagari"
    # Latin required: allow a stray Devanagari name, not Devanagari sentences.
    return len(language.DEVA.findall(reply)) > 6
