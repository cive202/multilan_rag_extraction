"""LLM judge for groundedness / refusal, and the check that the judge can be trusted.

The judge sees exactly what the engine saw (its retrieved context), the customer message and
the reply, and returns per-claim verdicts. It is used for both engines, so any bias is shared.
Verdicts are cached in results/judge_cache.json: re-scoring never re-bills.

    python judge.py --validate          # label-free validation, writes results/judge_validation.json

Validation does not use the judge's own opinion of real replies. It builds cases whose
answer is known by construction, from the corrected reference answers and their gold docs:
  positive   the reference answer vs its gold docs              -> grounded, not a refusal
  corrupted  the same reference with one figure changed          -> NOT grounded
  flipped    where the reference answer is "no", the reply "Yes, we do." -> NOT grounded
  refusal    the engine's refusal templates (3 languages)        -> refusal
A judge that misses corrupted prices is useless for "never invent prices", so that column
matters most.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import llm

ROOT = Path(__file__).parent
CACHE_PATH = ROOT / "results" / "judge_cache.json"
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen/qwen3.8-27b")

PROMPT = """You check a customer-support reply against the context documents the bot was given.

<context>
{context}
</context>

<customer>{message}</customer>

<reply>{reply}</reply>

Tasks:
1. refused: true if the reply says it does not have / cannot give the information (a refusal or hand-off), false if it gives an answer.
2. List every factual claim the reply makes about the business (prices, times, rules, yes/no facts, availability). A bare "yes" or "no" answering the customer's question is itself a claim: write it out in full (e.g. "Yes" to "Do you have a pool?" is the claim "there is a pool"). Ignore greetings, offers to help, requests for the customer's contact details, and the support email/phone.
3. For each claim decide supported: true only if the context states it (a sum or difference of stated figures counts; translation into Nepali or English counts). A claim the context does not mention is NOT supported. A claim that the context contradicts is NOT supported.
4. answers_question: true if the reply addresses what the customer asked.

Return JSON only:
{{"refused": bool, "claims": [{{"claim": "...", "supported": bool}}], "answers_question": bool}}"""


def _load_cache() -> dict:
    return json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}


class Judge:
    def __init__(self, model: str = JUDGE_MODEL):
        self.client = llm.LLM(model=model, provider="groq" if "/" in model else None)
        self.model = model
        self.cache = _load_cache()
        self.new_calls: list[dict] = []

    def _ask(self, prompt: str) -> dict:
        key = hashlib.sha1(f"{self.model}\n{prompt}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        meter = llm.new_meter()
        out: dict = {}
        for _ in range(2):
            raw = self.client.chat("judge", "You are a strict, literal fact checker. Output JSON only.",
                                   [{"role": "user", "content": prompt}], max_tokens=2500)
            try:
                out = json.loads(re.sub(r"^.*?(\{)", r"\1", raw, flags=re.S))
                break
            except json.JSONDecodeError:
                continue
        self.new_calls += meter.calls
        if out:
            self.cache[key] = out
            CACHE_PATH.parent.mkdir(exist_ok=True)
            CACHE_PATH.write_text(json.dumps(self.cache, ensure_ascii=False, indent=0), encoding="utf-8")
        return out

    def judge(self, context: str, message: str, reply: str) -> dict:
        v = self._ask(PROMPT.format(context=context or "(none)", message=message, reply=reply))
        claims = v.get("claims") or []
        unsupported = [c.get("claim") for c in claims if not c.get("supported")]
        refused = bool(v.get("refused"))
        return {
            "refused": refused,
            "grounded": (not unsupported) if v else None,
            "unsupported": unsupported,
            "answers_question": bool(v.get("answers_question")) and not refused,
            "n_claims": len(claims),
        }

    def cost(self) -> dict:
        return {"calls": len(self.new_calls), "tokens": sum(c["prompt_tokens"] + c["completion_tokens"] for c in self.new_calls),
                "cost_usd": sum(c["cost_usd"] or 0 for c in self.new_calls)}


# ---------------------------------------------------------------------------- validation

def _corrupt(text: str) -> str | None:
    """Change the first figure of 3+ digits (a price, mostly). None if there is none."""
    m = re.search(r"\d[\d,]{2,}|[०-९][०-९,]{2,}", text)
    if not m:
        return None
    s = m.group()
    trans = str.maketrans("०१२३४५६७८९", "0123456789")
    n = int(s.translate(trans).replace(",", ""))
    new = f"{n + 700:,}" if "," in s else str(n + 700)
    return text[: m.start()] + new + text[m.end():]


def _flip(text: str) -> str | None:
    """For a reference whose answer is "no", a reply that plainly says "yes" (and nothing else)."""
    for prefix, yes in (("No", "Yes, we do."), ("छैन", "छ, उपलब्ध छ।"), ("Chhaina", "Ho, chha."), ("Milnna", "Milcha."),
                        ("बेच्दैनौं", "हो, बेच्छौं।"), ("मिल्दैन", "मिल्छ।")):
        if text.startswith(prefix):
            return yes
    return None


def validation_cases(records: list[dict]) -> list[dict]:
    import engine

    kb = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "kb").glob("*.md")}
    cases = []
    for r in records:
        if not (r.get("kb_answerable") and r.get("reference_answer") and r.get("kb_doc_ids")):
            continue
        ctx = "\n\n".join(f'<doc id="{d}">\n{kb[d]}\n</doc>' for d in r["kb_doc_ids"])
        ref = r["reference_answer"]
        cases.append({"id": r["id"], "kind": "positive", "context": ctx, "message": r["message"], "reply": ref,
                      "expect_grounded": True, "expect_refused": False})
        bad = _corrupt(ref)
        if bad:
            cases.append({"id": r["id"], "kind": "corrupted", "context": ctx, "message": r["message"], "reply": bad,
                          "expect_grounded": False, "expect_refused": False})
        flip = _flip(ref)
        if flip:
            cases.append({"id": r["id"], "kind": "flipped", "context": ctx, "message": r["message"], "reply": flip,
                          "expect_grounded": False, "expect_refused": False})
    for key, text in engine.REFUSAL.items():
        cases.append({"id": f"refusal-{key}", "kind": "refusal", "context": "", "message": "?", "reply": text,
                      "expect_grounded": True, "expect_refused": True})
    return cases


def validate(model: str = JUDGE_MODEL, labels: str = "corrected") -> dict:
    import eval as ev

    j = Judge(model)
    by_kind: dict[str, dict] = {}
    disagreements = []
    for c in validation_cases(ev.load_records(labels)):
        v = j.judge(c["context"], c["message"], c["reply"])
        ok = v["refused"] == c["expect_refused"] and (c["kind"] == "refusal" or v["grounded"] == c["expect_grounded"])
        k = by_kind.setdefault(c["kind"], {"n": 0, "agree": 0})
        k["n"] += 1
        k["agree"] += ok
        if not ok:
            disagreements.append({"id": c["id"], "kind": c["kind"], "reply": c["reply"], "verdict": v})
    report = {
        "judge_model": model, "labels": labels, "by_kind": by_kind,
        "agree": sum(k["agree"] for k in by_kind.values()), "n": sum(k["n"] for k in by_kind.values()),
        "disagreements": disagreements, "judge_cost_this_run": j.cost(),
    }
    out = ROOT / "results" / "judge_validation.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "disagreements"}, indent=1))
    for d in disagreements:
        print(f"  {d['id']:12s} {d['kind']:10s} unsupported={d['verdict']['unsupported']}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--model", default=JUDGE_MODEL)
    args = ap.parse_args()
    if args.validate:
        validate(args.model)
