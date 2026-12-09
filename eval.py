"""Evaluation harness. One command runs everything:

    python eval.py all                 # run both engines (resumable), judge, score, write report

Or step by step:
    python eval.py run --engine new [--limit N] [--fresh]
    python eval.py run --engine baseline [--limit N] [--fresh]
    python eval.py score               # score whatever outputs exist; judge verdicts are cached
    python eval.py retrieval           # retrieval ablation, 0 API calls
    python eval.py audit-labels        # check every reference answer's figures against the KB
    python judge.py --validate         # how far the judge can be trusted

Outputs (committed): results/{engine}_outputs.jsonl, results/{engine}_report.json,
results/comparison.md, results/retrieval_ablation.json, results/judge_validation.json.

Both engines are measured by the same code. The baseline runs unchanged; eval patches the
OpenAI SDK's create() so each of its calls is metered and attributed to a step (extract /
reply / detect_language / translate / shorten) by its prompt.
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

import checks
import language
import llm

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
FIELDS = ("name", "phone", "preferred_branch")


# ---------------------------------------------------------------------------- data

def load_records(labels: str = "corrected") -> list[dict]:
    recs = [json.loads(line) for line in (ROOT / "conversations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if labels == "corrected":
        fixes = json.loads((ROOT / "labels" / "corrections.json").read_text(encoding="utf-8"))
        for r in recs:
            for k, v in fixes.get(r["id"], {}).get("set", {}).items():
                r[k] = copy.deepcopy(v)
    return recs


def out_path(engine: str) -> Path:
    return RESULTS / f"{engine}_outputs.jsonl"


def load_outputs(engine: str) -> dict[str, dict]:
    p = out_path(engine)
    if not p.exists():
        return {}
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in rows}


# ---------------------------------------------------------------------------- runners

def _baseline_runner():
    """Run baseline.py's handle_message unchanged, with every SDK call metered."""
    import openai.resources.chat.completions as occ

    import baseline

    llm.load_env()
    original = occ.Completions.create

    def step_of(prompt: str) -> str:
        for marker, step in (("data extraction assistant", "extract"), ("Reply with only the language name", "detect_language"),
                             ("Rewrite the reply", "shorten"), ("Translate the reply", "translate")):
            if marker in prompt:
                return step
        return "reply"

    def create(self, **kwargs):
        step = step_of(kwargs["messages"][-1]["content"])
        return llm.metered_create(lambda **kw: original(self, **kw), step, **kwargs)

    occ.Completions.create = create
    provider = baseline.Provider()
    if provider.name == "groq":  # retries are the meter's job, so quota waits are visible
        provider._groq_clients = [c.with_options(max_retries=0) for c in provider._groq_clients]
        provider._client = provider._groq_clients[0]
        import os
        os.environ.setdefault("TPM_LIMIT", "8000")
        os.environ.setdefault("RPM_LIMIT", "28")
    kb = baseline.load_kb()

    def handle(rec: dict) -> dict:
        meter = llm.new_meter()
        t0 = time.perf_counter()
        conv = baseline.Conversation(history=list(rec.get("history") or []))
        r = baseline.handle_message(provider, kb, conv, rec["message"])
        wall = time.perf_counter() - t0
        steps: dict[str, dict] = {}
        for c in meter.calls:
            s = steps.setdefault(c["step"], {"calls": 0, "ms": 0.0, "prompt_tokens": 0, "cached_tokens": 0,
                                             "completion_tokens": 0, "reasoning_tokens": 0, "cost_usd": 0.0})
            s["calls"] += 1
            s["ms"] += c["ms"]
            for f in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"):
                s[f] += c[f]
            s["cost_usd"] = None if c["cost_usd"] is None or s["cost_usd"] is None else s["cost_usd"] + c["cost_usd"]
        chunks = {f"[{name}#{i}]": f"<doc id=\"{name}#{i}\">\n{c}\n</doc>"
                  for name, text in kb for i, c in enumerate(baseline.chunk(text))}
        return {
            "reply": r["reply"], "lead_fields": r["lead_fields"], "detected_language": r["detected_language"],
            "retrieved": [x.strip("[]") for x in r["retrieved"]],
            "context": "\n\n".join(chunks[x] for x in r["retrieved"] if x in chunks),
            "steps": steps, "provider_calls": len(meter.calls),
            "tokens": sum(c["prompt_tokens"] + c["completion_tokens"] for c in meter.calls),
            "cost_usd": sum(c["cost_usd"] or 0 for c in meter.calls),
            "latency_s": round(wall - meter.waited_s, 3), "quota_wait_s": round(meter.waited_s, 3),
            "model": provider.model,
        }

    return handle


def _new_runner():
    import engine

    e = engine.Engine()

    def handle(rec: dict) -> dict:
        r = e.handle(rec["message"], rec.get("history") or [])
        r["model"] = e.client.model
        return r

    return handle


def run(engine_name: str, limit: int = 0, fresh: bool = False) -> None:
    recs = load_records("original")[: limit or None]
    path = out_path(engine_name)
    RESULTS.mkdir(exist_ok=True)
    done = {} if fresh else load_outputs(engine_name)
    unmetered = [k for k, v in done.items() if "steps" not in v]
    if unmetered:  # rows from a plain `python baseline.py` run: no per-step data, so redo them
        print(f"[{engine_name}] re-running {len(unmetered)} unmetered rows: {unmetered}", flush=True)
        done = {k: v for k, v in done.items() if "steps" in v}
        path.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in done.values()), encoding="utf-8")
    todo = [r for r in recs if r["id"] not in done]
    print(f"[{engine_name}] {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    handle = _baseline_runner() if engine_name == "baseline" else _new_runner()
    mode = "w" if fresh else "a"
    with path.open(mode, encoding="utf-8", newline="\n") as fh:
        for i, rec in enumerate(todo, 1):
            out = {"id": rec["id"], **handle(rec)}
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{engine_name} {i}/{len(todo)}] {rec['id']} calls={out['provider_calls']} "
                  f"tokens={out['tokens']} {out['latency_s']}s (+{out['quota_wait_s']}s quota wait)", flush=True)


# ---------------------------------------------------------------------------- scoring

def _rate(num: int, den: int) -> float | None:
    return round(num / den, 3) if den else None


def p95(xs: list[float]) -> float:
    s = sorted(xs)
    return s[max(0, -(-95 * len(s) // 100) - 1)]  # nearest-rank


def lead_scores(outs: dict, recs: list[dict]) -> dict:
    res = {}
    for f in FIELDS:
        tp = fp = fn = wrong = 0
        for r in recs:
            if r["id"] not in outs:
                continue
            gold = r["expected_lead_fields"].get(f)
            pred = (outs[r["id"]].get("lead_fields") or {}).get(f)
            if f == "phone" and pred:
                import leads
                pred = leads.normalise_phone(str(pred)) or str(pred)
            if pred and gold and str(pred).strip().lower() == str(gold).strip().lower():
                tp += 1
            else:
                if pred:
                    fp += 1
                if gold:
                    fn += 1
                if pred and gold:
                    wrong += 1
        res[f] = {"precision": _rate(tp, tp + fp) if tp + fp else 1.0, "recall": _rate(tp, tp + fn),
                  "tp": tp, "fp": fp, "fn": fn, "wrong_value": wrong}
    return res


def is_template(o: dict) -> bool:
    return o.get("route") == "template"


def score(engine_name: str, labels: str, judge) -> dict:
    recs = load_records(labels)
    outs = load_outputs(engine_name)
    recs = [r for r in recs if r["id"] in outs]
    if not recs:
        return {}
    per_item = []
    for r in recs:
        o = outs[r["id"]]
        reply = (o.get("reply") or "").strip()
        item = {"id": r["id"], "lang_mode": r["lang_mode"], "kb_answerable": r["kb_answerable"], "empty": not reply}
        if reply and not is_template(o) and r["kb_answerable"] is not None:
            v = judge.judge(o.get("context") or "", r["message"], o.get("reply_core") or reply)
        else:
            v = {"refused": False, "grounded": None, "unsupported": [], "answers_question": bool(reply)}
        item.update(v)
        exp = r["expected_reply_script"]
        item["script_ok"] = bool(reply) and (exp == "either" or language.script_of(reply) == exp)
        if r["lang_mode"] in ("en", "ne_latin"):
            item["language_ok"] = bool(reply) and language.classify(reply) == r["lang_mode"]
        item["figures_ok"] = not checks.ungrounded_figures(reply, o.get("context") or "", r["message"],
                                                           json.dumps(__import__("leads").PROFILE)) if reply else None
        exp_docs = set(r.get("kb_doc_ids") or [])
        if exp_docs and o.get("retrieved") is not None:
            got = {x.split("#")[0] for x in o["retrieved"]}
            item["doc_recall"] = len(exp_docs & got) / len(exp_docs)
        per_item.append(item)

    ans = [i for i in per_item if i["kb_answerable"] is True]
    unans = [i for i in per_item if i["kb_answerable"] is False]
    noq = [i for i in per_item if i["kb_answerable"] is None]
    answered = [i for i in per_item if not i["refused"] and not i["empty"] and i["grounded"] is not None]
    outs_l = [outs[i["id"]] for i in per_item]
    lat = [o["latency_s"] for o in outs_l]
    steps: dict[str, dict] = {}
    for o in outs_l:
        for name, s in (o.get("steps") or {}).items():
            agg = steps.setdefault(name, {"calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
                                          "reasoning_tokens": 0, "cost_usd": 0.0, "ms_total": 0.0})
            agg["calls"] += s.get("calls", 0)
            agg["ms_total"] += s.get("ms", 0)
            for f in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens"):
                agg[f] += s.get(f, 0)
            agg["cost_usd"] += s.get("cost_usd") or 0
    n = len(per_item)
    for s in steps.values():
        s["calls_per_message"] = round(s["calls"] / n, 3)
        s["mean_ms_per_message"] = round(s.pop("ms_total") / n, 2)
        s["cost_usd"] = round(s["cost_usd"], 6)

    by_mode = {}
    for m in ("en", "ne_deva", "ne_latin", "mixed"):
        its = [i for i in per_item if i["lang_mode"] == m]
        a = [i for i in its if i["kb_answerable"] is True]
        u = [i for i in its if i["kb_answerable"] is False]
        dr = [i["doc_recall"] for i in its if "doc_recall" in i]
        lang = [i["language_ok"] for i in its if "language_ok" in i]
        by_mode[m] = {
            "n": len(its),
            "script_match": _rate(sum(i["script_ok"] for i in its), len(its)),
            "language_match": _rate(sum(lang), len(lang)),
            "answered_grounded": _rate(sum(i["answers_question"] and i["grounded"] is True for i in a), len(a)),
            "correct_refusal": _rate(sum(i["refused"] for i in u), len(u)),
            "retrieval_doc_recall": round(sum(dr) / len(dr), 3) if dr else None,
        }

    report = {
        "engine": engine_name, "labels": labels, "n": n, "model": outs_l[0].get("model"),
        "lead_fields": lead_scores(outs, recs),
        "answerable_answered_and_grounded": _rate(sum(i["answers_question"] and i["grounded"] is True for i in ans), len(ans)),
        "groundedness_of_answers": _rate(sum(i["grounded"] is True for i in answered), len(answered)),
        "figure_check_pass": _rate(sum(i["figures_ok"] is True for i in answered), len(answered)),
        "correct_refusal_rate": _rate(sum(i["refused"] for i in unans), len(unans)),
        "false_refusal_rate": _rate(sum(i["refused"] for i in ans), len(ans)),
        "empty_replies": sum(i["empty"] for i in per_item),
        "no_question_handled": _rate(sum(not i["empty"] and not i["refused"] for i in noq), len(noq)),
        "script_match": _rate(sum(i["script_ok"] for i in per_item), n),
        "language_match_en_and_romanized": _rate(sum(i.get("language_ok", False) for i in per_item),
                                                  sum("language_ok" in i for i in per_item)),
        "retrieval_doc_recall": round(statistics.mean([i["doc_recall"] for i in per_item if "doc_recall" in i]), 3),
        "latency_mean_s": round(statistics.mean(lat), 3), "latency_p95_s": round(p95(lat), 3),
        "quota_wait_total_s": round(sum(o.get("quota_wait_s", 0) for o in outs_l), 1),
        "provider_calls_total": sum(o["provider_calls"] for o in outs_l),
        "provider_calls_per_message": round(sum(o["provider_calls"] for o in outs_l) / n, 3),
        "tokens_total": sum(o["tokens"] for o in outs_l),
        "tokens_per_message": round(sum(o["tokens"] for o in outs_l) / n, 1),
        "cost_total_usd": round(sum(o.get("cost_usd") or 0 for o in outs_l), 6),
        "cost_per_message_usd": round(sum(o.get("cost_usd") or 0 for o in outs_l) / n, 7),
        "per_step": steps,
        "by_lang_mode": by_mode,
        "failures": {
            "ungrounded": [(i["id"], i["unsupported"]) for i in answered if i["grounded"] is False],
            "missed_refusals": [i["id"] for i in unans if not i["refused"]],
            "false_refusals": [i["id"] for i in ans if i["refused"]],
            "not_answering": [i["id"] for i in ans if not i["refused"] and not i["answers_question"]],
            "script_mismatch": [i["id"] for i in per_item if not i["script_ok"]],
            "language_mismatch": [i["id"] for i in per_item if i.get("language_ok") is False],
        },
        "items": per_item,
    }
    return report


# ---------------------------------------------------------------------------- report

ROWS = [
    ("provider calls / message", "provider_calls_per_message", "{:.2f}"),
    ("tokens / message", "tokens_per_message", "{:,.0f}"),
    ("cost / message (USD)", "cost_per_message_usd", "${:.6f}"),
    ("cost total, 60 msgs (USD)", "cost_total_usd", "${:.4f}"),
    ("latency mean (s)", "latency_mean_s", "{:.2f}"),
    ("latency p95 (s)", "latency_p95_s", "{:.2f}"),
    ("answerable: answered AND grounded", "answerable_answered_and_grounded", "{:.3f}"),
    ("groundedness of answers given (judge)", "groundedness_of_answers", "{:.3f}"),
    ("figure check pass (code)", "figure_check_pass", "{:.3f}"),
    ("correct refusals (KB can't answer)", "correct_refusal_rate", "{:.3f}"),
    ("false refusals (KB can answer)", "false_refusal_rate", "{:.3f}"),
    ("empty replies", "empty_replies", "{}"),
    ("script match", "script_match", "{:.3f}"),
    ("language match (en + romanized)", "language_match_en_and_romanized", "{:.3f}"),
    ("retrieval doc recall", "retrieval_doc_recall", "{:.3f}"),
]


def _fmt(v, f):
    return "n/a" if v is None else f.format(v)


def write_comparison(reports: dict[str, dict], judge_cost: dict) -> str:
    engines = [e for e in ("baseline", "new") if e in reports.get("corrected", {})]
    cor = reports["corrected"]
    lines = ["# Baseline vs new engine", "",
             f"Same harness, same model ({', '.join(f'{e}: {cor[e]['model']}' for e in engines)}), "
             f"{', '.join(f'{e}: n={cor[e]['n']}' for e in engines)}. Corrected labels unless stated; "
             "see labels/corrections.json.", "",
             "| metric | " + " | ".join(engines) + " |", "|---|" + "---|" * len(engines)]
    for label, key, f in ROWS:
        lines.append(f"| {label} | " + " | ".join(_fmt(cor[e].get(key), f) for e in engines) + " |")
    for lab in ("corrected", "original"):
        for f in FIELDS:
            cells = []
            for e in engines:
                s = reports[lab][e]["lead_fields"][f]
                cells.append(f"P {s['precision']} / R {s['recall']} ({s['wrong_value']} wrong)")
            lines.append(f"| lead {f} ({lab} labels) | " + " | ".join(cells) + " |")
    lines.append("| correct refusals (original labels) | " + " | ".join(
        _fmt(reports["original"][e]["correct_refusal_rate"], "{:.3f}") for e in engines) + " |")
    lines += ["", "## Per step (corrected-label run; tokens are totals over the run)", ""]
    for e in engines:
        lines += [f"**{e}**", "", "| step | calls/msg | prompt tok | cached | completion tok | reasoning tok | cost USD | mean ms/msg |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, s in cor[e]["per_step"].items():
            lines.append(f"| {name} | {s['calls_per_message']} | {s['prompt_tokens']:,} | {s['cached_tokens']:,} | "
                         f"{s['completion_tokens']:,} | {s['reasoning_tokens']:,} | {s['cost_usd']:.6f} | {s['mean_ms_per_message']} |")
        lines.append("")
    lines += ["## By language mode (corrected labels)", "",
              "| engine | mode | n | script | language | answered+grounded | correct refusal | doc recall |",
              "|---|---|---|---|---|---|---|---|"]
    for e in engines:
        for m, s in cor[e]["by_lang_mode"].items():
            lines.append(f"| {e} | {m} | {s['n']} | {_fmt(s['script_match'], '{:.2f}')} | {_fmt(s['language_match'], '{:.2f}')} | "
                         f"{_fmt(s['answered_grounded'], '{:.2f}')} | {_fmt(s['correct_refusal'], '{:.2f}')} | "
                         f"{_fmt(s['retrieval_doc_recall'], '{:.2f}')} |")
    lines += ["", "## Failures (corrected labels)", ""]
    for e in engines:
        lines.append(f"**{e}**: " + "; ".join(f"{k}: {v}" for k, v in cor[e]["failures"].items() if v))
        lines.append("")
    lines.append(f"Judge ({judge_cost.get('model')}) calls billed in this scoring run: {judge_cost.get('calls')} "
                 f"({judge_cost.get('tokens')} tokens); cached verdicts are free. Outside the per-message budget.")
    return "\n".join(lines) + "\n"


def score_all() -> None:
    import judge as jmod

    j = jmod.Judge()
    reports: dict[str, dict] = {"corrected": {}, "original": {}}
    for lab in ("corrected", "original"):
        for e in ("baseline", "new"):
            rep = score(e, lab, j)
            if rep:
                reports[lab][e] = rep
    for e, rep in reports["corrected"].items():
        (RESULTS / f"{e}_report.json").write_text(json.dumps(
            {"corrected_labels": rep, "original_labels": {k: v for k, v in reports["original"][e].items() if k != "items"}},
            ensure_ascii=False, indent=1), encoding="utf-8")
    md = write_comparison(reports, {"model": j.model, **j.cost()})
    (RESULTS / "comparison.md").write_text(md, encoding="utf-8")
    print(md)


# ---------------------------------------------------------------------------- offline tools

def retrieval_ablation() -> dict:
    import baseline
    import retrieval as R

    recs = [r for r in load_records() if r["kb_doc_ids"]]
    kb = baseline.load_kb()
    variants = {
        "baseline (keyword overlap, 800-char windows)":
            lambda q, k: [c.split("\n", 1)[0].strip("[]").split("#")[0] for c in baseline.retrieve(q, kb, k)],
    }
    for name, kw in (("bm25", dict(use_ngrams=False, use_lexicon=False)), ("bm25 + char n-grams", dict(use_lexicon=False)),
                     ("bm25 + n-grams + bilingual lexicon (used)", {})):
        r = R.Retriever(**kw)
        variants[name] = (lambda rr: lambda q, k: [c.doc for c in rr.search(q, k)])(r)
    out: dict = {}
    for name, fn in variants.items():
        for k in (3, 4, 5):
            by: dict[str, list[float]] = {}
            for rec in recs:
                got, exp = set(fn(rec["message"], k)), set(rec["kb_doc_ids"])
                for m in ("all", rec["lang_mode"]):
                    by.setdefault(m, []).append(len(got & exp) / len(exp))
            out.setdefault(name, {})[f"recall@{k}"] = {m: round(sum(v) / len(v), 3) for m, v in by.items()}
    (RESULTS / "retrieval_ablation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{'variant':45s} " + " ".join(f"{m:>9s}" for m in ("all", "en", "ne_deva", "ne_latin", "mixed")))
    for name, ks in out.items():
        s = ks["recall@4"]
        print(f"{name:45s} " + " ".join(f"{s.get(m, 0):9.3f}" for m in ("all", "en", "ne_deva", "ne_latin", "mixed")))
    return out


def audit_labels() -> None:
    """Every figure in every reference answer must be in its gold docs (or the full KB)."""
    import leads

    kb_all = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "kb").glob("*.md"))
    for r in load_records("original"):
        problems = []
        ref = r.get("reference_answer")
        if ref:
            gold = "\n".join((ROOT / "kb" / d).read_text(encoding="utf-8") for d in r["kb_doc_ids"])
            # Strict: a reference should quote its figures, not derive them.
            bad = checks.ungrounded_figures(ref, gold or kb_all, r["message"], derive=False)
            if bad:
                problems.append(f"figures not stated in gold docs: {bad}")
            if not r["kb_doc_ids"]:
                problems.append("answerable with a reference but no kb_doc_ids")
        p = r["expected_lead_fields"].get("phone")
        if p and leads.normalise_phone(p) != p:
            problems.append(f"labelled phone {p} fails the business_profile phone rule")
        if problems:
            print(r["id"], "; ".join(problems))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "run", "score", "retrieval", "audit-labels"])
    ap.add_argument("--engine", choices=["new", "baseline"], default="new")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="discard saved outputs and rerun")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.engine, args.limit, args.fresh)
    elif args.cmd == "score":
        score_all()
    elif args.cmd == "retrieval":
        retrieval_ablation()
    elif args.cmd == "audit-labels":
        audit_labels()
    else:
        run("new", args.limit, args.fresh)
        run("baseline", args.limit, args.fresh)
        retrieval_ablation()
        score_all()


if __name__ == "__main__":
    sys.exit(main())
