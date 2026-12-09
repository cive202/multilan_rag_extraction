# NOTES

**Run:** put `GROQ_API_KEY` in `.env`, then `python eval.py all` (runs both engines, resumable;
judges; writes `results/comparison.md`). Offline: `python tests/test_offline.py`,
`python eval.py retrieval`, `python eval.py audit-labels`. Judge check: `python judge.py --validate`.
No new dependencies. One message: `python engine.py "sauna thamel ma cha ki chhaina?"`.

## Result: same harness, same model (`openai/gpt-oss-120b` on Groq), all 60 messages, corrected labels

| | baseline | **new** |
|---|---|---|
| provider calls / message | 4.58 | **0.93** (template replies need 0, a check failure retries once; max 2) |
| tokens / message · cost / message | 4,344 · $0.00170 | **1,459 · $0.00025** (6.8× cheaper) |
| latency mean / p95 | 9.24 s / 17.87 s | **1.34 s / 3.29 s** |
| answerable: answered **and** grounded | 0.50 | **0.975** |
| groundedness of answers given (judge) · figure check (code) | 0.56 · 0.81 | **0.975 · 1.00** |
| correct refusals · false refusals | 0.57 · 0.025 | **0.93 · 0.025** |
| script match · language match (en + romanized) | 0.72 · 0.51 | **1.00 · 0.94** |
| retrieval doc recall@4 (romanized / Devanagari) | 0.58 (0.60 / 0.25) | **0.95 (1.00 / 1.00)** |
| lead P/R: name · phone · branch | 1/1 · **0.875**/1 · 1/1 | 1/1 · 1/1 · 1/1, 0 wrong values |

Full tables, per step and per language mode: `results/comparison.md`. Latency excludes time spent waiting
for the free-tier quota (8k tokens/min), which measures the account, not the engine; both engines get the
same treatment and the waits are reported (`quota_wait_total_s`). One run per engine: treat ±3 pp as noise.

## What I did not use a model for, and the numbers that justified it

| step | baseline | new | evidence |
|---|---|---|---|
| lead extraction | 1 call, temp 0.7 | rules (`leads.py`), 0 calls, 0.14 ms | 60/60 labels except c009, where the label is wrong. The model captured `1234567890` from the injection message c060 (phone precision 0.875) and returned unnormalised phones like `98-41-22-33-44`, which the scorer normalises in its favour. 12 held-out phone cases pass (`tests/`). |
| language detection | 1 call | word lists + Unicode (`language.py`) | 60/60 lang_mode. The baseline's model said "nepali" for romanized Nepali and translated it into Devanagari: romanized script match **0/15**. |
| translation | 0.67 calls | none: the reply call is told the language | language match 0.51 → 0.94 |
| shortening | 0.92 calls | a length rule in the prompt | the baseline's most expensive step: 41% of its cost, 58k reasoning tokens |
| retrieval | keyword overlap | BM25 + char n-grams + bilingual lexicon, 0 calls, 3 ms | ablation below |
| "never invent prices" | prompt hope | code (`checks.py`) | every figure must be in the context; derived figures need their parts shown |
| refusals | model text | fixed templates in 3 languages | can't leak a figure; the harness recognises them without guessing |
| lead-only / thanks messages | 4-5 calls | template, 0 calls | 6/60 messages; routed by rules that send all 54 others to the model |

Retrieval ablation (`results/retrieval_ablation.json`, recall@4 on the 40 labelled items): baseline 0.58,
BM25 0.62, + n-grams 0.64, **+ lexicon 0.95** (Devanagari 0.25 → 1.00). The lexicon carries the result, and I
wrote it while reading these messages, so on 10 **held-out** queries I wrote afterwards it gets **8/10**.
I did not patch it to fix those two (`सार्न` = transfer, "15 year old son"): 0.8 is the honest number.
Embeddings were not worth a per-message call or a model download at 28 chunks. Index build: ~20 ms, 0 API
calls, rebuilt whenever `kb/*.md` changes.

**The model call** returns `{"status", "evidence", "reply"}`. Code checks that each evidence quote is really in the
retrieved text, that the figures are grounded, and that the script is right. On a failure it retries once with
the problems listed (2/60 messages), then falls back to a refusal (1/60).

## How the numbers are measured, and why to trust them

- **One meter for both engines.** `eval.py` runs `baseline.py` unchanged and patches the SDK's `create()`, so
  every call of both engines goes through `llm.metered_create`: step, prompt, cached, completion and reasoning
  tokens, cost, ms. Cost uses Groq list prices in `llm.PRICES`.
- **Leads:** exact match per field after normalisation. A wrong value counts as a false positive and a miss.
- **Groundedness:** a judge from another model family (`qwen3.8-27b`) sees the context the engine actually
  retrieved, and lists each claim as supported or not. The same judge scores both engines; verdicts are
  cached in `results/judge_cache.json`.
- **Judge validation, label-free (`results/judge_validation.json`): 67/70.** Cases whose answer is known by
  construction: 16/16 references with a corrupted price flagged, 11/11 "no" answers flipped to "Yes, we do"
  flagged, 3/3 refusals recognised, 37/40 correct references passed. Two of those three "misses" are real
  (c016's gold docs omit the NPR 1,000 fee; c059 hits the KB contradiction below); one is a judge error (c018).
  The first version scored 0/11 on flips: my flip kept the "no" sentence, so it tested nothing. I fixed the
  test and the prompt and re-ran. That run is the one reported.
- **Code cross-check:** the figure check (no model) agrees with the judge's direction: 1.00 vs 0.81.

## Flaws in the labelled data (`labels/corrections.json`; scores reported on both label sets)

- **c041:** Plus "NPR **4,500**". The KB says 5,200 (docs 04, 05; also the c001 label). Found by
  `python eval.py audit-labels`, which requires every figure in a reference to be *stated* in its gold docs.
  My reply-time figure check misses it, because 4,500 = 5,500 − 1,000. **The planted flaw, I believe.**
- **c009:** an order id labelled as the customer's phone; it fails the profile's own 97/98/01 rule.
- **c030:** "42 days left" marked answerable with no gold doc; the KB has no account data.
- **c059:** "closed all five days of Dashain"; the KB says first day only.
- **KB defects (reported, not fixed):** "close on the first day of Dashain (Ghatasthapana is a normal day)"
  contradicts itself; contact hours are Mon–Fri in `kb/25` but Sun–Fri in `business_profile.json`; c016's
  gold docs don't contain the fee its reference quotes.
- **A requirement I'd push back on:** "phone = 10 digits" contradicts the profile's own landline format
  (01 + 7 digits). I accept both.

## Where it breaks

- **Silent KB read as "no" (c033):** "no festival offers": the evidence quote was real (Dashain closing),
  but it doesn't support the claim. The check proves a quote exists, not that it entails the claim. The
  judge caught it.
- **Translated quotes (c056):** the model "quoted" a Devanagari table row half in English; the check
  correctly rejected it twice, giving a false refusal.
- **Romanized reply drifting to English (c041),** and a reply that repeats the nudge's phone request (c029).
- **Tuned on the eval set:** name patterns, routing words and the lexicon were built on these 60 messages.
  The held-out tests are small (12 phone, 7 name, 10 retrieval cases).
- **Single turn:** there is no lead store across turns and no rule for a customer correcting a field.

## With another week

1. A held-out set of ~200 real romanized messages; measure, then replace the hand lexicon with
   transliteration plus a small local multilingual embedder, if it beats 0.8 held-out.
2. An entailment check for "no" claims: the quoted line must contain a negation about the asked entity.
3. A human agreement rate for the judge (~100 hand-labelled replies), not only constructed cases.
4. Three runs per engine with confidence intervals; a stateful lead store with an overwrite guard.
5. Structure the KB (prices, hours as records): the figure check could then verify each answer field by field.
