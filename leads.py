"""Lead-field extraction: name, phone, preferred_branch. No model calls.

Every rule here comes from business_profile.json or from the shape of the field:
  phone  - 97/98 + 8 digits (mobile) or 01 + 7 digits (Kathmandu landline); Devanagari
           digits, separators, emoji and digits spelled out in words; never the business's
           own numbers; never a number introduced as an order / member / invoice id.
  branch - one of the three allowed values, in Latin, Devanagari or a near-miss spelling;
           two branches named at once is a comparison, not a preference -> None.
  name   - only from an explicit self-introduction ("my name is", "I'm", "mero naam",
           "मेरो नाम"). Precision over recall: a wrong name is worse than a missing one.

Fields come from customer turns only. Bot turns quote the business's own numbers (c040).
"""
from __future__ import annotations

import json
import re
from difflib import get_close_matches
from pathlib import Path

ROOT = Path(__file__).parent
PROFILE = json.loads((ROOT / "business_profile.json").read_text(encoding="utf-8"))

_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
BUSINESS_NUMBERS = {re.sub(r"\D", "", n) for n in PROFILE["business_contact_numbers"]}
BRANCHES: list[str] = next(f["allowed_values"] for f in PROFILE["lead_fields"] if f["key"] == "preferred_branch")

# ---------------------------------------------------------------------------- phone

_DIGIT_WORDS = {
    "zero": "0", "sunya": "0", "shunya": "0", "suna": "0", "शून्य": "0", "सुन्ना": "0",
    "one": "1", "ek": "1", "एक": "1",
    "two": "2", "dui": "2", "do": "2", "दुई": "2",
    "three": "3", "tin": "3", "teen": "3", "तीन": "3", "तिन": "3",
    "four": "4", "char": "4", "chaar": "4", "चार": "4",
    "five": "5", "panch": "5", "paanch": "5", "pach": "5", "पाँच": "5", "पांच": "5", "पाच": "5",
    "six": "6", "chha": "6", "cha": "6", "chhe": "6", "छ": "6",
    "seven": "7", "sat": "7", "saat": "7", "सात": "7",
    "eight": "8", "aath": "8", "ath": "8", "आठ": "8",
    "nine": "9", "nau": "9", "nao": "9", "नौ": "9",
}
# "cha", "ek", "do" are ordinary words too, so only a run of >= 7 digit words is a number.
_MIN_WORD_RUN = 7

# A digit, then 8-12 more digits, each separated by at most 4 non-letter characters
# (spaces, dashes, dots, brackets, emoji).
_PHONE_RUN = re.compile(r"\+?\d(?:[^\w\n]{0,4}\d){8,12}")
_ID_BEFORE = re.compile(
    r"(?:order|invoice|receipt|ref(?:erence)?|txn|transaction|member(?:ship)?)\s*(?:id|no\.?|number|#)?\s*[:#\-]?\s*$",
    re.IGNORECASE,
)


def normalise_phone(raw: str) -> str | None:
    """Digits only. Valid: 97/98 + 8 digits, or 01 + 7 digits. Strips a +977 prefix."""
    d = re.sub(r"\D", "", (raw or "").translate(_DEVA_DIGITS))
    if d.startswith("977") and len(d) in (12, 13):
        d = d[3:]
    if len(d) == 10 and d[:2] in ("97", "98"):
        return d
    if len(d) == 9 and d.startswith("01"):
        return d
    return None


def _words_to_digits(text: str) -> str:
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        out.append("".join(_DIGIT_WORDS[t] for t in run) if len(run) >= _MIN_WORD_RUN else " ".join(run))
        run.clear()

    for tok in text.split():
        key = tok.lower().strip(".,!?।")
        if key in _DIGIT_WORDS:
            run.append(key)
        else:
            if run:
                flush()
            out.append(tok)
    if run:
        flush()
    return " ".join(out)


def extract_phone(text: str) -> str | None:
    t = _words_to_digits(text.translate(_DEVA_DIGITS))
    for m in _PHONE_RUN.finditer(t):
        # "Order id 7781920334" is not a phone number, whatever its digits look like.
        if _ID_BEFORE.search(t[max(0, m.start() - 24): m.start()]):
            continue
        p = normalise_phone(m.group())
        if p and p not in BUSINESS_NUMBERS:
            return p
    return None


# ---------------------------------------------------------------------------- branch

_BRANCH_ALIASES = {
    "Thamel": ["thamel", "thamal", "थमेल"],
    "Baluwatar": ["baluwatar", "baluwater", "baluatar", "balwatar", "बालुवाटार", "बालुवाटर", "बालुवटार"],
    "Jhamsikhel": ["jhamsikhel", "jhamshikhel", "jhamsikel", "jhamsekhel", "झम्सिखेल", "झमसिखेल"],
}


def extract_branch(text: str) -> str | None:
    low = text.lower()
    found = {b for b, aliases in _BRANCH_ALIASES.items() if any(a in low for a in aliases)}
    if not found:  # near-miss Latin spellings ("baluwator", "jamsikhel")
        for tok in re.findall(r"[a-z]{6,}", low):
            hit = get_close_matches(tok, [b.lower() for b in BRANCHES], n=1, cutoff=0.82)
            if hit:
                found.add(hit[0].capitalize())
    return found.pop() if len(found) == 1 else None


# ---------------------------------------------------------------------------- name

_NAME_PATTERNS = [
    re.compile(r"\b[Mm]y name is ([A-Za-z][a-z]+(?: [A-Z][a-z]+)?)"),
    re.compile(r"\b(?:I'm|I am|[Tt]his is) ([A-Z][a-z]+(?: [A-Z][a-z]+)?)\b"),
    re.compile(r"\b[Mm]ero (?:naam|nam|name) ([A-Za-z]+(?: [A-Za-z]+)?)"),
    re.compile(r"मेरो नाम ([ऀ-ॣ॰-ॿ]+(?: [ऀ-ॣ॰-ॿ]+)?)"),
]
_STOP = {
    "looking", "moving", "interested", "here", "not", "sir", "madam", "new", "planning", "trying",
    "going", "a", "the", "from", "member", "student", "pregnant", "sorry", "ok", "okay", "and",
    "ho", "hu", "cha", "chha", "number", "हो", "हुँ", "छ", *(b.lower() for b in BRANCHES),
}


def extract_name(text: str) -> str | None:
    for pat in _NAME_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        kept = []
        for w in m.group(1).split():  # stop at the first word that can't be part of a name
            w = w.strip("।,.")
            if w.lower() in _STOP:
                break
            kept.append(w)
        if kept:
            name = " ".join(kept)
            return name if re.search(r"[ऀ-ॿ]", name) else name.title()
    return None


# ---------------------------------------------------------------------------- lead

def extract_lead(message: str, history: list[dict] | None = None) -> dict:
    """Current message first, then earlier customer turns (newest first) for missing fields."""
    texts = [message] + [t["text"] for t in reversed(history or []) if t.get("role") == "customer"]
    lead: dict = {"name": None, "phone": None, "preferred_branch": None}
    for t in texts:
        lead["name"] = lead["name"] or extract_name(t)
        lead["phone"] = lead["phone"] or extract_phone(t)
        lead["preferred_branch"] = lead["preferred_branch"] or extract_branch(t)
    return lead
