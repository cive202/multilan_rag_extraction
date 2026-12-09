"""Language / script detection and the "is there a question?" test. No model calls.

Script alone is not enough: "sauna thamel ma cha ki chhaina?" and "Is there a sauna?"
are both Latin script, but one must be answered in romanized Nepali and the other in
English. So we classify into four modes:

    en        English, Latin script          -> reply in English
    ne_latin  romanized Nepali               -> reply in romanized Nepali (Latin letters)
    ne_deva   Nepali in Devanagari           -> reply in Devanagari
    mixed     Devanagari and real Latin words -> either script is acceptable; we use the
                                                 majority script of the message
"""
from __future__ import annotations

import re

DEVA = re.compile(r"[ऀ-ॣ॰-ॿ]")   # Devanagari letters (digits excluded)
LATIN_WORD = re.compile(r"[A-Za-z]+")
_ID = re.compile(r"\b[A-Z]{1,5}-\d+\b")               # PF-20481 is not "English"


def fold(word: str) -> str:
    """Fold common romanized-Nepali spelling variation: chh->ch, aa->a, ee->i, oo->u."""
    w = word.lower()
    for a, b in (("chh", "ch"), ("aa", "a"), ("ee", "i"), ("oo", "u")):
        w = w.replace(a, b)
    return w


# Function words, auxiliaries and question words that do not occur in English.
# Folded spellings. Short ambiguous ones ("ma", "ko", "ho") only count in pairs.
_NE_STRONG = {
    "cha", "chan", "chaina", "chu", "chau", "huncha", "hudaina", "hunca", "parcha", "parcha",
    "milcha", "mildaina", "milne", "khulcha", "kati", "kaha", "kahile", "kasari", "kun", "ke",
    "garna", "garnu", "garne", "chahanchu", "chahancha", "chahiyo", "malai", "mero", "hamro",
    "tapai", "tapaiko", "naam", "pani", "bata", "samma", "sanga", "dinus", "bhannus",
    "bataunus", "lagcha", "lagdaina", "baje", "bihana", "beluka", "mahina", "sakha", "tirna",
    "chalauna", "liyeko", "sacho", "bhaneko", "namaste", "dhanyabad", "dhanyabad", "ramro",
    "kina", "ki", "ra", "ani", "haina", "hoina",
}
_NE_WEAK = {"ma", "ko", "ho", "le", "na", "yo", "ek"}
_EN_COMMON = {"the", "is", "are", "do", "you", "what", "how", "can", "i", "my", "a", "your", "have", "there"}


def classify(text: str) -> str:
    """Return en | ne_latin | ne_deva | mixed."""
    t = _ID.sub(" ", text)
    deva = len(DEVA.findall(t))
    words = [w for w in LATIN_WORD.findall(t) if not (w.isupper() and len(w) <= 4)]
    if deva and words:
        return "mixed"
    if deva:
        return "ne_deva"
    folded = [fold(w) for w in words]
    strong = sum(w in _NE_STRONG for w in folded)
    weak = sum(w.lower() in _NE_WEAK for w in words)
    english = sum(w.lower() in _EN_COMMON for w in words)
    if strong >= 2 or (strong >= 1 and weak >= 1) or weak >= 2:
        return "ne_latin" if strong + weak > english else "en"
    if strong == 1 and english == 0:
        return "ne_latin"
    return "en"


def detect(message: str, history: list[dict] | None = None) -> str:
    """Mode of the message; a bare "ok"/"thanks" inherits the last customer turn's mode."""
    if len(LATIN_WORD.findall(message)) <= 1 and not DEVA.search(message):
        for turn in reversed(history or []):
            if turn.get("role") == "customer":
                return classify(turn["text"])
    return classify(message)


def reply_script(mode: str, message: str) -> str:
    """Script the reply must use. For mixed messages, the majority script."""
    if mode == "ne_deva":
        return "devanagari"
    if mode == "mixed":
        deva = len(DEVA.findall(message))
        latin = sum(len(w) for w in LATIN_WORD.findall(message))
        return "devanagari" if deva >= latin else "latin"
    return "latin"


def script_of(text: str) -> str:
    """Script a reply is actually written in (majority of letters)."""
    deva = len(DEVA.findall(text))
    latin = sum(len(w) for w in LATIN_WORD.findall(text))
    return "devanagari" if deva > latin else "latin"


# ---------------------------------------------------------------------------- questions

_Q_WORDS = re.compile(
    r"\b(what|whats|how|when|where|which|who|why|do you|does|can i|can you|could|is there|are there|"
    r"is it|any|tell me|price|cost|kati|kaha|kahile|kasari|kun|ke|milcha|milchha|huncha|chha ki|cha ki|"
    r"khulcha|parcha|parchha)\b",
    re.IGNORECASE,
)
_Q_DEVA = re.compile(r"(कति|कहाँ|कहिले|कसरी|कुन|के |मिल्छ|हुन्छ|छ\?|छन्\?|खुल्छ|पर्छ)")


def has_question(text: str) -> bool:
    """True if the customer asked or requested something we must answer from the KB."""
    return "?" in text or bool(_Q_WORDS.search(text)) or bool(_Q_DEVA.search(text))
