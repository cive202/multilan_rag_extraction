"""Cross-lingual hybrid retrieval over kb/. No model calls, no embeddings.

Why not embeddings: the KB is 25 short files (25.7k chars). Half the facts exist only in
English docs, and customers write Devanagari or romanized Nepali, so the hard part is
vocabulary bridging ("aaitabar" -> Sunday, "किस्ता" -> instalment), which a small domain
lexicon does deterministically. `python eval.py --retrieval` measures every variant
against the 40 labelled kb_doc_ids, per language mode.

Index (rebuilt in ~50 ms whenever kb/*.md changes; 0 API calls):
  - short docs whole; long docs split on "## " with the doc title kept, so a pricing
    table is never cut mid-row (the baseline's 800-char windows did that);
  - BM25 over folded tokens (chh->ch, aa->a) with light Nepali suffix stripping;
  - character 3-5-gram TF-IDF cosine, for spelling variants the lexicon lacks;
  - the query is expanded through a bilingual concept lexicon;
  - BM25 and n-gram rankings are fused with reciprocal-rank fusion.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from language import fold

KB_DIR = Path(__file__).parent / "kb"
_TOKEN = re.compile(r"[a-z0-9]+|[ऀ-ॿ]+")
_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Each row: terms that mean the same thing for retrieval. Folded spellings.
CONCEPTS: list[tuple[str, ...]] = [
    ("thamel", "थमेल"),
    ("baluwatar", "बालुवाटार"),
    ("jhamsikhel", "झम्सिखेल"),
    ("branch", "branches", "sakha", "sakha", "शाखा", "locations", "location", "kaha", "कहाँ", "ठेगाना", "pokhara"),
    ("open", "opening", "hours", "close", "closed", "khulcha", "khulne", "banda", "baje", "samma",
     "खुल्छ", "खुल्ने", "बन्द", "समय", "बजे"),
    ("sunday", "aitabar", "आइतबार"), ("monday", "somabar", "सोमबार"),
    ("tuesday", "mangalbar", "मङ्गलबार", "मंगलबार"), ("wednesday", "budhabar", "बुधबार"),
    ("thursday", "bihibar", "बिहीबार"), ("friday", "sukrabar", "शुक्रबार"),
    ("saturday", "sanibar", "शनिबार"), ("weekdays", "weekday", "हप्ता"),
    ("holiday", "holidays", "dashain", "tihar", "दशैं", "दशैँ", "चाड", "बिदा", "festival"),
    ("membership", "plan", "plans", "price", "prices", "pricing", "fee", "cost", "monthly", "month",
     "sadasyata", "sulka", "mulya", "masik", "kati", "parcha", "rupiya", "सदस्यता", "शुल्क", "मूल्य",
     "मासिक", "महिना", "पर्छ"),
    ("basic", "बेसिक"), ("plus", "प्लस"), ("premium", "प्रिमियम"),
    ("registration", "darta", "दर्ता"),
    ("discount", "discounts", "student", "couple", "chut", "bidyarthi", "छुट", "विद्यार्थी", "offer"),
    ("corporate", "company", "staff", "employees", "कर्पोरेट"),
    ("referral", "refer", "friend"),
    ("surcharge", "rooftop", "रुफटप"),
    ("trial", "free", "parikshan", "nisulka", "परीक्षण", "निःशुल्क", "बुक", "book"),
    ("class", "classes", "group", "schedule", "yoga", "hiit", "zumba", "spin", "boxing", "online",
     "योग", "बक्सिङ", "क्लास", "कक्षा"),
    ("personal", "trainer", "training", "pt", "session", "prasiksan", "व्यक्तिगत", "प्रशिक्षण", "प्रशिक्षक"),
    ("payment", "pay", "esewa", "khalti", "fonepay", "ime", "card", "visa", "mastercard", "cash",
     "bank", "emi", "instalment", "installment", "bhuktani", "kista", "tirna", "भुक्तानी", "किस्ता",
     "किस्तामा", "तिर्न", "कार्ड"),
    ("freeze", "hold", "pause", "travel", "sthagit", "स्थगित"),
    ("cancel", "cancellation", "refund", "rad", "phirta", "रद्द", "फिर्ता"),
    ("transfer", "hastantaran", "हस्तान्तरण"),
    ("amenities", "facilities", "sauna", "steam", "plunge", "locker", "shower", "towel", "pool",
     "swimming", "supplement", "protein", "wifi", "सौना", "प्रोटिन", "सप्लिमेन्ट", "लकर"),
    ("parking", "car", "bike", "scooter", "पार्किङ"),
    ("age", "years", "health", "injury", "physiotherapy", "rehab", "pregnant", "umer", "barsa",
     "garbhavati", "उमेर", "वर्ष", "वर्षको", "गर्भवती", "छोरा", "छोरी", "चिकित्सक"),
    ("women", "ladies", "female", "mahila", "महिला"),
    ("contact", "phone", "whatsapp", "viber", "email", "support", "samparka", "सम्पर्क", "manager"),
]
_NE_SUFFIXES = ("हरूलाई", "हरूमा", "हरूको", "लाई", "बाट", "सम्म", "हरू", "मा", "को", "का", "की", "ले")


def _stem(tok: str) -> str:
    if tok[0] >= "ऀ" and len(tok) >= 4:
        for s in _NE_SUFFIXES:
            if tok.endswith(s) and len(tok) - len(s) >= 2:
                return tok[: -len(s)]
    return tok


def tokenize(text: str) -> list[str]:
    return [_stem(fold(t)) for t in _TOKEN.findall(text.translate(_DEVA_DIGITS).lower())]


_EXPAND: dict[str, set[str]] = {}
for _row in CONCEPTS:
    _norm = {_stem(fold(t)) for t in _row}
    for _t in _norm:
        _EXPAND.setdefault(_t, set()).update(_norm)


def expand(tokens: list[str]) -> list[str]:
    out = list(tokens)
    for t in tokens:
        out.extend(sorted(_EXPAND.get(t, set()) - {t}))
    return out


def _ngrams(text: str) -> Counter:
    grams: Counter = Counter()
    for w in tokenize(text):
        p = f"^{w}$"
        for n in (3, 4, 5):
            grams.update(p[i: i + n] for i in range(len(p) - n + 1))
    return grams


@dataclass(frozen=True)
class Chunk:
    doc: str
    id: str
    text: str


def load_chunks(kb_dir: Path = KB_DIR, split_over: int = 1200) -> list[Chunk]:
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if len(text) <= split_over or "\n## " not in text:
            chunks.append(Chunk(path.name, f"{path.name}#0", text))
            continue
        head, *sections = text.split("\n## ")
        title = head.splitlines()[0]
        for i, sec in enumerate(sections):
            body = f"{head}\n\n## {sec}" if i == 0 else f"{title}\n\n## {sec}"
            chunks.append(Chunk(path.name, f"{path.name}#{i}", body.strip()))
    return chunks


class Retriever:
    def __init__(self, kb_dir: Path = KB_DIR, *, use_ngrams: bool = True, use_lexicon: bool = True,
                 k1: float = 1.5, b: float = 0.5, rrf_k: int = 60):
        self.use_ngrams, self.use_lexicon, self.k1, self.b, self.rrf_k = use_ngrams, use_lexicon, k1, b, rrf_k
        self.chunks = load_chunks(kb_dir)
        self.tf = [Counter(tokenize(c.text)) for c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(t for tf in self.tf for t in tf)
        n = len(self.chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        grams = [_ngrams(c.text) for c in self.chunks]
        gdf = Counter(g for gs in grams for g in gs)
        self.gidf = {g: math.log((n + 1) / (f + 1)) + 1 for g, f in gdf.items()}
        self.gvec = [self._unit({g: (1 + math.log(c)) * self.gidf[g] for g, c in gs.items()}) for gs in grams]

    @staticmethod
    def _unit(v: dict) -> dict:
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {k: x / norm for k, x in v.items()}

    def _bm25(self, q: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        base = tokenize(query)
        q = expand(base) if self.use_lexicon else base
        # Exact query terms count double: the lexicon widens recall, it should not dominate.
        bm = [2 * a + c for a, c in zip(self._bm25(base), self._bm25(q))] if self.use_lexicon else self._bm25(base)
        rankings = [bm]
        if self.use_ngrams:
            qv = self._unit({g: (1 + math.log(c)) * self.gidf[g] for g, c in _ngrams(" ".join(q)).items() if g in self.gidf})
            rankings.append([sum(w * dv.get(g, 0.0) for g, w in qv.items()) for dv in self.gvec])
        fused: Counter = Counter()
        for weight, scores in zip((1.5, 1.0), rankings):
            order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])
            for rank, i in enumerate(order, 1):
                fused[i] += weight / (self.rrf_k + rank)
        return [self.chunks[i] for i, _ in fused.most_common(k)]
