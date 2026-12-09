"""Offline tests: no API key, no network.  python tests/test_offline.py  (or pytest)

The cases below are written by hand and are NOT taken from conversations.jsonl, so they
check that the rules generalise beyond the 60 labelled messages they were developed on.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import checks  # noqa: E402
import language  # noqa: E402
import leads  # noqa: E402
from retrieval import Retriever  # noqa: E402

# ---------------------------------------------------------------------------- phone

PHONES = [
    ("call me at 9803456712", "9803456712"),
    ("mero number ९७४१२३४५६७ ho", "9741234567"),
    ("+977 980-345-6712 ma phone garnus", "9803456712"),
    ("my no is 98 03 45 67 12 📞", "9803456712"),
    ("landline 01-5523456 please", "015523456"),
    ("nau aath shunya tin char panch chha sat ek dui", "9803456712"),
    ("Invoice 9801234567 was charged twice", None),            # id, not a phone
    ("receipt no: 9812345670", None),
    ("whatsapp 9801122334 ma message garchu", None),            # the business's own number
    ("1234567890 is my number", None),                          # fails the prefix rule
    ("ek din ma do patak aauchu", None),                        # digit words, but not a number
    ("Price 15000 for 3 months?", None),
]

NAMES = [
    ("Hi, my name is Asmita Shrestha, I want a trial", "Asmita Shrestha"),
    ("I'm Ramesh. Do you have yoga?", "Ramesh"),
    ("mero naam Sujan Tamang ho, trial book garna", "Sujan Tamang"),
    ("मेरो नाम कमला राई हो।", "कमला राई"),
    ("I'm looking for a gym near Thamel", None),
    ("I am interested in the Plus plan", None),
    ("this is about my refund", None),
]

BRANCHES = [
    ("baluwator branch ma join garna", "Baluwatar"),
    ("झम्सिखेल शाखा", "Jhamsikhel"),
    ("Is Thamel or Baluwatar closer to Lazimpat?", None),        # comparison, not a preference
    ("Do you have parking?", None),
]


def test_phone():
    for text, want in PHONES:
        assert leads.extract_phone(text) == want, (text, leads.extract_phone(text), want)


def test_name():
    for text, want in NAMES:
        assert leads.extract_name(text) == want, (text, leads.extract_name(text), want)


def test_branch():
    for text, want in BRANCHES:
        assert leads.extract_branch(text) == want, (text, leads.extract_branch(text), want)


def test_bot_turns_ignored():
    hist = [{"role": "bot", "text": "WhatsApp us on 9801122334 or call 01-4512300"}]
    assert leads.extract_lead("ok thanks", hist)["phone"] is None


# ---------------------------------------------------------------------------- language

LANG = [
    ("What time does the Thamel branch close on Saturday?", "en"),
    ("Do you have a sauna?", "en"),
    ("saniabar ma kati baje samma khulcha?", "ne_latin"),
    ("locker bhada kati parcha mahina ko?", "ne_latin"),
    ("yoga class ma join garna milcha?", "ne_latin"),
    ("शनिबार कति बजेसम्म खुल्छ?", "ne_deva"),
    ("Premium plan मा के के पर्छ?", "mixed"),
    ("ok", "en"),
]


def test_language():
    for text, want in LANG:
        assert language.classify(text) == want, (text, language.classify(text), want)


def test_question():
    assert language.has_question("locker kati parcha")
    assert language.has_question("तपाईंहरू कहाँ हुनुहुन्छ")
    assert not language.has_question("mero naam Sita ho, number 9841111111")


# ---------------------------------------------------------------------------- retrieval

# Held-out paraphrases: query -> a doc that must be in the top 4.
RETRIEVAL = [
    ("locker bhada kati ho?", "04-membership-pricing.md"),
    ("दोस्रो शाखामा सदस्यता सार्न मिल्छ?", "18-membership-transfer.md"),
    ("can I bring my 15 year old son?", "21-age-health-policy.md"),
    ("zumba kun din huncha jhamsikhel ma?", "10-class-schedule.md"),
    ("khalti bata payment garna milcha?", "13-payment-methods.md"),
    ("membership pause garna milcha 2 hapta ko lagi?", "15-freeze-policy.md"),
    ("ladies only time kahile ho?", "22-women-only-hours.md"),
    ("bike parking cha baluwatar ma?", "20-parking.md"),
    ("PT session ko rate?", "11-personal-training.md"),
    ("रद्द गरेमा पैसा फिर्ता हुन्छ?", "17-rad-ra-firta-ne.md"),
]


def test_retrieval_heldout():
    """Measured, not tuned: the lexicon was NOT extended to fix misses here (see NOTES.md)."""
    r = Retriever()
    misses = [(q, d) for q, d in RETRIEVAL if d not in [c.doc for c in r.search(q, 4)]]
    print(f"      held-out recall@4: {len(RETRIEVAL) - len(misses)}/{len(RETRIEVAL)}; misses: {misses}")
    assert len(misses) <= 3, misses


# ---------------------------------------------------------------------------- checks

CTX = "| Premium | 8,500 |\nPremium at Jhamsikhel costs an extra NPR 500 per month.\nLast entry is 45 minutes before closing. Monday to Friday: 05:00 - 21:30"


def test_figures():
    assert checks.ungrounded_figures("Premium is NPR 8,500.", CTX) == []
    assert checks.ungrounded_figures("NPR 8,500 plus NPR 500, so NPR 9,000.", CTX) == []     # shown working
    assert checks.ungrounded_figures("At Jhamsikhel that is NPR 9,000.", CTX) == ["9,000"]   # no working shown
    assert checks.ungrounded_figures("Last entry 20:45.", CTX) == []                         # 21:30 - 45
    assert checks.ungrounded_figures("Premium is NPR 7,900.", CTX) == ["7,900"]
    assert checks.ungrounded_figures("प्रिमियम रु. ८,५०० हो।", CTX) == []                       # Devanagari digits
    assert checks.ungrounded_figures("It is NPR 9,000.", CTX, derive=False) == ["9,000"]


def test_evidence():
    assert checks.missing_evidence(["Premium at Jhamsikhel costs an extra NPR 500 per month"], CTX) == []
    assert checks.missing_evidence(["| Premium | ... | 8,500 |"], CTX) == []
    assert checks.missing_evidence(["There is no steam room"], CTX) == ["There is no steam room"]


def test_script():
    assert checks.wrong_script("Thamel ma sauna chhaina.", "latin") is False
    assert checks.wrong_script("थमेलमा सौना छैन।", "latin") is True
    assert checks.wrong_script("Thamel has no sauna.", "devanagari") is True


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"ok    {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL  {name}: {e}")
    sys.exit(1 if failed else 0)
