"""Urdu text for MMS-TTS (facebook/mms-tts-urd-script_arabic): clean subtitle text into exactly the characters the
model's tokenizer knows, and write every number out as the words the speaker actually said.

Numbers are the hard part. The clips come from number-speech datasets, so almost every subtitle has digits, and one
numeral can be spoken several ways ("1990" = "انیس سو نوے" or "ایک ہزار نو سو نوے"; "2.5" = "ڈھائی" or
"دو اعشاریہ پانچ"; "1500" = "ڈیڑھ ہزار" or "ایک ہزار پانچ سو"). For each numeral every plausible reading is
generated and the one that best matches what Whisper heard in that clip (`heard` in the manifest) is used. If no
reading matches, the clip is dropped rather than trained on a guess, because a wrong reading teaches the model to say
words the audio does not contain.
"""
from __future__ import annotations

import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data-collector"))
from numbers_ur import _WORDS_1_TO_99  # noqa: E402  (shared word list: 1..99)

WORDS = {i: w for i, w in enumerate(_WORDS_1_TO_99, start=1)}
WORDS[0] = "صفر"
SCALES = [(1_000_000_000, "ارب"), (10_000_000, "کروڑ"), (100_000, "لاکھ"), (1_000, "ہزار"), (100, "سو")]
HALF = {1: "ڈیڑھ", 2: "ڈھائی"}  # 1.5, 2.5; from 3 on: "ساڑھے N"

# Characters of the MMS urd-script_arabic tokenizer (vocab.json), digits excluded on purpose (always verbalized).
VOCAB = set("دخآؤ'چطنوےألگاثقیص ڑرئتف_بظ—شغعٰمھضژزکٹذجۂپہحڈںس")

HONORIFICS = {
    "ﷺ": " صلی اللہ علیہ وآلہ وسلم ", "ؐ": " صلی اللہ علیہ وآلہ وسلم ", "ﷻ": " جل جلالہ ",
    "ؓ": " رضی اللہ عنہ ", "ؒ": " رحمت اللہ علیہ ", "ؑ": " علیہ السلام ",
}
CHAR_MAP = {
    "ي": "ی", "ى": "ی", "ې": "ی", "ك": "ک", "ه": "ہ", "ة": "ت", "ۃ": "ت", "إ": "ا", "ٱ": "ا",
    "ۓ": "ئے", "ء": "", "‌": "", "‍": "", "ـ": "",
    "“": " ", "”": " ", "\"": " ", "«": " ", "»": " ", "–": "—", "-": " ",
}
_DIACRITICS = re.compile(r"[ً-ٟ]")  # harakat and hamza marks (U+0670 superscript alef is in the vocab)
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_NUMERAL = re.compile(r"\d+(?:[,،٬]\d{2,3})*(?:[.٫]\d+)?%?")
_LATIN = re.compile(r"[A-Za-z]")
_SPACES = re.compile(r"\s+")


# ------------------------------------------------------------------------------------------- integers -> words
def int_words(n: int) -> str:
    """Standard Urdu reading in the South-Asian system: 1250000 -> 'بارہ لاکھ پچاس ہزار'."""
    if n < 100:
        return WORDS[n]
    for value, name in SCALES:
        if n >= value:
            head, rest = divmod(n, value)
            out = f"{int_words(head)} {name}"
            return out if rest == 0 else f"{out} {int_words(rest)}"
    raise ValueError(n)


def int_readings(n: int, raw: str) -> list[str]:
    """Every common way to say the integer n (written as `raw`)."""
    out = [int_words(n)]
    if raw.startswith("0") and len(raw) > 1:  # codes, phone numbers: digit by digit
        out.append(" ".join(WORDS[int(d)] for d in raw))
    if 1100 <= n <= 1999 and n % 100:  # years: 1990 -> انیس سو نوے
        out.append(f"{WORDS[n // 100]} سو {WORDS[n % 100]}")
    if 1100 <= n <= 1999 and n % 100 == 0:
        out.append(f"{WORDS[n // 100]} سو")
    for value, name in SCALES:  # 1500 -> ڈیڑھ ہزار, 2500 -> ڈھائی ہزار, 3500 -> ساڑھے تین ہزار
        if n >= value and n % value == value // 2 and value >= 100:
            whole = n // value
            if whole in HALF:
                out.append(f"{HALF[whole]} {name}")
            elif whole < 100:
                out.append(f"ساڑھے {WORDS[whole]} {name}")
            break
    if len(raw) >= 7:  # long ids read digit by digit
        out.append(" ".join(WORDS[int(d)] for d in raw))
    return list(dict.fromkeys(out))


def numeral_readings(token: str) -> list[str]:
    """All readings of one numeral token such as '4,582', '2.5', '3.75', '40%'."""
    percent = token.endswith("%")
    t = token.rstrip("%").replace(",", "").replace("،", "").replace("٬", "").replace("٫", ".")
    if "." in t:
        whole_s, frac_s = t.split(".", 1)
        whole = int(whole_s or 0)
        frac_digits = " ".join(WORDS[int(d)] for d in frac_s)
        reads = [f"{int_words(whole)} اعشاریہ {frac_digits}"]
        if len(frac_s) == 2 and frac_s[0] != "0":
            reads.append(f"{int_words(whole)} اعشاریہ {int_words(int(frac_s))}")
        if frac_s in ("5", "50"):
            reads.append(HALF[whole] if whole in HALF else (f"ساڑھے {int_words(whole)}" if whole >= 3 else "آدھا"))
        if frac_s in ("25",) and whole >= 1:
            reads.append(f"سوا {int_words(whole)}")
        if frac_s in ("75",) and whole >= 0:
            reads.append(f"پونے {int_words(whole + 1)}")
    else:
        reads = int_readings(int(t), t)
    if percent:
        reads = [f"{r} فیصد" for r in reads]
    return list(dict.fromkeys(reads))


# ---------------------------------------------------------------------------------------------- normalization
def _fold(text: str) -> str:
    """Spelling-insensitive form for comparing with Whisper's transcript."""
    text = _DIACRITICS.sub("", unicodedata.normalize("NFC", text))
    for a, b in (("ي", "ی"), ("ى", "ی"), ("ك", "ک"), ("ه", "ہ"), ("آ", "ا"), ("أ", "ا"), ("ۂ", "ہ"), ("ئ", "ی")):
        text = text.replace(a, b)
    return " ".join(re.findall(r"\w+", text))


def _base_clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    for sym, words in HONORIFICS.items():
        text = text.replace(sym, words)
    text = "".join(CHAR_MAP.get(c, c) for c in text)
    text = text.replace("\u06c1\u0654", "\u06c2").replace("\u0647\u0654", "\u06c2")  # heh + hamza above -> ۂ (in the vocab)
    return _DIACRITICS.sub("", text).translate(_DIGITS)


def to_vocab(text: str) -> str:
    """Drop punctuation and anything else the tokenizer does not know; collapse spaces."""
    text = "".join(c if c in VOCAB else " " for c in text)
    return _SPACES.sub(" ", text).strip()


def verbalize(text: str, heard: str | None = None, min_match: float = 0.5) -> tuple[str | None, str]:
    """Subtitle text -> (clean text in the model's alphabet, "ok") or (None, reason to drop the clip).

    With `heard` (Whisper's transcript of the same audio), each numeral gets the reading that best matches it;
    without it (synthesis time), the standard reading is used."""
    text = _base_clean(text)
    if _LATIN.search(text):
        return None, "latin_letters"
    if re.search(r"\d[:/]\d", text):
        return None, "time_or_date"  # 10:30, 12/05: too many spoken forms to guess safely
    heard_f = f" {_fold(heard)} " if heard else ""
    out, pos = [], 0
    for m in _NUMERAL.finditer(text):
        out.append(text[pos:m.start()])
        reads = numeral_readings(m.group())
        best = reads[0]
        if heard_f.strip():
            digits = m.group().rstrip("%").replace(",", "")
            if f" {digits} " in heard_f or digits in heard_f:
                best = reads[0]  # Whisper wrote the digits too: no evidence either way, use the standard reading
            else:
                scored = [(_reading_score(r, heard_f), r) for r in reads]
                score, best = max(scored)
                if score < min_match:
                    return None, "number_reading_not_heard"
        out.append(f" {best} ")
        pos = m.end()
    out.append(text[pos:])
    clean = to_vocab("".join(out))
    if not clean:
        return None, "empty"
    return clean, "ok"


def _reading_score(reading: str, heard_f: str) -> float:
    """How well a candidate reading appears in the heard text: best fuzzy match against any window of the same
    number of words (handles Whisper's spelling variants such as چھ/چھے)."""
    r = _fold(reading).split()
    h = heard_f.split()
    if not r or not h:
        return 0.0
    n = len(r)
    best = 0.0
    for i in range(max(1, len(h) - n + 1)):
        window = " ".join(h[i:i + n])
        best = max(best, SequenceMatcher(None, " ".join(r), window).ratio())
    return best


def for_synthesis(text: str) -> str:
    """Text typed by a user -> model input (standard number readings, unknown characters dropped)."""
    clean, _ = verbalize(_LATIN.sub(" ", text))
    return clean or ""


if __name__ == "__main__":
    for t, h in [("قیمت 4,582 روپے", "قیمت چار ہزار پانچ سو بیاسی روپے"), ("سال 1990 میں", "سال انیس سو نوے میں"),
                 ("2.5 فیصد", "ڈھائی فیصد"), ("1500 روپے", "ڈیڑھ ہزار روپے"), ("40% اضافہ", "چالیس فیصد اضافہ"),
                 ("نبی ﷺ نے فرمایا۔", None), ("10 گھنٹے", "دس گھنٹے"), ("CPU 5", None)]:
        print(t, "->", verbalize(t, h))
