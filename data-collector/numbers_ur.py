"""Urdu text helpers: find spoken numbers, and spot machine-made "manual" subtitles."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_WORDS_1_TO_99 = """
ایک دو تین چار پانچ چھ سات آٹھ نو دس
گیارہ بارہ تیرہ چودہ پندرہ سولہ سترہ اٹھارہ انیس بیس
اکیس بائیس تئیس چوبیس پچیس چھبیس ستائیس اٹھائیس انتیس تیس
اکتیس بتیس تینتیس چونتیس پینتیس چھتیس سینتیس اڑتیس انتالیس چالیس
اکتالیس بیالیس تینتالیس چوالیس پینتالیس چھیالیس سینتالیس اڑتالیس انچاس پچاس
اکاون باون ترپن چون پچپن چھپن ستاون اٹھاون انسٹھ ساٹھ
اکسٹھ باسٹھ تریسٹھ چونسٹھ پینسٹھ چھیاسٹھ سڑسٹھ اڑسٹھ انہتر ستر
اکہتر بہتر تہتر چوہتر پچھتر چھہتر ستتر اٹھہتر اناسی اسی
اکیاسی بیاسی تراسی چوراسی پچاسی چھیاسی ستاسی اٹھاسی نواسی نوے
اکانوے بانوے ترانوے چورانوے پچانوے چھیانوے ستانوے اٹھانوے ننانوے
""".split()
SMALL = {word: value for value, word in enumerate(_WORDS_1_TO_99, start=1)}
SMALL.update({"صفر": 0, "چھے": 6})
MULTIPLIERS = {"سو": 100, "ہزار": 1_000, "لاکھ": 100_000, "کروڑ": 10_000_000, "ارب": 1_000_000_000}

# These are everyday words as well as numbers: "a", "give", "new", "sleep",
# "that very", "better". They only count when next to a number or a unit.
AMBIGUOUS = {"ایک", "دو", "نو", "سو", "اسی", "بہتر", "چون"}
UNITS = {
    "ڈگری", "سینٹی", "گریڈ", "فیصد", "روپے", "روپیہ", "روپیے", "ڈالر", "پاؤنڈ", "تولہ", "تولے", "گرام", "کلو",
    "کلومیٹر", "میٹر", "ملی", "لیٹر", "رنز", "رن", "وکٹ", "وکٹیں", "سال", "مہینے", "ماہ", "ہفتے", "دن", "گھنٹے",
    "منٹ", "سیکنڈ", "بجے", "افراد", "لوگ", "مرتبہ", "بار", "گنا", "نمبر",
}

_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_NUMERAL = re.compile(r"[0-9۰-۹٠-٩]+(?:[.,:/\-][0-9۰-۹٠-٩]+)*")
_WORD = re.compile(r"\w+")  # \w excludes Urdu punctuation such as ۔ ، ؟
_TOKEN = re.compile(r"\w+|[۔،؟!؛,.?]")  # for numbers: punctuation is a token of its own, so a comma ends a number
_MARKS = re.compile(r"[ً-ٰٟ]")


def normalize(text: str) -> str:
    """Fold spelling variants so two renderings of the same speech can be compared."""
    text = unicodedata.normalize("NFC", text)
    text = _MARKS.sub("", text)
    for source, target in (("ي", "ی"), ("ى", "ی"), ("ك", "ک"), ("ه", "ہ"), ("ة", "ہ"), ("آ", "ا"), ("أ", "ا")):
        text = text.replace(source, target)
    return " ".join(_WORD.findall(text)).lower()


def _is_number_word(word: str) -> bool:
    return word in SMALL or word in MULTIPLIERS


def extract_numbers(text: str) -> list[str]:
    """Return canonical values of numbers in the text, e.g. '4,582' and 'چار ہزار پانچ سو بیاسی' both give '4582'.

    An empty list means the line has no real number, so it should be rejected.
    """
    found = [_NUMERAL_CANON(m.group()) for m in _NUMERAL.finditer(text)]
    words = _TOKEN.findall(_NUMERAL.sub(" ", _MARKS.sub("", unicodedata.normalize("NFC", text))))
    i = 0
    while i < len(words):
        if not _is_number_word(words[i]):
            i += 1
            continue
        end = i
        while end < len(words) and _is_number_word(words[end]):
            end += 1
        follows_unit = end < len(words) and words[end] in UNITS
        for run in _split_list(words[i:end]):
            if len(run) > 1 or run[0] not in AMBIGUOUS or follows_unit:
                found.append(str(_run_value(run)))
        i = end
    return found


def _split_list(run: list[str]) -> list[list[str]]:
    """'پچاس ساٹھ' is two numbers (50, 60), not 110: a number word from 1-99 right after another one starts a new
    number. Inside one number a 1-99 word only follows a multiplier ('دو سو پچاس' = 250)."""
    parts = [[run[0]]]
    for previous, word in zip(run, run[1:]):
        if word in SMALL and previous in SMALL:
            parts.append([word])
        else:
            parts[-1].append(word)
    return parts


def _NUMERAL_CANON(raw: str) -> str:
    return raw.translate(_DIGITS).replace(",", "")


def _run_value(run: list[str]) -> int:
    total, current = 0, 0
    for word in run:
        if word in SMALL:
            current += SMALL[word]
        elif MULTIPLIERS[word] == 100:
            current = max(current, 1) * 100
        else:
            total += max(current, 1) * MULTIPLIERS[word]
            current = 0
    return total + current


def urdu_script_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("؀" <= c <= "ۿ" for c in letters) / len(letters)


# Machine transcripts on YouTube often drop the madda: اپ for آپ, اج for آج.
_MADDA_DROPPED = {"اپ", "اج", "اگے", "انے", "ائے", "اتا", "اتے", "اتی", "ایا", "ائی", "اخری", "ادمی", "اواز"}
_MADDA_KEPT = {"آپ", "آج", "آگے", "آنے", "آئے", "آتا", "آتے", "آتی", "آیا", "آئی", "آخری", "آدمی", "آواز"}
_PUNCTUATION = set("۔،؟!؛,.?")


@dataclass(frozen=True)
class TrackVerdict:
    human_like: bool
    reason: str
    madda_dropped_ratio: float
    punctuation_per_100_words: float
    cues: int
    words: int


def classify_track(cue_texts: list[str], min_cues: int = 5, max_madda_dropped: float = 0.5,
                   min_punctuation_per_100: float = 0.5) -> TrackVerdict:
    """Decide whether an uploaded subtitle track looks human-written. Heuristic, so its signals are kept for audit."""
    joined = _MARKS.sub("", unicodedata.normalize("NFC", " ".join(cue_texts)))
    words = _WORD.findall(joined)
    dropped = sum(w in _MADDA_DROPPED for w in words)
    kept = sum(w in _MADDA_KEPT for w in words)
    ratio = dropped / (dropped + kept) if dropped + kept else 0.0
    punctuation = 100 * sum(c in _PUNCTUATION for c in joined) / max(len(words), 1)

    def verdict(human: bool, reason: str) -> TrackVerdict:
        return TrackVerdict(human, reason, round(ratio, 3), round(punctuation, 2), len(cue_texts), len(words))

    if len(cue_texts) < min_cues:
        return verdict(False, "too_few_cues")
    if urdu_script_ratio(joined) < 0.7:
        return verdict(False, "not_urdu_script")
    if dropped + kept >= 3 and ratio > max_madda_dropped:
        return verdict(False, "madda_dropped")
    if len(words) >= 100 and punctuation < min_punctuation_per_100:
        return verdict(False, "no_punctuation")
    return verdict(True, "ok")
