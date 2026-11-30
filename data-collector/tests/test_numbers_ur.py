import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from numbers_ur import classify_track, extract_numbers, normalize


@pytest.mark.parametrize("text, expected", [
    ("آج درجہ حرارت 44 ڈگری ہے", ["44"]),
    ("قیمت ۴۵ روپے ہے", ["45"]),
    ("کل 4,582 روپے", ["4582"]),
    ("شرح 12.5 فیصد", ["12.5"]),
    ("چار ہزار پانچ سو بیاسی روپے", ["4582"]),
    ("پینتالیس ڈگری", ["45"]),
    ("دو لاکھ افراد", ["200000"]),
    ("ایک سو روپے", ["100"]),
    ("دو ڈگری کم", ["2"]),
    ("ایک ہزار", ["1000"]),
    ("سو روپے", ["100"]),
    ("درجہ حرارت دو ڈگری۔", ["2"]),   # Urdu punctuation must not stick to the word
    ("قیمت پچاس، ساٹھ روپے", ["50", "60"]),
])
def test_finds_numbers(text, expected):
    assert extract_numbers(text) == expected


@pytest.mark.parametrize("text", [
    "ایک نیا سسٹم ملک میں داخل ہوا ہے",  # ایک = "a"
    "یہ بہتر ہے",                        # بہتر = "better"
    "اسی وجہ سے بارش ہوئی",               # اسی = "that very"
    "مجھے پانی دو",                       # دو = "give"
    "قیمت روپے میں بتائیں",                # a unit alone is not a number
    "موسم آج خوشگوار ہے",
    "",
])
def test_rejects_lines_without_real_numbers(text):
    assert extract_numbers(text) == []


def test_digits_and_words_share_a_canonical_value():
    assert extract_numbers("چار ہزار پانچ سو بیاسی") == extract_numbers("4,582")


def test_normalize_folds_arabic_and_urdu_letter_variants():
    assert normalize("آج كي قيمت۔") == normalize("اج کی قیمت")


HUMAN = ["آپ سب کو سلام۔ آج موسم اچھا ہے، اور درجہ حرارت 30 ڈگری ہے۔"] * 8
MACHINE_MADDA = ["اپ سب کو سلام اج موسم اچھا ہے اور اپ جانتے ہیں اج گرمی ہے"] * 8
NO_PUNCTUATION = ["موسم اچھا ہے اور درجہ حرارت تیس ڈگری ہے شہر میں بارش ہو گی"] * 12


def test_accepts_human_looking_track():
    assert classify_track(HUMAN).human_like


def test_rejects_madda_dropped_track():
    verdict = classify_track(MACHINE_MADDA)
    assert not verdict.human_like and verdict.reason == "madda_dropped"


def test_rejects_long_track_with_no_punctuation():
    verdict = classify_track(NO_PUNCTUATION)
    assert not verdict.human_like and verdict.reason == "no_punctuation"


def test_rejects_title_tag_track():
    assert classify_track([" | karachi weather update today 2022"]).reason == "too_few_cues"


def test_rejects_roman_urdu_track():
    assert classify_track(["aaj mausam acha hai aur garmi hai"] * 8).reason == "not_urdu_script"
