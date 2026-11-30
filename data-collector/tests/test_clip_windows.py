import signal
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import collect

CFG = {"min_clip_seconds": 15.0, "max_clip_seconds": 20.0, "max_cue_gap_seconds": 1.0}
NUMBER = "درجہ حرارت 25 ڈگری ہے"
PLAIN = "آج موسم بہت اچھا ہے"


def lines(*texts, length=5.0, gap=0.0, start=0.0):
    cues = []
    for text in texts:
        cues.append((start, start + length, text))
        start += length + gap
    return cues


def test_short_lines_merge_into_one_clip_of_the_wanted_length():
    kept, _ = collect.wanted_cues(lines(NUMBER, PLAIN, PLAIN), CFG)
    assert len(kept) == 1
    start, end, text, numbers = kept[0]
    assert (start, end) == (0.0, 15.0)
    assert text == f"{NUMBER} {PLAIN} {PLAIN}"
    assert numbers


def test_every_clip_is_within_bounds_and_clips_do_not_overlap():
    kept, _ = collect.wanted_cues(lines(*[NUMBER] * 20, length=4.0, gap=0.2), CFG)
    assert len(kept) >= 2
    for start, end, _, _ in kept:
        assert 15.0 <= end - start <= 20.0
    for before, after in zip(kept, kept[1:]):
        assert before[1] <= after[0]


def test_window_without_a_number_is_dropped():
    kept, dropped = collect.wanted_cues(lines(PLAIN, PLAIN, PLAIN), CFG)
    assert kept == []
    assert dropped["no_number"] >= 1


def test_lines_are_not_merged_across_a_long_pause():
    kept, dropped = collect.wanted_cues(lines(NUMBER, NUMBER, NUMBER, gap=3.0), CFG)
    assert kept == []
    assert dropped["bad_length"] == 3


def test_single_line_over_the_maximum_is_dropped():
    kept, dropped = collect.wanted_cues(lines(NUMBER, length=25.0), CFG)
    assert kept == []
    assert dropped["bad_length"] == 1


def test_timer_interrupts_work_with_time_up():
    signal.signal(signal.SIGALRM, collect._raise_time_up)
    signal.setitimer(signal.ITIMER_REAL, 0.05)
    with pytest.raises(collect.TimeUp):
        time.sleep(5)
