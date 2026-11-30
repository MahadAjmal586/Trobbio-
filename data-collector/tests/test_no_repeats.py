import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import collect


def make_db():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE videos(id TEXT PRIMARY KEY, title TEXT, duration REAL, status TEXT)")
    db.execute("CREATE TABLE clips(id TEXT PRIMARY KEY, video_id TEXT, text TEXT, status TEXT)")
    db.execute("INSERT INTO videos VALUES ('A', 'سونے کی قیمت آج', 600, 'done')")
    db.execute("INSERT INTO clips VALUES ('A_1', 'A', 'سونے کی قیمت 2000 روپے ہے', 'accepted')")
    return db


def video(db, vid):
    return db.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()


def test_reupload_with_same_title_and_length_is_skipped():
    db = make_db()
    db.execute("INSERT INTO videos VALUES ('B', 'سونے کی قیمت  اج', 602, 'new')")  # spacing/madda differ
    assert collect.duplicate_video_of(db, video(db, "B")) == "A"


def test_same_title_different_length_is_not_a_duplicate():
    db = make_db()
    db.execute("INSERT INTO videos VALUES ('C', 'سونے کی قیمت آج', 900, 'new')")
    assert collect.duplicate_video_of(db, video(db, "C")) is None


def test_clip_text_already_saved_or_repeated_is_dropped():
    db = make_db()
    kept = [(0, 16, "سونے کی قیمت 2000 روپے ہے", ["2000"]),
            (20, 36, "نیا جملہ 5 بار", ["5"]),
            (40, 56, "نیا  جملہ 5 بار", ["5"])]
    fresh, repeats = collect.drop_repeated_text(db, "B", kept)
    assert [k[0] for k in fresh] == [20] and repeats == 2


def test_redoing_the_same_video_keeps_its_own_clips():
    db = make_db()
    fresh, repeats = collect.drop_repeated_text(db, "A", [(0, 16, "سونے کی قیمت 2000 روپے ہے", ["2000"])])
    assert len(fresh) == 1 and repeats == 0
