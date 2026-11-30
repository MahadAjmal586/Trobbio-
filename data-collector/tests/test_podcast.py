"""Podcast mode: numbers optional, one speaker per clip, workers split the searches."""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import collect

CFG = {"min_clip_seconds": 15.0, "max_clip_seconds": 20.0, "max_cue_gap_seconds": 1.0}
PODCAST = {**CFG, "require_number": False, "split_on_speaker_change": True}
NUMBER = "درجہ حرارت 25 ڈگری ہے"
PLAIN = "آج موسم بہت اچھا ہے"
DECIDE = {"max_clipped_fraction": 0.001, "min_voice_to_background_db": 20.0, "accepted_languages": ["ur", "hi"],
          "review_similarity": 0.4, "accept_similarity": 0.6}


def lines(*texts, length=5.0, gap=0.0):
    cues, start = [], 0.0
    for text in texts:
        cues.append((start, start + length, text))
        start += length + gap
    return cues


def test_number_datasets_still_require_a_number():
    kept, dropped = collect.wanted_cues(lines(PLAIN, PLAIN, PLAIN), CFG)
    assert kept == [] and dropped["no_number"] >= 1


def test_podcast_clips_need_no_number_but_keep_them_when_present():
    kept, _ = collect.wanted_cues(lines(PLAIN, PLAIN, PLAIN, NUMBER, PLAIN, PLAIN), PODCAST)
    assert len(kept) == 2
    assert kept[0][3] == [] and kept[1][3]


def test_a_new_speaker_line_is_never_merged_into_a_clip():
    kept, _ = collect.wanted_cues(lines(PLAIN, PLAIN, "- " + PLAIN, PLAIN, PLAIN), PODCAST)
    for start, end, text, _ in kept:
        assert not text.startswith(PLAIN + " " + PLAIN + " -")
    assert kept and kept[0][0] == 10.0  # the clip starts at the new speaker's line


def test_a_turn_inside_a_line_drops_the_window():
    kept, dropped = collect.wanted_cues(lines(PLAIN + " - " + PLAIN, PLAIN, PLAIN), PODCAST)
    assert kept == [] and dropped["speaker_change"] >= 1


def test_clip_without_numbers_is_accepted_on_text_match_alone():
    assert collect.decide([], [], "ur", 0.9, 30.0, 0.0, DECIDE) == ("accepted", "ok")
    assert collect.decide(["25"], [], "ur", 0.9, 30.0, 0.0, DECIDE) == ("review", "number_not_confirmed")


def test_workers_split_the_searches_without_overlap(tmp_path, monkeypatch):
    queries = tmp_path / "q.txt"
    queries.write_text("# comment\n" + "".join(f"talk\tquery {i}\n" for i in range(10)), encoding="utf-8")
    monkeypatch.setitem(collect.PATHS, "queries", queries)
    seen = []
    for shard in range(4):
        monkeypatch.setattr(collect, "PROFILE", {"shards": 4, "shard": shard})
        db = sqlite3.connect(":memory:")
        db.executescript(collect.SCHEMA)
        collect.seed_sources(db)
        seen.append({u for (u,) in db.execute("SELECT url FROM sources")})
    assert sum(len(s) for s in seen) == 10 and len(set().union(*seen)) == 10
    assert max(len(s) for s in seen) - min(len(s) for s in seen) <= 1


def test_other_pc_snapshot_is_seen_and_own_live_db_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "ROOT", tmp_path)
    (tmp_path / "state").mkdir()
    (tmp_path / "shared_state").mkdir()
    for path in ("state/mine.db", "state/neighbour.db", "shared_state/neighbour.db", "shared_state/otherpc.db"):
        sqlite3.connect(tmp_path / path).close()
    monkeypatch.setitem(collect.PATHS, "state", tmp_path / "state/mine.db")
    found = {}
    for name, con in collect._other_datasets():
        found[name] = con.execute("PRAGMA database_list").fetchone()[2]
        con.close()
    assert set(found) == {"neighbour", "otherpc"}
    assert "/state/neighbour.db" in found["neighbour"]  # the live local copy, not the published one


def test_snapshot_is_published_whole(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "ROOT", tmp_path)
    monkeypatch.setattr(collect, "PROFILE", {"share_state": True})
    monkeypatch.setitem(collect.PATHS, "state", tmp_path / "state/podcast_x_a.db")
    db = sqlite3.connect(":memory:")
    db.executescript(collect.SCHEMA)
    db.execute("INSERT INTO videos(id, status) VALUES ('v1', 'done')")
    db.commit()
    collect.publish_snapshot(db, force=True)
    copy = sqlite3.connect(tmp_path / "shared_state/podcast_x_a.db")
    assert copy.execute("SELECT id FROM videos").fetchall() == [("v1",)]
    assert not list((tmp_path / "shared_state").glob(".*.tmp"))


def test_every_source_is_tried_before_a_productive_one_is_paged_deeper():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript(collect.SCHEMA)
    db.execute("INSERT INTO sources(url, kind, category, seen, accepted) VALUES ('s-hot', 'search', 'x', 300, 117)")
    db.execute("INSERT INTO sources(url, kind, category) VALUES ('s-new', 'search', 'x')")
    db.execute("INSERT INTO sources(url, kind, category) VALUES ('c-new', 'channel', 'x')")
    assert collect.next_source(db)["url"] == "c-new"  # a channel of a video that gave clips, first
    db.execute("UPDATE sources SET seen=30 WHERE url='c-new'")
    assert collect.next_source(db)["url"] == "s-new"  # then every unexplored search once
    db.execute("UPDATE sources SET seen=30 WHERE url='s-new'")
    assert collect.next_source(db)["url"] == "s-hot"  # then by yield
