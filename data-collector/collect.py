#!/usr/bin/env python
"""Runs the collector: yt-dlp finds videos, then ffmpeg, Demucs and faster-whisper cut and check clips.

  collect.py [--profile NAME] run [--max-videos N] [--max-minutes M]
                                    crawl until the target, the disk cap, N videos, or M minutes
  collect.py status                 show progress and rejection reasons
  collect.py export                 rewrite dataset/metadata.csv and manifest.jsonl

--profile NAME reads config/profiles/NAME.yaml, which can point at its own queries file, state database
and dataset folder and override settings, so a topic-specific dataset stays separate from the main one.
A profile can also set shards/shard (search only that share of its queries file, so parallel workers never run the same
search) and share_state: true (publish a copy of its database to shared_state/, which Syncthing carries to the other PC,
so the collectors there skip videos and text this one already used).

Exit codes: 0 done for now (time limit / video limit), 3 blocked by YouTube, 4 a source could not be listed,
6 every source exhausted, 7 target or disk cap reached.

All progress lives in state/collector.db (or the profile's database), so a killed run resumes where it stopped. A video
interrupted mid-way is redone, and clips are keyed by (video, start) so none are duplicated.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from numbers_ur import classify_track, extract_numbers, normalize, urdu_script_ratio

ROOT = Path(__file__).resolve().parent
YT_DLP = [str(ROOT / ".venv/bin/yt-dlp"), "--config-locations", str(ROOT / "config/collector.conf")]
SUBTITLED_FILTER = "EgIoAQ%253D%253D"  # YouTube's "Subtitles/CC" search filter
PATHS = {"queries": ROOT / "config/queries.txt", "state": ROOT / "state/collector.db", "dataset": ROOT / "dataset"}
PROFILE: dict = {}


def use_profile(name: str | None) -> None:
    """Point queries, state and dataset at a profile's own files (see config/profiles/)."""
    if not name:
        return
    PROFILE.update(yaml.safe_load((ROOT / "config/profiles" / f"{name}.yaml").read_text(encoding="utf-8")) or {})
    for key in PATHS:
        if key in PROFILE:
            PATHS[key] = ROOT / PROFILE[key]
    if "continue_from" in PROFILE and not PATHS["state"].exists():
        start_from(ROOT / PROFILE["continue_from"], PATHS["state"])


def start_from(previous: Path, state: Path) -> None:
    """Begin a new dataset where an earlier one stopped: same sources and finished videos, so nothing is
    re-downloaded, and earlier clips kept only as 'prior_*' so their text is never saved twice but does
    not count toward this dataset's target or appear in its export."""
    state.parent.mkdir(parents=True, exist_ok=True)
    temp = state.with_suffix(".tmp")
    with sqlite3.connect(previous) as old, sqlite3.connect(temp) as new:
        old.backup(new)
        new.execute("UPDATE clips SET status = 'prior_' || status WHERE status NOT LIKE 'prior_%'")
    os.replace(temp, state)
BLOCKED = re.compile(r"confirm you.re not a bot|HTTP Error 429|Too Many Requests|Sign in to confirm", re.I)
# The source itself is permanently gone: retrying can never succeed, so it is marked exhausted instead of stopping the run.
SOURCE_GONE = re.compile(r"channel was removed|channel does not exist|account .{0,40}has been terminated|"
                         r"This account has been terminated|playlist does not exist", re.I)
_TAG = re.compile(r"<[^>]+>|\[[^\]]*\]|\([^)]*\)|&nbsp;")
_TIME = re.compile(r"(?:(\d+):)?(\d+):(\d+)[.,](\d+)\s*-->\s*(?:(\d+):)?(\d+):(\d+)[.,](\d+)")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources(url TEXT PRIMARY KEY, kind TEXT, category TEXT, position INT DEFAULT 0,
    exhausted INT DEFAULT 0, seen INT DEFAULT 0, accepted INT DEFAULT 0);
CREATE TABLE IF NOT EXISTS videos(id TEXT PRIMARY KEY, url TEXT, title TEXT, channel TEXT, channel_id TEXT,
    duration REAL, language TEXT, category TEXT, source TEXT, status TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS clips(id TEXT PRIMARY KEY, video_id TEXT, start REAL, end REAL, text TEXT, numbers TEXT,
    status TEXT, reason TEXT, voice_db REAL, clipped REAL, similarity REAL, heard TEXT, language TEXT,
    subtitle_source TEXT, UNIQUE(video_id, start));
"""


class NetworkDown(RuntimeError):
    """A source listing failed (DNS/timeout/yt-dlp error). Not the same as the source having no more videos."""


class Blocked(RuntimeError):
    """YouTube refused us. We stop rather than try to get around it."""


class TimeUp(Exception):
    """The --max-minutes limit passed. Raised from a timer, so it can interrupt a video mid-way."""


class VideoTimeUp(Exception):
    """One video took longer than max_minutes_per_video. Only that video is given up; the run goes on."""


RUN_DEADLINE: float | None = None  # time.monotonic() at which --max-minutes ends the run
VIDEO_DEADLINE: float | None = None  # time.monotonic() at which the current video's time is up


def _raise_time_up(*_) -> None:
    # Only our own video timer, firing at its deadline, skips a video. Any other SIGALRM (the run limit, or
    # one sent from outside, such as run_gpu.sh's timeout or a manual stop) ends the run with progress saved.
    if VIDEO_DEADLINE is not None and time.monotonic() >= VIDEO_DEADLINE - 1:
        raise VideoTimeUp
    raise TimeUp


def arm_timer(video_seconds: float | None = None) -> None:
    """One SIGALRM timer serves both limits: it is set for whichever comes first, the end of the run or the
    end of the current video's time, and the handler raises the matching exception."""
    global VIDEO_DEADLINE
    remaining = RUN_DEADLINE - time.monotonic() if RUN_DEADLINE is not None else None
    if video_seconds is not None and (remaining is None or video_seconds < remaining):
        VIDEO_DEADLINE, seconds = time.monotonic() + video_seconds, video_seconds
    else:
        VIDEO_DEADLINE, seconds = None, remaining
    if seconds is None:
        signal.setitimer(signal.ITIMER_REAL, 0)
    elif seconds <= 0:
        raise TimeUp
    else:
        signal.setitimer(signal.ITIMER_REAL, seconds)


def load_settings() -> dict:
    cfg = yaml.safe_load((ROOT / "config/settings.yaml").read_text(encoding="utf-8"))
    cfg.update(PROFILE.get("settings") or {})
    return cfg


def connect() -> sqlite3.Connection:
    PATHS["state"].parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(PATHS["state"])
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def seed_sources(db: sqlite3.Connection) -> None:
    filters = PROFILE.get("search_filters", ["subtitled"])  # "any" also searches without the CC filter
    shards, shard = int(PROFILE.get("shards", 1)), int(PROFILE.get("shard", 0))
    lines = [line for line in PATHS["queries"].read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    for number, line in enumerate(lines):
        if number % shards != shard:
            continue  # round robin: another worker searches this one (so add new queries at the end of the file)
        category, query = line.split("\t", 1)
        for kind in filters:
            url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(query.strip())}"
            if kind == "subtitled":
                url += f"&sp={SUBTITLED_FILTER}"
            db.execute("INSERT OR IGNORE INTO sources(url, kind, category) VALUES (?, 'search', ?)", (url, category))
    db.commit()


# ---------------------------------------------------------------- finding videos
def discover(db: sqlite3.Connection, source: sqlite3.Row, cfg: dict) -> int:
    """Read one window of results from a source and record each new video. Metadata only."""
    start = source["position"] + 1
    end = source["position"] + cfg["search_window"]
    process = subprocess.Popen(
        [*YT_DLP, "--dump-json", "--skip-download", "--ignore-no-formats-error", "--playlist-items", f"{start}:{end}",
         "--", source["url"]],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    seen = 0
    try:
        for line in process.stdout:
            try:
                info = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen += 1
            record_video(db, info, source, cfg)
        stderr = process.stderr.read()
        process.wait()
    except TimeUp:
        process.kill()
        process.wait()
        raise
    if BLOCKED.search(stderr):
        raise Blocked(BLOCKED.search(stderr).group())
    if seen == 0 and SOURCE_GONE.search(stderr):
        print(f"  source gone, marked exhausted: {source['url']} ({SOURCE_GONE.search(stderr).group()})", flush=True)
        db.execute("UPDATE sources SET exhausted=1 WHERE url=?", (source["url"],))
        db.commit()
        return 0
    if seen == 0 and (process.returncode != 0 or "ERROR:" in stderr):
        # An empty listing caused by a network/yt-dlp error must not mark the source exhausted.
        last = stderr.strip().splitlines()[-1][:200] if stderr.strip() else f"exit code {process.returncode}"
        raise NetworkDown(last)
    db.execute("UPDATE sources SET position=?, exhausted=?, seen=seen+? WHERE url=?",
               (end, int(seen == 0), seen, source["url"]))
    db.commit()
    return seen


def route_video(info: dict, cfg: dict) -> str:
    """Return 'new' if this video should be processed, otherwise the reason it should not."""
    duration = info.get("duration") or 0
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        return "skip_live"
    if not cfg["min_video_seconds"] <= duration <= cfg["max_video_seconds"]:
        return "skip_duration"
    language = (info.get("language") or "").split("-")[0].lower()
    if language and language not in cfg["spoken_languages"]:
        return "skip_spoken_language"
    if not any(k == "ur" or k.startswith("ur-") for k in info.get("subtitles") or {}):
        return "no_human_track"  # auto-captions are deliberately never considered
    return "new"


def record_video(db: sqlite3.Connection, info: dict, source: sqlite3.Row, cfg: dict) -> None:
    db.execute(
        "INSERT OR IGNORE INTO videos(id, url, title, channel, channel_id, duration, language, category, source, status)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)",
        (info["id"], info.get("webpage_url"), info.get("title"), info.get("channel"), info.get("channel_id"),
         info.get("duration"), info.get("language"), source["category"], source["url"], route_video(info, cfg)))
    db.commit()


# ---------------------------------------------------------------- subtitles
def _seconds(h, m, s, frac) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(frac) / 10 ** len(frac)


def parse_vtt(path: Path) -> list[tuple[float, float, str]]:
    cues = []
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8", errors="replace")):
        lines = block.strip().splitlines()
        for i, line in enumerate(lines):
            match = _TIME.search(line)
            if match:
                text = _TAG.sub(" ", " ".join(lines[i + 1:]))
                text = " ".join(text.split())
                if text:
                    g = match.groups()
                    cues.append((_seconds(*g[:4]), _seconds(*g[4:]), text))
                break
    return cues


def fetch_subtitles(video: sqlite3.Row, folder: Path) -> Path | None:
    """--write-subs only: auto-captions can never be written by this call."""
    result = subprocess.run(
        [*YT_DLP, "--skip-download", "--ignore-no-formats-error", "--write-subs", "--no-write-auto-subs",
         "--sub-langs", "ur.*", "--sub-format", "vtt/best", "--convert-subs", "vtt",
         "-o", str(folder / "video.%(ext)s"), "--", video["url"]],
        capture_output=True, text=True)
    output = result.stderr + result.stdout
    if BLOCKED.search(output):
        raise Blocked(BLOCKED.search(output).group())
    tracks = sorted(folder.glob("video*.vtt"))
    if not tracks and "Writing video subtitles" in result.stdout:
        # yt-dlp found a track but could not save it. With --ignore-errors + --no-warnings (collector.conf) a 429 on
        # the subtitle file is hidden entirely, so treat it as a block: the video stays unprocessed instead of being
        # written off as no_subtitle_file.
        raise Blocked("subtitle track listed but not saved (hidden HTTP 429)")
    return tracks[0] if tracks else None


def fetch_audio(video: sqlite3.Row, folder: Path) -> Path | None:
    result = subprocess.run(
        [*YT_DLP, "-f", "bestaudio/best", "--no-playlist", "-o", str(folder / "audio.%(ext)s"), "--", video["url"]],
        capture_output=True, text=True)
    output = result.stderr + result.stdout
    if BLOCKED.search(output):
        raise Blocked(BLOCKED.search(output).group())
    found = [p for p in folder.glob("audio.*") if not p.name.endswith(".part")]
    return found[0] if found else None


# ---------------------------------------------------------------- cutting and checking
def cut_clip(audio: Path, start: float, end: float, out: Path, sample_rate: int) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(audio),
         "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(out)], check=True)


def clipped_fraction(samples: np.ndarray) -> float:
    return float(np.mean(np.abs(samples) >= 0.999)) if samples.size else 1.0


def score_text_match(subtitle: str, heard: str) -> float:
    return difflib.SequenceMatcher(None, normalize(subtitle), normalize(heard)).ratio()


def decide(numbers: list[str], heard_numbers: list[str], language: str, similarity: float, voice_db: float,
           clipped: float, cfg: dict) -> tuple[str, str]:
    """Return (accepted | review | rejected, reason). Only a clip passing every check is accepted."""
    if clipped > cfg["max_clipped_fraction"]:
        return "rejected", "clipped_audio"
    if voice_db < cfg["min_voice_to_background_db"]:
        return "rejected", "background_noise_or_music"
    if language not in cfg["accepted_languages"]:
        return "rejected", "wrong_spoken_language"
    if similarity < cfg["review_similarity"]:
        return "rejected", "speech_does_not_match_text"
    number_match = bool(set(numbers) & set(heard_numbers))
    if similarity < cfg["accept_similarity"]:
        return "review", "weak_text_match"
    # A clip without numbers (allowed when require_number is false) has nothing to confirm here.
    if numbers and not number_match and cfg.get("require_heard_number", True):
        return "review", "number_not_confirmed"
    return "accepted", "ok"


class Checker:
    """Loads Demucs and Whisper once, on first use: the models are large and many videos never need them."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._demucs = None
        self._whisper = None
        self.device = self._pick_device(cfg.get("device", "auto"))
        print(f"Checking clips on: {self.device}", flush=True)

    @staticmethod
    def _pick_device(wanted: str) -> str:
        if wanted == "cpu":
            return "cpu"
        import torch
        import ctranslate2

        ready = torch.cuda.is_available() and ctranslate2.get_cuda_device_count() > 0
        if wanted == "cuda" and not ready:
            raise RuntimeError("device: cuda was requested but no usable GPU was found")
        return "cuda" if ready else "cpu"

    def voice_to_background_db(self, wav: Path) -> float:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        if self._demucs is None:
            self._limit_gpu_memory()
            self._demucs = get_model("htdemucs")
            self._demucs.to(self.device).eval()
        with tempfile.NamedTemporaryFile(suffix=".wav") as temp:
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(wav), "-ac", "2", "-ar",
                            str(self._demucs.samplerate), temp.name], check=True)
            samples, _ = sf.read(temp.name, dtype="float32", always_2d=True)
        mix = torch.from_numpy(samples.T)[None]
        with torch.no_grad():
            stems = apply_model(self._demucs, mix, device=self.device, progress=False)[0].cpu()
        vocals = stems[self._demucs.sources.index("vocals")]
        background = sum(s for name, s in zip(self._demucs.sources, stems) if name != "vocals")
        voice_power = float((vocals ** 2).mean()) + 1e-12
        background_power = float((background ** 2).mean()) + 1e-12
        return 10 * float(np.log10(voice_power / background_power))

    def _load_whisper(self) -> None:
        from faster_whisper import WhisperModel

        if self._whisper is None:
            compute = "int8_float16" if self.device == "cuda" else "int8"
            self._whisper = WhisperModel(self.cfg["whisper_model"], device=self.device, compute_type=compute)

    def _limit_gpu_memory(self) -> None:
        """Keep the whole process under gpu_memory_limit_gb. Whisper (ctranslate2) cannot be capped, so it is
        loaded first and measured, and PyTorch (Demucs) gets whatever is left of the budget."""
        limit_gb = self.cfg.get("gpu_memory_limit_gb")
        if self.device != "cuda" or not limit_gb:
            return
        import torch

        self._load_whisper()
        torch.zeros(1, device="cuda")  # create the CUDA context so its memory is counted too
        free, total = torch.cuda.mem_get_info()
        used = total - free
        torch_bytes = limit_gb * 1024**3 - used
        if self.cfg.get("gpu_process_limit_gb"):  # a fixed share, for a card shared with other programs (shehzada-lab)
            torch_bytes = min(torch_bytes, self.cfg["gpu_process_limit_gb"] * 1024**3)
        if torch_bytes <= 256 * 1024**2:
            raise RuntimeError(f"gpu_memory_limit_gb={limit_gb} leaves no room for Demucs ({used / 1024**3:.2f} GB already used)")
        torch.cuda.set_per_process_memory_fraction(min(1.0, torch_bytes / total))
        print(f"GPU budget {limit_gb} GB: {used / 1024**3:.2f} GB in use, Demucs capped at {torch_bytes / 1024**3:.2f} GB",
              flush=True)

    def transcribe(self, wav: Path) -> tuple[str, str]:
        self._load_whisper()
        _, info = self._whisper.transcribe(str(wav), beam_size=1, without_timestamps=True)
        segments, _ = self._whisper.transcribe(str(wav), language="ur", beam_size=5, without_timestamps=True,
                                               condition_on_previous_text=False, vad_filter=False)
        return " ".join(s.text.strip() for s in segments), info.language


def clip_id(video_id: str, start: float) -> str:
    return f"{video_id}_{int(start * 1000):08d}"


# A subtitle line that starts a new speaker's turn ("- ...", ">> ...", "Name: ..."), and a turn inside a line.
TURN_START = re.compile(r"^\s*(?:[-–—]|>>)|^\s*[^\s:]{1,25}:\s")
TURN_INSIDE = re.compile(r"\s(?:[-–—]|>>)\s")


def wanted_cues(cues: list[tuple[float, float, str]], cfg: dict) -> tuple[list[tuple[float, float, str, list[str]]], dict]:
    """Merge consecutive lines into non-overlapping clips of the wanted length that hold a real number
    (with require_number: false any Urdu speech qualifies; numbers are then a plus, not a must).

    Subtitle lines are usually a few seconds long, so a clip is built from as many adjacent lines as it
    takes to reach min_clip_seconds. Text stays aligned because clips always start and end on line
    boundaries. With split_on_speaker_change (podcasts, interviews) a line that starts a new speaker's turn
    is never merged into a running clip, and a window with a turn inside a line is dropped, so a clip holds
    one voice. Each start position that yields no clip is counted under why it failed.
    """
    split = cfg.get("split_on_speaker_change", False)
    need_number = cfg.get("require_number", True)
    kept, dropped = [], {"no_number": 0, "bad_length": 0, "not_urdu": 0}
    if split:
        dropped["speaker_change"] = 0
    first = 0
    while first < len(cues):
        start = cues[first][0]
        last = first
        while cues[last][1] - start < cfg["min_clip_seconds"] and last + 1 < len(cues):
            gap = cues[last + 1][0] - cues[last][1]
            if not -0.5 <= gap <= cfg["max_cue_gap_seconds"]:  # a pause, or rolling captions that repeat text
                break
            if split and TURN_START.search(cues[last + 1][2]):  # the next line is another speaker
                break
            last += 1
        end = cues[last][1]
        text = " ".join(c[2] for c in cues[first:last + 1])
        numbers = extract_numbers(text)
        if not cfg["min_clip_seconds"] <= end - start <= cfg["max_clip_seconds"]:
            dropped["bad_length"] += 1
        elif split and any(TURN_INSIDE.search(c[2]) for c in cues[first:last + 1]):
            dropped["speaker_change"] += 1
        elif need_number and not numbers:
            dropped["no_number"] += 1
        elif urdu_script_ratio(text) < 0.7:
            dropped["not_urdu"] += 1
        else:
            kept.append((start, end, text, numbers))
            first = last + 1
            continue
        first += 1
    return kept, dropped


def duplicate_video_of(db: sqlite3.Connection, video: sqlite3.Row) -> str | None:
    """A re-upload under a new id: same title (spelling-folded) and length within 3 s of a video already used."""
    title = normalize(video["title"] or "")
    if not title:
        return None
    for other in db.execute(
            "SELECT id, title FROM videos WHERE id != ? AND status IN ('done', 'processing', 'duplicate_content')"
            " AND ABS(COALESCE(duration, 0) - ?) <= 3", (video["id"], video["duration"] or 0)):
        if normalize(other["title"] or "") == title:
            return other["id"]
    return None


def _other_datasets():
    """Read-only connections to the other datasets' databases. Several collectors can run at once, one per dataset,
    each with its own database; this is how they see each other's work: state/*.db are this PC's (live), and
    shared_state/*.db are copies the other PC's collectors publish (see publish_snapshot), read unless this PC
    has the live one."""
    own = PATHS["state"].resolve()
    local = sorted((ROOT / "state").glob("*.db"))
    names = {p.stem for p in local}
    shared = [p for p in sorted((ROOT / "shared_state").glob("*.db")) if p.stem not in names]
    for path in local + shared:
        if path.resolve() == own:
            continue
        try:
            other = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)
            other.row_factory = sqlite3.Row
        except sqlite3.Error:
            continue
        yield path.stem, other


def taken_by_other_dataset(video_id: str) -> str | None:
    """Name of another dataset that has already used this video, or is using it right now."""
    for name, other in _other_datasets():
        try:
            # rejected_subtitles / no_subtitle_file do not depend on a dataset's settings: no need to fetch them again
            row = other.execute("SELECT 1 FROM videos WHERE id=? AND status IN ('done', 'processing', 'timed_out', "
                                "'duplicate_content', 'rejected_subtitles', 'no_subtitle_file')", (video_id,)).fetchone()
        except sqlite3.Error:
            row = None
        finally:
            other.close()
        if row:
            return name
    return None


def drop_repeated_text(db: sqlite3.Connection, video_id: str, kept: list) -> tuple[list, int]:
    """Skip clips whose words we already saved (from any video, also in a dataset collected in parallel), and
    repeats inside this video."""
    seen = {normalize(r["text"]) for r in db.execute(
        "SELECT text FROM clips WHERE video_id != ? AND status IN ('accepted', 'review', 'prior_accepted', 'prior_review')",
        (video_id,))}
    for _, other in _other_datasets():
        try:
            seen |= {normalize(r["text"]) for r in other.execute(
                "SELECT text FROM clips WHERE video_id != ? AND status IN "
                "('accepted', 'review', 'prior_accepted', 'prior_review')", (video_id,))}
        except sqlite3.Error:
            pass
        finally:
            other.close()
    fresh = []
    for item in kept:
        key = normalize(item[2])
        if key in seen:
            continue
        seen.add(key)
        fresh.append(item)
    return fresh, len(kept) - len(fresh)


def work_prefix() -> str:
    """Temp folders are named after the dataset, so a worker can clear what an earlier run of its own left behind
    (killed mid-video) without touching the folders of a worker running beside it."""
    return f"v_{PATHS['state'].stem}_"


def clear_own_leftovers() -> None:
    for folder in (ROOT / "work").glob(work_prefix() + "*"):
        shutil.rmtree(folder, ignore_errors=True)


def process_video(db: sqlite3.Connection, video: sqlite3.Row, cfg: dict, checker: Checker) -> None:
    def finish(status: str, detail) -> None:
        db.execute("UPDATE videos SET status=?, detail=? WHERE id=?", (status, json.dumps(detail, ensure_ascii=False), video["id"]))
        db.commit()
        print(f"  {video['id']}  {status}  {detail}", flush=True)

    original = duplicate_video_of(db, video)
    if original:
        return finish("duplicate_video", {"of": original})
    other = taken_by_other_dataset(video["id"])
    if other:
        return finish("taken_by_other_dataset", {"by": other})
    db.execute("UPDATE videos SET status='processing' WHERE id=?", (video["id"],))
    db.commit()
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=work_prefix(), dir=work))
    try:
        track = fetch_subtitles(video, folder)
        if track is None:
            return finish("no_subtitle_file", {})
        cues = parse_vtt(track)
        verdict = classify_track([c[2] for c in cues], cfg["min_cues"], cfg["max_madda_dropped"], cfg["min_punctuation_per_100"])
        signals = {"reason": verdict.reason, "madda_dropped": verdict.madda_dropped_ratio,
                   "punct_per_100": verdict.punctuation_per_100_words, "cues": verdict.cues}
        if not verdict.human_like:
            return finish("rejected_subtitles", signals)
        kept, dropped = wanted_cues(cues, cfg)
        signals["dropped"] = dropped
        if not kept:
            return finish("no_numbers", signals)
        kept, repeats = drop_repeated_text(db, video["id"], kept)
        signals["repeated_text"] = repeats
        if not kept:
            return finish("duplicate_content", signals)  # a re-upload of speech we already have
        audio = fetch_audio(video, folder)
        if audio is None:
            return finish("audio_failed", signals)
        tally = {"accepted": 0, "review": 0, "rejected": 0}
        newly_accepted = 0
        for start, end, text, numbers in kept:
            done = db.execute("SELECT status FROM clips WHERE id=?", (clip_id(video["id"], start),)).fetchone()
            if done:  # checked before an interruption; don't redo it
                tally[done["status"].removeprefix("prior_")] += 1
                continue
            status = check_clip(db, video, audio, start, end, text, numbers, cfg, checker, folder)
            tally[status] += 1
            newly_accepted += status == "accepted"
        if newly_accepted:
            db.execute("UPDATE sources SET accepted=accepted+? WHERE url=?", (newly_accepted, video["source"]))
            if video["channel_id"]:
                db.execute("INSERT OR IGNORE INTO sources(url, kind, category) VALUES (?, 'channel', ?)",
                           (f"https://www.youtube.com/channel/{video['channel_id']}/videos", video["category"]))
        finish("done", {**signals, **tally})
        export(db)
    finally:
        shutil.rmtree(folder, ignore_errors=True)  # source audio is never kept


def check_clip(db, video, audio, start, end, text, numbers, cfg, checker, folder) -> str:
    identifier = clip_id(video["id"], start)
    pad = cfg["clip_padding_seconds"]
    temp = folder / f"{identifier}.wav"
    cut_clip(audio, max(0.0, start - pad), end + pad, temp, cfg["sample_rate"])
    samples, _ = sf.read(temp, dtype="float32")
    clipped = clipped_fraction(samples)
    voice_db = checker.voice_to_background_db(temp)
    heard, language = checker.transcribe(temp)
    similarity = score_text_match(text, heard)
    status, reason = decide(numbers, extract_numbers(heard), language, similarity, voice_db, clipped, cfg)
    if status != "rejected":
        folder_name = "wavs" if status == "accepted" else "review"
        target = PATHS["dataset"] / folder_name / f"{identifier}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(temp, target)
    db.execute(
        "INSERT OR REPLACE INTO clips(id, video_id, start, end, text, numbers, status, reason, voice_db, clipped, similarity,"
        " heard, language, subtitle_source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (identifier, video["id"], start, end, text, json.dumps(numbers), status, reason, round(voice_db, 2), clipped,
         round(similarity, 3), heard, language, "human_track"))
    db.commit()
    return status


# ---------------------------------------------------------------- output
def export(db: sqlite3.Connection) -> None:
    """Rebuild outputs from the database, so they can never hold duplicates. Written atomically."""
    dataset = PATHS["dataset"]
    dataset.mkdir(parents=True, exist_ok=True)
    rows = db.execute(
        "SELECT c.*, v.url, v.title, v.channel, v.channel_id, v.category FROM clips c JOIN videos v ON v.id = c.video_id"
        " WHERE c.status IN ('accepted', 'review') ORDER BY c.id").fetchall()
    metadata = [f"{r['id']}|{r['text']}|{r['text']}" for r in rows if r["status"] == "accepted"]
    manifest = []
    for r in rows:
        entry = dict(r)
        entry["numbers"] = json.loads(r["numbers"])
        entry["wav"] = f"{'wavs' if r['status'] == 'accepted' else 'review'}/{r['id']}.wav"
        manifest.append(json.dumps(entry, ensure_ascii=False))
    for name, lines in (("metadata.csv", metadata), ("manifest.jsonl", manifest)):
        temp = dataset / f".{name}.tmp"
        temp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        os.replace(temp, dataset / name)


LAST_SNAPSHOT = 0.0


def publish_snapshot(db: sqlite3.Connection, force: bool = False) -> None:
    """With share_state: true, copy this dataset's database to shared_state/<name>.db (at most every
    snapshot_minutes), so the collectors on the other PC skip the videos and text it has. Written to a dot-file
    first and renamed, so Syncthing and readers only ever see a whole database."""
    global LAST_SNAPSHOT
    if not PROFILE.get("share_state"):
        return
    if not force and time.monotonic() - LAST_SNAPSHOT < 60 * float(PROFILE.get("snapshot_minutes", 10)):
        return
    shared = ROOT / "shared_state"
    shared.mkdir(exist_ok=True)
    temp = shared / f".{PATHS['state'].stem}.db.tmp"
    out = sqlite3.connect(temp)
    try:
        db.backup(out)
    finally:
        out.close()
    os.replace(temp, shared / f"{PATHS['state'].stem}.db")
    LAST_SNAPSHOT = time.monotonic()


def accepted_seconds(db: sqlite3.Connection) -> float:
    return db.execute("SELECT COALESCE(SUM(end - start), 0) FROM clips WHERE status='accepted'").fetchone()[0]


def folder_gb() -> float:
    total = sum(p.stat().st_size for d in (PATHS["dataset"], ROOT / "work") for p in d.rglob("*") if p.is_file())
    return total / 1e9


def next_source(db: sqlite3.Connection) -> sqlite3.Row | None:
    """Every source gets one look first (one search window), channels of videos that gave clips before searches; after
    that, the best clips-per-video goes first. Without the first look, one search that paid off early is paged ever
    deeper into irrelevant results while the other searches and the productive channels are never tried."""
    return db.execute(
        "SELECT * FROM sources WHERE exhausted=0 ORDER BY (seen = 0) DESC, (seen = 0 AND kind = 'channel') DESC,"
        " (accepted + 1.0) / (seen + 10.0) DESC, seen ASC LIMIT 1").fetchone()


def give_up_on_video(db: sqlite3.Connection, video: sqlite3.Row, minutes: float) -> None:
    """Mark a video that ran past its time as timed_out so no later run retries it. Clips it already checked
    are committed one by one, so they stay saved."""
    db.rollback()
    checked = db.execute("SELECT status, COUNT(*) AS n FROM clips WHERE video_id=? GROUP BY status", (video["id"],)).fetchall()
    detail = {"minutes": minutes, **{row["status"]: row["n"] for row in checked}}
    db.execute("UPDATE videos SET status='timed_out', detail=? WHERE id=?", (json.dumps(detail), video["id"]))
    db.commit()
    print(f"  {video['id']}  timed_out  {detail}", flush=True)
    export(db)


def run(max_videos: int | None, max_minutes: float | None = None) -> int:
    global RUN_DEADLINE
    signal.signal(signal.SIGALRM, _raise_time_up)
    RUN_DEADLINE = time.monotonic() + max_minutes * 60 if max_minutes is not None else None
    arm_timer()
    cfg = load_settings()
    video_limit = cfg.get("max_minutes_per_video")
    db = connect()
    db.execute("UPDATE videos SET status='new' WHERE status='processing'")  # a previous run was interrupted
    db.commit()
    clear_own_leftovers()  # a killed run's downloads; the video is redone and downloaded again
    seed_sources(db)
    checker = Checker(cfg)
    processed = 0
    try:
        while True:
            if accepted_seconds(db) >= cfg["target_seconds"]:
                print("Target reached.")
                return 7
            if folder_gb() >= cfg["disk_cap_gb"]:
                print("Disk cap reached.")
                return 7
            if max_videos is not None and processed >= max_videos:
                print(f"Processed {processed} videos, the requested limit.")
                return 0
            video = db.execute("SELECT * FROM videos WHERE status='new' LIMIT 1").fetchone()
            if video is not None:
                arm_timer(video_limit * 60 if video_limit else None)
                try:
                    process_video(db, video, cfg, checker)
                except VideoTimeUp:
                    give_up_on_video(db, video, video_limit)
                arm_timer()
                processed += 1
                publish_snapshot(db)
                continue
            source = next_source(db)
            if source is None:
                print(f"All sources exhausted. Add more to {PATHS['queries'].relative_to(ROOT)}.")
                return 6
            print(f"Searching [{source['kind']}/{source['category']}] position {source['position']}", flush=True)
            discover(db, source, cfg)
    except TimeUp:
        db.rollback()
        db.execute("UPDATE videos SET status='new' WHERE status='processing'")  # the next run redoes this one
        db.commit()
        print(f"Time limit of {max_minutes:g} minutes reached. Progress is saved.")
        return 0
    except NetworkDown as error:
        print(f"\nSTOPPED: could not list a source ({error}). Source left unchanged; the next run retries it.",
              file=sys.stderr)
        return 4
    except Blocked as error:
        print(f"\nSTOPPED: YouTube refused the request ({error}). Progress is saved. Wait before re-running; "
              "this tool will not try to get around the block.", file=sys.stderr)
        return 3
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        export(db)
        publish_snapshot(db, force=True)


def status() -> int:
    db = connect()
    print("Videos:")
    for row in db.execute("SELECT status, COUNT(*) n FROM videos GROUP BY status ORDER BY n DESC"):
        print(f"  {row['status']:<22} {row['n']}")
    print("Why uploaded subtitle tracks were rejected:")
    for row in db.execute("SELECT json_extract(detail,'$.reason') r, COUNT(*) n FROM videos WHERE status='rejected_subtitles' GROUP BY r"):
        print(f"  {row['r']:<22} {row['n']}")
    print("Clips:")
    for row in db.execute("SELECT status, reason, COUNT(*) n, ROUND(SUM(end-start)) s FROM clips GROUP BY status, reason ORDER BY status, n DESC"):
        print(f"  {row['status']:<10} {row['reason']:<30} {row['n']:>5} clips  {row['s']:>7.0f} s")
    print(f"Accepted speech: {accepted_seconds(db):.0f} s of target {load_settings()['target_seconds']} s")
    print("Most productive sources:")
    for row in db.execute("SELECT kind, category, seen, accepted FROM sources WHERE seen>0 ORDER BY accepted DESC, seen LIMIT 5"):
        print(f"  {row['kind']:<8}{row['category']:<14} seen {row['seen']:>4}  accepted clips {row['accepted']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", help="config/profiles/NAME.yaml: separate queries, state and dataset folder")
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--max-videos", type=int)
    run_parser.add_argument("--max-minutes", type=float, help="stop after this long, even in the middle of a video")
    commands.add_parser("status")
    commands.add_parser("export")
    args = parser.parse_args()
    use_profile(args.profile)
    if args.command == "run":
        return run(args.max_videos, args.max_minutes)
    if args.command == "status":
        return status()
    export(connect())
    return 0


if __name__ == "__main__":
    sys.exit(main())
