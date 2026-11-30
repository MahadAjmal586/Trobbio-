"""Client for the voice service (voice_server.py, port 8001 on this PC): Whisper and the two Urdu voices.

The app never loads speech models itself; if the voice service is down, typing still works and the page says so.
"""
from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path

import httpx

VOICE_URL = os.environ.get("VOICE_URL", "http://127.0.0.1:8001")
AUDIO_DIR = Path(__file__).resolve().parent / "audio_cache"  # spoken replies, served at /api/audio/<name>
AUDIO_KEEP_HOURS = 24
AUDIO_NAME = re.compile(r"^[0-9a-f]{32}\.wav$")


class VoiceUnavailable(RuntimeError):
    """The voice service is not running or did not answer."""


def _call(method: str, path: str, **kw) -> httpx.Response:
    try:
        r = httpx.request(method, VOICE_URL + path, timeout=kw.pop("timeout", 120), **kw)
    except httpx.HTTPError as e:
        raise VoiceUnavailable(f"voice service not reachable at {VOICE_URL} ({type(e).__name__})") from e
    if r.status_code >= 400:
        try:
            detail = r.json().get("error", r.text)
        except ValueError:
            detail = r.text
        raise (ValueError if r.status_code == 400 else VoiceUnavailable)(detail[:300])
    return r


def health() -> dict | None:
    try:
        return _call("GET", "/health", timeout=3).json()
    except (VoiceUnavailable, ValueError):
        return None


def voices() -> list[dict]:
    return _call("GET", "/voices", timeout=5).json()


def transcribe(audio: bytes) -> dict:
    """Speech -> {"text", "language", "seconds"}."""
    return _call("POST", "/transcribe", content=audio).json()


# Parts of an answer a voice should not read out: markdown, source notes, file names, links, Latin-script words.
_UNSPOKEN = [re.compile(p) for p in (
    r"\[[^\]]*\]", r"\([^)]*\.(?:pdf|docx?|pptx?|xlsx?|csv|txt|md|png|jpe?g|tiff?|webp|bmp)[^)]*\)",
    r"https?://\S+", r"\S+\.(?:pdf|docx?|pptx?|xlsx?|csv|txt|md|png|jpe?g|tiff?|webp|bmp)\b",
    r"[*_#>`|]+", r"[A-Za-z][A-Za-z'\-]*")]


def speakable(text: str) -> str:
    for pattern in _UNSPOKEN:
        text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def speak(text: str, voice: str, speaker: int | None = None) -> str | None:
    """Read the Urdu part of an answer aloud; returns the audio file name, or None if there is nothing to say."""
    words = speakable(text)
    if not re.search(r"[؀-ۿ]", words):
        return None  # no Urdu script to read: the voices speak Urdu only
    wav = _call("POST", "/speak", json={"text": words, "voice": voice, "speaker": speaker}).content
    AUDIO_DIR.mkdir(exist_ok=True)
    _prune()
    name = f"{uuid.uuid4().hex}.wav"
    (AUDIO_DIR / name).write_bytes(wav)
    return name


def audio_path(name: str) -> Path | None:
    path = AUDIO_DIR / name
    return path if AUDIO_NAME.match(name) and path.is_file() else None


def _prune() -> None:
    cutoff = time.time() - AUDIO_KEEP_HOURS * 3600
    for old in AUDIO_DIR.glob("*.wav"):
        if old.stat().st_mtime < cutoff:
            old.unlink(missing_ok=True)
