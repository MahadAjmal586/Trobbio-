"""Voice service: Whisper (speech -> text) and the two fine-tuned Urdu voices (text -> speech).

    ../tts-training/.venv/bin/python voice_server.py          http://127.0.0.1:8001   (service: voice-agent)

Runs in the TTS training environment (torch, transformers, faster-whisper are already there), in its own process, so
the web app stays light and a voice problem never takes the document assistant down. Listens on this PC only.

  GET  /health                      {"ok": true, "whisper": "...", "voices": [...]}
  GET  /voices                      the voices and, for the multi-speaker one, its speakers
  POST /transcribe                  body: audio in any format ffmpeg/PyAV reads (webm, ogg, wav, mp3, m4a)
                                    -> {"text": "...", "language": "ur", "seconds": 3.2}
  POST /speak                       {"text": "...", "voice": "sunojano" | "all30h", "speaker": 23} -> audio/wav

Voices (folders in voices/: scripts/download_voices.sh fetches them from Hugging Face):
  sunojano  Suno Jano: one voice, fine-tuned on Dekho Suno Jano (~12.5 h)
  all30h    All voices: 25 voices from ~30 h of Urdu speech; pick one with "speaker"
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from transformers import VitsModel, VitsTokenizer

HERE = Path(__file__).resolve().parent
TRAINING = Path(os.environ.get("TRAINING_DIR", HERE.parent / "tts-training"))
sys.path.insert(0, str(TRAINING))
from urdu_text import for_synthesis  # noqa: E402  same number reading and alphabet the voices were trained with

HOST = os.environ.get("VOICE_HOST", "127.0.0.1")
PORT = int(os.environ.get("VOICE_PORT", 8001))
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
MAX_AUDIO_MB = 25
MAX_SPEAK_CHARS = 1500
URDU_LIKE = {"ur", "hi", "pa"}  # Whisper often labels Urdu speech as Hindi; it is then written in Urdu script

VOICES = {
    "sunojano": {"name": "Suno Jano", "description": "one voice, trained on Dekho Suno Jano (~12.5 h)"},
    "all30h": {"name": "All voices", "description": "25 voices from ~30 h of Urdu speech"},
}
DEFAULT_SPEAKER = "ZikreAhlebaita.s #0"  # most speech after Dekho Suno Jano (which has its own voice)

device = "cuda" if torch.cuda.is_available() else "cpu"
gpu = threading.Lock()  # one model call at a time: the GPU is shared with the LLM and the collectors
MODELS: dict = {}  # "whisper" -> WhisperModel, filled by load()


def speaker_list(folder: Path) -> list[dict]:
    """Speakers of a multi-speaker voice with their minutes of training speech, most first."""
    ids = json.loads((folder / "speakers.json").read_text(encoding="utf-8"))
    minutes = {}
    report = folder / "report.md"
    if report.exists():
        for line in report.read_text(encoding="utf-8").splitlines():
            if line.startswith("- ") and " clips, " in line and line.endswith(" min"):
                name, rest = line[2:].rsplit(": ", 1)
                minutes[name] = int(rest.split(", ")[1].split()[0])
    rows = [{"id": i, "name": n, "minutes": minutes.get(n)} for n, i in ids.items()]
    return sorted(rows, key=lambda r: -(r["minutes"] or 0))


def load() -> None:
    t0 = time.perf_counter()
    compute = "int8_float16" if device == "cuda" else "int8"
    MODELS["whisper"] = WhisperModel(WHISPER_MODEL, device=device, compute_type=compute)
    for key, info in VOICES.items():
        folder = HERE / "voices" / key
        model = VitsModel.from_pretrained(folder).to(device).eval()
        info.update(model=model, tokenizer=VitsTokenizer.from_pretrained(folder),
                    checkpoint=(folder / "CHECKPOINT").read_text().strip() if (folder / "CHECKPOINT").exists() else None)
        if model.config.num_speakers > 1:
            info["speakers"] = speaker_list(folder)
            info["default_speaker"] = next(s["id"] for s in info["speakers"] if s["name"] == DEFAULT_SPEAKER)
    print(f"voice service ready on {device} in {time.perf_counter() - t0:.1f} s: Whisper {WHISPER_MODEL}, "
          f"voices {', '.join(VOICES)}", flush=True)


def public_voices() -> list[dict]:
    return [{"id": k, "name": v["name"], "description": v["description"], "checkpoint": v.get("checkpoint"),
             "speakers": v.get("speakers"), "default_speaker": v.get("default_speaker")} for k, v in VOICES.items()]


def transcribe(audio: bytes) -> dict:
    whisper = MODELS["whisper"]
    with tempfile.NamedTemporaryFile(suffix=".audio") as f:  # PyAV reads the container from the file itself
        f.write(audio)
        f.flush()
        with gpu:
            _, info = whisper.transcribe(f.name, beam_size=1)  # language detection only (segments are lazy)
            language = "ur" if info.language in URDU_LIKE else info.language
            segments, info = whisper.transcribe(f.name, language=language, beam_size=5, vad_filter=True,
                                                condition_on_previous_text=False)
            text = " ".join(s.text.strip() for s in segments).strip()
    return {"text": text, "language": language, "seconds": round(info.duration, 2)}


def speak(text: str, voice: str, speaker: int | None) -> bytes:
    info = VOICES[voice]
    model, tokenizer = info["model"], info["tokenizer"]
    words = for_synthesis(text)
    if not words.strip():
        raise ValueError("nothing to say: the voices speak Urdu script only")
    kwargs = {}
    if model.config.num_speakers > 1:
        sid = info["default_speaker"] if speaker is None else int(speaker)
        if not 0 <= sid < model.config.num_speakers:
            raise ValueError(f"speaker must be 0..{model.config.num_speakers - 1}")
        kwargs["speaker_id"] = sid
    inputs = tokenizer(words, return_tensors="pt").to(device)
    with gpu, torch.no_grad():
        wave = model(**inputs, **kwargs).waveform[0].cpu().numpy()
    out = io.BytesIO()
    sf.write(out, np.clip(wave, -1, 1), model.config.sampling_rate, format="WAV", subtype="PCM_16")
    return out.getvalue()


class Handler(BaseHTTPRequestHandler):
    server_version = "voice-agent/1"

    def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data) -> None:
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _body(self) -> bytes:
        size = int(self.headers.get("Content-Length") or 0)
        if size > MAX_AUDIO_MB * 1024 * 1024:
            raise ValueError(f"request larger than {MAX_AUDIO_MB} MB")
        return self.rfile.read(size)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"ok": True, "device": device, "whisper": WHISPER_MODEL, "voices": list(VOICES)})
        if self.path == "/voices":
            return self._json(200, public_voices())
        self._json(404, {"error": "not found"})

    def do_POST(self):
        try:
            if self.path == "/transcribe":
                audio = self._body()
                if not audio:
                    raise ValueError("empty audio")
                return self._json(200, transcribe(audio))
            if self.path == "/speak":
                req = json.loads(self._body() or b"{}")
                text, voice = (req.get("text") or "")[:MAX_SPEAK_CHARS], req.get("voice")
                if voice not in VOICES:
                    raise ValueError(f"voice must be one of {', '.join(VOICES)}")
                return self._send(200, speak(text, voice, req.get("speaker")), "audio/wav")
            self._json(404, {"error": "not found"})
        except ValueError as e:
            self._json(400, {"error": str(e)})
        except Exception as e:  # a bad file or a model error answers the request instead of killing the server
            self._json(500, {"error": f"{type(e).__name__}: {e}"[:300]})

    def log_message(self, fmt, *args):  # one short line per request
        print(f"{self.address_string()} {fmt % args}", flush=True)


if __name__ == "__main__":
    load()
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
