"""Text-to-speech timing for Kokoro (English) and MMS (Urdu), in two settings:

  sentence  the whole sentence is synthesized once it has been typed
  word      each word is synthesized on its own as soon as it is typed

Not installed in wisper/.venv: run_all.sh starts this script with the engine's own venv
  kokoro -> "english tts/.venv"     mms -> project root .venv

Writes results/tts_<engine>.json and the generated audio to audio/ (STT later transcribes the sentence wavs).
Model loading and a warm-up call are timed separately and are not part of the per-sentence numbers.
"""
import argparse
import json
import statistics
import time
import wave
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LANG = {"kokoro": "en", "mms": "ur"}
WORD_GAP_S = 0.08  # silence put between words when the word-by-word audio is joined, so you can listen to it


class Kokoro:
    sr = 24000

    def __init__(self, device, voice):
        from kokoro import KPipeline

        self.pipe, self.voice = KPipeline(lang_code="a", device=device), voice

    def __call__(self, text):
        chunks = [audio for _, _, audio in self.pipe(text, voice=self.voice)]
        return torch.cat(chunks).cpu().numpy() if chunks else np.zeros(0, np.float32)

    def dropped(self, text):
        return []


class MMS:
    MODEL = "facebook/mms-tts-urd-script_arabic"

    def __init__(self, device, voice):
        from transformers import VitsModel, VitsTokenizer

        self.tok = VitsTokenizer.from_pretrained(self.MODEL)
        self.model = VitsModel.from_pretrained(self.MODEL).to(device).eval()
        self.sr, self.device, self.vocab = self.model.config.sampling_rate, device, set(self.tok.get_vocab())

    def __call__(self, text):
        ids = self.tok(text, return_tensors="pt").to(self.device)
        if ids["input_ids"].shape[-1] == 0:
            return np.zeros(0, np.float32)
        with torch.inference_mode():
            return self.model(**ids).waveform[0].float().cpu().numpy()

    def dropped(self, text):
        """Characters MMS silently ignores (not in its vocabulary)."""
        return sorted({c for c in text if c not in self.vocab and not c.isspace()})


def write_wav(path, audio, sr):
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr), w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=list(LANG), required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--voice", default="af_heart", help="Kokoro voice")
    ap.add_argument("--repeats", type=int, default=3, help="timings per sentence; the median is reported")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available (run through run_all.sh, which uses optirun)")
    lang = LANG[args.engine]
    sentences = json.loads((HERE / "sentences.json").read_text())[lang]
    (HERE / "audio").mkdir(exist_ok=True), (HERE / "results").mkdir(exist_ok=True)

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    def timed(fn, *a):
        sync()
        t0 = time.perf_counter()
        out = fn(*a)
        sync()
        return out, time.perf_counter() - t0

    torch.manual_seed(0)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tts, load_s = timed({"kokoro": Kokoro, "mms": MMS}[args.engine], args.device, args.voice)
    _, warm_s = timed(tts, sentences[0])
    timed(tts, "test")

    rows = []
    for i, text in enumerate(sentences, 1):
        runs = [timed(tts, text) for _ in range(args.repeats)]
        audio = runs[0][0]
        write_wav(HERE / "audio" / f"{lang}_{i}.wav", audio, tts.sr)
        sent = {"gen_s": statistics.median(t for _, t in runs), "audio_s": len(audio) / tts.sr,
                "wav": f"audio/{lang}_{i}.wav"}

        words, pieces = [], []
        for w in text.split():
            times = [timed(tts, w) for _ in range(args.repeats)]
            a = times[0][0]
            words.append({"word": w, "gen_s": statistics.median(t for _, t in times), "audio_s": len(a) / tts.sr})
            pieces += [a, np.zeros(int(WORD_GAP_S * tts.sr), np.float32)]
        write_wav(HERE / "audio" / f"{lang}_{i}_words.wav", np.concatenate(pieces), tts.sr)
        rows.append({"text": text, "sentence": sent, "words": words, "words_wav": f"audio/{lang}_{i}_words.wav",
                     "dropped_chars": tts.dropped(text)})
        print(f"[{args.engine}] {i}: sentence {sent['gen_s']:.3f}s for {sent['audio_s']:.2f}s audio | "
              f"words {sum(w['gen_s'] for w in words):.3f}s total over {len(words)} words", flush=True)

    out = {"engine": args.engine, "lang": lang, "device": args.device, "load_s": load_s, "first_call_s": warm_s,
           "repeats": args.repeats, "sample_rate": tts.sr,
           "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else None,
           "sentences": rows}
    (HERE / "results" / f"tts_{args.engine}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
