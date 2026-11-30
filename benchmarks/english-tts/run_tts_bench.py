"""Finance-focused TTS benchmark: Kokoro, Chatterbox-Turbo, Chatterbox on GPU.

For every corpus item, each model synthesizes two inputs:
  raw    - the text exactly as a finance system would emit it ($4,582.37, 12.5%, ...)
  spoken - a hand-normalized reading ("four thousand five hundred eighty-two dollars ...")
so we can separate "can the model read digits itself" from "voice quality given clean text".

Text is synthesized sentence by sentence (the realistic streaming pattern), so
ttfa_s = time until the first sentence's audio is ready and gen_s = total time.

Results are appended to results/tts_runs.jsonl; re-running skips finished entries.

Usage:
    ../.venv/bin/python run_tts_bench.py --models all --repeats 3
"""

import argparse
import gc
import json
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from tts_test import MODELS, load, require_gpu, synthesize  # noqa: E402

CORPUS = HERE / "corpus.json"
AUDIO_DIR = HERE / "audio"
RESULTS = HERE / "results" / "tts_runs.jsonl"
MODES = ["raw", "spoken"]
KOKORO_VOICE = "af_heart"
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_SPLIT.split(text.strip()) if s]


def done_keys() -> set[tuple]:
    if not RESULTS.exists():
        return set()
    with RESULTS.open() as f:
        return {(r["model"], r["mode"], r["id"], r["rep"]) for r in map(json.loads, f)}


def timed_synth(name, model, text):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    parts, ttfa = [], None
    for sent in sentences(text):
        wav, sr = synthesize(name, model, sent, None, KOKORO_VOICE)
        torch.cuda.synchronize()
        if ttfa is None:
            ttfa = time.perf_counter() - t0
        parts.append(wav)
    gen_s = time.perf_counter() - t0
    return np.concatenate(parts).astype(np.float32), sr, ttfa, gen_s


def bench_model(name, corpus, repeats, device, done, out):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model = load(name, device)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0

    torch.manual_seed(0)
    t0 = time.perf_counter()
    synthesize(name, model, "Warm up.", None, KOKORO_VOICE)
    torch.cuda.synchronize()
    cold_s = time.perf_counter() - t0
    out.write(json.dumps({"model": name, "mode": "_meta", "id": "_load", "rep": 0,
                          "load_s": load_s, "cold_first_call_s": cold_s}) + "\n")
    out.flush()
    print(f"[{name}] load {load_s:.1f}s, cold first call {cold_s:.2f}s", flush=True)

    for mode in MODES:
        for rep in range(repeats):
            for item in corpus:
                key = (name, mode, item["id"], rep)
                if key in done:
                    continue
                text = item["text"] if mode == "raw" else item["spoken"]
                torch.manual_seed(1000 * rep + 7)
                wav, sr, ttfa, gen_s = timed_synth(name, model, text)
                path = AUDIO_DIR / name / mode / f"{item['id']}_r{rep}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, wav, sr)
                audio_s = len(wav) / sr
                rec = {
                    "model": name, "mode": mode, "id": item["id"], "rep": rep,
                    "category": item["category"], "chars": len(text),
                    "n_sentences": len(sentences(text)),
                    "gen_s": gen_s, "ttfa_s": ttfa, "audio_s": audio_s,
                    "rtf": gen_s / audio_s if audio_s else None,
                    "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
                    "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
                    "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                    "sr": sr, "wav": str(path.relative_to(HERE)),
                }
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(f"[{name}/{mode}/r{rep}] {item['id']}: gen {gen_s:.2f}s "
                      f"ttfa {ttfa:.2f}s audio {audio_s:.2f}s RTF {rec['rtf']:.2f}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="all", help="comma list or 'all'")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    device = require_gpu()
    names = MODELS if args.models == "all" else args.models.split(",")
    corpus = json.loads(CORPUS.read_text())
    RESULTS.parent.mkdir(exist_ok=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | items: {len(corpus)} | repeats: {args.repeats}")

    done = done_keys()
    with RESULTS.open("a") as out:
        for name in names:
            try:
                bench_model(name, corpus, args.repeats, device, done, out)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[{name}] CUDA out of memory - skipped", flush=True)


if __name__ == "__main__":
    main()
