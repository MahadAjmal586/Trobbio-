"""Round-trip intelligibility scoring: transcribe every benchmark wav with Whisper
and compare against the hand-written spoken reference of each corpus item.

Metrics per clip (both sides pass through Whisper's EnglishTextNormalizer, so
"four thousand five hundred eighty-two dollars" and "$4,582.37" compare equal):
  wer          - word error rate on normalized text
  digit_er     - character edit distance between the digit sequences, / ref digits
  digits_exact - every digit of the reference spoken in the right order

Runs in its own venv (faster-whisper + jiwer + regex), separate from the TTS venv.

Usage:
    <asr-venv>/bin/python score_asr.py --device cuda
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import jiwer
from faster_whisper import WhisperModel

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from english_normalizer import EnglishTextNormalizer  # noqa: E402  (copied from transformers)

RUNS = HERE / "results" / "tts_runs.jsonl"
OUT = HERE / "results" / "asr_scores.jsonl"
NORM = EnglishTextNormalizer({})


def digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--model", default="large-v3-turbo")
    args = p.parse_args()

    corpus = {c["id"]: c for c in json.loads((HERE / "corpus.json").read_text())}
    runs = [r for r in map(json.loads, RUNS.open()) if r["mode"] != "_meta"]
    done = set()
    if OUT.exists():
        done = {r["wav"] for r in map(json.loads, OUT.open())}

    compute = "float16" if args.device == "cuda" else "int8"
    asr = WhisperModel(args.model, device=args.device, compute_type=compute)
    with OUT.open("a") as out:
        for i, r in enumerate(runs):
            if r["wav"] in done:
                continue
            t0 = time.perf_counter()
            segs, _ = asr.transcribe(str(HERE / r["wav"]), language="en", beam_size=5,
                                     condition_on_previous_text=False, vad_filter=False)
            hyp = " ".join(s.text.strip() for s in segs)
            ref_n = NORM(corpus[r["id"]]["spoken"])
            hyp_n = NORM(hyp)
            rd, hd = digits(ref_n), digits(hyp_n)
            rec = {
                "model": r["model"], "mode": r["mode"], "id": r["id"], "rep": r["rep"],
                "wav": r["wav"], "hyp": hyp, "ref_norm": ref_n, "hyp_norm": hyp_n,
                "wer": jiwer.wer(ref_n, hyp_n) if hyp_n else 1.0,
                "digit_er": edit_distance(rd, hd) / len(rd) if rd else 0.0,
                "digits_exact": rd == hd,
                "asr_s": time.perf_counter() - t0,
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if i % 25 == 0:
                print(f"{i}/{len(runs)} {r['model']}/{r['mode']} {r['id']} wer={rec['wer']:.2f} "
                      f"der={rec['digit_er']:.2f}", flush=True)


if __name__ == "__main__":
    main()
