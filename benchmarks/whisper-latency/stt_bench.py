"""Speech-to-text timing with faster-whisper (English + Urdu), in two settings:

  sentence  the speaker finishes, then the whole recording is transcribed once
  word      live transcription: each time another word has been spoken, everything heard so far is transcribed
            again (how Whisper is normally streamed). Calls run one after another, so if a call is slower than the
            speaker, the next word waits; "lag" is how far behind the speaker the text is when each word appears.

Audio: the sentence wavs from tts_bench.py, real Urdu clips from the voice collector (--real N), and any
inputs/<en|ur>_<name>.wav you add (with an optional <same name>.txt holding what was said).
Writes results/stt_<model>_<device>.json. Model loading and a warm-up call are not part of the per-clip numbers.
"""
import argparse
import json
import statistics
import time
import unicodedata
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel, decode_audio

HERE = Path(__file__).resolve().parent
COLLECTOR = HERE.parents[1] / "data-collector"
SR = 16000
TAIL_S = 0.15  # audio kept after a word's end before transcribing, as a live system would wait a moment


def norm_words(text):
    keep = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text.lower())
    return keep.split()


def wer(ref, hyp):
    r, h = norm_words(ref), norm_words(hyp)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(h)] / max(len(r), 1)


def clips(real):
    found = []
    for f in sorted((HERE / "results").glob("tts_*.json")):
        res = json.loads(f.read_text())
        found += [{"source": f"{res['engine']} (synthetic)", "lang": res["lang"], "text": s["text"],
                   "wav": HERE / s["sentence"]["wav"]} for s in res["sentences"]]
    if real:
        rows = []
        for m in sorted(COLLECTOR.glob("dataset*/manifest.jsonl")):
            for line in m.open():
                r = json.loads(line)
                if r.get("status") == "accepted" and r.get("language") == "ur" and 8 <= r["end"] - r["start"] <= 15:
                    rows.append((r["voice_db"], m.parent / r["wav"], r["text"]))
        rows.sort(reverse=True)
        found += [{"source": "voice collector (real speech)", "lang": "ur", "text": t, "wav": w}
                  for _, w, t in rows[:real]]
    for w in sorted((HERE / "inputs").glob("*.wav")):
        lang = w.stem.split("_")[0]
        if lang in ("en", "ur"):
            txt = w.with_suffix(".txt")
            found.append({"source": "inputs/ (your recording)", "lang": lang,
                          "text": txt.read_text().strip() if txt.exists() else "", "wav": w})
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3-turbo", help="faster-whisper model (large-v3-turbo, medium, small...)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3, help="timings per clip in sentence mode; median reported")
    ap.add_argument("--real", type=int, default=2, help="real Urdu clips to take from the voice collector")
    args = ap.parse_args()
    compute = "int8_float16" if args.device == "cuda" else "int8"

    t0 = time.perf_counter()
    model = WhisperModel(args.model, device=args.device, compute_type=compute)
    load_s = time.perf_counter() - t0

    def transcribe(audio, lang, **kw):
        segs, _ = model.transcribe(audio, language=lang, beam_size=args.beam, vad_filter=False,
                                   condition_on_previous_text=False, **kw)
        segs = list(segs)  # the generator does the actual decoding
        return segs, "".join(s.text for s in segs).strip()

    def timed(audio, lang):
        t0 = time.perf_counter()
        _, text = transcribe(audio, lang, without_timestamps=True)
        return text, time.perf_counter() - t0

    items = clips(args.real)
    if not items:
        raise SystemExit("no audio: run the TTS step first (run_all.sh) or put wavs in inputs/")
    t0 = time.perf_counter()
    timed(np.zeros(SR, np.float32), "en")
    timed(decode_audio(str(items[0]["wav"]), sampling_rate=SR), items[0]["lang"])
    warm_s = time.perf_counter() - t0

    rows = []
    for it in items:
        audio = decode_audio(str(it["wav"]), sampling_rate=SR)
        dur = len(audio) / SR
        runs = [timed(audio, it["lang"]) for _ in range(args.repeats)]
        hyp, sent_s = runs[0][0], statistics.median(t for _, t in runs)

        # Word mode: find when each word ends (untimed), then replay the speech word by word.
        segs, _ = transcribe(audio, it["lang"], word_timestamps=True)
        ends = [w.end for s in segs for w in (s.words or [])] or list(np.linspace(dur / 4, dur, 4))
        steps, finish = [], 0.0
        for end in ends:
            buf = audio[: int(min(end + TAIL_S, dur) * SR)]
            text, proc = timed(buf, it["lang"])
            start = max(end, finish)  # cannot start before the word is spoken or before the previous call is done
            finish = start + proc
            steps.append({"word_end_s": end, "proc_s": proc, "lag_s": finish - end, "text": text})

        rows.append({**it, "wav": str(Path(it["wav"]).relative_to(HERE.parent)), "audio_s": dur,
                     "sentence": {"proc_s": sent_s, "rtf": sent_s / dur, "hyp": hyp,
                                  "wer": wer(it["text"], hyp) if it["text"] else None},
                     "word": {"steps": steps, "final_text": steps[-1]["text"] if steps else "",
                              "wait_after_speech_s": steps[-1]["lag_s"] if steps else None}})
        print(f"[whisper {it['lang']}] {dur:5.2f}s audio | sentence {sent_s:.3f}s | word mode {len(steps)} steps, "
              f"text {rows[-1]['word']['wait_after_speech_s']:.2f}s behind at the end | {hyp[:60]}", flush=True)

    out = {"model": args.model, "device": args.device, "compute_type": compute, "beam": args.beam,
           "load_s": load_s, "warmup_s": warm_s, "repeats": args.repeats, "clips": rows}
    (HERE / "results" / f"stt_{args.model}_{args.device}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
