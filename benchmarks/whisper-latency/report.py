"""Builds REPORT.md from results/*.json (run by run_all.sh; needs only the standard library)."""
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = {"en": "English", "ur": "Urdu"}


def ms(s):
    return f"{s * 1000:.0f} ms"


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def main():
    res = HERE / "results"
    tts = {d["lang"]: d for d in (json.loads(f.read_text()) for f in sorted(res.glob("tts_*.json")))}
    stt_files = sorted(res.glob("stt_*.json"), key=lambda f: f.stat().st_mtime)
    if not stt_files:
        sys.exit("no STT results")
    stt = json.loads(stt_files[-1].read_text())
    L = [f"# Whisper + TTS timing — {datetime.now():%d %b %Y, %I:%M %p}", ""]
    L += [f"STT: faster-whisper `{stt['model']}` on **{stt['device']}** ({stt['compute_type']}, beam {stt['beam']}), "
          f"loaded in {stt['load_s']:.1f} s.  "]
    for lang, t in tts.items():
        vram = f", peak VRAM {t['peak_vram_mb']:.0f} MB" if t.get("peak_vram_mb") else ""
        L += [f"TTS {NAME[lang]}: `{t['engine']}` on **{t['device']}**, loaded in {t['load_s']:.1f} s{vram}.  "]
    L += ["", "Times are medians of repeated runs, after a warm-up call; model loading is a one-off cost and is not "
          "included. RTF = processing time / audio length (below 1 = faster than real time).", ""]

    # Summary
    L += ["## Summary: time from the user to the reply (no LLM in between)", "",
          "| Language | Setting | Speech → text ready | Text → first reply audio | Total |", "|---|---|---:|---:|---:|"]
    for lang in tts:
        cl = [c for c in stt["clips"] if c["lang"] == lang and "synthetic" in c["source"]]
        rows = tts[lang]["sentences"]
        s_stt = med(c["sentence"]["proc_s"] for c in cl)
        s_tts = med(r["sentence"]["gen_s"] for r in rows)
        w_stt = med(c["word"]["wait_after_speech_s"] for c in cl)
        w_tts = med(r["words"][0]["gen_s"] for r in rows)
        if s_stt is not None:
            L += [f"| {NAME[lang]} | whole sentence | {ms(s_stt)} | {ms(s_tts)} | **{ms(s_stt + s_tts)}** |",
                  f"| {NAME[lang]} | word by word | {ms(w_stt)} | {ms(w_tts)} | **{ms(w_stt + w_tts)}** |"]
    L += ["", "- *Speech → text ready*: whole sentence = transcribe once after the user stops talking; word by word = "
          "how far the live transcript is behind when the user stops (it has to catch up first).",
          "- *Text → first reply audio*: whole sentence = synthesize the full sentence; word by word = synthesize the "
          "first word alone.", ""]

    # TTS
    for lang, t in tts.items():
        L += [f"## Text to speech — {NAME[lang]} ({t['engine']})", "",
              "| # | Words | Audio | Whole sentence | RTF | Word by word: avg / slowest word | Word by word: all words |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
        for i, r in enumerate(t["sentences"], 1):
            s, w = r["sentence"], [x["gen_s"] for x in r["words"]]
            L += [f"| {i} | {len(w)} | {s['audio_s']:.2f} s | {ms(s['gen_s'])} | {s['gen_s'] / s['audio_s']:.3f} | "
                  f"{ms(statistics.mean(w))} / {ms(max(w))} | {ms(sum(w))} |"]
        gone = sorted({c for r in t["sentences"] for c in r["dropped_chars"]})
        if gone:
            L += ["", f"Characters the model ignored: {' '.join(gone)}"]
        L += ["", f"Listen: `audio/{lang}_N.wav` (whole sentence) vs `audio/{lang}_N_words.wav` (word by word).", ""]

    # STT
    for lang in ("en", "ur"):
        cl = [c for c in stt["clips"] if c["lang"] == lang]
        if not cl:
            continue
        L += [f"## Speech to text — {NAME[lang]}", "",
              "| Audio | Source | Whole sentence | RTF | Word errors | Word by word: avg call | Behind at end | "
              "Most behind |", "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for c in cl:
            s, st = c["sentence"], c["word"]["steps"]
            w = "—" if s["wer"] is None else f"{s['wer'] * 100:.0f}%"
            L += [f"| {c['audio_s']:.2f} s | {c['source']} | {ms(s['proc_s'])} | {s['rtf']:.3f} | {w} | "
                  f"{ms(statistics.mean(x['proc_s'] for x in st))} | {ms(c['word']['wait_after_speech_s'])} | "
                  f"{ms(max(x['lag_s'] for x in st))} |"]
        L += ["", "| Said | Whisper heard (whole sentence) |", "|---|---|"]
        L += [f"| {c['text'][:120]} | {c['sentence']['hyp'][:120]} |" for c in cl]
        L += [""]

    (HERE / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
