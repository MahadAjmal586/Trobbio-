# Urdu TTS Benchmark Report

**Date of run:** 2026-10-21. **Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM).
**Corpus (`corpus.json`):** 8 items, 2 per type, using the same four types as the English benchmark: finance, tongue_twister,
edge_case and long_paragraph.
**Protocol:** the same as `english tts/benchmark`. Each item × 3 repeats × 2 input modes:
- `raw`: text as a system would emit it, e.g. `4,582 روپے`, `12.5%`, `15/03/2026`, `ATM card`.
- `spoken`: the same sentence written out in Urdu words, e.g. `چار ہزار پانچ سو بیاسی روپے`.

Text is synthesized one sentence at a time. TTFA is the time until the first sentence's audio is ready.
Source data: `results/tts_runs.jsonl` (144 clips + 3 load records). Audio: `audio/<model>/<mode>/`.

## Models

All three are MMS/VITS checkpoints with 36.3M parameters and an identical 58-symbol character vocab:

| Model | HF repo | Clips |
|---|---|---|
| mms_original | `facebook/mms-tts-urd-script_arabic` | 48 / 48 ✅ |
| mms_hamza | `hamza-amin/mms-tts-urd-fine-tuned` | 48 / 48 ✅ |
| mms_zia | `muhammadsaadgondal/mms-tts-urdu-finetune-zia-saab` | 48 / 48 ✅ |

## Headline numbers (raw input)

| Metric | mms_original | mms_hamza | mms_zia |
|---|---|---|---|
| Model load time | 2.9 s | 2.7 s | 2.7 s |
| Cold first call | 4.51 s * | 0.39 s | 0.24 s |
| Time to first audio: p50 | 0.26 s | 0.28 s | 0.26 s |
| Time to first audio: p95 | 0.63 s | 0.43 s | 0.42 s |
| Synthesis time per item: p50 | 0.27 s | 0.31 s | 0.30 s |
| Synthesis time per item: p95 † | 1.40 s | 1.24 s | 1.24 s |
| Real-time factor, mean | 0.071 (14× faster than real time) | 0.051 (20×) | 0.056 (18×) |
| Peak VRAM allocated / reserved | **0.25 / 0.32 GB** | 0.26 / 0.43 GB | 0.26 / 0.39 GB |
| Peak process RSS | 1.67 GB | 1.83 GB | 1.92 GB |
| Average spoken-clip length | 9.6 s | **11.9 s** (slowest speaker) | 10.8 s |

\* mms_original ran first, so its cold call also paid for CUDA start-up. The first two raw clips were slower for the same reason,
which also pushes up its p95.
† The total-time p95 is set by the two long paragraphs, which are 25% of this small corpus. In the English corpus they were 5%.
Compare by category instead (below).

With `spoken` input, all three models answer within 0.32–0.42 s (p95 TTFA).

## Latency by category (raw input, p50 / p95)

| Category | mms_original | mms_hamza | mms_zia |
|---|---|---|---|
| finance | 0.31 / 0.81 s | 0.28 / 0.37 s | 0.26 / 0.32 s |
| tongue_twister | 0.23 / 0.31 s | 0.31 / 0.36 s | 0.26 / 0.32 s |
| edge_case | 0.24 / 0.35 s | 0.25 / 0.39 s | 0.23 / 0.52 s |
| long_paragraph (~25 s of audio) | 1.05 / 1.70 s | 1.09 / 1.34 s | 1.17 / 1.35 s |

For long paragraphs the first audio still arrives in about 0.4 s, because the first sentence plays while the rest is generated.

## Raw vs spoken: the big difference for Urdu

For English, raw and spoken differed little. **For Urdu the difference is large.** Raw clips are 12–15% shorter on average,
and up to 43% shorter on single items:

| Item | Raw input | raw ÷ spoken length (orig / hamza / zia) | What happens |
|---|---|---|---|
| UE02 | `میرا ATM card block ہو گیا ہے، please مدد کریں۔` | **0.57 / 0.63 / 0.63** | The vocab has **no Latin letters**, so `ATM card block … please` is **silently deleted**. The listener hears «میرا ہو گیا ہے مدد کریں». |
| UF01 | `4,582 روپے` | **0.68 / 0.65 / 0.72** | Digits are in the vocab, but the model has no rule to say them as «چار ہزار پانچ سو بیاسی». The amount comes out as a short mumble. |
| UF02 | `12.5% … 11%` | 0.91 / 0.78 / 0.81 | `%` and `.` are deleted, so «فیصد» is never said. |
| UE01 | `15/03/2026 … 9:30` | 0.89 / 0.85 / 0.96 | `/` and `:` are deleted, so the digits run together as one string. |
| UL01 / UL02 | `37%`, `50,000`, `111-222-333` | 0.92–0.96 | Same problems, diluted by the surrounding Urdu text. |
| UT01 / UT02 | pure Urdu (UT02 has `44`) | 1.00–1.12 | No loss on Urdu words. |

Characters the tokenizer drops in **every** mode include `۔ ، ؟` (Urdu punctuation) and `ً` (tanween, as in تقریباً). Sentences are
already split before synthesis, so this mainly costs comma pauses, not words.

*The length ratio is a proxy. No speech recognizer has scored these clips, so listen to `audio/*/raw/UF01_r0.wav` and
`audio/*/raw/UE02_r0.wav` against their `spoken/` versions to confirm.*

## Findings

1. **All three Urdu models are fast and light enough for real-time use on this GPU.** First audio arrives in under 0.45 s
   (p95, excluding mms_original's cold start). They run 14–20× faster than real time and use about 0.3–0.4 GB VRAM, roughly a third of
   Kokoro's and a tenth of Chatterbox-Turbo's.
2. **Speed does not separate the three.** They share the same architecture and size, so differences are within noise for 24 clips per mode.
   The choice between them must come from listening quality. mms_hamza speaks noticeably slower: its clips are about 24% longer than mms_original's.
3. **Raw text is not usable with any of them.** English words disappear without any error, and numbers, percentages, dates and phone numbers are lost
   or garbled. **An Urdu text normalizer that writes numbers out as Urdu words and transliterates English words into Urdu script is required
   before TTS.** This matters most for the code-mixed (`mixed`) language case in the orchestrator, because English words are exactly what gets deleted.

## Limits of this run

- The corpus is small on purpose (2 items per type), so p95 values come from 24 samples and are rough.
- No speech-recognizer accuracy scoring was done, and voice quality and pronunciation have not been rated by a listener.

## Reproduce

```bash
cd "urdu llm/benchmark"
HF_HUB_OFFLINE=1 "../../english tts/.venv/bin/python" run_tts_bench.py --models all --repeats 3
```
