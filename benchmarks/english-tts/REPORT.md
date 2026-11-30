# English TTS Benchmark Report

**Date of run:** 2026-10-17. **Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM).
**Corpus:** 42 finance-focused items (16 finance, 12 tongue twisters, 12 edge cases, 2 long paragraphs).
**Protocol:** each item × 3 repeats × 2 input modes (`raw`, the text exactly as a finance system emits it, e.g. `$4,582.37`;
`spoken`, a hand-normalized reading). Text is synthesized one sentence at a time, the way it would be streamed.
Source data: `results/tts_runs.jsonl` (504 clips + 2 load records).

## Coverage

| Model | Params | Clips | Status |
|---|---|---|---|
| Kokoro (`af_heart` voice) | 82M | 252 / 252 | ✅ complete |
| Chatterbox-Turbo | 350M | 252 / 252 | ✅ complete |
| Chatterbox | 500M | 0 / 252 | ❌ **not benchmarked.** No records or log entries. It was either not run or did not fit in 4 GB |
| Whisper round-trip accuracy (`score_asr.py`) | n/a | 0 | ❌ **not run**: `results/asr_scores.jsonl` does not exist |

Because of the last row, this report covers **latency and resources only**. WER and digit accuracy are still pending (see *Next steps*).

## Headline numbers

| Metric | Kokoro | Chatterbox-Turbo |
|---|---|---|
| Model load time | 18.4 s | 29.9 s |
| Cold first call | 1.93 s | 2.58 s |
| Synthesis time per item: p50 (raw) | **0.37 s** | 4.36 s |
| Synthesis time per item: p95 (raw) | **0.54 s** | 7.28 s |
| Synthesis time per item: max (raw) | 2.12 s | 24.02 s |
| Time to first audio: p50 (raw) | **0.36 s** | 4.32 s |
| Time to first audio: p95 (raw) | **0.46 s** | 5.73 s |
| Real-time factor, mean (raw) | **0.050** (20× faster than real time) | 0.714 (1.4× faster than real time) |
| Real-time factor, p95 / max (raw) | 0.064 / 0.086 | 0.851 / **1.068** |
| Throughput (raw, chars/s) | 175 | 15 |
| Peak VRAM allocated / reserved | **0.81 / 1.03 GB** | 3.09 / 3.71 GB |
| Peak process RSS | 1.99 GB | 5.39 GB |
| Deterministic across repeats | Yes (identical clip lengths) | No (±0.7 s per item on average) |

`spoken` mode gives almost the same latency (Kokoro p95 0.52 s, Turbo p95 7.59 s), so normalization costs nothing at synthesis time.

## Latency by category (raw input)

| Category | Avg chars | Kokoro p50 / p95 | Turbo p50 / p95 | Kokoro TTFA p95 | Turbo TTFA p95 |
|---|---|---|---|---|---|
| finance | 65 | 0.38 / 0.51 s | 4.25 / 5.52 s | 0.50 s | 5.52 s |
| tongue_twister | 70 | 0.34 / 0.41 s | 4.12 / 5.14 s | 0.41 s | 5.14 s |
| edge_case | 62 | 0.40 / 0.46 s | 4.72 / 6.35 s | 0.46 s | 6.35 s |
| long_paragraph | 292 | 1.65 / 2.08 s | 19.86 / 23.41 s | 0.28 s | 3.15 s |

Sentence-level streaming keeps time-to-first-audio flat as input grows. Total time grows linearly with length.

## Early accuracy signal (proxy only, not a substitute for WER)

When I compared clip length between `raw` and `spoken` versions of the same item, some sentences came out much shorter
from raw text. That usually means the model skipped or compressed digits or symbols:

| Model | raw ÷ spoken audio length, mean | worst |
|---|---|---|
| Kokoro | 1.00 | 0.81: E03 IBAN `PK36 SCBL 0000 0011 2345 6702` |
| Chatterbox-Turbo | 0.94 | 0.61: E03 IBAN; also E01 `-$1,250.00 → +$3,400.50` (0.71), E05 `$45.6M` / `EBITDA` (0.73) |

Chatterbox-Turbo appears to drop content on raw finance text more often than Kokoro, and it varies from repeat to repeat.
Only the Whisper scoring can confirm this.

## Findings

1. **Kokoro is the only model that fits a real-time voice budget on this GPU.** Its p95 first audio is 0.46 s, it needs about 1 GB of VRAM,
   and it runs about 20× faster than real time. This leaves headroom for an LLM and an embedder on a shared GPU.
2. **Chatterbox-Turbo is too slow for interactive use here.** It takes over 4 s before the first audio and occasionally runs slower than
   real time (RTF > 1.0), so streamed playback would stall. It uses about 3.7 GB, almost the whole 4 GB card.
3. **Chatterbox (500M) has no data.** Given that Turbo already peaks at 3.7 GB, the full model most likely cannot run on a 4 GB card.
   It needs to be tested on a larger GPU or recorded as an OOM result.
4. **Accuracy is unmeasured.** The duration proxy points to IBANs, signed amounts and abbreviations (`M`, `EBITDA`) as the risky inputs.
   This favours putting a text normalizer in front of either model.

## Next steps

1. Run `score_asr.py` (faster-whisper large-v3-turbo) to produce `results/asr_scores.jsonl`.
2. Run `make_report.py` to get the WER, digit-error and per-category accuracy CSVs and charts.
3. Re-run `run_tts_bench.py --models chatterbox` and record either its results or the OOM.
4. Update this report with the accuracy tables.
