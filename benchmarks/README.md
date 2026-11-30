# Benchmarks

Measurements that informed the model choices. Each folder has the script, its input corpus and the resulting
`REPORT.md`; generated audio and raw results are not in git (re-run to reproduce).

| Folder | Measures | Result in short |
|---|---|---|
| [`whisper-latency/`](whisper-latency/REPORT.md) | Whisper large-v3-turbo (speech → text) and Kokoro / MMS (text → speech), whole sentence vs word by word | ~0.7 s from the end of speech to the first reply audio on an RTX A4000, Urdu and English |
| [`urdu-tts/`](urdu-tts/REPORT.md) | MMS Urdu and two community fine-tunes: latency, real-time factor, VRAM, numbers and edge cases | all three are 36 M-parameter VITS models, 14–20× faster than real time, 0.25 GB VRAM |
| [`english-tts/`](english-tts/REPORT.md) | Kokoro vs Chatterbox(-Turbo): latency, VRAM, quality proxies | only Kokoro fits a real-time budget (0.46 s p95 first audio, ~1 GB VRAM) |

The Urdu and English TTS benchmarks were run on a laptop (RTX 2050, 4 GB); the Whisper benchmark on the lab PC.
`whisper-latency/run_all.sh` expects a `.venv` in each benchmark folder (see the script header).
