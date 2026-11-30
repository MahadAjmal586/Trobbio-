# Trobbio: a local Urdu voice and document assistant

A privacy-preserving assistant that runs entirely on local GPUs. You upload documents (scanned or digital), ask
questions by typing or speaking, and get answers drawn from your documents with file and page cited. Answers can be
read aloud in Urdu by voices fine-tuned for this project. No data leaves the machine: the LLM, embeddings, OCR, speech
recognition and speech synthesis all run locally.

```
                 ┌──────────────────────── assistant/ (document assistant, port 8000) ─────────────────────────┐
 browser ──────▶ │ app.py ──▶ agent.py: LangGraph orchestrator   START ─▶ listen? ─▶ answer ─▶ speak? ─▶ END      │
 (type / speak)  │                                               │          │           │                     │
                 │   voice_server.py (port 8001) ◀───────────────┘ Whisper  │           └ Urdu voice (VITS)   │
                 │   documents.py: OCR (PP-StructureV3) + SQLite + Chroma ◀─┘ qwen2.5:7b via Ollama            │
                 └─────────────────────────────────────────────────────────────────────────────────────────────┘
                                                           ▲ the voices
 data-collector/ ──Urdu speech + human subtitles──▶ tts-training/ ──fine-tuned MMS-VITS──▶ Hugging Face
```

| Component | What it is |
|---|---|
| [`assistant/`](assistant/README.md) | The web app: upload, OCR, retrieval, LangGraph orchestrator, Whisper speech input, spoken Urdu replies. FastAPI + a dependency-free page. |
| [`tts-training/`](tts-training/README.md) | Fine-tuning Meta's MMS Urdu VITS on the collected speech, checkpoint scoring (Whisper CER + ECAPA speaker similarity), synthesis. |
| [`data-collector/`](data-collector/README.md) | Collects Urdu speech clips with human-written subtitles (podcasts, number-rich speech), with automatic quality checks. |
| [`benchmarks/`](benchmarks/README.md) | Latency and quality measurements of the speech models considered (Whisper, MMS, Kokoro, …). |
| [`deploy/`](deploy/README.md) | Pinned environments, install script, systemd units, the two-PC setup. |

## Models

The fine-tuned voices are published on Hugging Face (weights are not stored in git; `scripts/download_voices.sh`):

| Voice | Base | Data | Checkpoint | CER (Whisper) | Speaker similarity |
|---|---|---|---|---|---|
| **Suno Jano** (`mms-tts-urdu-suno-jano`) | `facebook/mms-tts-urd-script_arabic` | ~12.5 h, one narrator | 34 000 | 29.1 % | 0.776 |
| **All voices** (`mms-tts-urdu-all-voices`) | `facebook/mms-tts-urd-script_arabic` | ~30 h, 25 speakers | 60 000 | 28.2 % | 0.691 |

CER is the character error rate of Whisper-medium reading the synthetic speech back (the untouched MMS base model
scores 8.7–9.2 % with speaker similarity 0.15–0.19): the fine-tuned voices sound like their speakers, at a cost in
intelligibility that further training data is meant to recover. Other models used as they are: Whisper
large-v3-turbo (faster-whisper), qwen2.5:7b and nomic-embed-text (Ollama), PP-StructureV3 (PaddleOCR).

## Quick start (one PC with an NVIDIA GPU, 16 GB recommended)

```bash
git clone https://github.com/MahadAjmal586/Trobbio-.git trobbio && cd trobbio
deploy/install_envs.sh assistant ocr tts-training      # pinned Python environments (uv, Python 3.11)
scripts/download_voices.sh                             # the two voices from Hugging Face
ollama pull qwen2.5:7b && ollama pull nomic-embed-text # https://ollama.com
sudo deploy/install_services.sh "$USER"
sudo systemctl enable --now ollama voice-agent doc-assistant
```
Open `http://localhost:8000`. Details, the data collector and training: [`deploy/README.md`](deploy/README.md).

## Hardware it was built on

Two lab PCs on a Tailscale network, each with an RTX A4000 (16 GB), Windows + WSL2 Ubuntu: `shehzada-lab` serves
the assistant and collects data; `mahad-1` trains and collects data and holds the datasets. Both share code through
Syncthing. Design and operating notes: [`deploy/README.md`](deploy/README.md).

## Tests

```bash
cd data-collector && .venv/bin/python -m pytest -q tests          # unit tests, no GPU or network (also run by CI)
cd assistant && .venv/bin/python tests/run_integration_tests.py   # end to end through the running service
```

## Licence and data

The voices are fine-tuned from Meta's MMS-TTS, released under **CC BY-NC 4.0**: they may not be used commercially.
The training speech comes from publicly available YouTube videos with human subtitles; the clips themselves are not
published. Add a licence file for the code before publishing the repository.


## Author

**Author:** Shehzada Gushtasp Khan, Mahad Ajmal    
**Institution:** Bahria University
