# Deployment

## Environments

Every component has its own Python 3.11 environment with the exact versions of the working deployment
(`requirements/`). `install_envs.sh` builds them with uv, inside the checkout:

| Environment | Used by | Key packages |
|---|---|---|
| `assistant/.venv` | `app.py`, `chat.py` | FastAPI, LangGraph, langchain-ollama, Chroma |
| `.venv` (root, via `env.sh`) | `assistant/ocr` (run as a separate process) | PaddlePaddle-GPU 3.0 (CUDA 11.8), PaddleOCR |
| `tts-training/.venv` | training, evaluation, `assistant/voice_server.py` | torch 2.5.1 (cu124), transformers 4.46, faster-whisper |
| `data-collector/.venv` | the collector | torch 2.14 (cu126), demucs, faster-whisper, yt-dlp |

`env.sh` (sourced by the scripts) points every component at one model cache (`models/`) and sets the GPU-sharing
options. System packages: `ffmpeg`, `node` (yt-dlp), `git`, an NVIDIA driver with CUDA 12, and Ollama for the LLM.

## Services (`systemd/`, installed by `install_services.sh <user>`)

| Unit | Port | What |
|---|---|---|
| `ollama` (Ollama's own) | 11434 | qwen2.5:7b + nomic-embed-text |
| `voice-agent` | 8001, localhost only | Whisper large-v3-turbo + the two voices |
| `doc-assistant` | 8000 | the web app; starts `voice-agent` with it, works without it (typing only) |
| `voice-podcast@a`, `@b` | – | two podcast collector workers per GPU |
| `tts-train@<config>`, `tts-eval@<run>`, `tts-progress@<run>.timer` | – | training, checkpoint scoring, progress page |

Logs: `journalctl -u <unit> -f`; the collector also writes `data-collector/podcast_<PC>_<worker>.log`.

## The two-PC setup

| | shehzada-lab | mahad-1 |
|---|---|---|
| GPU | RTX A4000 16 GB, shared | RTX A4000 16 GB |
| Runs | document assistant, voice service, 2 collector workers | 2 collector workers, training |
| Data | sends its clips to mahad-1 | **keeps all datasets** |

Code is shared with Syncthing over Tailscale. Each PC keeps its own environments, models, databases and work
folders. `.stignore` on both PCs:

```
/.venv
/.tools
/.python
/models
**/.venv
**/__pycache__
**/.pytest_cache
*.tmp
**/.idea
/data-collector/state
/data-collector/work
/data-collector/*.log
/tts-training/work
/tts-training/vendor
/assistant/chroma_db
/assistant/ocr_cache
/assistant/data
/assistant/documents
/assistant/audio_cache
```
plus, on **shehzada-lab** only, `/data-collector/podcasts/mahad-1-*` (mahad-1's clips stay on mahad-1), and on
**mahad-1** only, `/data-collector/dataset*/review` and `/assistant` (no assistant there).
`data-collector/shared_state/` must sync both ways: it is how the workers on the two PCs avoid each other's videos.

## GPU sharing on one 16 GB card (shehzada-lab)

| | Memory |
|---|---|
| qwen2.5:7b + embeddings (Ollama, unloads after 5 min idle) | ~5.1 GB |
| voice service (Whisper int8 + two voices) | ~1.5–2 GB |
| each collector worker (Whisper medium + Demucs capped by `gpu_process_limit_gb: 2.0`) | ~3–4 GB |
| OCR (separate process, only while a document is read) | needs 3.5 GB free, else runs on the CPU |

With both collectors running the card is nearly full and the OCR uses the CPU (slower). The card runs at 80–90 °C
under this load; keep the case ventilated.

## Moving the lab PCs to this layout

The lab PCs still run the older folder layout (`~/trobbio/ghosty/{training,voice collector}`,
`~/trobbio/shehzada`). To switch: stop the services, clone this repository, move each PC's runtime folders
(`data-collector/{state,shared_state,podcasts,dataset*}`, `tts-training/work`, `assistant/{data,documents,chroma_db,
ocr_cache}`, `models/`) into the same places in the checkout, run `install_envs.sh`, `install_services.sh` and update
`.stignore` as above.
