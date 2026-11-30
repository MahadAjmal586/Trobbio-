#!/bin/bash
# Downloads the two fine-tuned Urdu voices from Hugging Face into assistant/voices/ (used by assistant/voice_server.py).
#   scripts/download_voices.sh                    HF_NAMESPACE=<user or org> scripts/download_voices.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
NS=${HF_NAMESPACE:-MahadAjmal586}
PY=${PYTHON:-$ROOT/tts-training/.venv/bin/python}   # any Python with huggingface_hub
declare -A VOICES=([sunojano]="$NS/mms-tts-urdu-suno-jano" [all30h]="$NS/mms-tts-urdu-all-voices")
for key in "${!VOICES[@]}"; do
  "$PY" - "${VOICES[$key]}" "$ROOT/assistant/voices/$key" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], allow_patterns=["*.json", "*.safetensors", "*.md", "CHECKPOINT"]))
PY
done
