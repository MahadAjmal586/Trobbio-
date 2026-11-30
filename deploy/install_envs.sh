#!/bin/bash
# Builds the Python environments, each with the exact versions of the working deployment (deploy/requirements/).
#   deploy/install_envs.sh assistant ocr tts-training        a PC that serves the document assistant
#   deploy/install_envs.sh data-collector tts-training       a PC that collects data and trains
#   deploy/install_envs.sh all
# Needs: python3, git, ffmpeg, node (yt-dlp), an NVIDIA driver with CUDA 12. uv and Python 3.11 are installed inside
# the checkout (.tools/, .python/), nothing system-wide. Safe to re-run.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export UV_PYTHON_INSTALL_DIR="$ROOT/.python"
[ -x .tools/bin/uv ] || { python3 -m venv .tools && .tools/bin/pip install -q uv; }
UV="$ROOT/.tools/bin/uv"
"$UV" python install 3.11

TORCH_CU124="--extra-index-url https://download.pytorch.org/whl/cu124"
TORCH_CU126="--extra-index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://download.pytorch.org/whl/cpu"
PADDLE_CU118="--extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu118/"

build() {  # build <venv folder> <requirements name> <extra index options>
  "$UV" venv --allow-existing --python 3.11 "$1"
  # shellcheck disable=SC2086
  "$UV" pip install --python "$1/bin/python" -r "deploy/requirements/$2.txt" $3 --index-strategy unsafe-best-match
  echo "== $2 ready: $1"
}

components=("$@")
[ "${components[*]:-}" = all ] && components=(assistant ocr tts-training data-collector)
[ ${#components[@]} -gt 0 ] || { sed -n 2,5p "$0"; exit 1; }
for c in "${components[@]}"; do
  case $c in
    assistant)      build assistant/.venv assistant "" ;;
    ocr)            build .venv ocr "$PADDLE_CU118" ;;
    tts-training)   build tts-training/.venv tts-training "$TORCH_CU124"
                    tts-training/setup_env.sh ;;  # finetune-hf-vits (pinned, patched) and the MMS base model
    data-collector) build data-collector/.venv data-collector "$TORCH_CU126" ;;
    *) echo "unknown component: $c (assistant, ocr, tts-training, data-collector, all)" >&2; exit 1 ;;
  esac
done
