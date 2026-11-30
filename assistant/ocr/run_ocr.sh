#!/bin/bash
# Runs main.py on the GPU. The RTX 2050 is managed by bumblebee, so CUDA is only visible inside optirun.
# The laptop is kept awake (no suspend / idle sleep) for as long as the OCR runs.
cd "$(dirname "$0")"
NV=.venv/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH="$(ls -d "$PWD"/$NV/*/lib 2>/dev/null | tr '\n' ':')${LD_LIBRARY_PATH}"
export PYTHONUNBUFFERED=1 DISABLE_MODEL_SOURCE_CHECK=True PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
# 4 GB card: cap cuDNN's per-convolution scratch memory (default lets it ask for ~1 GB at once) and grow memory on demand.
export FLAGS_conv_workspace_size_limit=256 FLAGS_allocator_strategy=auto_growth
GPU=""; command -v optirun >/dev/null && GPU="optirun -b none"
AWAKE=""; command -v systemd-inhibit >/dev/null && \
  AWAKE="systemd-inhibit --what=sleep:idle --who=ocr --why=OCR-run-in-progress"
exec $AWAKE $GPU .venv/bin/python main.py "$@"
