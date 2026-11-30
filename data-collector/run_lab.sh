#!/bin/bash
# One collector run on the lab PC's RTX A4000 (WSL2). Lab version of run_gpu.sh (no bumblebee/optirun).
# Usage: ./run_lab.sh MINUTES [PROFILE]
# GPU budget: gpu_memory_limit_gb in config/settings.yaml (13 GB here). It counts everything on the card, also
# other programs, so the card as a whole stays under 13 of its 16 GB.
cd "$(dirname "$(readlink -f "$0")")"
source ../env.sh
MIN=${1:-60}
PROF=${2:+--profile $2}
NV=.venv/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$(ls -d "$PWD"/$NV/*/lib 2>/dev/null | tr '\n' ':')${LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
date
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
if ! .venv/bin/python -c "import torch,sys; sys.exit(not torch.cuda.is_available())" 2>/dev/null; then
  echo "CUDA not usable: not collecting on CPU; exit 5"; date; exit 5
fi
timeout --signal=ALRM --kill-after=20m $(( MIN + 10 ))m .venv/bin/python collect.py ${PROF} run --max-minutes "$MIN"
CODE=$?
echo "exit: $CODE"
.venv/bin/python collect.py ${PROF} export
.venv/bin/python collect.py ${PROF} status
nvidia-smi --query-gpu=memory.used --format=csv,noheader
date
exit $CODE
