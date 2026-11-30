# Shared environment for every component of this repository.   Use:  source <repository>/env.sh
# One Python (3.11, .venv), one model cache (models/) and one GPU setup for every project folder, so models are
# downloaded once and every project uses the same CUDA libraries.
export TROBBIO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

# Python: the shared virtual environment
export VIRTUAL_ENV="$TROBBIO/.venv"
export PATH="$VIRTUAL_ENV/bin:$TROBBIO/.tools/bin:$PATH"
export UV_PYTHON_INSTALL_DIR="$TROBBIO/.python"

# Models: one cache for all projects (PaddleX/PaddleOCR, Hugging Face, PyTorch hub)
export PADDLE_PDX_CACHE_HOME="$TROBBIO/models/paddlex"
export HF_HOME="$TROBBIO/models/huggingface"
export TORCH_HOME="$TROBBIO/models/torch"
mkdir -p "$PADDLE_PDX_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"

# GPU (WSL2): the Windows driver's CUDA lives in /usr/lib/wsl/lib; the CUDA 11.8 runtime/cuDNN come from pip.
NV_LIBS="$(ls -d "$VIRTUAL_ENV"/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr "\n" ":" || true)"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${NV_LIBS}${LD_LIBRARY_PATH}"
export PATH="/usr/lib/wsl/lib:$PATH"          # nvidia-smi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Sharing the GPU: other jobs use this card too, so nothing grabs all 16 GB up front.
#   Paddle: allocate on demand instead of reserving most of the card.
#   PyTorch: caps itself where needed (the voice collector: gpu_memory_limit_gb).
export FLAGS_allocator_strategy=auto_growth
# (PYTORCH_CUDA_ALLOC_CONF=expandable_segments is NOT set: WSL2's GPU driver does not support it -> "CUDA driver error: unknown error")
# CPU: 32 threads; leave room for parallel jobs instead of one job taking every core.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

export PYTHONUNBUFFERED=1
export DISABLE_MODEL_SOURCE_CHECK=True PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

gpu() { nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv; }
