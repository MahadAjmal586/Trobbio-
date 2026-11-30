#!/bin/bash
# One-time setup of the training environment on this PC (not synced: every PC builds its own).
#   training/.venv                         Python 3.11 + PyTorch 2.5.1 (CUDA 12.4) + transformers 4.46 + tools
#   training/vendor/finetune-hf-vits       Hugging Face's VITS/MMS fine-tuning code (pinned commit, patched)
#   training/work/base/mms-tts-urd-train   facebook/mms-tts-urd-script_arabic + its original discriminator
# Safe to re-run: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
TRAINING=$PWD
T=$(cd .. && pwd)                          # repository root (env.sh)
set +eu; source "$T/env.sh"; set -eu   # env.sh is not written for strict mode
UV="$T/.tools/bin/uv"
export UV_PYTHON_INSTALL_DIR="$T/.python"
COMMIT=6f3f51f4d667f5c3eef89484d151ffd39d2c2b89

echo "== 1. Python environment"
[ -x .venv/bin/python ] || "$UV" venv --python 3.11 .venv
"$UV" pip install --python .venv/bin/python -q \
  torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
"$UV" pip install --python .venv/bin/python -q \
  "transformers==4.46.3" "datasets[audio]==3.6.0" "accelerate==1.1.1" tensorboard matplotlib Cython \
  "speechbrain==1.0.3" "demucs==4.0.1" "faster-whisper==1.1.1" pyloudnorm scikit-learn soundfile "numpy<2.1"
PY=$TRAINING/.venv/bin/python
$PY -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

echo "== 2. finetune-hf-vits ($COMMIT)"
if [ ! -d vendor/finetune-hf-vits/.git ]; then
  mkdir -p vendor && git clone -q https://github.com/ylacombe/finetune-hf-vits.git vendor/finetune-hf-vits
fi
git -C vendor/finetune-hf-vits checkout -q $COMMIT
$PY patch_vendor.py vendor/finetune-hf-vits/run_vits_finetuning.py
( cd vendor/finetune-hf-vits/monotonic_align && mkdir -p monotonic_align && $PY setup.py build_ext --inplace -q )

echo "== 3. Base model: MMS Urdu + discriminator"
BASE=work/base/mms-tts-urd-train
if [ ! -f $BASE/model.safetensors ]; then
  ( cd vendor/finetune-hf-vits && $PY convert_original_discriminator_checkpoint.py \
      --language_code urd-script_arabic --pytorch_dump_folder_path "$TRAINING/$BASE" )
fi
ls -la $BASE
echo "SETUP_DONE"
