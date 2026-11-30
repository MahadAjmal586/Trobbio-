#!/bin/bash
# Times Whisper (speech -> text) and Kokoro / MMS (text -> speech), whole-sentence vs word-by-word, then writes REPORT.md.
# Usage: ./run_all.sh [cuda|cpu] [whisper model]      e.g. ./run_all.sh cuda large-v3-turbo
#
# Only faster-whisper is installed in this folder's .venv. The TTS models run from the venvs they already have:
#   Kokoro -> benchmarks/english-tts/.venv       MMS -> benchmarks/urdu-tts/.venv
# The 4 GB GPU is shared with the voice collector: pause it first, or the timings are slower and memory may run out.
set -euo pipefail
cd "$(dirname "$0")"
HERE="$PWD"; ROOT="$(cd ../.. && pwd)"   # repository root
DEVICE=${1:-cuda}; MODEL=${2:-large-v3-turbo}
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1   # all models are already in the Hugging Face cache

# The NVIDIA card is managed by bumblebee: CUDA is only visible inside optirun.
GPU=""; [ "$DEVICE" = cuda ] && command -v optirun >/dev/null && GPU="optirun -b none"
# faster-whisper's ctranslate2 needs cuBLAS 12 + cuDNN 9. They are borrowed from the voice collector's venv rather than
# installed a second time (~1 GB); set only for the Whisper step so the TTS venvs keep their own CUDA libraries.
NV="$ROOT/data-collector/.venv/lib/python3.11/site-packages/nvidia"
WHISPER_LIBS="$(ls -d "$NV"/cublas/lib "$NV"/cudnn/lib "$NV"/cuda_runtime/lib 2>/dev/null | tr '\n' ':')"

mkdir -p results audio inputs
rm -f results/*.json
echo "== Kokoro (English TTS)";  $GPU "$ROOT/benchmarks/english-tts/.venv/bin/python" tts_bench.py --engine kokoro --device "$DEVICE"
echo "== MMS (Urdu TTS)";        $GPU "$ROOT/benchmarks/urdu-tts/.venv/bin/python" tts_bench.py --engine mms --device "$DEVICE"
echo "== Whisper $MODEL (STT)";  env LD_LIBRARY_PATH="$WHISPER_LIBS${LD_LIBRARY_PATH:-}" \
                                   $GPU .venv/bin/python stt_bench.py --device "$DEVICE" --model "$MODEL"
.venv/bin/python report.py > /dev/null
echo "Done: $HERE/REPORT.md"
