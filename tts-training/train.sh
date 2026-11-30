#!/bin/bash
# Starts (or resumes) a fine-tuning run in the background.
#   ./train.sh configs/mahad1_all30h.json            train; resumes from the newest checkpoint if there is one
#   ./train.sh configs/mahad1_all30h.json check      30 steps only: checks that it runs and how much GPU memory it needs
#   ./train.sh configs/mahad1_all30h.json fg         train in the foreground (used by the systemd service tts-train)
# GPU sharing: gpu_governor.py lets training use 90 % of the card, 60 % while other programs use > 2 GB (never less).
# Log: work/runs/<name>.log · TensorBoard: .venv/bin/tensorboard --logdir work/runs/<name>
# Stop: pkill -f run_vits_finetuning.py   (the next ./train.sh continues from the last checkpoint)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
TRAINING=$PWD
set +eu; source ../env.sh; set -eu   # env.sh is not written for strict mode
CONFIG=${1:?config file}
MODE=${2:-train}
export TROBBIO_TRAINING=$TRAINING
PY=$TRAINING/.venv/bin/python
[ -x "$PY" ] || { echo "run ./setup_env.sh first"; exit 1; }

NAME=$($PY -c "import json,sys,os; print(os.path.basename(json.load(open(sys.argv[1]))['output_dir']))" "$CONFIG")
[ "$MODE" = check ] && NAME="$NAME-check"
RUN=work/runs/$NAME
export TROBBIO_GPU_STATUS=$TRAINING/$RUN.gpu.json
mkdir -p work/runs
$PY - "$CONFIG" "$TRAINING" "$MODE" "$TRAINING/$RUN.json" <<'PY'
import json, sys
cfg, training, mode, out = sys.argv[1:]
c = json.loads(open(cfg).read().replace("@TRAINING@", training))
c.pop("_comment", None)
if mode == "check":
    c.update(output_dir=c["output_dir"] + "-check", max_steps=30, do_eval=False, save_steps=10**9,
             overwrite_output_dir=True, resume_from_checkpoint=None)
    c.pop("max_eval_samples", None)  # the script trims the eval split even when do_eval is off
json.dump(c, open(out, "w"), ensure_ascii=False, indent=2)
PY
DATA=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['dataset_name'])" "$RUN.json")
[ -d "$DATA" ] || { echo "no training data at $DATA: run prepare_data.py first"; exit 1; }
# a run that stopped before its first checkpoint leaves files the script refuses to start over
if [ "$MODE" != check ] && [ -d "$RUN" ] && ! ls -d "$RUN"/checkpoint-* >/dev/null 2>&1; then rm -rf "$RUN"; fi

cd vendor/finetune-hf-vits
CMD=("$TRAINING/.venv/bin/accelerate" launch --num_processes 1 --num_machines 1 --mixed_precision fp16 --dynamo_backend no
     run_vits_finetuning.py "$TRAINING/$RUN.json")
if [ "$MODE" = check ]; then
  peak=0; "${CMD[@]}" > "$TRAINING/$RUN.log" 2>&1 & pid=$!
  while kill -0 $pid 2>/dev/null; do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$m" -gt "$peak" ] && peak=$m; sleep 2
  done
  wait $pid && echo "check OK" || { echo "check FAILED, see $RUN.log"; tail -20 "$TRAINING/$RUN.log"; }
  echo "peak GPU memory on the card during the check: $peak MiB (other programs included)"
elif [ "$MODE" = fg ]; then
  exec "${CMD[@]}" >> "$TRAINING/$RUN.log" 2>&1 < /dev/null
else
  nohup "${CMD[@]}" >> "$TRAINING/$RUN.log" 2>&1 < /dev/null &
  echo "training started (pid $!), log: $TRAINING/$RUN.log"
fi
