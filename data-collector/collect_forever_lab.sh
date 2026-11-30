#!/bin/bash
# Lab PC (shehzada-lab) version of collect_forever.sh: runs ./run_lab.sh instead of run_gpu.sh, no optirun.
# Several of these loops can run at once (systemd units voice-collector, voice-collector-2): each dataset is locked
# (state/.lock_datasetN) by the loop collecting it, so the other loop takes the next dataset, creating it if needed.
# collect.py skips videos and text another dataset already has, so parallel datasets never share a clip.
# Hourly GPU collector runs until stopped by hand. Works on the lowest-numbered datasetN profile (N >= 2) that has
# not reached its target. When every one has, it writes the next profile (dataset N+1 -> "dataset N+1/", continuing
# from dataset N's state so no speech is saved twice) and keeps collecting into that.
# Rules: GPU capped at gpu_memory_limit_gb (15.5 on the lab PC), a video is dropped after max_minutes_per_video (10) — both in config/settings.yaml.
cd "$(dirname "$(readlink -f "$0")")"
i=${1:-2017}
# Back-off after a run that ended early. Retrying straight away keeps a YouTube rate limit (HTTP 429) alive.
BLOCKED_WAIT=${BLOCKED_WAIT:-7200}     # seconds to wait after exit 3 (YouTube refused / rate-limited us)
NETWORK_WAIT=${NETWORK_WAIT:-600}      # seconds to wait after exit 4 (a source could not be listed)

profiles() { ls config/profiles/ | sed -nE 's/^dataset([0-9]+)\.yaml$/\1/p' | sort -n | sed 's/^/dataset/'; }

reached() {  # "Accepted speech: 18251 s of target 18000 s" -> $3 = accepted, $7 = target
  .venv/bin/python collect.py --profile $1 status 2>/dev/null | awk '/^Accepted speech:/{found=1; done=($3+0 >= $7+0)} END{exit !(found && done)}'
}

new_profile() {  # new_profile N : dataset N continues from dataset N-1
  local n=$1 prev=$(( $1 - 1 ))
  cat > config/profiles/dataset$n.yaml <<YAML
# Number-speech dataset $n, started automatically after "dataset $prev/" (finished, or collected in parallel). Saved to "dataset $n/".
# State starts as a copy of dataset$prev's, so search positions continue and no speech already saved is saved again.
# started: $(date +%F)
state: state/dataset$n.db
dataset: dataset $n
queries: config/queries_dataset2.txt
continue_from: state/dataset$prev.db
settings:
  target_seconds: 18000
  min_voice_to_background_db: 20.0
  accepted_languages: [ur, hi]
YAML
  mkdir -p "dataset $n"
  echo "===== created dataset$n (folder \"dataset $n/\"), continuing from dataset$prev (finished, or being collected by the other loop): $(date)"
}

while true; do
  prof=""
  for p in $(profiles); do
    if ! reached $p && flock -n "state/.lock_$p" true; then prof=$p; break; fi
  done
  if [ -z "$prof" ]; then
    (  # every dataset is finished or taken by the other loop: start the next one (once, even with two loops)
      flock 9
      last=$(profiles | tail -1 | tr -dc 0-9)
      if reached dataset$last || ! flock -n "state/.lock_dataset$last" true; then new_profile $((last + 1)); fi
    ) 9>state/.lock_new_profile
    continue
  fi
  # Never collect on CPU (videos would hit the 10 min limit and be skipped for good): wait for the GPU driver.
  # optirun (bumblebee, no sudo) loads the driver and powers the card on if a reboot left it off.
  if ! /usr/lib/wsl/lib/nvidia-smi >/dev/null 2>&1; then
    echo "===== GPU not usable, waiting: $(date)"
    until /usr/lib/wsl/lib/nvidia-smi >/dev/null 2>&1; do sleep 60; done
    echo "===== GPU is back: $(date)"
  fi
  echo "===== loop run $i [$prof] start: $(date)"
  flock -n -E 75 "state/.lock_$prof" ./run_lab.sh 60 $prof
  code=$?
  if [ $code = 75 ]; then echo "===== $prof was just taken by the other loop: picking again"; sleep 5; continue; fi
  echo "===== loop run $i [$prof] end (exit $code): $(date)"
  i=$((i+1))
  case $code in
    3) echo "===== blocked by YouTube: waiting $((BLOCKED_WAIT / 60)) min before the next run"; sleep "$BLOCKED_WAIT" ;;
    4) echo "===== a source could not be listed: waiting $((NETWORK_WAIT / 60)) min before the next run"; sleep "$NETWORK_WAIT" ;;
    *) sleep 15 ;;
  esac
done
