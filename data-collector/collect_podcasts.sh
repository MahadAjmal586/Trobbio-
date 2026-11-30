#!/bin/bash
# Urdu podcast collector loop for one worker: ./collect_podcasts.sh a|b   (systemd: voice-podcast@a, voice-podcast@b)
# Runs on both PCs, two workers each. Worker W on this PC collects profile podcast_<PC>_<W> into "podcasts/<PC>-<W>/".
#  - Two workers per GPU: yt-dlp waits between requests on purpose (config/collector.conf), so while one worker is
#    downloading, the other keeps the GPU busy with Demucs + Whisper.
#  - The 4 workers search different lines of config/queries_podcast.txt (shard in the profile), and skip videos and
#    text another worker already has: state/*.db on this PC, shared_state/*.db (published copies) from the other PC.
#  - Data: shehzada-lab's podcasts/shehzada-lab-* folders reach mahad-1 through Syncthing; mahad-1's own stay on
#    mahad-1 (shehzada-lab's .stignore skips podcasts/mahad-1-*). So everything ends up on mahad-1.
cd "$(dirname "$(readlink -f "$0")")"
W=${1:?usage: collect_podcasts.sh WORKER   (a or b)}
# This PC's name (profiles are config/profiles/podcast_<PC>_<W>.yaml): COLLECTOR_PC, or the lab PCs by home folder.
case "${COLLECTOR_PC:-$PWD}" in
  mahad-1|/home/mahad/*) PC=mahad-1 ;;
  shehzada-lab|/home/shehzada/*) PC=shehzada-lab ;;
  *) echo "unknown PC: set COLLECTOR_PC (and add config/profiles/podcast_<PC>_a.yaml, _b.yaml)" >&2; exit 2 ;;
esac
prof=podcast_${PC}_$W
exec >> "podcast_${PC}_$W.log" 2>&1
[ -f "config/profiles/$prof.yaml" ] || { echo "missing config/profiles/$prof.yaml"; exit 2; }
mkdir -p state shared_state
BLOCKED_WAIT=${BLOCKED_WAIT:-7200}      # exit 3: YouTube refused / rate-limited us; retrying at once keeps the block alive
NETWORK_WAIT=${NETWORK_WAIT:-600}       # exit 4: a source could not be listed
EXHAUSTED_WAIT=${EXHAUSTED_WAIT:-21600} # exit 6: every source exhausted (new uploads appear over time)
DONE_WAIT=${DONE_WAIT:-86400}           # exit 7: target or disk cap reached

# Clean stop (systemctl stop/restart, KillMode=mixed sends SIGALRM to this loop only): pass SIGALRM on to the collector,
# which then saves its progress like at its own time limit, and wait for it to finish before exiting.
COLLECTOR="^\.venv/bin/python collect.py --profile $prof run"
stop() {
  echo "===== stopping $prof: letting the current run save its progress: $(date)"
  pkill -ALRM -f -- "$COLLECTOR"
  for _ in $(seq 100); do pgrep -f -- "$COLLECTOR" > /dev/null || break; sleep 1; done
  echo "===== $prof stopped: $(date)"
  exit 0
}
trap stop ALRM TERM INT
nap() { sleep "$1" & wait $!; }  # a plain sleep would hold off the trap until it ends

[ "$W" = b ] && nap "${STAGGER:-240}"  # offset b from a so their downloads and GPU work interleave
i=1
while true; do
  if ! /usr/lib/wsl/lib/nvidia-smi >/dev/null 2>&1; then  # never collect on CPU: videos would just time out
    echo "===== GPU not usable, waiting: $(date)"
    until /usr/lib/wsl/lib/nvidia-smi >/dev/null 2>&1; do nap 60; done
  fi
  echo "===== $prof run $i start: $(date)"
  flock -n -E 75 "state/.lock_$prof" ./run_lab.sh 60 "$prof" &
  wait $!
  code=$?
  echo "===== $prof run $i end (exit $code): $(date)"
  i=$((i + 1))
  case $code in
    75) echo "===== $prof is held by another loop: exiting"; exit 0 ;;
    3) echo "===== blocked by YouTube: waiting $((BLOCKED_WAIT / 60)) min"; nap "$BLOCKED_WAIT" ;;
    4) nap "$NETWORK_WAIT" ;;
    5) nap 300 ;;
    6) echo "===== every source exhausted: waiting $((EXHAUSTED_WAIT / 3600)) h"; nap "$EXHAUSTED_WAIT" ;;
    7) echo "===== 10 h target reached: worker idle"; nap "$DONE_WAIT" ;;
    *) nap 15 ;;
  esac
done
