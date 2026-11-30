#!/bin/bash
# Installs the systemd units in deploy/systemd for this checkout and this user (run as root).
#   sudo deploy/install_services.sh <user>                     then e.g.:
#   sudo systemctl enable --now voice-agent doc-assistant        the document assistant (needs ollama)
#   sudo systemctl enable --now voice-podcast@a voice-podcast@b  the podcast collector, two workers
#   sudo systemctl enable --now tts-train@shehzada_sunojano tts-eval@sunojano tts-progress@sunojano.timer
set -euo pipefail
USER_NAME=${1:?usage: install_services.sh <user that owns the checkout>}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
case "$ROOT" in *" "*) echo "the checkout path must not contain spaces: $ROOT" >&2; exit 1 ;; esac
for unit in "$ROOT"/deploy/systemd/*.service "$ROOT"/deploy/systemd/*.timer; do
  sed -e "s|@ROOT@|$ROOT|g" -e "s|@USER@|$USER_NAME|g" "$unit" > "/etc/systemd/system/$(basename "$unit")"
  echo "installed $(basename "$unit")"
done
systemctl daemon-reload
