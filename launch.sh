#!/bin/sh
# ./launch.sh DIR [key=value ...]   Run a study as a background service that outlives the login and restarts after a crash.
# Progress: tail -f DIR.log     Stop: sudo systemctl stop aod-$(basename DIR)
set -eu
dir=$(realpath -m "$1"); shift
cd "$(dirname "$0")"; mkdir -p "$(dirname "$dir")"
exec sudo systemd-run --unit="aod-$(basename "$dir")" --uid="$(id -u)" --gid="$(id -g)" --working-directory="$PWD" --setenv=HOME="$HOME" --setenv=PATH="$PATH" \
  -p Restart=on-failure -p RestartSec=60 -p StartLimitIntervalSec=0 -p "StandardOutput=append:$dir.log" -p "StandardError=append:$dir.log" \
  "$(command -v python)" -m aod.campaign "$dir" "$@"
