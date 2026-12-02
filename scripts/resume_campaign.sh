#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 1 || $# -gt 2 || ${2:-} != "" && ${2:-} != "--restart-paused" ]]; then
  echo "Usage: bash scripts/resume_campaign.sh EXISTING_RUN_ID_OR_ABSOLUTE_PATH [--restart-paused]" >&2
  exit 2
fi
root="$(pwd -P)"
if [[ "$1" = /* ]]; then
  run="$(realpath -e -- "$1")"
elif [[ "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  run="$(realpath -e -- "$root/runs/$1")"
else
  exit 2
fi
run_id="${run##*/}"
shift
test "${run#/home/jovyan/zzx/}" != "$run"
test -f "$run/queue.json"
test -f "$run/code/pointcloud_lab/campaign.py"
if [[ -f "$run/resources/maintenance.json" ]]; then
  PYTHONDONTWRITEBYTECODE=1 python -c '
import sys
from pathlib import Path
from pointcloud_lab.maintenance import OPEN, read_marker
if read_marker(Path(sys.argv[1])).get("status") in OPEN:
    sys.exit("Release the authorized maintenance window before resuming")
' "$run"
fi
launch="$(realpath -m -- "$root/runs/_launch/$run_id")"
[[ "$launch" = /home/jovyan/zzx/* && "$launch" = "$root/runs/_launch/"* ]]
mkdir -p "$launch"
log="$launch/resume_console.log"
# Phase 4 resource-managed queues need the updated controller. The controller
# still runs every ordinary child from the queue's frozen code snapshot.
if [[ -f "$run/resources/pause.json" || -f "$run/resources/current.json" ]]; then
  :
else
  if [[ $# != 0 ]]; then
    echo "--restart-paused requires a recorded performance pause" >&2
    exit 2
  fi
  cd "$run/code"
fi
export TMPDIR="$launch"
CUDA_VISIBLE_DEVICES=0,1 nohup python -u -m pointcloud_lab.campaign \
  --out "$run" --resume "$@" >> "$log" 2>&1 < /dev/null &
pid="$!"
printf '%s\n' "$pid" > "$launch/resume_pid"
printf 'Resume controller PID: %s\nLog: %s\n' "$pid" "$log"
