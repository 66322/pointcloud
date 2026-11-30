#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 1 || $# -gt 2 || ! "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ || ${2:-} != "" && ${2:-} != "--restart-paused" ]]; then
  echo "Usage: bash scripts/resume_campaign.sh EXISTING_RUN_ID [--restart-paused]" >&2
  exit 2
fi
run_id="$1"
shift
root="$PWD"
test -f "runs/$run_id/queue.json"
test -f "runs/$run_id/code/pointcloud_lab/campaign.py"
launch="$root/runs/_launch/$run_id"
mkdir -p "$launch"
log="$launch/resume_console.log"
# Phase 4 resource-managed queues need the updated controller. The controller
# still runs every ordinary child from the queue's frozen code snapshot.
if [[ -f "runs/$run_id/resources/pause.json" || -f "runs/$run_id/resources/current.json" ]]; then
  :
else
  if [[ $# != 0 ]]; then
    echo "--restart-paused requires a recorded performance pause" >&2
    exit 2
  fi
  cd "runs/$run_id/code"
fi
export TMPDIR="$root/runs/_launch"
CUDA_VISIBLE_DEVICES=0,1 nohup python -u -m pointcloud_lab.campaign \
  --out "$root/runs/$run_id" --resume "$@" >> "$log" 2>&1 < /dev/null &
pid="$!"
printf '%s\n' "$pid" > "$root/runs/_launch/$run_id/resume_pid"
printf 'Resume controller PID: %s\nLog: %s\n' "$pid" "$log"
