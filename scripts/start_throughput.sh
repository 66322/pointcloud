#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$(pwd -P)"
if [[ "$root" != /home/jovyan/zzx/* || $# -lt 2 || ! "$2" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  echo "Usage: bash scripts/start_throughput.sh QUEUE_ID_OR_ABSOLUTE_PATH TRIAL_ID [--mode throughput|modules|torch|nsys]" >&2
  exit 2
fi
if [[ "$1" = /* ]]; then
  queue="$(realpath -e -- "$1")"
elif [[ "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  queue="$(realpath -e -- "$root/runs/$1")"
else
  exit 2
fi
output="$(realpath -m -- "$root/runs/$2")"
launch="$(realpath -m -- "$root/runs/_launch/$2")"
if [[ "$queue" != /home/jovyan/zzx/* || "$output" != "$root/runs/"* ||
      "$launch" != "$root/runs/_launch/"* || "$output" = "$queue" ||
      "$output" = "$queue/"* || "$launch" = "$queue/"* ]]; then
  echo "Use diagnostic outputs under the checkout runs directory and outside the queue" >&2
  exit 2
fi
shift 2
test -f "$queue/queue.json"
if [[ -e "$output" || -e "$launch" ]]; then
  echo "Trial output or launch directory already exists" >&2
  exit 2
fi
mkdir -p "$root/runs/_launch"
mkdir "$launch"
TMPDIR="$launch" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0,1 \
  nohup python -u -m pointcloud_lab.throughput "$@" --run "$queue" --out "$output" \
  > "$launch/console.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$launch/pid"
printf 'Trial PID %s\nLauncher log: %s\nResults: %s\n' "$!" "$launch/console.log" "$output"
