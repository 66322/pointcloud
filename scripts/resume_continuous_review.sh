#!/usr/bin/env bash
# Read-only preflight by default. --launch uses the original sequence after operator approval.
set -euo pipefail
mode=${1:---check}
stage=${2:-first_review}
gpus=${3:-0,1}
[[ "$mode" == --check || "$mode" == --launch ]] || exit 2
[[ "$stage" == first_review || "$stage" == priority_pool || "$stage" == all ]] || exit 2
[[ "$gpus" == 0 || "$gpus" == 1 || "$gpus" == 0,1 ]] || exit 2

lab="$(cd "$(dirname "$0")/.." && pwd -P)"
case "$lab" in /home/jovyan/zzx/*) ;; *) echo "Use an independent checkout under /home/jovyan/zzx" >&2; exit 2;; esac
cd "$lab"
git diff --quiet
git diff --cached --quiet
test -z "$(git status --porcelain)"
py=${POINTCLOUD_PYTHON:-$(command -v python)}
project=/home/jovyan/zzx/pointcloud
seq="$project/runs/continuous_r01"
frozen="$project/runs/phase4_full_20261130_r01"
policy="$lab/configs/training/phase4_research_priority_20261206.json"
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
command -v tmux
CUDA_VISIBLE_DEVICES='' "$py" -B -c 'import torch, spconv.pytorch, torch_scatter; print("torch", torch.__version__, "CUDA", torch.version.cuda)'
nvidia-smi -i "$gpus" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
"$py" -B -m pointcloud_lab.continuous_campaign --frozen "$frozen" --out "$seq" --status
"$py" -B -m pointcloud_lab.dispatch_priority --queue "$frozen/queue.json" --priority-file "$policy" --review-stage "$stage"
"$py" -B - "$frozen" "$seq" "$gpus" "$policy" "$stage" <<'PY'
from pathlib import Path
import sys

from pointcloud_lab import campaign, continuous_campaign as sequence, maintenance
from pointcloud_lab.common import read_json
from pointcloud_lab.dispatch_priority import inspect

frozen, out = [Path(value).resolve(strict=True) for value in sys.argv[1:3]]
gpus, policy, stage = sys.argv[3:]
window, later = sequence.stage_runs(out)
identity = read_json(out / "experiment.json")
assert Path(identity["frozen"]) == frozen
plan = read_json(frozen / "plan.json")
assert plan["schema"] == "phase4_suite_v1" and not plan.get("shared_cpu_budget")
assert sequence.terminal(window), "Original window is not terminal"
assert not sequence.queue_status(later).get("running"), "Phase 5 already has running tasks"
assert sequence.queue_status(later)["state"] == "not_started", "Use the recorded Phase 5 resume if it already exists"
record = maintenance.read_marker(frozen)
assert record["id"] == identity["maintenance_id"] and record["status"] == "released", "Check original release first"
receipt = frozen / "resources" / "maintenance" / (record["id"] + ".json")
assert read_json(receipt) == record and not record.get("abandoned"), "Original release archive differs"
for run in (frozen, window):
    controller = campaign.optional_json(run / "controller.json")
    assert not controller or not campaign.process_alive(controller["pid"], run), f"Controller still active in {run.name}"
    assert not any(job["status"] == "running" for job in read_json(run / "queue.json")["jobs"])
seq_pid = out / "sequence.pid"
assert not seq_pid.exists() or not campaign.process_alive(int(seq_pid.read_text().strip()), out), "Sequence still active"
assert all(campaign.gpu_idle(gpu) for gpu in gpus.split(",")), "Selected GPU still occupied"

# Prove command construction uses the original worker package, without starting CUDA.
jobs = read_json(frozen / "queue.json")["jobs"]
preview = inspect(read_json(policy), jobs, stage)
if preview["ready_in_order"]:
    first_id = preview["ready_in_order"][0]
    first = next(job for job in jobs if job["id"] == first_id)
    argv = maintenance.frozen_controller_call(frozen, "command",
                                              [dict(first, gpu=gpus.split(",")[0]), len(read_json(frozen / "tokens.json"))])
    assert argv and any(name.startswith("pointcloud_lab.") for name in argv)
print("Recovery inputs and frozen command builder passed; no GPU task launched.")
PY
[[ "$mode" == --launch ]] || exit 0

# Derive the exact original settings from the registered sequence, never from sample paths.
readarray -t inputs < <("$py" -B -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    record = json.load(stream)
for key in ("paths", "official_ptv3", "maintenance_id"):
    print(record[key])
' "$seq/experiment.json")
[[ ${#inputs[@]} -eq 3 ]] || exit 2
launch="$project/runs/_launch/continuous_r01_research_review"
mkdir -p "$launch/tmp"
export TMPDIR="$launch/tmp"
sock="$launch/tmux.sock"
printf -v command '%q ' "$py" -u -m pointcloud_lab.continuous_campaign --frozen "$frozen" --out "$seq" \
  --paths "${inputs[0]}" --official-ptv3 "${inputs[1]}" --maintenance-id "${inputs[2]}" \
  --authorize-window-and-release --priority-file "$policy" --review-stage "$stage" --gpus "$gpus"
printf -v log '%q' "$launch/console.log"
tmux -S "$sock" new-session -d -s pointcloud-review -c "$lab" "exec $command >> $log 2>&1"
printf 'Log %s\nAttach with tmux -S %q attach -t pointcloud-review\n' "$launch/console.log" "$sock"
