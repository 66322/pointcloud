#!/usr/bin/env bash
# Run from an isolated checkout. V3 / E02 is never launched from this queue.
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT=${PROJECT:-/home/jovyan/zzx/pointcloud}
ENV_DIR=${ENV:-/home/jovyan/miniconda3/envs/pointcept-torch2.5.0-cu12.4}
PYTHON_BIN=${PYTHON:-"$ENV_DIR/bin/python"}
PATHS_FILE=${PATHS:-"$PROJECT/configs/paths.local.json"}
RUN_ROOT=${RUN_ROOT:-"$PROJECT/runs/gemini_gpu0_next_stage_20261228_r02"}
QUEUE_FILE=${QUEUE_FILE:-"$REPO_ROOT/configs/training/gemini_gpu0_master_queue_20261227.json"}
if [[ "${GPU:-0}" != 0 || "${CUDA_VISIBLE_DEVICES-0}," != 0,* ]]; then
  echo '只允许物理 GPU 0，请检查 GPU 和 CUDA_VISIBLE_DEVICES。' >&2
  exit 2
fi
[[ -x "$PYTHON_BIN" ]] || { echo "找不到 Python，请指定 PYTHON=$PYTHON_BIN" >&2; exit 2; }
[[ -f "$PATHS_FILE" ]] || { echo "找不到服务器配置 $PATHS_FILE" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 GPUS=1 HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
queue=("$PYTHON_BIN" -u -B "$REPO_ROOT/full_training/experiments/next_stage/gpu0_queue.py")
opts=(--queue-file "$QUEUE_FILE" --run-root "$RUN_ROOT" --paths "$PATHS_FILE" --gpu 0 --python "$PYTHON_BIN")
case "${1:-start}" in
  status|plan|check|self-check) exec "${queue[@]}" "$1" "${opts[@]}" ;;
  start) ;;
  --retry-skipped) opts+=(--retry-skipped) ;;
  *) echo '用法: start_gemini_gpu0_queue.sh [check|start|status|plan|self-check|--retry-skipped]' >&2; exit 2 ;;
esac
"${queue[@]}" check "${opts[@]}"
mkdir -p "$RUN_ROOT"
nohup "${queue[@]}" run "${opts[@]}" >> "$RUN_ROOT/queue_master.log" 2>&1 < /dev/null &
pid=$!
echo "已提交 GPU 0 队列进程 PID=$pid，启动和训练状态以日志为准。"
echo "tail -f '$RUN_ROOT/queue_master.log'"
echo "bash '$REPO_ROOT/scripts/start_gemini_gpu0_queue.sh' status"
