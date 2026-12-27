#!/usr/bin/env bash
# 服务器 GPU 0 单卡满全局批量串行容错队列一键后台启动入口（gemini 分支）。
#
# 特性：
#   1. 严格锁定物理 GPU 0（CUDA_VISIBLE_DEVICES=0），自动透传项目 Conda Python 与离线 HF/SAM2 路径；
#   2. 串行执行阶段一至阶段六全部实验（一个跑完自动启动下一个）；
#   3. 任一实验预检不满足（如暂未放置 SAM2 权重或某外部仓库缺依赖）或运行异常退出时，
#      自动落盘日志并跳过该实验，继续执行队列中下一个独立实验，绝不卡死整条流水线！
#
# 用法（在服务器上执行）：
#   ENV=/home/jovyan/miniconda3/envs/pointcept-torch2.5.0-cu12.4 \
#   PATHS=/home/jovyan/zzx/pointcloud/configs/paths.local.json \
#   bash scripts/start_gemini_gpu0_queue.sh
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_DIR=${ENV:-/home/jovyan/miniconda3/envs/pointcept-torch2.5.0-cu12.4}
PYTHON_BIN=${PYTHON:-"$ENV_DIR/bin/python"}
PATHS_FILE=${PATHS:-"$REPO_ROOT/configs/paths.local.json"}
RUN_ROOT=${RUN_ROOT:-"$REPO_ROOT/runs/gemini_gpu0_next_stage_20261227_r01"}
QUEUE_FILE=${QUEUE_FILE:-"$REPO_ROOT/configs/training/gemini_gpu0_master_queue_20261227.json"}
GPU_ID=${GPU:-0}

if [ ! -x "$PYTHON_BIN" ]; then
  echo "错误：找不到指定的项目 Python 解释器：$PYTHON_BIN（请通过 ENV=... 或 PYTHON=... 指定）" >&2
  exit 2
fi
if [ ! -f "$PATHS_FILE" ]; then
  echo "错误：找不到服务器路径配置文件：$PATHS_FILE" >&2
  exit 2
fi

mkdir -p "$RUN_ROOT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "[start_gemini_gpu0_queue] 先运行本地契约与语法快速自检..."
"$PYTHON_BIN" -u "$REPO_ROOT/full_training/experiments/next_stage/gpu0_queue.py" status \
  --queue-file "$QUEUE_FILE" --run-root "$RUN_ROOT" --paths "$PATHS_FILE" --gpu "$GPU_ID" --python "$PYTHON_BIN"

nohup "$PYTHON_BIN" -u "$REPO_ROOT/full_training/experiments/next_stage/gpu0_queue.py" run \
  --queue-file "$QUEUE_FILE" \
  --run-root "$RUN_ROOT" \
  --paths "$PATHS_FILE" \
  --gpu "$GPU_ID" \
  --python "$PYTHON_BIN" \
  > "$RUN_ROOT/queue_master.log" 2>&1 &

QUEUE_PID=$!
echo "$QUEUE_PID" > "$RUN_ROOT/queue.pid"
echo "[start_gemini_gpu0_queue] 已在后台启动 GPU-$GPU_ID 串行容错队列：PID=$QUEUE_PID"
echo "  查看实时进度：\"$PYTHON_BIN\" \"$REPO_ROOT/full_training/experiments/next_stage/gpu0_queue.py\" status --queue-file \"$QUEUE_FILE\" --run-root \"$RUN_ROOT\" --paths \"$PATHS_FILE\""
echo "  查看主控日志：tail -f \"$RUN_ROOT/queue_master.log\""
