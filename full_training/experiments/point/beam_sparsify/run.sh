#!/usr/bin/env bash
# 整束 / 等点数均匀回波稀疏（§3.4 第三行、§3.6 第 1 条）—— 入口脚本
#
# 真实训练/评测（服务器；需要 nuScenes、DITR 源码、GPU 0/1）：
#   ./run.sh train  <beam|uniform> <out> [gpu]      # 50 轮完整训练（禁止提前结束）
#   ./run.sh resume <beam|uniform> <out> [gpu]      # 意外中断后沿用同一协议续训
#   ./run.sh eval   <train_out> [gpu] [tta] [sparsity] [mode]   # 单条件评测
#   ./run.sh eval-grid <train_out> [gpu] [tta]      # clean + 0.2/0.5/0.7 × beam/uniform
# 本机结构自检（纯 CPU，不需要数据/GPU；不代替真实训练/评测）：
#   ./run.sh smoke
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HERE/configs/beam_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

usage() {
  echo "用法：" >&2
  echo "  $0 train  <beam|uniform> <out> [gpu]" >&2
  echo "  $0 resume <beam|uniform> <out> [gpu]" >&2
  echo "  $0 eval   <train_out> [gpu] [1|10] [sparsity] [beam|uniform]" >&2
  echo "  $0 eval-grid <train_out> [gpu] [1|10]" >&2
  echo "  $0 smoke" >&2
  exit 2
}

case "${1:-}" in
  train)
    METHOD="${2:?需要 beam|uniform}"
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --method "$METHOD" --gpu "${4:-0}" --out "${3:?需要 out 目录}"
    ;;
  resume)
    METHOD="${2:?需要 beam|uniform}"
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --method "$METHOD" --gpu "${4:-0}" --out "${3:?需要 out 目录}" --resume
    ;;
  eval)
    TRAIN_OUT="${2:?需要训练输出目录}"
    GPU="${3:-0}"
    TTA="${4:-1}"
    SPARSITY="${5:-0}"
    MODE="${6:-none}"
    SUFFIX="clean"
    if [ "$SPARSITY" != "0" ]; then
      SUFFIX="${MODE}_${SPARSITY}"
    fi
    ARGS=(--paths "$PATHS" --config "$CONFIG"
          --weight "$TRAIN_OUT/model/model_best.pth" --tta "$TTA" --gpu "$GPU"
          --sparsity "$SPARSITY" --out "$TRAIN_OUT/eval_${SUFFIX}")
    if [ "$SPARSITY" != "0" ]; then
      ARGS+=(--sparsity-mode "$MODE")
    fi
    "$PY" "$HERE/evaluate.py" "${ARGS[@]}"
    ;;
  eval-grid)
    TRAIN_OUT="${2:?需要训练输出目录}"
    GPU="${3:-0}"
    TTA="${4:-1}"
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --weight "$TRAIN_OUT/model/model_best.pth" --tta "$TTA" --gpu "$GPU" \
      --sparsity 0 --out "$TRAIN_OUT/eval_clean"
    for SPARSITY in 0.2 0.5 0.7; do
      for MODE in beam uniform; do
        "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
          --weight "$TRAIN_OUT/model/model_best.pth" --tta "$TTA" --gpu "$GPU" \
          --sparsity "$SPARSITY" --sparsity-mode "$MODE" \
          --out "$TRAIN_OUT/eval_${MODE}_${SPARSITY}"
      done
    done
    ;;
  smoke)
    "$PY" "$HERE/smoke.py"
    ;;
  *)
    usage
    ;;
esac
