#!/usr/bin/env bash
# P1 纯点局部结构残差 —— 入口脚本
#
# 真实训练/评测（服务器；需要 nuScenes、DITR 源码与权重、GPU 0/1）
#   ./run.sh train  <out> <b9_fresh_lidar|ptv3_redesign_pointwise|ptv3_redesign_lss> [gpu]
#   ./run.sh resume <out> <method> [gpu]
#   ./run.sh eval   <out> [gpu]            # 组别取检查点记录值
# 本机链路检查（合成批；只证明接线）
#   ./run.sh smoke
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
CONFIG="$HERE/configs/local_structure_10ep.json"
MOCK_CONFIG="$HERE/configs/mock_smoke.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

case "${1:-}" in
  train)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --method "${3:?需要 method}" --gpu "${4:-0}" --out "${2:?需要 out 目录}"
    ;;
  resume)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --method "${3:?需要 method}" --gpu "${4:-0}" --out "${2:?需要 out 目录}" --resume
    ;;
  eval)
    # 读取训练目录下的 model_best.pth；评测输出写到单独的 eval 目录
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --train-out "${2:?需要训练输出目录}" --gpu "${3:-0}" \
      --out "${2:?需要训练输出目录}/eval"
    ;;
  smoke)
    # mock 工具保留在历史目录；真实方案目录不含 smoke 入口
    MOCK="$ROOT/experiments/training/lidar_only_deployment"
    for arm in lidar_only lidar_only_subvoxel_bypass; do
      "$PY" "$MOCK/smoke_train.py" --config "$MOCK/configs/mock_smoke.json" \
        --backend mock --steps 2 --arm "$arm" --out "$ROOT/runs/_p1_smoke_$arm"
    done
    "$PY" "$MOCK/smoke_evaluate.py" \
      --checkpoint "$ROOT/runs/_p1_smoke_lidar_only/checkpoint.pth" --backend mock \
      --out "$ROOT/runs/_p1_smoke_eval"
    ;;
  *)
    echo "用法：$0 {train|resume|eval|smoke} ..." >&2
    exit 2
    ;;
esac
