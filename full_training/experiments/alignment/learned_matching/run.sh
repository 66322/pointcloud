#!/usr/bin/env bash
# §5.2 学习式局部匹配与全局姿态估计（local / coords）——入口脚本
#
#   协议：docs/EXPERIMENT_PROPOSALS.md §5.2；配置 configs/matching_40ep.json
#   数据：nuScenes 官方 train / val（28,130 / 6,019 帧）；DINOv2-L/14 只从 hf_cache 离线加载
#   记录：<out>/epochs.csv、trajectory.jsonl、summary.json、status.json、config.py、
#         model/model_best.pth（评测只读它）、model/model_resume.pth（正常结束自动删除）
#
# 用法（任意目录可执行；脚本自己 cd 到 repo/full_training）：
#   ./run.sh smoke
#   ./run.sh train  local  0 runs/matching_local_r01
#   ./run.sh train  coords 1 runs/matching_coords_r01
#   ./run.sh resume local  0 runs/matching_local_r01
#   ./run.sh eval   local  0 runs/matching_local_r01        # 验证 7 条件 + 未训练泛化
#   ./run.sh eval-gen local 0 runs/matching_local_r01       # 只跑未训练泛化条件
#
# 环境变量：PATHS=configs/paths.local.json（默认）、PYTHON=python、DEVICE=cuda:0
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
CONFIG="$HERE/configs/matching_40ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"
COMMAND="${1:-help}"
METHOD="${2:-local}"
GPU="${3:-0}"
OUT="${4:-runs/matching_${METHOD}_r01}"

cd "$ROOT"

case "$COMMAND" in
  smoke)
    "$PY" "$HERE/smoke.py"
    ;;
  train)
    "$PY" "$HERE/train.py" --method "$METHOD" --paths "$PATHS" --config "$CONFIG" \
      --gpu "$GPU" --out "$OUT"
    ;;
  resume)
    "$PY" "$HERE/train.py" --method "$METHOD" --paths "$PATHS" --config "$CONFIG" \
      --gpu "$GPU" --out "$OUT" --resume
    ;;
  eval)
    "$PY" "$HERE/evaluate.py" --method "$METHOD" --paths "$PATHS" --config "$CONFIG" \
      --checkpoint "$OUT/model/model_best.pth" --device "${DEVICE:-cuda:$GPU}" \
      --out "$OUT/eval" --conditions all
    ;;
  eval-gen)
    "$PY" "$HERE/evaluate.py" --method "$METHOD" --paths "$PATHS" --config "$CONFIG" \
      --checkpoint "$OUT/model/model_best.pth" --device "${DEVICE:-cuda:$GPU}" \
      --out "$OUT/eval_generalization" --conditions generalization
    ;;
  *)
    sed -n '2,20p' "${BASH_SOURCE[0]}" >&2
    echo "" >&2
    echo "用法：$0 {smoke|train|resume|eval|eval-gen} [method] [gpu] [out]" >&2
    exit 2
    ;;
esac
