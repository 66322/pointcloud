#!/usr/bin/env bash
# F 组（点云始终给完整预测，图像只修正自己看得到的点）—— 训练 / 续训 / 三条件评测入口
#
# 用法（任意目录执行都可以，脚本自己 cd 到仓库根）：
#   ./experiments/fusion/point_independent_correction/run.sh smoke
#   ./experiments/fusion/point_independent_correction/run.sh self-check
#   ./experiments/fusion/point_independent_correction/run.sh train  runs/ditr_f_point_independent_correction_r01
#   ./experiments/fusion/point_independent_correction/run.sh resume runs/ditr_f_point_independent_correction_r01
#   ./experiments/fusion/point_independent_correction/run.sh eval   runs/ditr_f_point_independent_correction_r01 [tta，默认 10]
#   ./experiments/fusion/point_independent_correction/run.sh eval-one runs/ditr_f_point_independent_correction_r01 clean [tta]
#   ./experiments/fusion/point_independent_correction/run.sh eval-none-point runs/ditr_f_point_independent_correction_r01 [tta]
#
# 环境变量：PATHS（默认 configs/paths.local.json）、PYTHON、NPROC（默认 1）、
#           MASTER_PORT（默认 29532）、GPU_EVAL（默认 0）、TTA（默认 10）
#
# 注意：
#   * 双卡训练用 torchrun --nproc_per_node=2（协议：每卡 batch 6、全局 12、50 轮、seed 24549500）；
#   * 不自动启动训练、不改配置；训练只留 model/model_best.pth，恢复权重正常结束后删除；
#   * 评测只读 model/model_best.pth，三条件各写 <out>/<condition>/summary.json。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
CONFIG="$HERE/configs/f_group_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"
NPROC="${NPROC:-1}"
MASTER_PORT="${MASTER_PORT:-29532}"
GPU_EVAL="${GPU_EVAL:-0}"
TTA="${TTA:-10}"

cd "$ROOT"

case "${1:-}" in
  smoke)
    "$PY" "$HERE/smoke.py"
    ;;
  compile)
    "$PY" -m py_compile "$HERE/model.py" "$HERE/evaluate.py" "$HERE/train.py" "$HERE/smoke.py"
    ;;
  self-check)
    "$PY" -m py_compile "$HERE/model.py" "$HERE/evaluate.py" "$HERE/train.py" "$HERE/smoke.py"
    "$PY" "$HERE/smoke.py"
    "$PY" "$HERE/train.py" --self-check
    "$PY" "$HERE/evaluate.py" --self-check
    ;;
  train)
    OUT="${2:?需要训练输出目录}"
    torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
      "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" --out "$OUT"
    ;;
  resume)
    OUT="${2:?需要训练输出目录}"
    torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
      "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" --out "$OUT" --resume
    ;;
  eval)
    OUT="${2:?需要训练输出目录}"
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --weight "$OUT/model/model_best.pth" --out "$OUT/eval" \
      --condition clean --tta "${3:-$TTA}" --gpu "$GPU_EVAL"
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --weight "$OUT/model/model_best.pth" --out "$OUT/eval" \
      --condition only_front --tta "${3:-$TTA}" --gpu "$GPU_EVAL"
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --weight "$OUT/model/model_best.pth" --out "$OUT/eval" \
      --condition none --tta "${3:-$TTA}" --gpu "$GPU_EVAL"
    ;;
  eval-one)
    OUT="${2:?需要训练输出目录}"
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --weight "$OUT/model/model_best.pth" --out "$OUT/eval" \
      --condition "${3:?需要 clean|only_front|none}" --tta "${4:-$TTA}" --gpu "$GPU_EVAL"
    ;;
  eval-none-point)
    OUT="${2:?需要训练输出目录}"
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --weight "$OUT/model/model_best.pth" --out "$OUT/eval-point-only" \
      --condition none --tta "${3:-$TTA}" --gpu "$GPU_EVAL" --skip-vision
    ;;
  *)
    echo "用法：$0 {smoke|compile|self-check|train|resume|eval|eval-one|eval-none-point} ..." >&2
    exit 2
    ;;
esac
