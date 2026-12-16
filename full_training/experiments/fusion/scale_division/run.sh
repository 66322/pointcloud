#!/usr/bin/env bash
# 逐尺度分工（scale_division，50 轮 DITR D0 协议）—— 四组训练 / 续训 / 三条件评测 /
# 同协议对比表 / 自检。
#
# 用法（在仓库根目录或任意目录执行都可以，脚本自己 cd 到仓库根）：
#   ./experiments/fusion/scale_division/run.sh train  four_layer
#   ./experiments/fusion/scale_division/run.sh train  coarsest_only
#   ./experiments/fusion/scale_division/run.sh train  coarse_semantic_fine_detail
#   ./experiments/fusion/scale_division/run.sh train  same_capacity_point
#   ./experiments/fusion/scale_division/run.sh resume coarse_semantic_fine_detail
#   ./experiments/fusion/scale_division/run.sh eval   four_layer          # 三条件，单次原始点
#   ./experiments/fusion/scale_division/run.sh eval-one four_layer clean 10
#   ./experiments/fusion/scale_division/run.sh compare                  # 四组同协议对比表
#   ./experiments/fusion/scale_division/run.sh self-check
#
# 环境变量：PATHS（默认 configs/paths.local.json）、PYTHON、NPROC（默认 1）、MASTER_PORT（29533）、
#           GPU_EVAL（默认 0）、TTA（默认 1=单次恒等；10=五尺度×原/翻）、
#           RUNS（默认 runs/scale_division_50ep）。
# 注意：
#   * 单卡 12 为优先布局；双卡各 6 用 NPROC=2（全局仍 12、50 轮、seed 24549500）；
#   * 本脚本不排队、不自动启动训练；四组各自完整 50 轮、互不共享权重；
#   * 评测只读 model/model_best.pth；训练正常结束后 model/model_resume.pth 会被删除（AGENTS §4）。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
EXP="$HERE"
CONFIG="$EXP/configs/scale_division_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"
NPROC="${NPROC:-1}"
MASTER_PORT="${MASTER_PORT:-29533}"
GPU_EVAL="${GPU_EVAL:-0}"
TTA="${TTA:-1}"
RUNS="${RUNS:-runs/scale_division_50ep}"
TREATMENTS="four_layer coarsest_only coarse_semantic_fine_detail same_capacity_point"

cd "$ROOT"

run_dir() {
  local treatment="$1"
  echo "$RUNS/$treatment"
}

case "${1:-}" in
  train|resume)
    MODE="$1"
    TREATMENT="${2:?需要组别：$TREATMENTS}"
    OUT="${3:-$(run_dir "$TREATMENT")}"
    EXTRA=""
    if [ "$MODE" = "resume" ]; then EXTRA="--resume"; fi
    # shellcheck disable=SC2086
    torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
      "$EXP/train.py" --paths "$PATHS" --config "$CONFIG" \
      --treatment "$TREATMENT" --out "$OUT" $EXTRA
    ;;
  eval)
    TREATMENT="${2:?需要组别：$TREATMENTS}"
    OUT="$(run_dir "$TREATMENT")"
    for CONDITION in clean only_front none; do
      "$PY" "$EXP/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
        --treatment "$TREATMENT" --condition "$CONDITION" --tta "${3:-$TTA}" \
        --weight "$OUT/model/model_best.pth" --out "$RUNS/eval" --gpu "$GPU_EVAL"
    done
    ;;
  eval-one)
    TREATMENT="${2:?需要组别：$TREATMENTS}"
    CONDITION="${3:?需要 clean|only_front|none}"
    OUT="$(run_dir "$TREATMENT")"
    "$PY" "$EXP/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --treatment "$TREATMENT" --condition "$CONDITION" --tta "${4:-$TTA}" \
      --weight "$OUT/model/model_best.pth" --out "$RUNS/eval" --gpu "$GPU_EVAL"
    ;;
  compare)
    "$PY" "$EXP/evaluate.py" --compare --config "$CONFIG" --out "$RUNS/eval"
    ;;
  self-check)
    "$PY" "$EXP/smoke.py" --config "$CONFIG"
    "$PY" "$EXP/train.py" --self-check --config "$CONFIG"
    "$PY" "$EXP/evaluate.py" --self-check --config "$CONFIG"
    ;;
  *)
    sed -n '2,20p' "${BASH_SOURCE[0]}" >&2
    echo "未知子命令：${1:-}（train|resume|eval|eval-one|compare|self-check）" >&2
    exit 2
    ;;
esac
