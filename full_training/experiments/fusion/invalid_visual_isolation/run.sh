#!/usr/bin/env bash
# F0′（无效视觉特征隔离，50 轮 DITR D0 协议）—— 严格 2×2 + 历史组训练 / 续训 / 三条件评测 /
# 同协议对比表 / 赋值诊断 / 自检。
#
# 用法（在仓库根目录或任意目录执行都可以，脚本自己 cd 到仓库根）：
#   ./experiments/fusion/invalid_visual_isolation/run.sh train  original
#   ./experiments/fusion/invalid_visual_isolation/run.sh train  masked_max
#   ./experiments/fusion/invalid_visual_isolation/run.sh train  masked_max_all_rows
#   ./experiments/fusion/invalid_visual_isolation/run.sh train  valid_rows
#   ./experiments/fusion/invalid_visual_isolation/run.sh train  masked_max_valid_rows
#   ./experiments/fusion/invalid_visual_isolation/run.sh resume valid_rows
#   ./experiments/fusion/invalid_visual_isolation/run.sh eval   valid_rows      # 三条件，单次原始点
#   ./experiments/fusion/invalid_visual_isolation/run.sh eval-one valid_rows clean 10
#   ./experiments/fusion/invalid_visual_isolation/run.sh pairs  valid_rows      # 净改对 + 视锥内外
#   ./experiments/fusion/invalid_visual_isolation/run.sh compare                # 同协议对比表
#   ./experiments/fusion/invalid_visual_isolation/run.sh audit                  # 赋值诊断（paths.weight）
#   ./experiments/fusion/invalid_visual_isolation/run.sh audit <weight.pth> 150
#   ./experiments/fusion/invalid_visual_isolation/run.sh self-check
#
# 环境变量：PATHS（默认 configs/paths.local.json）、PYTHON、NPROC（默认 1）、MASTER_PORT（29532）、
#           GPU_EVAL（默认 0）、TTA（默认 1=单次恒等；10=五尺度×原/翻）、RUNS（默认 runs/f0_isolated_50ep）。
# 注意：
#   * 双卡训练用 torchrun --nproc_per_node=2（协议要求每卡 batch 6、全局 12、50 轮、seed 24549500）；
#   * 本脚本不排队、不自动启动训练；五组各自完整 50 轮、互不共享权重；
#   * 评测只读 model/model_best.pth；训练正常结束后 model/model_resume.pth 会被删除（AGENTS §4）。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
EXP="$HERE"
CONFIG="$EXP/configs/f0_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"
NPROC="${NPROC:-1}"
MASTER_PORT="${MASTER_PORT:-29532}"
GPU_EVAL="${GPU_EVAL:-0}"
TTA="${TTA:-1}"
RUNS="${RUNS:-runs/f0_isolated_50ep}"

cd "$ROOT"

run_dir() {
  local treatment="$1"
  echo "$RUNS/$treatment"
}

case "${1:-}" in
  train|resume)
    MODE="$1"
    TREATMENT="${2:?需要组别：original|masked_max|masked_max_all_rows|valid_rows|masked_max_valid_rows}"
    OUT="${3:-$(run_dir "$TREATMENT")}"
    EXTRA=""
    if [ "$MODE" = "resume" ]; then EXTRA="--resume"; fi
    # shellcheck disable=SC2086
    torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
      "$EXP/train.py" --paths "$PATHS" --config "$CONFIG" \
      --treatment "$TREATMENT" --out "$OUT" $EXTRA
    ;;
  eval)
    TREATMENT="${2:?需要组别}"
    OUT="$(run_dir "$TREATMENT")"
    for CONDITION in clean only_front none; do
      "$PY" "$EXP/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
        --treatment "$TREATMENT" --condition "$CONDITION" --tta "${3:-$TTA}" \
        --weight "$OUT/model/model_best.pth" --out "$RUNS/eval" --gpu "$GPU_EVAL"
    done
    ;;
  eval-one)
    TREATMENT="${2:?需要组别}"
    CONDITION="${3:?需要 clean|only_front|none}"
    OUT="$(run_dir "$TREATMENT")"
    "$PY" "$EXP/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --treatment "$TREATMENT" --condition "$CONDITION" --tta "${4:-$TTA}" \
      --weight "$OUT/model/model_best.pth" --out "$RUNS/eval" --gpu "$GPU_EVAL"
    ;;
  pairs)
    TREATMENT="${2:?需要组别}"
    OUT="$(run_dir "$TREATMENT")"
    "$PY" "$EXP/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --treatment "$TREATMENT" --pairs "clean:none,only_front:none" \
      --weight "$OUT/model/model_best.pth" --out "$RUNS/eval" --gpu "$GPU_EVAL"
    ;;
  compare)
    "$PY" "$EXP/evaluate.py" --compare --config "$CONFIG" --out "$RUNS/eval"
    ;;
  audit)
    WEIGHT="${2:-}"
    FRAMES="${3:-}"
    if [ -n "$FRAMES" ]; then FRAMES="--frames $FRAMES"; fi
    # shellcheck disable=SC2086
    if [ -n "$WEIGHT" ]; then
      "$PY" "$EXP/audit.py" --audit-assignment --paths "$PATHS" --config "$CONFIG" \
        --weight "$WEIGHT" --gpu "$GPU_EVAL" --out "$RUNS/audit" $FRAMES
    else
      "$PY" "$EXP/audit.py" --audit-assignment --paths "$PATHS" --config "$CONFIG" \
        --gpu "$GPU_EVAL" --out "$RUNS/audit" $FRAMES
    fi
    ;;
  self-check)
    "$PY" "$EXP/smoke.py" --config "$CONFIG"
    "$PY" "$EXP/train.py" --self-check --config "$CONFIG"
    "$PY" "$EXP/evaluate.py" --self-check --config "$CONFIG"
    ;;
  *)
    sed -n '2,25p' "${BASH_SOURCE[0]}" >&2
    echo "未知子命令：${1:-}（train|resume|eval|eval-one|pairs|compare|audit|self-check）" >&2
    exit 2
    ;;
esac
