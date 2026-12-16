#!/usr/bin/env bash
# §3.6 完整纯点整网（整束稀疏 + E + U + 回填头 + 格内均衡损失）—— 入口脚本
#
# 真实训练/评测（服务器；需要 nuScenes、DITR/pointcept 源码、spconv、GPU 0/1）
#   ./run.sh train   <out> <ablation> [gpu]      # 50 轮完整训练（禁止提前结束）
#   ./run.sh resume  <out> <ablation> [gpu]      # 意外中断后沿用同一协议与同一 ablation 续训
#   ./run.sh eval    <train_out> [gpu] [tta]     # 单次/十组 TTA（消融从权重里读，不手填）
#   ./run.sh sparse  <train_out> <ratio> <beam|uniform> [gpu] [tta]   # 稀疏扰动条件
# 本机结构自检（纯 CPU，不需要数据/GPU/pointcept；不代替真实训练/评测）
#   ./run.sh smoke
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HERE/configs/full_point_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

usage() {
  cat >&2 <<'EOF'
用法：run.sh {train|resume|eval|sparse|smoke} ...
  train  <out> <ablation> [gpu]                          ablation=full|minus_beam|minus_encoder|minus_decoder|zero_geom
  resume <out> <ablation> [gpu]
  eval   <train_out> [gpu] [tta]                         tta=1|10（默认 1；消融从权重读）
  sparse <train_out> <ratio> <beam|uniform> [gpu] [tta]  ratio=0.2|0.5|0.7
  smoke
EOF
  exit 2
}

case "${1:-}" in
  train|resume)
    ACTION="$1"
    TRAIN_OUT="${2:?需要 out 目录}"
    ABLATION="${3:?需要 ablation：full|minus_beam|minus_encoder|minus_decoder|zero_geom}"
    GPU="${4:-0}"
    ARGS=(--paths "$PATHS" --config "$CONFIG" --ablation "$ABLATION" --gpu "$GPU" --out "$TRAIN_OUT")
    if [ "$ACTION" = "resume" ]; then
      ARGS+=(--resume)
    fi
    "$PY" "$HERE/train.py" "${ARGS[@]}"
    ;;
  eval)
    TRAIN_OUT="${2:?需要训练输出目录}"
    GPU="${3:-0}"
    TTA="${4:-1}"
    WEIGHT="$TRAIN_OUT/model/model_best.pth"
    if [ "$TTA" = "10" ]; then
      "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" --weight "$WEIGHT" \
        --tta 10 --gpu "$GPU" --out "$TRAIN_OUT/eval_tta10" \
        --compare-to "$TRAIN_OUT/eval/summary.json"
    else
      "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" --weight "$WEIGHT" \
        --tta 1 --gpu "$GPU" --out "$TRAIN_OUT/eval"
    fi
    ;;
  sparse)
    TRAIN_OUT="${2:?需要训练输出目录}"
    RATIO="${3:?需要稀疏比例：0.2|0.5|0.7}"
    MODE="${4:?需要稀疏模式：beam|uniform}"
    GPU="${5:-0}"
    TTA="${6:-1}"
    OUT="$TRAIN_OUT/eval_${MODE}_${RATIO}"
    ARGS=(--paths "$PATHS" --config "$CONFIG" --weight "$TRAIN_OUT/model/model_best.pth"
          --tta "$TTA" --gpu "$GPU" --out "$OUT" --sparsity "$RATIO" --sparsity-mode "$MODE")
    if [ "$TTA" = "10" ]; then
      OUT="$TRAIN_OUT/eval_${MODE}_${RATIO}_tta10"
      ARGS=(--paths "$PATHS" --config "$CONFIG" --weight "$TRAIN_OUT/model/model_best.pth"
            --tta 10 --gpu "$GPU" --out "$OUT" --sparsity "$RATIO" --sparsity-mode "$MODE")
    fi
    "$PY" "$HERE/evaluate.py" "${ARGS[@]}"
    ;;
  smoke)
    "$PY" "$HERE/smoke.py"
    ;;
  *)
    usage
    ;;
esac
