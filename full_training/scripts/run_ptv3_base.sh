#!/usr/bin/env bash
# PTv3 纯点底座入口：训练 / 续训 / 评测（含十组 TTA 分支）
#
#   ./run_ptv3_base.sh train  <out> [gpu]
#   ./run_ptv3_base.sh resume <out> [gpu]
#   ./run_ptv3_base.sh eval   <out> [gpu] [tta]     # tta=1（默认）或 10
#
# 需要仓库根目录的 configs/paths.local.json（可用 PATHS 覆盖）。脚本会先 cd 到仓库根目录，
# 因此 <out>、PATHS 都按仓库根目录解析。十组 TTA 写到 <out>/eval_tta10，并与 <out>/eval/summary.json 对比。
# 训练不支持短训：默认 50 轮完整训练（见 experiments/point/_ptv3_base/README.md）。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
CONFIG="$ROOT/experiments/point/_ptv3_base/configs/ptv3_50ep.json"
TRAIN="$ROOT/experiments/point/_ptv3_base/train.py"
EVAL="$ROOT/experiments/point/_ptv3_base/evaluate.py"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

cd "$ROOT"

case "${1:-}" in
  train)
    "$PY" "$TRAIN" --paths "$PATHS" --config "$CONFIG" --gpu "${3:-0}" \
      --out "${2:?需要训练输出目录}"
    ;;
  resume)
    "$PY" "$TRAIN" --paths "$PATHS" --config "$CONFIG" --gpu "${3:-0}" \
      --out "${2:?需要训练输出目录}" --resume
    ;;
  eval)
    OUT="${2:?需要训练输出目录}"
    GPU="${3:-0}"
    TTA="${4:-1}"
    if [ "$TTA" = "10" ]; then
      "$PY" "$EVAL" --paths "$PATHS" --config "$CONFIG" --gpu "$GPU" \
        --weight "$OUT/model/model_best.pth" --tta 10 --out "$OUT/eval_tta10" \
        --compare-to "$OUT/eval/summary.json"
    else
      "$PY" "$EVAL" --paths "$PATHS" --config "$CONFIG" --gpu "$GPU" \
        --weight "$OUT/model/model_best.pth" --tta 1 --out "$OUT/eval"
    fi
    ;;
  *)
    echo "用法：$0 {train|resume|eval} <out> [gpu] [tta]" >&2
    exit 2
    ;;
esac
