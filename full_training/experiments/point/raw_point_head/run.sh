#!/usr/bin/env bash
# §3.4 第一行｜原始点回填头（zero / geom）—— 入口脚本
#
# 真实训练/评测（服务器；需要 nuScenes、DITR 源码、GPU 0/1）
#   ./run.sh train  <out> <method:zero|geom> [gpu]   # 50 轮完整训练（禁止提前结束）
#   ./run.sh resume <out> <method:zero|geom> [gpu]   # 意外中断后沿用同一协议与同一 method 续训
#   ./run.sh eval   <train_out> [gpu] [tta]          # tta=1|10（默认 1；method 从权重读取）
# 本机结构自检（纯 CPU，不需要数据/GPU；不代替真实训练/评测）
#   ./run.sh smoke
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HERE/configs/raw_head_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

case "${1:-}" in
  train)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --method "${3:?需要 method：zero|geom}" --gpu "${4:-0}" --out "${2:?需要 out 目录}"
    ;;
  resume)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --method "${3:?需要 method：zero|geom}" --gpu "${4:-0}" --out "${2:?需要 out 目录}" --resume
    ;;
  eval)
    TRAIN_OUT="${2:?需要训练输出目录}"
    GPU="${3:-0}"
    TTA="${4:-1}"
    OUT="$TRAIN_OUT/eval"
    ARGS=(--paths "$PATHS" --config "$CONFIG" --weight "$TRAIN_OUT/model/model_best.pth"
          --tta "$TTA" --gpu "$GPU" --out "$OUT")
    if [ "$TTA" = "10" ]; then
      OUT="$TRAIN_OUT/eval_tta10"
      ARGS=(--paths "$PATHS" --config "$CONFIG" --weight "$TRAIN_OUT/model/model_best.pth"
            --tta 10 --gpu "$GPU" --out "$OUT" --compare-to "$TRAIN_OUT/eval/summary.json")
    fi
    "$PY" "$HERE/evaluate.py" "${ARGS[@]}"
    ;;
  smoke)
    "$PY" "$HERE/smoke.py"
    ;;
  *)
    echo "用法：$0 {train|resume|eval|smoke} ..." >&2
    echo "  train  <out> <zero|geom> [gpu]" >&2
    echo "  resume <out> <zero|geom> [gpu]" >&2
    echo "  eval   <train_out> [gpu] [1|10]" >&2
    exit 2
    ;;
esac
