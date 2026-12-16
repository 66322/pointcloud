#!/usr/bin/env bash
# 单帧能否学到补密度的几何（occupancy_aux）—— 三组入口脚本
#
# 真实训练（服务器；需要 nuScenes、DITR 源码、GPU 0/1）
#   ./run.sh train  <self|history> <out> [gpu]      # 50 轮完整训练（禁止提前结束）
#   ./run.sh resume <self|history> <out> [gpu]      # 意外中断后沿用同一协议与方法续训
# 真实评测（三组共用；p0 复用已有自训权重，不训练）
#   ./run.sh eval   <p0|self|history> <weight> <out> [gpu] [1|10] [compare_to] [occ_frames]
# 本机结构自检（纯 CPU，不需要数据/GPU；不代替真实训练/评测）
#   ./run.sh smoke
#
# 说明：p0 用历史自训权重时加 PATHS 里没有的信息也没关系；若权重的 lab.treatment 不是
# ptv3_base，需要在命令里显式加 --allow-foreign-weight（脚本用 P0_FOREIGN=1 打开）。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HERE/configs/occupancy_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

case "${1:-}" in
  train)
    METHOD="${2:?需要 self|history}"
    OUT="${3:?需要 out 目录}"
    "$PY" "$HERE/train.py" --method "$METHOD" --paths "$PATHS" --config "$CONFIG" \
      --gpu "${4:-0}" --out "$OUT"
    ;;
  resume)
    METHOD="${2:?需要 self|history}"
    OUT="${3:?需要 out 目录}"
    "$PY" "$HERE/train.py" --method "$METHOD" --paths "$PATHS" --config "$CONFIG" \
      --gpu "${4:-0}" --out "$OUT" --resume
    ;;
  eval)
    METHOD="${2:?需要 p0|self|history}"
    WEIGHT="${3:?需要权重路径}"
    OUT="${4:?需要评测输出目录}"
    GPU="${5:-0}"
    TTA="${6:-1}"
    COMPARE="${7:-}"
    OCC_FRAMES="${8:-0}"
    ARGS=(--method "$METHOD" --paths "$PATHS" --config "$CONFIG"
          --weight "$WEIGHT" --tta "$TTA" --gpu "$GPU" --out "$OUT")
    if [ -n "$COMPARE" ]; then
      ARGS+=(--compare-to "$COMPARE")
    fi
    if [ "$OCC_FRAMES" != "0" ]; then
      ARGS+=(--occ-frames "$OCC_FRAMES")
    fi
    if [ "$METHOD" = "p0" ] && [ "${P0_FOREIGN:-0}" = "1" ]; then
      ARGS+=(--allow-foreign-weight)
    fi
    "$PY" "$HERE/evaluate.py" "${ARGS[@]}"
    ;;
  smoke)
    "$PY" "$HERE/smoke.py"
    ;;
  *)
    echo "用法：$0 {train|resume|eval|smoke} ..." >&2
    echo "  train  <self|history> <out> [gpu]" >&2
    echo "  resume <self|history> <out> [gpu]" >&2
    echo "  eval   <p0|self|history> <weight> <out> [gpu] [1|10] [compare_to] [occ_frames]" >&2
    echo "  smoke" >&2
    exit 2
    ;;
esac
