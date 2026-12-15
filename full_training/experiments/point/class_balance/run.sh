#!/usr/bin/env bash
# 类别均衡 / 背景误报监督（§3.4 第四行）—— 入口脚本
#
# 三组（p0 复用已有自训，不训练）：
#   p0    原 CE+Lovász（复用现有自训最佳权重，只评测）
#   freq  训练集类别频率平方根倒数加权 CE（归一、截断 [0.5,2]），Lovász 不变
#   bgfp  原 CE + 背景误报项：每帧最高前景置信的 10% 背景点加 0.2 倍 CE，
#         固定类别对（植被→摩托车、人造物→挂车），禁用验证集动态挖例
#
# 真实训练/评测（服务器；需要 nuScenes、DITR 源码、GPU 0/1）：
#   ./run.sh train  <freq|bgfp> <out> [gpu]       # 50 轮完整训练（禁止提前结束）
#   ./run.sh resume <freq|bgfp> <out> [gpu]       # 意外中断后沿用同一协议续训
#   ./run.sh eval   <p0|freq|bgfp> <out> [gpu] [1|10] [weight]
#       p0 的 <out> 是评测输出目录，weight 缺省取协议登记的 P0 权重；
#       freq/bgfp 的 <out> 是训练输出目录，读 <out>/model/model_best.pth
# 本机结构自检（纯 CPU，不需要数据/GPU；不代替真实训练/评测）：
#   ./run.sh smoke
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HERE/configs/class_balance_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

usage() {
  echo "用法：" >&2
  echo "  $0 train  <freq|bgfp> <out> [gpu]" >&2
  echo "  $0 resume <freq|bgfp> <out> [gpu]" >&2
  echo "  $0 eval   <p0|freq|bgfp> <out> [gpu] [1|10] [weight]" >&2
  echo "  $0 smoke" >&2
  exit 2
}

case "${1:-}" in
  train)
    METHOD="${2:?需要 freq|bgfp}"
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --method "$METHOD" --gpu "${4:-0}" --out "${3:?需要 out 目录}"
    ;;
  resume)
    METHOD="${2:?需要 freq|bgfp}"
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --method "$METHOD" --gpu "${4:-0}" --out "${3:?需要 out 目录}" --resume
    ;;
  eval)
    METHOD="${2:?需要 p0|freq|bgfp}"
    OUT="${3:?需要 out 目录}"
    GPU="${4:-0}"
    TTA="${5:-1}"
    WEIGHT="${6:-}"
    if [ "$METHOD" = "p0" ]; then
      # p0：<out> 就是评测输出目录；权重缺省取协议登记的历史自训 P0
      ARGS=(--paths "$PATHS" --config "$CONFIG" --method p0 --tta "$TTA" --gpu "$GPU"
            --out "$OUT")
      if [ -n "$WEIGHT" ]; then
        ARGS+=(--weight "$WEIGHT")
      fi
    else
      OUT_DIR="$OUT/eval"
      if [ "$TTA" = "10" ]; then
        OUT_DIR="$OUT/eval_tta10"
      fi
      ARGS=(--paths "$PATHS" --config "$CONFIG" --method "$METHOD" --tta "$TTA" --gpu "$GPU"
            --weight "$OUT/model/model_best.pth" --out "$OUT_DIR")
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
