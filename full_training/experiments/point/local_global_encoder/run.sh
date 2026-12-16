#!/usr/bin/env bash
# E 组（局部-全局编码器）入口：纯 CPU 冒烟 / 结构自检 / 训练 / 续训 / 评测（含十组 TTA）
#
#   ./run.sh smoke                # 纯 CPU 合成点冒烟（不读数据、不产科研结论）
#   ./run.sh check                # 训练入口 --self-check（后端探测 + 协议/机制核对）
#   ./run.sh train  <out> [gpu]
#   ./run.sh resume <out> [gpu]
#   ./run.sh eval   <out> [gpu] [tta]     # tta=1（默认）或 10
#
# 需要仓库根目录的 configs/paths.local.json（可用 PATHS 覆盖）。脚本先 cd 到仓库根目录，
# <out>、PATHS 都按仓库根目录解析。十组 TTA 写到 <out>/eval_tta10，并与 <out>/eval/summary.json 对比。
# 训练默认 50 轮完整训练，不支持短训（见 README「协议」与 AGENTS §3）。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
CONFIG="$HERE/configs/encoder_50ep.json"
TRAIN="$HERE/train.py"
EVAL="$HERE/evaluate.py"
SMOKE="$HERE/smoke.py"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

cd "$ROOT"

case "${1:-}" in
  smoke)
    "$PY" "$SMOKE"
    ;;
  check)
    "$PY" -m experiments.point.local_global_encoder.train --self-check
    ;;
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
    echo "用法：$0 {smoke|check|train|resume|eval} [out] [gpu] [tta]" >&2
    exit 2
    ;;
esac
