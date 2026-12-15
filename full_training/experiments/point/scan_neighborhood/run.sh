#!/usr/bin/env bash
# 扫描稀疏与三维近邻（scan_neighborhood）入口：纯 CPU 冒烟 / 结构自检 / 四格训练 / 续训 / 评测 / 效应量
#
#   ./run.sh smoke                          # 纯 CPU 合成点冒烟（不读数据、不产科研结论）
#   ./run.sh check                          # train --self-check（协议 + 四格登记核对）
#   ./run.sh train  <out> <method> [gpu]    # method ∈ e0|e1|s0|s1；gpu ∈ 0|1
#   ./run.sh resume <out> <method> [gpu]
#   ./run.sh eval   <out> <method> [gpu] [tta]   # tta=1（默认）或 10
#   ./run.sh effects <out> <e0.json> <e1.json> <s0.json> <s1.json>
#
# 需要仓库根目录的 configs/paths.local.json（可用 PATHS 覆盖）。脚本先 cd 到仓库根目录，
# <out> 与 PATHS 都按仓库根目录解析。训练默认 50 轮完整训练，不支持短训（见 README「协议」）。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
CONFIG="$HERE/configs/scan_50ep.json"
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
    "$PY" -m experiments.point.scan_neighborhood.train --self-check
    ;;
  train)
    "$PY" "$TRAIN" --paths "$PATHS" --config "$CONFIG" --gpu "${4:-0}" \
      --method "${3:?需要 method：e0|e1|s0|s1}" --out "${2:?需要训练输出目录}"
    ;;
  resume)
    "$PY" "$TRAIN" --paths "$PATHS" --config "$CONFIG" --gpu "${4:-0}" \
      --method "${3:?需要 method：e0|e1|s0|s1}" --out "${2:?需要训练输出目录}" --resume
    ;;
  eval)
    OUT="${2:?需要训练输出目录}"
    METHOD="${3:?需要 method：e0|e1|s0|s1}"
    GPU="${4:-0}"
    TTA="${5:-1}"
    if [ "$TTA" = "10" ]; then
      "$PY" "$EVAL" --paths "$PATHS" --config "$CONFIG" --gpu "$GPU" --method "$METHOD" \
        --weight "$OUT/model/model_best.pth" --tta 10 --out "$OUT/eval_tta10" \
        --compare-to "$OUT/eval/summary.json"
    else
      "$PY" "$EVAL" --paths "$PATHS" --config "$CONFIG" --gpu "$GPU" --method "$METHOD" \
        --weight "$OUT/model/model_best.pth" --tta 1 --out "$OUT/eval"
    fi
    ;;
  effects)
    OUT="${2:?需要效应量输出目录}"
    "$PY" "$EVAL" --out "$OUT" --compare-runs \
      "e0=${3:?需要 e0 summary},e1=${4:?需要 e1 summary},s0=${5:?需要 s0 summary},s1=${6:?需要 s1 summary}"
    ;;
  *)
    echo "用法：$0 {smoke|check|train|resume|eval|effects} ..." >&2
    exit 2
    ;;
esac
