#!/usr/bin/env bash
# F0 无效视觉特征隔离 —— 一键入口
# 用法：
#   ./run.sh smoke                 # 本机 CPU 链路验证（无数据/无 GPU）
#   ./run.sh train <run_id>        # 服务器真实训练（默认处理 valid_isolated）
#   ./run.sh control <run_id>      # 服务器对照（valid_both）
#   ./run.sh eval <run_id>         # 评测已有 checkpoint
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CONFIG="$HERE/configs/f0_6ep.json"
PY="${PYTHON:-python}"

case "${1:-smoke}" in
  smoke)
    OUT="$ROOT/runs/_f0_smoke"
    "$PY" "$HERE/train.py" --config "$CONFIG" --backend mock --steps 2 --out "$OUT"
    "$PY" "$HERE/evaluate.py" --checkpoint "$OUT/checkpoint.pth" --backend mock --out "$OUT/eval"
    ;;
  train)
    OUT="$ROOT/runs/${2:?需要 run_id}"
    "$PY" "$HERE/train.py" --config "$CONFIG" --paths configs/paths.local.json \
        --backend upstream --gpu "${GPU:-0}" --out "$OUT"
    "$PY" "$HERE/evaluate.py" --checkpoint "$OUT/checkpoint.pth" --paths configs/paths.local.json \
        --backend upstream --gpu "${GPU:-0}" --out "$OUT/eval"
    ;;
  control)
    OUT="$ROOT/runs/${2:?需要 run_id}"
    "$PY" "$HERE/train.py" --config "$CONFIG" --paths configs/paths.local.json \
        --backend upstream --gpu "${GPU:-0}" --treatment valid_both --out "$OUT"
    ;;
  eval)
    OUT="$ROOT/runs/${2:?需要 run_id}"
    "$PY" "$HERE/evaluate.py" --checkpoint "$OUT/checkpoint.pth" --paths configs/paths.local.json \
        --backend upstream --gpu "${GPU:-0}" --out "$OUT/eval"
    ;;
  *)
    echo "未知子命令：$1" >&2
    exit 2
    ;;
esac
