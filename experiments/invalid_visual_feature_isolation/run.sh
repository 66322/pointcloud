#!/usr/bin/env bash
# F0 无效视觉特征隔离 —— 入口脚本
#
# 真实训练/评测（服务器；需要 nuScenes、DITR 源码与权重、GPU 0/1）
#   训练：  ./run.sh train  <out>  <valid_isolated|valid_both>  [gpu]
#   续训：  ./run.sh resume <out>  <valid_isolated|valid_both>  [gpu]
#   评测：  ./run.sh eval   <out>  [gpu]        # 组别取检查点记录值
# 本机链路检查（合成批；只证明接线，不是科研结果）
#   ./run.sh smoke
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CONFIG="$HERE/configs/f0_6ep.json"
MOCK_CONFIG="$HERE/configs/mock_smoke.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

case "${1:-}" in
  train)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --treatment "${3:?需要 treatment}" --gpu "${4:-0}" --out "${2:?需要 out 目录}"
    ;;
  resume)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --treatment "${3:?需要 treatment}" --gpu "${4:-0}" --out "${2:?需要 out 目录}" --resume
    ;;
  eval)
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --checkpoint "${2:?需要 out 目录}/model/model_resume.pth" --gpu "${3:-0}" \
      --out "${2:?需要 out 目录}/eval"
    ;;
  smoke)
    for treatment in valid_both valid_isolated; do
      "$PY" "$HERE/smoke_train.py" --config "$MOCK_CONFIG" --backend mock --steps 2 \
        --treatment "$treatment" --out "$ROOT/runs/_f0_smoke_$treatment"
    done
    # smoke_evaluate 从检查点读取 config/treatment（与真实 evaluate 的"以检查点为准"一致）
    "$PY" "$HERE/smoke_evaluate.py" --backend mock \
      --checkpoint "$ROOT/runs/_f0_smoke_valid_isolated/checkpoint.pth" \
      --out "$ROOT/runs/_f0_smoke_eval"
    ;;
  *)
    echo "用法：$0 {train|resume|eval|smoke} ..." >&2
    exit 2
    ;;
esac
