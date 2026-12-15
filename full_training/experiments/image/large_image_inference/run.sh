#!/usr/bin/env bash
# §5.1 图像细节、网格与偏航 —— 固定 L2 四层 control 末轮权重的推理期图像输入。
#
# 真实评测（服务器，仓库根目录；只用授权 GPU 0/1）：
#   ./run.sh eval  <a_baseline|b_upsampled|c_direct> <clean|yaw_m3|yaw_p3> [gpu]
#   ./run.sh a     <clean|yaw_m3|yaw_p3> [gpu]     # a_baseline 的可选口径自检
#   ./run.sh sweep [gpu]                           # B/C × 三个角度，共 6 次
# 本机纯 CPU 自检（无科研结论）：
#   ./run.sh smoke
#
# 环境变量：PATHS（默认 configs/paths.local.json）、PYTHON、OUT_ROOT
#           （默认 runs/large_image_inference，每次评测写到 <OUT_ROOT>/<variant>_<condition>/eval）
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HERE/configs/large_image_inference.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"
OUT_ROOT="${OUT_ROOT:-runs/large_image_inference}"

eval_one() {
  local variant="$1" condition="$2" gpu="${3:-0}"
  local out="$OUT_ROOT/${variant}_${condition}/eval"
  "$PY" "$HERE/evaluate.py" \
    --paths "$PATHS" \
    --config "$CONFIG" \
    --variant "$variant" \
    --condition "$condition" \
    --gpu "$gpu" \
    --out "$out"
}

case "${1:-}" in
  eval)
    eval_one "${2:?需要 variant：a_baseline|b_upsampled|c_direct}" \
             "${3:?需要 condition：clean|yaw_m3|yaw_p3}" "${4:-0}"
    ;;
  a)
    eval_one a_baseline "${2:?需要 condition：clean|yaw_m3|yaw_p3}" "${3:-0}"
    ;;
  sweep)
    gpu="${2:-0}"
    for variant in b_upsampled c_direct; do
      for condition in clean yaw_m3 yaw_p3; do
        eval_one "$variant" "$condition" "$gpu"
      done
    done
    ;;
  smoke)
    "$PY" "$HERE/smoke.py"
    ;;
  *)
    echo "用法：$0 {eval <variant> <condition> [gpu]|a <condition> [gpu]|sweep [gpu]|smoke}" >&2
    exit 2
    ;;
esac
