#!/usr/bin/env bash
# §4.4 语义与深度几何 —— 等容量辅助分类头（aux_head）/ 训练期稀疏深度头（depth_head）。
# 入口脚本：服务器手动执行，不自动排队、不自动启动训练。
#
#   ./run.sh train     <aux_head|depth_head> <out> [gpu]        # 两组各一次（两张卡各跑一组）
#   ./run.sh resume    <aux_head|depth_head> <out> [gpu]        # 同一 out 续训（协议/变体/编码器指纹必须一致）
#   ./run.sh eval      <aux_head|depth_head> <weight> <out> [gpu]  # 读 model_best.pth，先移除训练期分支
#   ./run.sh eval-main <weight> <out> [gpu]                     # main 组：转发底座 evaluate.py（同一口径）
#   ./run.sh smoke                                              # 本机纯 CPU 自检（不产科研结论）
#
# 环境变量：PATHS（默认 configs/paths.local.json，与底座同一份）、PYTHON（默认 python）、
#           BASE_CONFIG（默认 experiments/image/_rgb_base/configs/rgb_sparse_50ep.json）
#
# 协议（docs/EXPERIMENT_PROPOSALS.md §4.1 + §4.4 第二行）：50 轮、单卡全局 12、seed 24549500、
# AdamW 0.001/wd 0.01、5% 预热 + 余弦到 1e-5、AMP；aux_head 加 1.0×辅助 CE，
# depth_head 加 0.1×有效深度点上的对数深度 Smooth L1；推理去掉训练期分支、不输入深度。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$HERE/../_rgb_base"
CONFIG="$HERE/configs/rgb_depth_aux_50ep.json"
BASE_CONFIG="${BASE_CONFIG:-$BASE_DIR/configs/rgb_sparse_50ep.json}"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

case "${1:-}" in
  train)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --variant "${2:?需要 aux_head|depth_head}" --gpu "${4:-0}" \
      --out "${3:?需要 out 目录}"
    ;;
  resume)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --variant "${2:?需要 aux_head|depth_head}" --gpu "${4:-0}" \
      --out "${3:?需要 out 目录}" --resume
    ;;
  eval)
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --variant "${2:?需要 aux_head|depth_head}" \
      --weight "${3:?需要 model_best.pth}" --gpu "${5:-0}" --out "${4:?需要 out 目录}"
    ;;
  eval-main)
    "$PY" "$BASE_DIR/evaluate.py" --paths "$PATHS" --config "$BASE_CONFIG" \
      --weight "${2:?需要底座 model_best.pth}" --gpu "${4:-0}" --out "${3:?需要 out 目录}"
    ;;
  smoke)
    "$PY" "$HERE/smoke.py"
    ;;
  *)
    echo "用法：$0 {train <aux_head|depth_head> <out> [gpu]|resume <变体> <out> [gpu]|" >&2
    echo "          eval <变体> <weight> <out> [gpu]|eval-main <weight> <out> [gpu]|smoke}" >&2
    exit 2
    ;;
esac
