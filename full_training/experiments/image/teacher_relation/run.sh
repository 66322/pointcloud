#!/usr/bin/env bash
# 训练期图像教师 · 关系目标 —— 入口脚本（服务器手动执行，不自动排队、不自动启动训练）
#
#   ./run.sh train    <t1|t2|t3> <out> [gpu]      # 三组各一次（两张卡各跑一组）
#   ./run.sh resume   <t1|t2|t3> <out> [gpu]      # 同一 out 续训
#   ./run.sh eval     <out> [gpu]                 # 读 <out>/model/model_best.pth
#   ./run.sh eval-p0  <p0_checkpoint> <out> [gpu] # 复用 p0 自训权重补同口径单次评测
#   ./run.sh smoke                                # 本机纯 CPU 自检（不产科研结论）
#
# 需要先准备 configs/paths.local.json：ditr_root / data_root / config（DITR 图像配置）/
# ptv3_config（官方 PTv3 base 配置）/ teacher_hf_cache（DINOv2-L/14 本地缓存）。
#
# 协议（docs/EXPERIMENT_PROPOSALS.md §7 + §2.1/§2.2）：50 轮、单卡全局 batch 12、
# seed 28024989、随机初始化、CE+Lovász、0.1×关系损失（温度 0.1）、每轮普通验证选模；
# 辅助侧不用图像增强，T1 训练期不读图像像素，验证/终评纯点。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HERE/configs/teacher_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

case "${1:-}" in
  train)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --method "${2:?需要 t1|t2|t3}" --gpu "${4:-0}" --out "${3:?需要 out 目录}"
    ;;
  resume)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --method "${2:?需要 t1|t2|t3}" --gpu "${4:-0}" --out "${3:?需要 out 目录}" --resume
    ;;
  eval)
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --train-out "${2:?需要训练输出目录}" --gpu "${3:-0}" \
      --out "${2:?需要训练输出目录}/eval"
    ;;
  eval-p0)
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --checkpoint "${2:?需要 p0 权重路径}" --method p0 --gpu "${4:-0}" \
      --out "${3:?需要评测输出目录}"
    ;;
  smoke)
    "$PY" "$HERE/smoke.py"
    ;;
  *)
    echo "用法：$0 {train|resume|eval|eval-p0|smoke} ..." >&2
    exit 2
    ;;
esac
