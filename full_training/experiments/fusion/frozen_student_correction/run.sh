#!/usr/bin/env bash
# 冻结学生修正头（fusion / frozen_student_correction）—— 六路 FSC 包链入口脚本
#
#   协议：docs/EXPERIMENT_PROPOSALS.md §6.3（P/V 等容量头、9,296 参数、末层零初始化、损失/选模不变）
#   + 六路包链：六路相机 raw6、多视角合法均值、逐视角深度一致掩码、DINO 第 12/18/24 层、
#   bilinear 采样、局部图像质量系数、C5 1–6 路相机子集抽样、0-Cam 物理跳过。
#   主配置 configs/correction_50ep.json；g=1 消融 configs/correction_50ep_g1.json。
#
#   真实流程（服务器；需要 nuScenes、DITR 源码与权重缓存、GPU 0/1）
#     ./run.sh pca                         # 训练集拟合 PCA + 质量归一化（两者都只用训练集）
#     ./run.sh train t0 v                  # T0 的图像修正头 → runs/fsc_t0/v（50 轮，C5 子集）
#     ./run.sh train t0 p                  # T0 的纯点修正头 → runs/fsc_t0/p（50 轮，同子集/同随机流）
#     ./run.sh train t3 p                  # T3 未就绪：显式报错退出（不静默回退）
#     ./run.sh resume t0 v                 # 续训（同一 --out）
#     ./run.sh eval t0                     # 每个学生一次评测：O/O+P/O+V/O+P+V × 全部配置条件
#     ./run.sh eval-zero t0                # 只评 0-Cam（物理跳过；不读图像/DINO cache/PCA）
#     ./run.sh eval-yaw t0                 # clean + yaw ±3° 等（可自定义）
#     CONFIG="$HERE/configs/correction_50ep_g1.json" ./run.sh train t0 v   # g=1 消融
#     ./run.sh g1 train t0 v               # 等价：用 g=1 配置训练/评测（第二个参数是动作）
#
#   本机链路自检（纯 CPU，不产科研结论）
#     ./run.sh smoke
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
CONFIG="${CONFIG:-$HERE/configs/correction_50ep.json}"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"
PCA="${PCA:-runs/fsc_pca}"
GPU="${GPU:-0}"

cd "$ROOT"

# g1 前缀：切换到 g=1 消融配置，其余动作参数顺延
if [[ "${1:-}" == "g1" ]]; then
  CONFIG="$HERE/configs/correction_50ep_g1.json"
  shift
fi

ACTION="${1:-}"
STUDENT="${2:-t0}"
HEAD="${3:-p}"
if [[ "$ACTION" == "smoke" ]]; then
  "$PY" "$HERE/smoke.py"
  exit $?
fi

case "$ACTION" in
  pca)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" --fit-pca \
      --out "$PCA" --gpu "$GPU"
    ;;
  train)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --student "$STUDENT" --head "$HEAD" --pca "$PCA/dino_pca_1024_64.npz" \
      --gpu "$GPU" --out "runs/fsc_${STUDENT}/${HEAD}"
    ;;
  resume)
    "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
      --student "$STUDENT" --head "$HEAD" --resume --pca "$PCA/dino_pca_1024_64.npz" \
      --gpu "$GPU" --out "runs/fsc_${STUDENT}/${HEAD}"
    ;;
  eval)
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --student "$STUDENT" --student-out "runs/fsc_${STUDENT}" \
      --pca "$PCA/dino_pca_1024_64.npz" --gpu "$GPU" --out "runs/fsc_${STUDENT}/eval"
    ;;
  eval-zero)
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --student "$STUDENT" --student-out "runs/fsc_${STUDENT}" \
      --pca "$PCA/dino_pca_1024_64.npz" --conditions zero_cam \
      --gpu "$GPU" --out "runs/fsc_${STUDENT}/eval_zero_cam"
    ;;
  eval-yaw)
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --student "$STUDENT" --student-out "runs/fsc_${STUDENT}" \
      --pca "$PCA/dino_pca_1024_64.npz" --gpu "$GPU" \
      --conditions clean yaw_m1 yaw_p1 yaw_m3 yaw_p3 --out "runs/fsc_${STUDENT}/eval_yaw"
    ;;
  *)
    echo "用法：$0 [g1] {pca|train|resume|eval|eval-zero|eval-yaw|smoke} [student] [head]" >&2
    exit 2
    ;;
esac
