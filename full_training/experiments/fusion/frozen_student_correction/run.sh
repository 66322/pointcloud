#!/usr/bin/env bash
# 冻结学生修正头（fusion / frozen_student_correction）—— 入口脚本
#
#   协议：docs/EXPERIMENT_PROPOSALS.md §6.3 —— 两个头各完整训练 50 轮、单卡全局 12、
#   seed 28024989、AdamW lr 0.001 / wd 0.005、前 5% 预热再余弦到 1e-5、
#   关闭 Mix3D 但保留 §2.2 成对点增强与原始投影；配置 configs/correction_50ep.json
#   （configs/correction_6ep.json 已撤回，仅存档，脚本不再引用）。
#
#   真实流程（服务器；需要 nuScenes、DITR 源码与权重缓存、GPU 0/1）
#     ./run.sh pca                        # 训练集拟合一次 PCA（两个学生共用）
#     ./run.sh train t0 p                 # T0 的纯点修正头  → runs/fsc_t0/p（50 轮）
#     ./run.sh train t0 v                 # T0 的图像修正头  → runs/fsc_t0/v（50 轮）
#     ./run.sh train t3 p                 # T3 未就绪：显式报错退出（不静默回退）
#     ./run.sh resume t0 p                # 续训（同一 --out）
#     ./run.sh eval t0                    # 每个学生一次评测：O/P/V × clean/blur/block_permute
#     ./run.sh eval-yaw t0                # 可选：另评偏航 ±3°（yaw_m3 yaw_p3）
#
#   本机链路自检（纯 CPU，不产科研结论）
#     ./run.sh smoke
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
CONFIG="$HERE/configs/correction_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"
PCA="${PCA:-runs/fsc_pca}"
STUDENT="${2:-t0}"
HEAD="${3:-p}"
GPU="${4:-0}"

cd "$ROOT"

case "${1:-}" in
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
  eval-yaw)
    "$PY" "$HERE/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --student "$STUDENT" --student-out "runs/fsc_${STUDENT}" \
      --pca "$PCA/dino_pca_1024_64.npz" --gpu "$GPU" \
      --conditions clean yaw_m3 yaw_p3 --out "runs/fsc_${STUDENT}/eval_yaw"
    ;;
  smoke)
    "$PY" "$HERE/smoke.py"
    ;;
  *)
    echo "用法：$0 {pca|train|resume|eval|eval-yaw|smoke} [student] [head] [gpu]" >&2
    exit 2
    ;;
esac
