#!/usr/bin/env bash
# §4.4 图像质量退化（clean / blur / blur_consistency）—— 服务器运行入口。
#
# 用法（在任意目录执行都可以，脚本自己切到 full_training/）：
#   bash experiments/image/rgb_quality_consistency/run.sh smoke
#   bash experiments/image/rgb_quality_consistency/run.sh train clean 0
#   bash experiments/image/rgb_quality_consistency/run.sh train blur 1
#   bash experiments/image/rgb_quality_consistency/run.sh train blur_consistency 0
#   bash experiments/image/rgb_quality_consistency/run.sh eval 0
#
# 环境变量：
#   PATHS       paths.local.json（默认 configs/paths.local.json，相对 full_training/；
#               文件实际在仓库根目录时用 PATHS=../configs/paths.local.json）
#   OUT_ROOT    训练输出根目录（默认 runs/image_rgb_quality）
#   EVAL_OUT    评测输出目录（默认 runs/image_rgb_quality_eval）
#   PYTHON      python 解释器（默认 python）
#
# 说明：本脚本只做“一条命令跑一组”，不替你启动服务器任务、不动别的进程、不覆盖已有输出目录。
# 50 轮是完整周期（AGENTS §3：禁止提前结束、禁止用第 2/6/10 轮排名淘汰）。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="$(cd "${HERE}/../../.." && pwd)"          # full_training/
cd "${WORKDIR}"

PACKAGE="experiments/image/rgb_quality_consistency"
CONFIG="${PACKAGE}/configs/rgb_quality_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
OUT_ROOT="${OUT_ROOT:-runs/image_rgb_quality}"
EVAL_OUT="${EVAL_OUT:-runs/image_rgb_quality_eval}"
PYTHON="${PYTHON:-python}"

mode="${1:-help}"

case "${mode}" in
  smoke)
    # 纯 CPU 自检：不读数据、不建 DINOv2、不训练
    "${PYTHON}" "${PACKAGE}/smoke.py"
    ;;
  train)
    variant="${2:-}"
    if [[ "${variant}" != "clean" && "${variant}" != "blur" && "${variant}" != "blur_consistency" ]]; then
      echo "用法：bash ${PACKAGE}/run.sh train <clean|blur|blur_consistency> [GPU=0|1]" >&2
      exit 2
    fi
    "${PYTHON}" "${PACKAGE}/train.py" \
      --paths "${PATHS}" --config "${CONFIG}" --variant "${variant}" \
      --gpu "${3:-0}" \
      --out "${OUT_ROOT}_${variant}"
    ;;
  eval)
    # 三组 × 四条件 + 条件收益表；权重缺哪组就在 --weight 里去掉哪组（只报绝对分）
    "${PYTHON}" "${PACKAGE}/evaluate.py" \
      --paths "${PATHS}" --config "${CONFIG}" --gpu "${2:-0}" \
      --weight "clean=${OUT_ROOT}_clean/model/model_best.pth" \
      --weight "blur=${OUT_ROOT}_blur/model/model_best.pth" \
      --weight "blur_consistency=${OUT_ROOT}_blur_consistency/model/model_best.pth" \
      --control blur --new blur_consistency \
      --out "${EVAL_OUT}"
    ;;
  help|*)
    sed -n '2,24p' "${BASH_SOURCE[0]}"
    echo
    echo "当前：WORKDIR=${WORKDIR}  CONFIG=${CONFIG}  PATHS=${PATHS}  OUT_ROOT=${OUT_ROOT}"
    ;;
esac
