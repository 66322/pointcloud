#!/usr/bin/env bash
# A01 AnyUp 五方案 —— 可行性核对 + 评测入口骨架。
#
# 本文件目前**不实现**任何评测：默认所有 eval-* 打印“待接评测器”并退出 3，
# 不产生任何科研成绩。本仓库内已存在的能力只覆盖其中三个方案的「图像级」条件，
# 且不是 A01 协议（无共同有效点集、无模糊/固定前视、patch 混类率只算 27×48）：
#
#   A01-NATIVE  ≈ experiments/image/large_image_inference 变体 a_baseline（27×48）
#   A01-HIGHRES ≈ 同入口变体 c_direct（原图直接 resize 到 518×924，37×66）
#   A01-UPRGB   ≈ 同入口变体 b_upsampled（378×672 双三次放大到 518×924，37×66）
#   A01-BILINEAR / A01-ANYUP 在现有入口里没有对应变体（37×66 非整数倍率，
#   _wrap_get_image_feat 只接受整数 scale，official_anyup_grid 硬编码 2×）。
#
# 显式转调（仍是部分条件、仍不是 A01 科研成绩）：
#   A01_DELEGATE=1 A01_WEIGHT=/abs/model_best_compat.pth \
#     ./run.sh eval-native clean 0
#
# 用法：
#   ./run.sh prepare [--dry-run]                       # 离线可行性核对，写 provenance.json
#   ./run.sh eval-<scheme> [clean|yaw_m3|yaw_p3] [gpu]  # 默认打印待接并退出 3
#   scheme ∈ native | bilinear | anyup | highres | uprgb
# 环境变量：PATHS、PYTHON、OUT_ROOT、A01_DELEGATE、A01_WEIGHT
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY="${PYTHON:-python}"
PATHS="${PATHS:-$REPO/configs/paths.local.json}"
OUT_ROOT="${OUT_ROOT:-$HERE/runs}"
EXISTING_EVAL="$REPO/full_training/experiments/image/large_image_inference/evaluate.py"
EXISTING_CONFIG="$REPO/full_training/experiments/image/large_image_inference/configs/large_image_inference.json"
GUIDE="full_training/reproduction/A01_anyup/README.md"

pending() {
  local scheme="$1"
  {
    echo "[A01] 待接评测器：scheme=${scheme} 尚未实现，未产生任何科研成绩。"
    echo "[A01] 原因：A01 要求五方案在同一批原始点上、同一目标网格(37×66)、共同有效点集与"
    echo "[A01]       正常/模糊/标定偏移/固定前视/六路条件下比较；现有入口只能单方案单次评测。"
    echo "[A01] 未实现清单与接入点：${GUIDE}（README『尚未实现部分』一节）。"
  } >&2
  exit 3
}

delegate_available() {
  # 只有 NATIVE / HIGHRES / UPRGB 有图像级既有变体可借；且必须显式指定固定 checkpoint。
  local variant="$1"
  [[ -f "$EXISTING_EVAL" ]] || return 1
  [[ -f "$EXISTING_CONFIG" ]] || return 1
  [[ -n "${A01_WEIGHT:-}" && -f "${A01_WEIGHT:-}" ]] || return 2
  case "$variant" in
    a_baseline|c_direct|b_upsampled) return 0 ;;
    *) return 1 ;;
  esac
}

delegate() {
  local scheme="$1" variant="$2" condition="$3" gpu="$4"
  local out="$OUT_ROOT/a01_${scheme}_${condition}/eval"
  echo "[A01] 注意：转调既有 large_image_inference 入口，只覆盖该入口的条件" >&2
  echo "[A01]       （clean / yaw_m3 / yaw_p3），没有共同有效点集与 37×66 patch 混类率，" >&2
  echo "[A01]       输出不能当作 A01 五方案结果；只作为接入前的可行性冒烟。" >&2
  set --  --paths "$PATHS" --config "$EXISTING_CONFIG" \
          --variant "$variant" --condition "$condition" \
          --weight "$A01_WEIGHT" --gpu "$gpu" --out "$out"
  mkdir -p "$OUT_ROOT"
  "$PY" "$EXISTING_EVAL" "$@"
}

case "${1:-}" in
  prepare)
    shift
    exec "$PY" "$HERE/prepare.py" "$@"
    ;;
  eval-native|eval-bilinear|eval-anyup|eval-highres|eval-uprgb)
    scheme="${1#eval-}"
    condition="${2:-clean}"
    gpu="${3:-0}"
    case "$condition" in
      clean|yaw_m3|yaw_p3) ;;
      *) echo "[A01] condition 只支持 clean|yaw_m3|yaw_p3（现有入口的条件集合）" >&2; exit 2 ;;
    esac
    case "$scheme" in
      native)  variant="a_baseline" ;;
      highres) variant="c_direct" ;;
      uprgb)   variant="b_upsampled" ;;
      bilinear|anyup) variant="" ;;
      *) echo "未知 scheme：$scheme" >&2; exit 2 ;;
    esac
    if [[ "${A01_DELEGATE:-0}" != "1" ]]; then
      pending "$scheme"
    fi
    if [[ -z "$variant" ]]; then
      pending "$scheme"   # 现有入口没有对应变体，不能拿别的插值冒充
    fi
    if ! delegate_available "$variant"; then
      {
        echo "[A01] A01_DELEGATE=1 但缺少转调前提（scheme=${scheme}）："
        echo "[A01]   - 需要 A01_WEIGHT=<固定 DITR checkpoint 绝对路径>（协议要求五方案共用同一权重）"
        echo "[A01]   - 需要 ${EXISTING_EVAL} 与 ${EXISTING_CONFIG} 存在"
        echo "[A01]   - 需要 PATHS=${PATHS} 提供 ditr_root/config/data_root/hf_cache"
      } >&2
      exit 3
    fi
    delegate "$scheme" "$variant" "$condition" "$gpu"
    ;;
  *)
    echo "用法：$0 {prepare [--dry-run]|eval-<native|bilinear|anyup|highres|uprgb> [clean|yaw_m3|yaw_p3] [gpu]}" >&2
    exit 2
    ;;
esac
