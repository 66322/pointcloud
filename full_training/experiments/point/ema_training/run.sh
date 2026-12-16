#!/usr/bin/env bash
# PTv3 + EMA 0.999（docs/EXPERIMENT_PROPOSALS.md §3.6 第二个训练问题）—— 入口脚本
#
# 两组（同 §2 纯点协议）：
#   base  原 PTv3（复用已有自训 P0，**不训练**；数字取自 reproduction/ptv3/README.md）
#   ema   原 PTv3 + EMA 0.999（一次训练，同时维护原始参数与影子参数）
#
# 真实训练/评测（服务器；需要 nuScenes、DITR 源码、GPU 0/1）：
#   ./run.sh train   <out> [gpu]                         # 50 轮完整训练（禁止提前结束）
#   ./run.sh resume  <out> [gpu]                         # 意外中断后沿用同一协议续训
#   ./run.sh eval    <out> [main|raw|both] [gpu] [1|10]  # 正式终评（默认 main + 单次恒等）
#   ./run.sh base-eval <p0_weight> [gpu] [1|10]          # base 组：用底座评测入口重评 P0 权重
# 本机结构自检（纯 CPU，不需要数据/GPU；不代替真实训练/评测）：
#   ./run.sh smoke
#
# 注意：base-eval 走的是底座 `_ptv3_base/evaluate.py`，它会拒绝 lab.treatment 不是
# "ptv3_base" 的权重；P0 是历史运行器产物，若其权重没有该标记，重评会被拒绝（见 README
# “需要决策的偏差”）。base 组的默认数字直接引 P0 记录，不重评。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$HERE/../_ptv3_base" && pwd)"
CONFIG="$HERE/configs/ema_50ep.json"
BASE_CONFIG="$BASE/configs/ptv3_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"

usage() {
  echo "用法：" >&2
  echo "  $0 train   <out> [gpu]" >&2
  echo "  $0 resume  <out> [gpu]" >&2
  echo "  $0 eval    <out> [main|raw|both] [gpu] [1|10]" >&2
  echo "  $0 base-eval <p0_weight> [gpu] [1|10]" >&2
  echo "  $0 smoke" >&2
  exit 2
}

train() {
  "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
    --gpu "${2:-0}" --out "${1:?需要 out 目录}"
}

resume() {
  "$PY" "$HERE/train.py" --paths "$PATHS" --config "$CONFIG" \
    --gpu "${2:-0}" --out "${1:?需要 out 目录}" --resume
}

eval_one() {
  local train_out="$1" role="$2" gpu="$3" tta="$4"
  local out="$train_out/eval_${role}"
  [ "$tta" = "10" ] && out="$train_out/eval_${role}_tta10"
  local args=(--paths "$PATHS" --config "$CONFIG" --run "$train_out"
              --weight "$role" --tta "$tta" --gpu "$gpu" --out "$out")
  if [ "$tta" = "10" ] && [ -f "$train_out/eval_${role}/summary.json" ]; then
    args+=(--compare-to "$train_out/eval_${role}/summary.json")
  fi
  "$PY" "$HERE/evaluate.py" "${args[@]}"
}

case "${1:-}" in
  train)  train "${2:-}" "${3:-0}" ;;
  resume) resume "${2:-}" "${3:-0}" ;;
  eval)
    TRAIN_OUT="${2:?需要训练输出目录}"
    ROLE="${3:-main}"
    GPU="${4:-0}"
    TTA="${5:-1}"
    case "$ROLE" in
      main|raw) eval_one "$TRAIN_OUT" "$ROLE" "$GPU" "$TTA" ;;
      both)
        # 主结果（EMA）与对照（原参数）各出全套数字，不做“取较高”择优
        eval_one "$TRAIN_OUT" main "$GPU" "$TTA"
        eval_one "$TRAIN_OUT" raw "$GPU" "$TTA"
        ;;
      *) usage ;;
    esac
    ;;
  base-eval)
    WEIGHT="${2:?需要 P0 权重路径}"
    GPU="${3:-0}"
    TTA="${4:-1}"
    OUT="$(dirname "$(dirname "$WEIGHT")")/eval_base_tta${TTA}"
    "$PY" "$BASE/evaluate.py" --paths "$PATHS" --config "$BASE_CONFIG" \
      --weight "$WEIGHT" --tta "$TTA" --gpu "$GPU" --out "$OUT"
    ;;
  smoke) "$PY" "$HERE/smoke.py" ;;
  *) usage ;;
esac
