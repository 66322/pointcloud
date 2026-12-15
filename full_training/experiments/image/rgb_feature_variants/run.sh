#!/usr/bin/env bash
# §4.1/§4.2 RGB 特征变体 —— 入口脚本（服务器手动执行；不自动排队、不自动启动训练）
#
#   ./run.sh train  <variant> <out> [gpu] [其余参数...]    # 单组完整 50 轮
#   ./run.sh resume <variant> <out> [gpu] [其余参数...]    # 同一 out 续训
#   ./run.sh eval   <variant> <train_out> [gpu] [其余参数...]
#   ./run.sh smoke                                         # 本机纯 CPU 自检（不产科研结论）
#
# variant: multilayer_equal_capacity | semantic_detail | intra_patch_rgb | intra_patch_shuffled
#
# 需要 configs/paths.local.json（data_root / train_info / val_info / hf_cache）。
# 四组协议与底座 experiments/image/_rgb_base 逐项相同：50 轮、单卡全局 12、seed 24549500、
# AdamW 峰值 0.001 / wd 0.01、前 5% 步线性预热再余弦到 1e-5、同增强、按验证稀疏 mIoU 选模。
# 调试子集：train 追加 --limit 200 --allow-subset（结果不得当协议成绩）。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HERE/configs/rgb_feature_variants_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"
VARIANTS="multilayer_equal_capacity semantic_detail intra_patch_rgb intra_patch_shuffled"

usage() {
  echo "用法：$0 {train|resume|eval|smoke} ..." >&2
  echo "  train  <variant> <out> [gpu] [其余参数...]" >&2
  echo "  resume <variant> <out> [gpu] [其余参数...]" >&2
  echo "  eval   <variant> <train_out> [gpu] [其余参数...]" >&2
  echo "  smoke" >&2
  echo "variant: $VARIANTS" >&2
}

check_variant() {
  case " $VARIANTS " in
    *" $1 "*) ;;
    *) echo "未知 variant：$1（可选 $VARIANTS）" >&2; exit 2 ;;
  esac
}

case "${1:-}" in
  train|resume)
    variant="${2:?需要 variant}"
    out="${3:?需要 out 目录}"
    gpu="${4:-0}"
    check_variant "$variant"
    extra=()
    if [ "$1" = "resume" ]; then extra+=(--resume); fi
    "$PY" "$HERE/train.py" --variant "$variant" --paths "$PATHS" --config "$CONFIG" \
      --gpu "$gpu" --out "$out" "${extra[@]}" "${@:5}"
    ;;
  eval)
    variant="${2:?需要 variant}"
    train_out="${3:?需要训练输出目录}"
    gpu="${4:-0}"
    check_variant "$variant"
    "$PY" "$HERE/evaluate.py" --variant "$variant" --paths "$PATHS" --config "$CONFIG" \
      --gpu "$gpu" --weight "$train_out/model/model_best.pth" --out "$train_out/eval" \
      "${@:5}"
    ;;
  smoke)
    "$PY" "$HERE/smoke.py"
    ;;
  *)
    usage
    exit 2
    ;;
esac
