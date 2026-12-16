#!/usr/bin/env bash
# R02 Volt-S（单数据集）官方复现入口。默认不启动训练：只有显式 `run.sh train` 才会调用官方 scripts/train.sh。
# 所有官方命令都在官方检出目录内执行，经 _shared.launch 落日志；本脚本不修改官方仓库文件、不下载权重。
#
# 环境变量（均可用命令行前缀覆盖）：
#   VOLT_REPO       官方检出目录（外部，需预先 clone 到固定 commit；本脚本不 clone）
#   NUSCENES_DATA   nuScenes 根目录（含 info/ 与 raw/；需含 gt_panoptic_path 与 raw/panoptic）
#   PATHS           可选 configs/paths.local.json（volt_repo/data_root/teacher_weight/author_weight）
#   WORK            实验目录根（默认本包 runs/）
#   GPUS            训练卡数（默认 2，H800 两卡；全局 batch 保持 16 ⇒ 每卡 8）
#   NAME            官方实验名（默认 semseg-volt-distill，产物在 <repo>/exp/nuscenes/<NAME>）
#   TEACHER_WEIGHT  可选教师权重覆盖路径（默认 <repo>/weights/teacher_weights/nuscenes_unet_teacher.pth）
#   AUTHOR_WEIGHT   作者学生权重绝对路径（仅 eval-author 需要）
#   PYTHON          python 解释器（默认 python；应指向 uv 建的独立环境）
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPRO=$(cd "$HERE/.." && pwd)          # full_training/reproduction（_shared 所在）
PYTHON=${PYTHON:-python}
REPO=${VOLT_REPO:-}
DATA=${NUSCENES_DATA:-}
PATHS=${PATHS:-}
WORK=${WORK:-$HERE/runs}
GPUS=${GPUS:-2}
NAME=${NAME:-semseg-volt-distill}
TEACHER_WEIGHT=${TEACHER_WEIGHT:-}
AUTHOR_WEIGHT=${AUTHOR_WEIGHT:-}
CONFIG=configs/nuscenes/semseg-volt-distill.py
OFFICIAL_EXP="$REPO/exp/nuscenes/$NAME"

die() { echo "错误：$*" >&2; exit 2; }

usage() {
  cat <<'EOF'
用法: run.sh <命令>
  prepare              核对 commit/config/关键超参/官方代码语义/教师与可选学生权重/数据(含 panoptic)，写 provenance.json
  eval-author          作者学生权重复评：官方 tools/test.py（test_cfg 10 组 TTA 精测）
  train                prepare 通过后跑官方 scripts/train.sh（-g $GPUS，全局 batch 16），结束后自动 collect
  eval-selftrain       自训 model_best.pth 复评：官方 tools/test.py（10 组 TTA 精测）
  collect <stage> <log> <out>   解析官方日志 → metrics.csv（stage ∈ train/eval_author/eval_selftrain）
  status               打印检出/产物/逐轮记录状态
环境变量: VOLT_REPO NUSCENES_DATA PATHS WORK GPUS NAME TEACHER_WEIGHT AUTHOR_WEIGHT PYTHON
EOF
}

cmd_prepare() {
  local args=("$PYTHON" "$HERE/prepare.py" --out "$WORK")
  [ -n "$REPO" ] && args+=(--repo "$REPO")
  [ -n "$DATA" ] && args+=(--data-root "$DATA")
  [ -n "$PATHS" ] && args+=(--paths "$PATHS")
  [ -n "$TEACHER_WEIGHT" ] && args+=(--teacher-weight "$TEACHER_WEIGHT")
  [ -n "$AUTHOR_WEIGHT" ] && args+=(--author-weight "$AUTHOR_WEIGHT")
  "${args[@]}"
}

# 在官方检出目录内用 _shared.launch 执行官方命令，日志同时落到实验目录。
# 用法: run_official <日志文件> <命令...>
run_official() {
  local log=$1
  shift
  [ -n "$REPO" ] || die "需要 VOLT_REPO=<官方检出目录>"
  [ -d "$REPO" ] || die "官方检出目录不存在：$REPO"
  mkdir -p "$(dirname "$log")"
  REPRO="$REPRO" "$PYTHON" - "$REPO" "$log" "$@" <<'PY'
import os
import sys

root, log, *command = sys.argv[1:]
sys.path.insert(0, os.environ["REPRO"])
from _shared import launch  # noqa: E402

result = launch(command, cwd=root, log_path=log, env={"PYTHONPATH": "."})
print(f"官方命令完成：returncode={result['returncode']} 用时={result['seconds']:.1f}s 日志={result['log']}")
PY
}

cmd_eval_author() {
  [ -n "$REPO" ] || die "需要 VOLT_REPO=<官方检出目录>"
  [ -n "$AUTHOR_WEIGHT" ] || die "eval-author 需要 AUTHOR_WEIGHT=<已下载并校验的作者学生 model_best.pth 绝对路径>"
  local exp="$WORK/eval_author"
  mkdir -p "$exp"
  run_official "$exp/test_author.log" "$PYTHON" -u tools/test.py \
    --config-file "$CONFIG" --num-gpus 1 \
    --options save_path="$exp" weight="$AUTHOR_WEIGHT" data.test.data_root="${DATA:-data/nuscenes}" \
    model.teacher_weights="${TEACHER_WEIGHT:-weights/teacher_weights/nuscenes_unet_teacher.pth}"
  "$PYTHON" "$HERE/collect.py" --log "$exp/test_author.log" --stage eval_author --out "$exp"
}

cmd_train() {
  [ -n "$REPO" ] || die "需要 VOLT_REPO=<官方检出目录>"
  # 放行闸门：prepare 非 0 不启动训练（缺教师权重/缺 panoptic/协议不匹配都会拦下）。
  cmd_prepare || die "prepare 未通过（见上方 ERROR/BLOCK）；修复后再训练"
  local run_dir="$WORK/train"
  mkdir -p "$run_dir"
  if [ -f "$run_dir/console.log" ]; then
    mv "$run_dir/console.log" "$run_dir/console.$(date +%Y%m%d_%H%M%S).log"
  fi
  run_official "$run_dir/console.log" "$PYTHON" -u tools/train.py \
    --config-file "$CONFIG" --num-gpus "$GPUS" --options save_path="$run_dir" \
    data.train.data_root="${DATA:-data/nuscenes}" data.val.data_root="${DATA:-data/nuscenes}" \
    data.test.data_root="${DATA:-data/nuscenes}" \
    model.teacher_weights="${TEACHER_WEIGHT:-weights/teacher_weights/nuscenes_unet_teacher.pth}"
  "$PYTHON" "$HERE/collect.py" --log "$run_dir/console.log" --stage train --out "$run_dir"
}

cmd_eval_selftrain() {
  [ -n "$REPO" ] || die "需要 VOLT_REPO=<官方检出目录>"
  local weight="$WORK/train/model/model_best.pth"
  [ -f "$weight" ] || die "自训最佳权重不存在：$weight（先完成 train）"
  local exp="$WORK/eval_selftrain"
  mkdir -p "$exp"
  run_official "$exp/test_selftrain.log" "$PYTHON" -u tools/test.py \
    --config-file "$CONFIG" --num-gpus 1 \
    --options save_path="$exp" weight="$weight" data.test.data_root="${DATA:-data/nuscenes}" \
    model.teacher_weights="${TEACHER_WEIGHT:-weights/teacher_weights/nuscenes_unet_teacher.pth}"
  "$PYTHON" "$HERE/collect.py" --log "$exp/test_selftrain.log" --stage eval_selftrain --out "$exp"
}

cmd_collect() {
  [ $# -ge 3 ] || die "用法：run.sh collect <stage> <log> <out>"
  "$PYTHON" "$HERE/collect.py" --log "$2" --stage "$1" --out "$3"
}

cmd_status() {
  echo "R02 Volt-S 状态"
  echo "  官方检出: ${REPO:-<未设置 VOLT_REPO>}"
  if [ -n "$REPO" ] && [ -d "$REPO/.git" ]; then
    echo "  HEAD: $(git -C "$REPO" rev-parse --short HEAD)（登记 8dcd608a）"
    if [ -f "$REPO/weights/teacher_weights/nuscenes_unet_teacher.pth" ]; then
      echo "  [有] 教师权重 $REPO/weights/teacher_weights/nuscenes_unet_teacher.pth"
    else
      echo "  [缺] 教师权重 $REPO/weights/teacher_weights/nuscenes_unet_teacher.pth"
    fi
  fi
  local f
  for f in "$HERE/provenance.json" "$HERE/protocol.json" "$WORK/train/console.log" \
           "$WORK/train/metrics.csv" "$WORK/eval_author/metrics.csv" "$WORK/eval_selftrain/metrics.csv"; do
    if [ -f "$f" ]; then echo "  [有] $f"; else echo "  [缺] $f"; fi
  done
  if [ -n "$REPO" ] && [ -f "$OFFICIAL_EXP/model/model_best.pth" ]; then
    echo "  [有] 自训最佳权重 $OFFICIAL_EXP/model/model_best.pth"
  else
    echo "  [缺] 自训最佳权重 ${OFFICIAL_EXP}/model/model_best.pth"
  fi
  for f in "$WORK/train/metrics.csv" "$WORK/eval_author/metrics.csv" "$WORK/eval_selftrain/metrics.csv"; do
    if [ -f "$f" ]; then echo "  $(basename "$(dirname "$f")")/metrics.csv 行数: $(($(wc -l < "$f") - 1))"; fi
  done
}

case "${1:-}" in
  prepare) cmd_prepare ;;
  eval-author) cmd_eval_author ;;
  train) cmd_train ;;
  eval-selftrain) cmd_eval_selftrain ;;
  collect) shift; cmd_collect "$@" ;;
  status) cmd_status ;;
  -h|--help|"") usage ;;
  *) echo "未知命令：$1" >&2; usage; exit 1 ;;
esac
