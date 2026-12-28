#!/usr/bin/env bash
# R08 VINO 官方复现入口（两个发布阶段 × 线性探测/全量微调）。默认不训练。
# 官方命令在 $VINO_REPO 内执行；日志落到 $WORK/logs；不改官方仓库。
#
# 环境变量：
#   VINO_REPO    官方检出（固定 commit；本脚本不 clone）
#   WEIGHTS_DIR  vino_outdoor_stage1.pth / vino_outdoor_stage2.pth 所在目录
#   NUSCENES_DATA  data/nuscenes（含 info/ 与 raw/；需 panoptic 与 10sweeps info）
#   PATHS        可选 configs/paths.local.json
#   WORK         实验根目录（默认本包 runs）
#   GPUS         训练卡数（默认 1，作者示例为 4）
#   PYTHON       官方依赖环境解释器
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python}
REPO=${VINO_REPO:-}
WEIGHTS=${WEIGHTS_DIR:-}
DATA=${NUSCENES_DATA:-}
PATHS=${PATHS:-}
WORK=${WORK:-$HERE/runs}
GPUS=${GPUS:-1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_DEVICE_ORDER=PCI_BUS_ID

die() { echo "错误：$*" >&2; exit 2; }

usage() {
  cat <<'EOF'
用法: run.sh <命令>
  prepare                     核对官方 commit/配置/权重/数据，写 provenance.json
  train <s1_lin|s2_lin|s1_ft|s2_ft>   官方 scripts/train.sh（-w 对应 stage 权重），结束后 collect
  eval <stage>                官方 scripts/test.sh（作者评测，不擅自加 TTA）
  collect <stage> [log]       解析官方日志 → metrics.csv
  status                      打印产物状态
环境变量: VINO_REPO WEIGHTS_DIR NUSCENES_DATA PATHS WORK GPUS PYTHON
EOF
}

stage_conf() {
  case "$1" in
    s1_lin) echo "semseg-vino-lin stage1";;
    s2_lin) echo "semseg-vino-lin stage2";;
    s1_ft)  echo "semseg-vino-ft stage1";;
    s2_ft)  echo "semseg-vino-ft stage2";;
    *) die "未知 stage：$1（s1_lin|s2_lin|s1_ft|s2_ft）";;
  esac
}

cmd_prepare() {
  [ -n "$REPO" ] || die "需要 VINO_REPO"
  mkdir -p "$WORK"
  local args=("$PYTHON" "$HERE/prepare.py"
              --official-root "$REPO" --out "$WORK/provenance.json")
  [ -n "$DATA" ] && args+=(--data-root "$DATA")
  [ -n "$WEIGHTS" ] && args+=(--weights-dir "$WEIGHTS" --hash-weights)
  [ -z "${1:-}" ] || args+=(--weight-role "$1" --strict)
  "${args[@]}"
}

cmd_train() {
  local stage=${1:?需要 stage}
  read -r config role <<<"$(stage_conf "$stage")"
  [ -n "$REPO" ] || die "需要 VINO_REPO"
  [ -n "$WEIGHTS" ] || die "需要 WEIGHTS_DIR（stage1/stage2 权重）"
  local weight="$WEIGHTS/vino_outdoor_$role.pth"
  [ -f "$weight" ] || die "缺权重：$weight"
  local run="$WORK/$stage"
  if [[ -n "${QUEUE_ROOT:-}" ]]; then
    action=$("$PYTHON" "$HERE/../_shared/stage_result.py" "$run")
    if [[ "$action" == reuse ]]; then
      echo "已核对并复用 $run"
      exit 0
    fi
  fi
  cmd_prepare "$role"
  mkdir -p "$run/logs"
  "$PYTHON" - "$HERE" "$REPO" "$run/logs/train.log" "$PYTHON" -u tools/train.py \
    --config-file "configs/nuscenes/$config.py" --num-gpus "$GPUS" --options "save_path=$run" "weight=$weight" \
    "data.train.data_root=${DATA:-data/nuscenes}" "data.val.data_root=${DATA:-data/nuscenes}" \
    "data.test.data_root=${DATA:-data/nuscenes}" <<'PY'
import sys
from pathlib import Path
here, repo, log, *command = sys.argv[1:]
sys.path.insert(0, str(Path(here).resolve().parent))
from _shared import launch
launch(command, cwd=repo, log_path=log, env={"PYTHONPATH": "."})
PY
  local log="$run/logs/train.log"
  "$PYTHON" "$HERE/collect.py" --log "$log" --stage "$stage" --out "$run/metrics.csv"
}

cmd_eval() {
  local stage=${1:?需要 stage}
  [ -n "$REPO" ] || die "需要 VINO_REPO"
  read -r config _ <<<"$(stage_conf "$stage")"
  local run="$WORK/$stage"
  if [[ -n "${QUEUE_ROOT:-}" ]]; then
    action=$("$PYTHON" "$HERE/../_shared/stage_result.py" "$run/eval")
    if [[ "$action" == reuse ]]; then
      echo "已核对并复用 $run/eval"
      exit 0
    fi
  fi
  local weight="$run/model/model_best.pth"
  [ -f "$weight" ] || die "缺权重：$weight"
  mkdir -p "$run/logs"
  "$PYTHON" - "$HERE" "$REPO" "$run/logs/eval.log" "$PYTHON" -u tools/test.py \
    --config-file "configs/nuscenes/$config.py" --num-gpus "$GPUS" --options "save_path=$run/eval" "weight=$weight" \
    "data.test.data_root=${DATA:-data/nuscenes}" <<'PY'
import sys
from pathlib import Path
here, repo, log, *command = sys.argv[1:]
sys.path.insert(0, str(Path(here).resolve().parent))
from _shared import launch
launch(command, cwd=repo, log_path=log, env={"PYTHONPATH": "."})
PY
  "$PYTHON" "$HERE/collect.py" --log "$run/logs/eval.log" --stage "eval_$stage" \
      --out "$run/eval/metrics.csv"
}

cmd_collect() {
  local stage=${1:?需要 stage}
  local log=${2:-$WORK/$stage/logs/train.log}
  "$PYTHON" "$HERE/collect.py" --log "$log" --stage "$stage" --out "$WORK/$stage/metrics.csv"
}

cmd_status() {
  echo "REPO=${REPO:-<未设置>} WEIGHTS=${WEIGHTS:-<未设置>} WORK=$WORK GPUS=$GPUS"
  for stage in s1_lin s2_lin s1_ft s2_ft; do
    echo -n "$stage: "
    [ -f "$WORK/$stage/metrics.csv" ] && echo "metrics OK ($(($(wc -l < "$WORK/$stage/metrics.csv")-1)) 行)" || echo "尚无 metrics"
  done
  [ -f "$WORK/provenance.json" ] && echo "provenance OK" || echo "provenance 缺"
}

case "${1:-}" in
  prepare)  cmd_prepare ;;
  train)    shift; cmd_train "$@" ;;
  eval)     shift; cmd_eval "$@" ;;
  collect)  shift; cmd_collect "$@" ;;
  status|"") cmd_status ;;
  -h|--help|help) usage ;;
  *) usage; die "未知命令：$1" ;;
esac
