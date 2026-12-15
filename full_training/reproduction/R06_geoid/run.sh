#!/usr/bin/env bash
# R06 GeoID 官方复现入口。默认不训练；只有显式命令才调用官方脚本。
# 官方脚本在 $GEOID_REPO 内执行，日志落到 $WORK/logs；本脚本不修改官方仓库。
#
# 环境变量：
#   GEOID_REPO     官方检出（必须已 checkout 到固定 commit；本脚本不 clone）
#   NUSCENES_DATA  nuScenes v1.0-trainval 根目录
#   NUSCENES_C     nuScenes-C 根目录（仅 adapt 阶段需要）
#   PATHS          可选 configs/paths.local.json
#   WORK           实验目录（默认本包 runs/）
#   GPUS           使用卡数（默认 1；作者脚本按实际显存调整）
#   PYTHON         指向已装 MinkowskiEngine 的独立环境解释器
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python}
REPO=${GEOID_REPO:-}
DATA=${NUSCENES_DATA:-}
DATAC=${NUSCENES_C:-}
PATHS=${PATHS:-}
WORK=${WORK:-$HERE/runs}
GPUS=${GPUS:-1}

die() { echo "错误：$*" >&2; exit 2; }

usage() {
  cat <<'EOF'
用法: run.sh <命令>
  prepare         核对官方 commit/config/数据/环境，写 provenance.json（--stage source）
  prepare-adapt   同上，核对 nuScenes-C 布局（--stage adapt）
  train-source    官方 run_train_nusc.sh（400k 步，clean 源训练）
  train-adapt     官方 run_adapt_nusc.sh（需要 nuScenes-C）
  collect <stage> 解析 <WORK>/logs 下的官方 metric.txt → metrics.csv（stage: source_train|adapt）
  compare         适应前后差（collect.py --compare）
  status          打印检查/产物/记录状态
环境变量: GEOID_REPO NUSCENES_DATA NUSCENES_C PATHS WORK GPUS PYTHON
EOF
}

cmd_prepare() {
  local stage=${1:-source}
  [ -n "$REPO" ] || die "需要 GEOID_REPO（官方检出）"
  local args=("$PYTHON" "$HERE/prepare.py" --stage "$stage" --out "$WORK/provenance.json")
  [ -n "$DATA" ] && args+=(--data-root "$DATA")
  [ -n "$DATAC" ] && args+=(--data-c "$DATAC")
  [ -n "$PATHS" ] && args+=(--paths "$PATHS")
  args+=(--repo "$REPO")
  mkdir -p "$WORK"
  "${args[@]}"
}

cmd_train_source() {
  [ -n "$REPO" ] || die "需要 GEOID_REPO"
  cmd_prepare source
  mkdir -p "$WORK/logs"
  ( cd "$REPO" && "$PYTHON" main_geoid.py \
      --config "${GEOID_SOURCE_CONFIG:-configs/geoid/config_train_nusc_source.yaml}" \
      --logdir nuscenes_source_train --expname ExpGeoID --savedir "$WORK" ) 2>&1 | tee -a "$WORK/logs/train_source.log"
}

cmd_train_adapt() {
  [ -n "$REPO" ] || die "需要 GEOID_REPO"
  [ -n "$DATAC" ] || die "adapt 需要 NUSCENES_C（官方 nuScenes-C），无数据时只跑 source"
  cmd_prepare adapt
  mkdir -p "$WORK/logs"
  ( cd "$REPO" && "$PYTHON" main_geoid_corr.py \
      --config "${GEOID_ADAPT_CONFIG:?需要实际数据和源模型 checkpoint 的 GeoID 适应配置}" \
      --logdir "$WORK/nusc_corr_adapt" --expname ExpTTA_GeoID --tta ) 2>&1 | tee -a "$WORK/logs/train_adapt.log"
}

cmd_collect() {
  local stage=${1:?需要 stage：source_train|adapt}
  local log
  case "$stage" in
    source_train) log="$WORK/logs/metric.txt" ;;
    adapt)        log="$WORK/logs" ;;
    *) die "未知 stage：$stage" ;;
  esac
  "$PYTHON" "$HERE/collect.py" --log "$log" --stage "$stage" --out "$WORK/metrics.csv"
}

cmd_compare() {
  "$PYTHON" "$HERE/collect.py" --compare "$WORK/metrics.csv" \
    --stage-a tta_nusc_c_test_only --stage-b tta_nusc_c_adapt \
    --diff-out "$WORK/adapt_diff.json"
}

cmd_status() {
  echo "REPO=${REPO:-<未设置>}  WORK=$WORK  GPUS=$GPUS"
  echo "--- 文件 ---"
  for file in "$WORK/provenance.json" "$WORK/metrics.csv" "$WORK/adapt_diff.json"; do
    [ -f "$file" ] && echo "OK   $file" || echo "MISS $file"
  done
  echo "--- 官方 metric.txt ---"
  ls -1 "$WORK/logs"/metric*.txt 2>/dev/null || echo "（尚无）"
}

case "${1:-}" in
  prepare)       shift; cmd_prepare source ;;
  prepare-adapt) shift; cmd_prepare adapt ;;
  train-source)  cmd_train_source ;;
  train-adapt)   cmd_train_adapt ;;
  collect)       shift; cmd_collect "$@" ;;
  compare)       cmd_compare ;;
  status|"")     cmd_status ;;
  -h|--help|help) usage ;;
  *) usage; die "未知命令：$1" ;;
esac
