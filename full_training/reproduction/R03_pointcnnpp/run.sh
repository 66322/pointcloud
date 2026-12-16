#!/usr/bin/env bash
# R03 PointCNN++ 复现入口（官方仓库 + overlay 构建树；不修改官方代码、不另起训练框架）
#
# 用法：
#   bash run.sh prepare [--dry-run] [--repo DIR] [--data-root DIR ...]
#   bash run.sh train [--dry-run]            # R03-PRE (MSC 5ep) -> R03-FT-SELF (50ep)
#   bash run.sh pretrain [--dry-run]         # 仅 R03-PRE
#   bash run.sh ft-self [--dry-run]          # 仅 R03-FT-SELF（依赖自训 MSC model_last.pth）
#   bash run.sh ft-author [--dry-run]        # 仅 R03-FT-AUTHOR（依赖作者 MSC model_last.pth）
#   bash run.sh eval-author [--dry-run]      # 作者 model_best.pth：官方 TTA + 单增强普通复评
#   bash run.sh eval-selftrain [--dry-run]   # 自训 model_best.pth：官方 TTA + 单增强普通复评
#   bash run.sh collect --log <log> --stage <stage> --out metrics.csv [--grad-accum N]
#   bash run.sh status
#
# 必填环境变量（见 protocol.json -> env_vars 与 README）：
#   R03_POINTELLIGENCE_DIR  官方仓库检出（git clone --recursive，含 examples/Pointcept）
#   R03_NUSCENES_PROCESSED  预处理数据目录（raw/ 与 info/nuscenes_infos_10sweeps_*.pkl）
# 可选：R03_WEIGHTS_DIR（默认 <包>/weights）、R03_RUNS_DIR（默认 <包>/runs）、
#       R03_NPROC（默认 2）、R03_GRAD_ACCUM（默认 4，对应每卡 6；每卡 12 时设 2）。
#
# 本脚本不下载权重、不安装依赖、不改官方仓库；所有官方命令原文来自 protocol.json -> stages。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"

# 默认运行目录都落在本包内，避免在官方仓库 exp/ 下堆积产物
export R03_WEIGHTS_DIR="${R03_WEIGHTS_DIR:-$HERE/weights}"
export R03_RUNS_DIR="${R03_RUNS_DIR:-$HERE/runs}"
export R03_NPROC="${R03_NPROC:-2}"
export R03_GRAD_ACCUM="${R03_GRAD_ACCUM:-4}"
export R03_FT_BATCH_SIZE="${R03_FT_BATCH_SIZE:-$((48 / R03_GRAD_ACCUM))}"
if (( R03_GRAD_ACCUM < 1 || R03_NPROC < 1 || R03_FT_BATCH_SIZE * R03_GRAD_ACCUM != 48 || R03_FT_BATCH_SIZE % R03_NPROC != 0 )); then
  echo "PointCNN++ FT 需要可在各卡均分的批量，且实际全局批量 × 累积次数 = 48" >&2
  exit 2
fi
export R03_MSC_EXP_DIR="${R03_MSC_EXP_DIR:-$R03_RUNS_DIR/msc_pretrain}"
export R03_FT_SELF_DIR="${R03_FT_SELF_DIR:-$R03_RUNS_DIR/ft_self}"
export R03_FT_AUTHOR_DIR="${R03_FT_AUTHOR_DIR:-$R03_RUNS_DIR/ft_author}"
export R03_EVAL_AUTHOR_TTA_DIR="${R03_EVAL_AUTHOR_TTA_DIR:-$R03_RUNS_DIR/eval_author_tta}"
export R03_EVAL_AUTHOR_PLAIN_DIR="${R03_EVAL_AUTHOR_PLAIN_DIR:-$R03_RUNS_DIR/eval_author_plain}"
export R03_EVAL_SELFTRAIN_TTA_DIR="${R03_EVAL_SELFTRAIN_TTA_DIR:-$R03_RUNS_DIR/eval_selftrain_tta}"
export R03_EVAL_SELFTRAIN_PLAIN_DIR="${R03_EVAL_SELFTRAIN_PLAIN_DIR:-$R03_RUNS_DIR/eval_selftrain_plain}"
if [ -n "${R03_POINTELLIGENCE_DIR:-}" ]; then
  export R03_BUILD_DIR="${R03_BUILD_DIR:-$R03_POINTELLIGENCE_DIR/build/Pointcept}"
fi

# 通过 _shared.official.launch 执行 protocol.json 里的官方命令；日志同时写本包 logs/
launch_stage() {
  local stage="$1"; shift || true
  "$PY" - "$HERE" "$stage" "$@" <<'PY'
import json
import os
import re
import shlex
import sys
from pathlib import Path

here = Path(sys.argv[1])
stage = sys.argv[2]
extra = sys.argv[3:]
sys.path.insert(0, str(here.parent))
from _shared import launch, record

proto = json.loads((here / "protocol.json").read_text(encoding="utf-8"))
stage_cfg = proto["stages"][stage]
env = {key: os.path.expandvars(value) for key, value in stage_cfg.get("env", {}).items()}
cwd = os.path.expandvars(stage_cfg["cwd"])
command = os.path.expandvars(stage_cfg["command"])
unset = sorted(set(re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", " ".join([command, cwd, *env.values()]))))
dry_run = "--dry-run" in extra
if unset and not dry_run:
    raise SystemExit("[launch] 未设置环境变量：" + ", ".join(unset)
                     + "（见 README 的“前置依赖与环境变量”；先 bash run.sh prepare 核对）")
if unset:
    # dry-run 只验证命令模板：未设置的变量以 <UNSET:VAR> 形式打印，不执行
    print("[dry-run] 以下环境变量未设置（不会执行命令）：" + ", ".join(unset))
    for name in unset:
        command = command.replace("${" + name + "}", f"<UNSET:{name}>")
        cwd = cwd.replace("${" + name + "}", f"<UNSET:{name}>")
        env = {key: value.replace("${" + name + "}", f"<UNSET:{name}>") for key, value in env.items()}
log_path = Path(os.environ["R03_RUNS_DIR"]) / "logs" / Path(stage_cfg["log"]).name
arguments = shlex.split(command)
if arguments[0] == "python":
    arguments[0] = sys.executable
result = launch(arguments, cwd, log_path, env={"PYTHONPATH": ".", **env}, dry_run=dry_run)
record(here, last_launch={
    "stage": stage,
    "command": " ".join(command.split()),
    "cwd": cwd,
    "returncode": result["returncode"],
    "seconds": result["seconds"],
    "log": str(log_path),
    "dry_run": dry_run,
})
print(f"[launch] {stage}: exit={result['returncode']} seconds={result['seconds']:.1f} log={log_path}")
PY
}

status() {
  echo "== R03 PointCNN++ 包状态 =="
  echo "包目录: $HERE"
  echo "R03_POINTELLIGENCE_DIR: ${R03_POINTELLIGENCE_DIR:-<未设置>}"
  echo "R03_BUILD_DIR: ${R03_BUILD_DIR:-<未设置>}"
  echo "R03_NUSCENES_PROCESSED: ${R03_NUSCENES_PROCESSED:-<未设置>}"
  echo "R03_NPROC=$R03_NPROC R03_GRAD_ACCUM=$R03_GRAD_ACCUM（每卡 batch = 48/NPROC 仅在不改配置时为 24；本入口用每卡 config batch × accum）"
  echo "-- 关键产物 --"
  for f in \
    "$R03_MSC_EXP_DIR/model/model_last.pth" \
    "$R03_FT_SELF_DIR/model/model_best.pth" \
    "$R03_FT_AUTHOR_DIR/model/model_best.pth" \
    "$HERE/weights/msc_model_last.pth" \
    "$HERE/weights/finetune_model_best.pth"; do
    if [ -f "$f" ]; then echo "  [存在] $f"; else echo "  [缺失] $f"; fi
  done
  echo "-- 最近日志（Val result / Current best）--"
  for pair in "pretrain:$R03_MSC_EXP_DIR/train.log" "ft_self:$R03_FT_SELF_DIR/train.log" \
              "ft_author:$R03_FT_AUTHOR_DIR/train.log" "eval_author_tta:$R03_EVAL_AUTHOR_TTA_DIR/test.log" \
              "eval_selftrain_tta:$R03_EVAL_SELFTRAIN_TTA_DIR/test.log"; do
    name="${pair%%:*}"; file="${pair#*:}"
    if [ -f "$file" ]; then
      echo "  [$name] $file"
      grep -E "Val result:|Currently Best|Best validation|Train result:" "$file" | tail -n 3 || true
    fi
  done
  if [ -f "$HERE/metrics.csv" ]; then
    echo "-- metrics.csv --"
    echo "  行数: $(($(wc -l < "$HERE/metrics.csv") - 1))"
  else
    echo "-- metrics.csv 尚未生成（bash run.sh collect --log ... --out metrics.csv）--"
  fi
}

cmd="${1:-help}"
cmd="${cmd//_/-}"
shift || true
case "$cmd" in
  prepare)
    "$PY" "$HERE/prepare.py" "$@"
    ;;
  pretrain)
    launch_stage pretrain "$@"
    ;;
  ft-self)
    launch_stage ft_self "$@"
    ;;
  ft-author)
    launch_stage ft_author "$@"
    ;;
  train)
    launch_stage pretrain "$@"
    launch_stage ft_self "$@"
    ;;
  eval-author)
    launch_stage eval_author_tta "$@"
    launch_stage eval_author_plain "$@"
    ;;
  eval-selftrain)
    launch_stage eval_selftrain_tta "$@"
    launch_stage eval_selftrain_plain "$@"
    ;;
  collect)
    "$PY" "$HERE/collect.py" "$@"
    ;;
  status)
    status
    ;;
  help|-h|--help)
    sed -n '1,30p' "${BASH_SOURCE[0]}"
    ;;
  *)
    echo "未知子命令：$cmd（支持 prepare/train/pretrain/ft-self/ft-author/eval-author/eval-selftrain/collect/status）" >&2
    exit 2
    ;;
esac
