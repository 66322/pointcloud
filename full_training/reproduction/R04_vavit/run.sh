#!/usr/bin/env bash
# R04 VaViT 复现入口（官方仓库 + 官方 train.py；不改官方代码、不另起训练框架、不加 TTA）
#
# 用法：
#   bash run.sh prepare [--dry-run] [--repo DIR] [--data-root DIR ...]
#   bash run.sh train [--dry-run]            # 45 轮训练（官方 train.py）
#   bash run.sh eval-author [--dry-run]      # 作者 ckpt_last.pth 与 ckpt_best.pth 复评（无 TTA）
#   bash run.sh eval-selftrain [--dry-run]   # 自训 ckpt_last.pth 与 ckpt_best.pth 复评（无 TTA）
#   bash run.sh collect --log <log> --stage <stage> --out metrics.csv [--eval-kind last|best]
#   bash run.sh status
#
# 必填环境变量（见 protocol.json -> env_vars 与 README）：
#   R04_VAVIT_DIR   官方仓库检出（含 datasets/list_files_nuscenes.npz 与 mapping_class_index_nuscenes.npy）
#   NUSCENES_RAW    nuScenes 原始根（含 v1.0-trainval/ 与 lidarseg/，即 --path_dataset）
# 可选：R04_RUNS_DIR（默认 <包>/runs）、R04_RUN_DIR（自训输出）、R04_AUTHOR_RUN_DIR（作者权重）、
#       R04_LAUNCH_FLAG（默认 "--gpu 0"；2 卡推荐 "--multiprocessing-distributed"）、
#       R04_EVAL_LAUNCH_FLAG（默认 "--gpu 0"）、R04_NPROC（prepare 的 batch 语义核对用，默认 2）。
#
# 本脚本不下载权重、不安装依赖、不改官方仓库；所有官方命令原文来自 protocol.json -> stages。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"

export R04_RUNS_DIR="${R04_RUNS_DIR:-$HERE/runs}"
export R04_RUN_DIR="${R04_RUN_DIR:-$R04_RUNS_DIR/self_train}"
export R04_AUTHOR_RUN_DIR="${R04_AUTHOR_RUN_DIR:-$R04_RUNS_DIR/author_release}"
export R04_LAUNCH_FLAG="${R04_LAUNCH_FLAG:---gpu 0}"
export R04_EVAL_LAUNCH_FLAG="${R04_EVAL_LAUNCH_FLAG:---gpu 0}"
export R04_NPROC="${R04_NPROC:-2}"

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
    print("[dry-run] 以下环境变量未设置（不会执行命令）：" + ", ".join(unset))
    for name in unset:
        command = command.replace("${" + name + "}", f"<UNSET:{name}>")
        cwd = cwd.replace("${" + name + "}", f"<UNSET:{name}>")
        env = {key: value.replace("${" + name + "}", f"<UNSET:{name}>") for key, value in env.items()}
log_path = Path(os.environ["R04_RUNS_DIR"]) / "logs" / Path(stage_cfg["log"]).name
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
  echo "== R04 VaViT 包状态 =="
  echo "包目录: $HERE"
  echo "R04_VAVIT_DIR: ${R04_VAVIT_DIR:-<未设置>}"
  echo "NUSCENES_RAW: ${NUSCENES_RAW:-<未设置>}"
  echo "训练启动参数 R04_LAUNCH_FLAG=${R04_LAUNCH_FLAG}；评测 R04_EVAL_LAUNCH_FLAG=${R04_EVAL_LAUNCH_FLAG}"
  echo "-- 关键产物 --"
  for f in \
    "$R04_RUN_DIR/ckpt_last.pth" "$R04_RUN_DIR/ckpt_best.pth" \
    "$R04_AUTHOR_RUN_DIR/ckpt_last.pth" "$R04_AUTHOR_RUN_DIR/ckpt_best.pth"; do
    if [ -f "$f" ]; then echo "  [存在] $f"; else echo "  [缺失] $f"; fi
  done
  echo "-- 最近日志 --"
  for pair in "train:$R04_RUN_DIR/train.log" "eval_author_last:$HERE/logs/R04_eval_author_last.log" \
              "eval_author_best:$HERE/logs/R04_eval_author_best.log" \
              "eval_selftrain_last:$HERE/logs/R04_eval_selftrain_last.log"; do
    name="${pair%%:*}"; file="${pair#*:}"
    if [ -f "$file" ]; then
      echo "  [$name] $file"
      grep -E "Epoch:|Loss =|Best mIoU was|New best mIoU" "$file" | tail -n 4 || true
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
  train)
    launch_stage train "$@"
    ;;
  eval-author)
    launch_stage eval_author_last "$@"
    launch_stage eval_author_best "$@"
    ;;
  eval-selftrain)
    launch_stage eval_selftrain_last "$@"
    launch_stage eval_selftrain_best "$@"
    ;;
  collect)
    "$PY" "$HERE/collect.py" "$@"
    ;;
  status)
    status
    ;;
  help|-h|--help)
    sed -n '1,25p' "${BASH_SOURCE[0]}"
    ;;
  *)
    echo "未知子命令：$cmd（支持 prepare/train/eval-author/eval-selftrain/collect/status）" >&2
    exit 2
    ;;
esac
