#!/usr/bin/env bash
# V3 配置/身份/名额入口的薄包装（仅转发 experiments.v3.configgen；不训练、不排队、不连服务器）。
#
# 用法（任意目录执行均可，脚本自己 cd 到 full_training）：
#   ./scripts/run_v3.sh check
#   ./scripts/run_v3.sh list
#   ./scripts/run_v3.sh show --slot E04
#   ./scripts/run_v3.sh generate --slot E01 --run-id E01_s1_d0_v3_r01
#   ./scripts/run_v3.sh dry-run --slot E01 --run-id E01_s1_d0_v3_r01
#   ./scripts/run_v3.sh dry-run --slot E04 --run-id E04_s1_f05az_r01 --model F05a-Z --trigger E04=F05a-Z
#   ./scripts/run_v3.sh dry-run --slot C02 --run-id C02_s2_locked_r01 --model F05a-Z --lock-model F05a-Z
#   ./scripts/run_v3.sh dry-run --slot C03 --run-id C03_s1_t0_new_r01
#   ./scripts/run_v3.sh dry-run --slot E01 --run-id E01_s1_d0_v3_2x6_r01 --nproc 2   # 2×6 与 1×12 布局不同，须换 run_id
#   RUN_ROOT=/path/runs/v3 ./scripts/run_v3.sh dry-run --slot E02 --run-id ... --run-root "$RUN_ROOT"
#
# 环境变量：PYTHON（默认 python）。真实训练的启动授权、paths.local.json 与 GPU 使用仍由用户/root 决定；
# 本脚本只生成有效配置（runs/v3/configs）并打印 dry-run 计划，绝不执行打印出的命令。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PYTHON:-python}"

cd "$ROOT"
# 显式把 full_training 加入 PYTHONPATH：即使在 WSL/特殊 cwd 下也能 import experiments.v3。
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Windows/GBK 控制台默认编码下打印含 U+2212 的 JSON/说明可能 UnicodeEncodeError；统一 UTF-8。
export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"
export PYTHONUTF8="${PYTHONUTF8:-1}"
exec "$PY" -B -m experiments.v3.configgen "$@"
