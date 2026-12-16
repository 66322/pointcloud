#!/usr/bin/env bash
# D0（DITR 完整复现）—— 单卡实测 / 训练 / 续训 / 三条件评测 入口
#
# 用法（在仓库根目录或任意目录执行都可以，脚本自己 cd 到仓库根）：
#   ./scripts/run_ditr_d0.sh train   runs/ditr_d0_nuscenes_r01
#   ./scripts/run_ditr_d0.sh resume  runs/ditr_d0_nuscenes_r01
#   ./scripts/run_ditr_d0.sh eval    runs/ditr_d0_nuscenes_r01 [tta 组数，默认 10]
#   ./scripts/run_ditr_d0.sh eval-one runs/ditr_d0_nuscenes_r01 clean [tta]
#   ./scripts/run_ditr_d0.sh self-check
#
# 环境变量：PATHS（默认 configs/paths.local.json）、PYTHON、NPROC（默认 1）、
#           MASTER_PORT（默认 29531）、GPU_EVAL（默认 0）、TTA（默认 10）、
#           RUNS_DIR（实测输出父目录，默认本目录下的 runs/）
#
# 注意：
#   * 默认单卡 12，显式 NPROC=2 时双卡各 6；同一组按同一布局训练。
#   * 不自动启动训练、不改配置；评测只读 model/model_best.pth；
#   * 训练正常结束后 model/model_resume.pth 会被删除（AGENTS §4）。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
EXP="$ROOT/experiments/fusion/_ditr_base"
CONFIG="$EXP/configs/ditr_nuscenes_50ep.json"
PATHS="${PATHS:-configs/paths.local.json}"
PY="${PYTHON:-python}"
NPROC="${NPROC:-1}"
MASTER_PORT="${MASTER_PORT:-29531}"
GPU_EVAL="${GPU_EVAL:-0}"
TTA="${TTA:-10}"
RUNS_DIR="${RUNS_DIR:-$ROOT/runs}"

cd "$ROOT"

probe_paths() {
  if [[ "$PATHS" == configs/paths.local.json && ! -f "$PATHS" ]]; then
    if [[ -f ../configs/paths.local.json ]]; then
      PATHS="$ROOT/../configs/paths.local.json"
    else
      PATHS="$ROOT/../configs/paths.server.example.json"
    fi
  fi
}

case "${1:-}" in
  probe-pair)
    BS="${2:-12}"
    probe_paths
    mkdir -p -- "$RUNS_DIR"
    WORK="$(mktemp -d "$RUNS_DIR/ditr_pair.XXXXXXXX")"
    echo "本次实测 $WORK，路径配置 $PATHS，每卡 $BS 帧"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    probe_one() {
      local gpu="$1" name="$2" entry="$3"
      shift 3
      CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m torch.distributed.run --standalone --nproc_per_node=1 \
        "experiments/fusion/$entry/train.py" --paths "$PATHS" --out "$WORK/$name" \
        --probe-batch "$BS" "$@" >"$WORK/$name.log" 2>&1
    }
    probe_one 0 D0 _ditr_base &
    d0=$!
    probe_one 1 F0 invalid_visual_isolation --treatment masked_max_valid_rows &
    f0=$!
    rc=0
    wait "$d0" || rc=1
    wait "$f0" || rc=1
    for name in D0 F0; do
      echo "===== $name ====="
      if [[ -s "$WORK/$name/probe.json" ]]; then
        cat "$WORK/$name/probe.json"
      else
        tail -n 130 "$WORK/$name.log"
        rc=1
      fi
    done
    exit "$rc"
    ;;
  probe)
    GPU="${2:?请指定空闲物理卡 0 或 1}"
    BS="${3:-12}"
    case "$GPU" in 0|1) ;; *) echo "只选择一张空闲卡 0 或 1" >&2; exit 2;; esac
    probe_paths
    mkdir -p -- "$RUNS_DIR"
    WORK="$(mktemp -d "$RUNS_DIR/ditr_probe.XXXXXXXX")"
    echo "输出 $WORK，路径配置 $PATHS，GPU $GPU，每批 $BS 帧"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" -m torch.distributed.run --standalone --nproc_per_node=1 \
      "$EXP/train.py" --paths "$PATHS" --config "$CONFIG" --out "$WORK/result" \
      --probe-batch "$BS" 2>&1 | tee "$WORK/console.log"
    ;;
  train)
    OUT="${2:?需要训练输出目录}"
    torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
      "$EXP/train.py" --paths "$PATHS" --config "$CONFIG" --out "$OUT"
    ;;
  resume)
    OUT="${2:?需要训练输出目录}"
    torchrun --standalone --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
      "$EXP/train.py" --paths "$PATHS" --config "$CONFIG" --out "$OUT" --resume
    ;;
  eval)
    OUT="${2:?需要训练输出目录}"
    "$PY" "$EXP/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --weight "$OUT/model/model_best.pth" --out "$OUT/eval" \
      --condition clean --tta "${3:-$TTA}" --gpu "$GPU_EVAL"
    "$PY" "$EXP/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --weight "$OUT/model/model_best.pth" --out "$OUT/eval" \
      --condition only_front --tta "${3:-$TTA}" --gpu "$GPU_EVAL"
    "$PY" "$EXP/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --weight "$OUT/model/model_best.pth" --out "$OUT/eval" \
      --condition none --tta "${3:-$TTA}" --gpu "$GPU_EVAL"
    ;;
  eval-one)
    OUT="${2:?需要训练输出目录}"
    "$PY" "$EXP/evaluate.py" --paths "$PATHS" --config "$CONFIG" \
      --weight "$OUT/model/model_best.pth" --out "$OUT/eval" \
      --condition "${3:?需要 clean|only_front|none}" --tta "${4:-$TTA}" --gpu "$GPU_EVAL"
    ;;
  self-check)
    "$PY" "$EXP/train.py" --self-check
    "$PY" "$EXP/evaluate.py" --self-check
    ;;
  *)
    echo "用法：$0 {probe-pair [batch]|probe GPU [batch]|train|resume|eval|eval-one|self-check} ..." >&2
    exit 2
    ;;
esac
