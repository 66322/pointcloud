#!/usr/bin/env bash
# R05 RangeViM 运行入口。
#
# 只做四件事：解析路径 -> 调官方 main.py（作者原入口）-> 把日志/命令落盘 -> 调 collect.py 解析。
# 不改官方仓库、不下载权重、不启动训练（训练由操作者在服务器上显式执行 train 子命令）。
#
# 用法（服务器，先看 protocol.json 与 README）:
#   bash run.sh prepare                     # 离线核对（含 commit/配置/权重/数据/环境）
#   bash run.sh smoke                       # 单帧前向/算子导入（入队前必做，不需要权重）
#   bash run.sh train                       # 官方 DDP 训练（默认 2 卡 × 每卡 12 = 全局 24）
#   bash run.sh eval                        # 官方 --val_only 验证（作者权重或自训 best）
#   bash run.sh collect                     # console.log -> metrics.csv
#
# 可用环境变量覆盖（也支持 configs/paths.local.json 里的 rangevim_root / nuScenes_root /
# tinyvim_weight，见仓库 configs/paths.server.example.json 的约定）:
#   REPO DATA_ROOT OUT PRETRAINED CKPT NPROC BATCH GPU_LIST SEED MASTER_PORT STAGE_NAME PYTHON
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$PKG_DIR/../../.." && pwd)"
PY="${PYTHON:-python3}"
STAGE="${1:-}"

# ---- 可选 paths.local.json（本项目既有约定）----------------------------------
PATHS_JSON="${PATHS:-}"
for cand in "$REPO_ROOT/configs/paths.local.json" "$REPO_ROOT/full_training/configs/paths.local.json"; do
  if [ -z "$PATHS_JSON" ] && [ -f "$cand" ]; then PATHS_JSON="$cand"; fi
done

paths_get() {  # $1 = paths.json 的键；没有就输出空
  local key="$1"
  if [ -z "${PATHS_JSON:-}" ] || [ ! -f "$PATHS_JSON" ]; then echo ""; return 0; fi
  "$PY" - "$PATHS_JSON" "$key" <<'PY'
import json, sys
try:
    payload = json.load(open(sys.argv[1], encoding="utf-8-sig"))
except Exception:
    payload = {}
value = payload.get(sys.argv[2])
print("" if value is None else value)
PY
}

first_nonempty() { local v; for v in "$@"; do if [ -n "$v" ]; then echo "$v"; return 0; fi; done; echo ""; }

REPO="$(first_nonempty "${REPO:-}" "$(paths_get rangevim_root)" "/home/jovyan/zzx/pointcloud_repro/RangeViM")"
DATA_ROOT="$(first_nonempty "${DATA_ROOT:-}" "$(paths_get nuScenes_root)" "$(paths_get nuscenes_root)" "/home/jovyan/zzx/pointcloud_data/nuScenes")"
PRETRAINED="$(first_nonempty "${PRETRAINED:-}" "$(paths_get tinyvim_weight)" "")"
OUT="${OUT:-$PKG_DIR/runs/nusc_selftrain}"
NPROC="${NPROC:-2}"
BATCH="${BATCH:-12}"                 # 每卡 batch；2 × 12 = 全局 24，与作者 4 × 6 的全局 batch/更新数一致
GPU_LIST="${GPU_LIST:-0,1}"
EVAL_GPU="${EVAL_GPU:-0}"
SEED="${SEED:-1}"
MASTER_PORT="${MASTER_PORT:-63545}"
CKPT="${CKPT:-}"
LOG="${LOG:-}"
CONFIG_AUTHOR="config/nusc/config_nusc_tinyvim_full.yaml"
SAVE_DIR="$OUT/train"
RUN_DIR="$SAVE_DIR/log_exp_nusc_tinyvim_full"
EVAL_DIR="$OUT/eval/log_exp_nusc_tinyvim_full/Eval_exp_nusc_tinyvim_full"

die() { echo "错误：$*" >&2; exit 1; }

if [ -z "$STAGE" ]; then
  sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 0
fi

mkdir -p "$OUT/logs"

emit_config() {  # 生成只改登记键的本地配置；打印路径到 stdout
  local batch="$1"
  "$PY" "$PKG_DIR/prepare.py" --emit-config --repo "$REPO" --out "$OUT/configs" \
        --batch-size "$batch" >&2
  echo "$OUT/configs/config_nusc_tinyvim_full.local.yaml"
}

case "$STAGE" in
  prepare)
    "$PY" "$PKG_DIR/prepare.py" --dry-run --strict --repo "$REPO" --data-root "$DATA_ROOT" \
          --pretrained "$PRETRAINED" --out "$OUT/prepare" --json
    ;;

  smoke)
    [ -d "$REPO" ] || die "官方仓库不存在：$REPO（git clone https://github.com/winprn/rangevim $REPO）"
    echo "== 1) 算子/环境导入 =="
    "$PY" -c "import torch, selective_scan_cuda, mamba_ssm, timm; print('torch', torch.__version__, torch.version.cuda, 'gpu', torch.cuda.get_device_capability(0), 'mamba', mamba_ssm.__version__)"
    echo "== 2) 官方单帧前向/显存探针（合成张量，不需要权重，不训练）=="
    ( cd "$REPO" && CUDA_VISIBLE_DEVICES="$EVAL_GPU" "$PY" tools/profile_metrics.py \
        "$CONFIG_AUTHOR" --device cuda --amp --validation_style --batch_size 1 \
        --warmup 5 --iters 5 --json ) | tee "$OUT/logs/smoke_profile.json"
    echo "smoke 结果：$OUT/logs/smoke_profile.json；通过后才把 train 入队"
    ;;

  train)
    [ -d "$REPO" ] || die "官方仓库不存在：$REPO"
    [ -n "$PRETRAINED" ] || die "缺 TinyViM ImageNet 权重：设置 PRETRAINED=<path>（作者 README 链接 2026-12-15 为 404，见 README 阻塞项）"
    [ -f "$PRETRAINED" ] || die "预训练权重不存在：$PRETRAINED"
    {
      echo "== 入队前核对（失败即停止）=="
      "$PY" "$PKG_DIR/prepare.py" --dry-run --strict --repo "$REPO" --data-root "$DATA_ROOT" \
            --pretrained "$PRETRAINED" --nproc "$NPROC" --batch-size "$BATCH" --seed "$SEED" \
            --out "$OUT/prepare"
    } || die "prepare --strict 未通过，训练不入队（先按上面的提示补齐 blocker）"
    CFG="$(emit_config "$BATCH")"
    CMD=("$PY" -m torch.distributed.launch --nproc_per_node="$NPROC" \
         --master_port="$MASTER_PORT" --use_env main.py "$CFG" \
         --data_root "$DATA_ROOT" --save_path "$SAVE_DIR" \
         --pretrained_model "$PRETRAINED" --seed "$SEED")
    {
      echo "stage=train"
      echo "cwd=$REPO"
      echo "CUDA_VISIBLE_DEVICES=$GPU_LIST"
      echo "cmd=${CMD[*]}"
      echo "author_config=$CONFIG_AUTHOR"
      echo "local_config=$CFG"
      echo "nproc=$NPROC batch_per_gpu=$BATCH global_batch=$((NPROC * BATCH))"
      echo "note=作者 4 卡每卡 6；本机 2 卡。每 epoch 更新数/全局 batch 见 prepare 输出"
    } > "$OUT/logs/train.cmd"
    echo "== 训练（官方 main.py + DDP；日志 $OUT/logs/train.log；作者日志 $RUN_DIR/log/console.log）=="
    ( cd "$REPO" && CUDA_VISIBLE_DEVICES="$GPU_LIST" "${CMD[@]}" ) 2>&1 | tee "$OUT/logs/train.log"
    ;;

  eval|eval-selftrain)
    [ -d "$REPO" ] || die "官方仓库不存在：$REPO"
    if [ "$STAGE" = eval-selftrain ] && [ -z "$CKPT" ]; then
      CKPT="$RUN_DIR/checkpoint/best_miou_model.pth"
    fi
    [ -n "$CKPT" ] || die "缺 CKPT=<best_miou_model.pth 路径>（作者权重或自训 best）"
    [ -f "$CKPT" ] || die "checkpoint 不存在：$CKPT"
    CFG="$(emit_config 12)"
    CMD=("$PY" main.py "$CFG" --data_root "$DATA_ROOT" --save_path "$OUT/eval" \
         --checkpoint "$CKPT" --val_only)
    {
      echo "stage=eval"
      echo "cwd=$REPO"
      echo "CUDA_VISIBLE_DEVICES=$EVAL_GPU"
      echo "cmd=${CMD[*]}"
      echo "ckpt=$CKPT"
    } > "$OUT/logs/eval.cmd"
    echo "== 官方验证（--val_only，KNN 后处理，batch_val=1；日志 $OUT/logs/eval.log）=="
    ( cd "$REPO" && CUDA_VISIBLE_DEVICES="$EVAL_GPU" "${CMD[@]}" ) 2>&1 | tee "$OUT/logs/eval.log"
    ;;

  collect)
    STAGE_NAME="${STAGE_NAME:-selftrain}"
    LOG="${LOG:-}"
    if [ -z "$LOG" ]; then
      LOG="$(find "$OUT/train" "$OUT/eval" -name console.log -type f 2>/dev/null | sort | tail -1 || true)"
    fi
    [ -n "$LOG" ] && [ -f "$LOG" ] || die "找不到 console.log（用 LOG=<path> 指定）"
    "$PY" "$PKG_DIR/collect.py" --log "$LOG" --stage "$STAGE_NAME" --out "$OUT/metrics.csv"
    ;;

  *)
    die "未知子命令 '${STAGE}'（prepare|smoke|train|eval|collect）"
    ;;
esac
