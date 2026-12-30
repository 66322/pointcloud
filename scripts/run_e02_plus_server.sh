#!/usr/bin/env bash
# E02+ Resource-Planned Server Check, DataLoader Benchmark, VRAM Probe, Training & Evaluation Script
# Target Hardware: Single NVIDIA H800 (80GB, physical GPU 0), ZERO SAM2 checkpoint required!
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT=${PROJECT:-/home/jovyan/zzx/pointcloud}
ENV_DIR=${ENV:-/home/jovyan/miniconda3/envs/pointcept-torch2.5.0-cu12.4}
PYTHON_BIN=${PYTHON:-"$ENV_DIR/bin/python"}
PATHS_FILE=${PATHS:-"$PROJECT/configs/paths.local.json"}
RUN_ROOT=${RUN_ROOT:-"$PROJECT/runs/e02_plus_opt_20261229"}
WARMSTART=${WARMSTART:-none} # none | s2_star | s2 | /abs/path/to/model_best.pth
S2_STAR_DEFAULT_WEIGHT=${S2_STAR_DEFAULT_WEIGHT:-"$PROJECT/runs/gemini_gpu0_next_stage_20261228_r02/S2_litept_star_pure_50ep/model/model_best.pth"}
S2_DEFAULT_WEIGHT=${S2_DEFAULT_WEIGHT:-"$PROJECT/runs/gemini_gpu0_next_stage_20261228_r02/S2_litept_s_pure_50ep/model/model_best.pth"}

if [[ "${GPU:-0}" != 0 || "${CUDA_VISIBLE_DEVICES-0}," != 0,* ]]; then
  echo "错误：本实验严格绑定物理 GPU 0，请检查 GPU 与 CUDA_VISIBLE_DEVICES。" >&2
  exit 2
fi

[[ -x "$PYTHON_BIN" ]] || { echo "错误：找不到 Python 可执行文件：$PYTHON_BIN" >&2; exit 2; }
[[ -f "$PATHS_FILE" ]] || { echo "错误：找不到服务器路径配置：$PATHS_FILE" >&2; exit 2; }

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export GPUS=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CFG_DIR="$REPO_ROOT/full_training/experiments/next_stage/e02_plus_opt/configs"
TRAIN_PY="$REPO_ROOT/full_training/experiments/next_stage/e02_plus_opt/train.py"

resolve_variant() {
  local tag="${1:-full}"
  case "$tag" in
    full) echo "$CFG_DIR/e02p_full_multiview_50ep.json|E02P_full_multiview_50ep" ;;
    ab1)  echo "$CFG_DIR/e02p_ab1_grad_isolation_50ep.json|E02P_ab1_grad_isolation_50ep" ;;
    ab2)  echo "$CFG_DIR/e02p_ab2_multiview_boundary_50ep.json|E02P_ab2_multiview_boundary_50ep" ;;
    ab3)  echo "$CFG_DIR/e02p_ab3_blind_diffusion_50ep.json|E02P_ab3_blind_diffusion_50ep" ;;
    *)
      echo "未知实验变体 '$tag'（可选：full | ab1 | ab2 | ab3）" >&2
      exit 2
      ;;
  esac
}

require_gpu0_idle() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    local pids
    pids=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | sed '/^$/d' || true)
    if [[ -n "$pids" ]]; then
      echo "保护拦截：检测到 GPU 0 当前正在运行其他计算任务（PID: $(echo "$pids" | tr '\n' ' ')）。" >&2
      echo "请等当前队列任务释放 GPU 0 后再执行 probe / start / eval（目前可安全执行 check 或 bench-io）。" >&2
      exit 3
    fi
  fi
}

cmd="${1:-check}"
variant="${2:-full}"
IFS='|' read -r CFG_PATH EXP_ID <<< "$(resolve_variant "$variant")"

case "$cmd" in
  check)
    echo "================ 1. 服务器硬件与内存/共享内存巡检 ================"
    echo "CPU 逻辑核数: $(nproc 2>/dev/null || echo unknown)"
    if [[ -f /proc/meminfo ]]; then
      awk '/MemTotal|MemAvailable/ {printf "%s %.2f GiB\n", $1, $2/1048576}' /proc/meminfo
    fi
    df -h /dev/shm 2>/dev/null || true
    if command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
      echo "当前 GPU 0 计算进程："
      nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_memory --format=csv || true
    fi
    echo "================ 2. 数据集与离线 DINOv2 缓存核验（零 SAM2 依赖） ================"
    "$PYTHON_BIN" -u -B - "$PATHS_FILE" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "full_training")
from experiments.next_stage.runtime.gpu_env import load_local_paths, verify_dino_offline_cache
paths = load_local_paths(sys.argv[1])
dr = Path(paths["data_root"])
for sp in ("train", "val"):
    pkl = dr / "info" / f"nuscenes_infos_10sweeps_{sp}.pkl"
    assert pkl.is_file(), f"缺少 {pkl}"
dino = verify_dino_offline_cache(paths["hf_cache"])
print(json.dumps({
    "data_root": str(dr),
    "dino_offline_weight": str(dino),
    "requires_sam2_checkpoint": False,
    "status": "assets_ready",
}, ensure_ascii=False, indent=2))
PY
    echo "================ 3. 全部 4 组 E02+ 配置契约自检 (--self-check) ================"
    for c in \
      "$CFG_DIR/e02p_full_multiview_50ep.json" \
      "$CFG_DIR/e02p_ab1_grad_isolation_50ep.json" \
      "$CFG_DIR/e02p_ab2_multiview_boundary_50ep.json" \
      "$CFG_DIR/e02p_ab3_blind_diffusion_50ep.json"; do
      "$PYTHON_BIN" -u -B "$TRAIN_PY" --config "$c" --self-check
    done
    ;;

  bench-io)
    echo "================ 真实多进程 DataLoader 吞吐压测（不抢占训练显存） ================"
    "$PYTHON_BIN" -u -B - "$PATHS_FILE" "$CFG_PATH" <<'PY'
import json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, "full_training")
from experiments.next_stage.runtime.gpu_env import load_local_paths
from experiments.next_stage.runtime.fast_data import FastNuScenesDataset, build_gpu0_dataloaders

paths = load_local_paths(sys.argv[1])
cfg = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
proto = cfg["protocol"]

t0 = time.perf_counter()
ds = FastNuScenesDataset(
    paths["data_root"],
    split="train",
    with_images=True,
    image_hw=tuple(proto.get("image_hw", [378, 672])),
    intra_spin_sync=bool(proto.get("intra_spin_sync", True)),
    perturb_projection=bool(proto.get("perturb_projection", True)),
    camera_failure_aug=str(proto.get("camera_failure_aug", "single_drop")),
    samples_json_path=paths.get("nuscenes_samples"),
    ipc_uint8_images=True,
    keep_raw_in_train=False,
    lidar_ram_cache=str(proto.get("lidar_ram_cache", "auto")),
)
init_sec = time.perf_counter() - t0
train_loader, _ = build_gpu0_dataloaders(
    ds, ds,
    batch_size=int(proto.get("batch_size", 12)),
    val_batch_size=int(proto.get("val_batch_size", 4)),
    mix_prob=float(proto.get("mix_prob", 0.8)),
    mix_mode=str(proto.get("mix_mode", "pie_sync")),
    train_workers=int(proto.get("workers", 16)),
    val_workers=0,
    prefetch_factor=int(proto.get("prefetch_factor", 4)),
)
it = iter(train_loader)
_ = next(it)  # warmup worker spawn + first prefetch fill
n_measure = 25
t1 = time.perf_counter()
pts_total = 0
for _ in range(n_measure):
    b = next(it)
    pts_total += int(b["coord"].shape[0])
dt = time.perf_counter() - t1
bps = n_measure / max(dt, 1e-6)
bsz = int(proto.get("batch_size", 12))
est_ep_data_sec = len(train_loader) / max(bps, 1e-6)
print(json.dumps({
    "dataset_init_sec": round(init_sec, 2),
    "shared_ram_lidar_cache_active": ds._shared_lidar_pack is not None,
    "active_train_workers": train_loader.num_workers,
    "measured_batches": n_measure,
    "batches_per_sec": round(bps, 2),
    "frames_per_sec": round(bps * bsz, 1),
    "avg_5cm_voxels_per_batch": round(pts_total / n_measure),
    "estimated_pure_io_sec_per_epoch": round(est_ep_data_sec, 1),
    "note": "与 CUDAPrefetcher 异步重叠后，只要 batches_per_sec > 5.5，H800 计算几乎零等待！",
}, ensure_ascii=False, indent=2))
PY
    ;;

  probe)
    require_gpu0_idle
    PROBE_DIR="$RUN_ROOT/_probe_${EXP_ID}_$(date +%Y%m%d_%H%M%S)"
    echo "================ GPU 0 真实数据 3 步更新 + 2 批验证显存探针 ================"
    "$PYTHON_BIN" -u -B "$TRAIN_PY" \
      --paths "$PATHS_FILE" \
      --config "$CFG_PATH" \
      --out "$PROBE_DIR" \
      --probe-batch 12 \
      --gpu 0
    cat "$PROBE_DIR/status.json"
    ;;

  start)
    require_gpu0_idle
    OUT_DIR="$RUN_ROOT/$EXP_ID"
    mkdir -p "$OUT_DIR"
    EXTRA_ARGS=()
    if [[ -f "$OUT_DIR/model/model_resume.pth" ]]; then
      echo "检测到断点文件，启用自动续训 --resume：$OUT_DIR/model/model_resume.pth"
      EXTRA_ARGS+=(--resume)
    elif [[ "$WARMSTART" == "s2_star" ]]; then
      [[ -f "$S2_STAR_DEFAULT_WEIGHT" ]] || { echo "找不到 S2-Star 热启动权重：$S2_STAR_DEFAULT_WEIGHT" >&2; exit 2; }
      EXTRA_ARGS+=(--weight "$S2_STAR_DEFAULT_WEIGHT")
    elif [[ "$WARMSTART" == "s2" ]]; then
      [[ -f "$S2_DEFAULT_WEIGHT" ]] || { echo "找不到 S2 热启动权重：$S2_DEFAULT_WEIGHT" >&2; exit 2; }
      EXTRA_ARGS+=(--weight "$S2_DEFAULT_WEIGHT")
    elif [[ "$WARMSTART" != "none" ]]; then
      [[ -f "$WARMSTART" ]] || { echo "找不到指定热启动权重：$WARMSTART" >&2; exit 2; }
      EXTRA_ARGS+=(--weight "$WARMSTART")
    fi

    LOG_FILE="$OUT_DIR/train.nohup.log"
    nohup "$PYTHON_BIN" -u -B "$TRAIN_PY" \
      --paths "$PATHS_FILE" \
      --config "$CFG_PATH" \
      --out "$OUT_DIR" \
      --gpu 0 \
      "${EXTRA_ARGS[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
    pid=$!
    echo "已启动 $EXP_ID (GPU 0, PID=$pid)"
    echo "日志实时查看: tail -f '$LOG_FILE'"
    echo "进度文件查看: cat '$OUT_DIR/status.json'"
    ;;

  eval)
    require_gpu0_idle
    OUT_DIR="$RUN_ROOT/$EXP_ID"
    BEST_W="$OUT_DIR/model/model_best.pth"
    [[ -f "$BEST_W" ]] || { echo "找不到最佳权重：$BEST_W" >&2; exit 2; }
    for cond in clean only_front zero_cam; do
      echo ">>> 评测条件: $cond"
      "$PYTHON_BIN" -u -B "$TRAIN_PY" \
        --paths "$PATHS_FILE" \
        --config "$CFG_PATH" \
        --out "$OUT_DIR" \
        --weight "$BEST_W" \
        --condition "$cond" \
        --eval-only \
        --gpu 0
    done
    "$PYTHON_BIN" -u -B - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
for cond in ("clean", "only_front", "zero_cam"):
    s = json.loads((out / "eval" / cond / "summary.json").read_text(encoding="utf-8"))
    uc = s["metrics"]["unified_coverage"]
    print(f"\n=== {s['experiment_id']} [{cond}] (DINO调用={s['image_encode_calls']}) ===")
    for k, label in (("all_points", "全部点"), ("visible_points", "有图像点"), ("invisible_points", "无图像点")):
        row = uc[k]
        print(
            f"  {label:<5} ({row['share_pct']:>6.2f}%): fused={row['miou_pct']:.4f}% | "
            f"point_head={row.get('point_head_miou_pct', 0.0):.4f}% | "
            f"Δ={row.get('fused_minus_point_miou_pct', 0.0):+.4f} pp | "
            f"纠错={row.get('wrong_to_right', 0)} 改坏={row.get('right_to_wrong', 0)}"
        )
PY
    ;;

  *)
    echo "用法: bash scripts/run_e02_plus_server.sh [check|bench-io|probe|start|eval] [full|ab1|ab2|ab3]" >&2
    exit 2
    ;;
esac
