#!/usr/bin/env bash
set -euo pipefail
# Phase 4 unified server verification & dual-GPU launcher (GPU 0 & 1 only, under /home/jovyan/zzx/pointcloud)

cd /home/jovyan/zzx/pointcloud
export CUDA_VISIBLE_DEVICES=0,1

echo "[1/3] Running Phase 4 mock-DITR end-to-end check across all B1-B25 methods..."
python -m pointcloud_lab.unified_runner --mode mock_ditr_e2e --method all

echo "[2/3] Previewing B-suite and 14-model campaign plans..."
for cfg in configs/training/b_suite/*.json; do
  python -m pointcloud_lab.campaign --plan "$cfg" --preview
done
python -m pointcloud_lab.proposal_queue --plan configs/training/proposal_mixed_14.json --preview

echo "[3/3] Ready for real DITR smoke (--mode real_ditr_smoke) or dual-GPU campaign launch."
