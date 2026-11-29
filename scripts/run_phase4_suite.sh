#!/usr/bin/env bash
set -euo pipefail
# Phase 4 unified server verification & dual-GPU launcher (GPU 0 & 1 only, under /home/jovyan/zzx/pointcloud)

cd /home/jovyan/zzx/pointcloud
export CUDA_VISIBLE_DEVICES=0,1

echo "[1/3] Running Phase 4 CUDA + AMP smoke verification..."
python -m pointcloud_lab.unified_runner --smoke --device cuda --amp

echo "[2/3] Previewing 14-model mixed screening queue..."
python -m pointcloud_lab.proposal_queue --plan configs/training/proposal_mixed_14.json --preview || true

echo "[3/3] Ready for dual-GPU execution via scripts/start_proposal.sh or scripts/start_campaign.sh"
