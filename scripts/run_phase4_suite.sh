#!/usr/bin/env bash
set -euo pipefail
# Phase 4 unified server verification & dual-GPU launcher (GPU 0 & 1 only, under /home/jovyan/zzx/pointcloud)

cd /home/jovyan/zzx/pointcloud
export CUDA_VISIBLE_DEVICES=0,1

echo "[1/2] Checking the local mock-DITR forward, gradients and strict reload..."
python -m pointcloud_lab.unified_runner --mode mock_ditr_e2e --method all

echo "[2/2] Previewing the unified campaign with matched controls..."
python -m pointcloud_lab.campaign --plan configs/training/phase4_b1_b25_suite.json --preview
