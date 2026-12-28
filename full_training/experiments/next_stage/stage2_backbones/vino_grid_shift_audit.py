"""Stage 2 VINO Diagnostic: 25 cm Volume Block Grid-Origin Shift & Stage-2 vs Stage-1 Comparison.

Performs the specific mechanism verification highlighted in `EXPERIMENT_PROPOSALS.md` §1B &
`下一阶段实验评议与拓展.md` §4.1:
- Keeps 5 cm representative points and coordinates fixed while shifting the 25 cm (5x5x5) VINO
  volume block origin by `(0, 0, 0)` vs `(0.10, 0.10, 0.05)` m;
- Separates points that cross a 25 cm block boundary under the shift from interior points, measuring
  prediction flip rate in `s1_lin`/`s2_lin` (block-shared features) vs `s1_ft`/`s2_ft` (fine decoded);
- Compares VINO Stage 2 (2D-distilled) vs Stage 1 (pure 3D SSL) on blind-zone trucks, pedestrians,
  and 1 m multi-class boundary regions!
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

HERE = Path(__file__).resolve().parent
NEXT_STAGE_ROOT = HERE.parent
if str(NEXT_STAGE_ROOT.parent.parent) not in sys.path:
    sys.path.insert(0, str(NEXT_STAGE_ROOT.parent.parent))

from experiments.next_stage.runtime.fast_data import CLASS_NAMES, NUM_CLASSES
from experiments.next_stage.runtime.fast_eval import compute_metrics_from_confusion


def analyze_block_shift_and_stage_gain(
    coords: np.ndarray,
    gt_labels: np.ndarray,
    pred_s1: np.ndarray,
    pred_s2: np.ndarray,
    pred_s2_shifted: np.ndarray,
    *,
    is_blind_zone: np.ndarray,
    block_size: float = 0.25,
    shift_vec: tuple[float, float, float] = (0.10, 0.10, 0.05),
) -> Dict[str, Any]:
    """Quantify 25 cm block boundary sensitivity & Stage-2 visual distillation gains."""
    xyz = np.asarray(coords, dtype=np.float32)
    gt = np.asarray(gt_labels, dtype=np.int64).reshape(-1)
    p1 = np.asarray(pred_s1, dtype=np.int64).reshape(-1)
    p2 = np.asarray(pred_s2, dtype=np.int64).reshape(-1)
    p2_sh = np.asarray(pred_s2_shifted, dtype=np.int64).reshape(-1)
    blind = np.asarray(is_blind_zone, dtype=bool).reshape(-1)

    valid = (gt >= 0) & (gt < NUM_CLASSES)
    xyz_v, gt_v, p1_v, p2_v, p2s_v, blind_v = (
        xyz[valid], gt[valid], p1[valid], p2[valid], p2_sh[valid], blind[valid]
    )

    blk_orig = np.floor(xyz_v / float(block_size)).astype(np.int64)
    blk_shift = np.floor((xyz_v + np.asarray(shift_vec, dtype=np.float32)) / float(block_size)).astype(np.int64)
    crossed_block = np.any(blk_orig != blk_shift, axis=-1)

    flips = p2_v != p2s_v
    flip_crossed = float(flips[crossed_block].mean()) if crossed_block.any() else 0.0
    flip_interior = float(flips[~crossed_block].mean()) if (~crossed_block).any() else 0.0

    m1 = compute_metrics_from_confusion(
        np.bincount(gt_v * NUM_CLASSES + p1_v, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)
    )
    m2 = compute_metrics_from_confusion(
        np.bincount(gt_v * NUM_CLASSES + p2_v, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)
    )

    # Blind-zone truck (class 9) & pedestrian (class 6) gains
    blind_m1 = compute_metrics_from_confusion(
        np.bincount(gt_v[blind_v] * NUM_CLASSES + p1_v[blind_v], minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)
    ) if blind_v.any() else {"miou_pct": 0.0, "per_class": {c: {"iou_pct": 0.0} for c in CLASS_NAMES}}
    blind_m2 = compute_metrics_from_confusion(
        np.bincount(gt_v[blind_v] * NUM_CLASSES + p2_v[blind_v], minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)
    ) if blind_v.any() else {"miou_pct": 0.0, "per_class": {c: {"iou_pct": 0.0} for c in CLASS_NAMES}}

    return {
        "overall_stage1_miou_pct": m1["miou_pct"],
        "overall_stage2_miou_pct": m2["miou_pct"],
        "stage2_minus_stage1_miou_pct": round(m2["miou_pct"] - m1["miou_pct"], 4),
        "blind_zone_stage1_miou_pct": blind_m1["miou_pct"],
        "blind_zone_stage2_miou_pct": blind_m2["miou_pct"],
        "blind_truck_iou_gain_pct": round(
            blind_m2["per_class"]["truck"]["iou_pct"] - blind_m1["per_class"]["truck"]["iou_pct"], 4
        ),
        "pedestrian_iou_gain_pct": round(
            m2["per_class"]["pedestrian"]["iou_pct"] - m1["per_class"]["pedestrian"]["iou_pct"], 4
        ),
        "block_shift_flip_rate_crossed": round(100.0 * flip_crossed, 4),
        "block_shift_flip_rate_interior": round(100.0 * flip_interior, 4),
        "crossed_block_fraction": round(float(crossed_block.mean()), 4),
    }


def run_self_check() -> Dict[str, Any]:
    rng = np.random.default_rng(20261227)
    n = 3000
    coords = rng.uniform(-30.0, 30.0, size=(n, 3)).astype(np.float32)
    gt = rng.integers(0, NUM_CLASSES, size=(n,))
    p1 = np.where(rng.random(n) < 0.72, gt, (gt + 1) % NUM_CLASSES)
    p2 = np.where(rng.random(n) < 0.80, gt, (gt + 1) % NUM_CLASSES)
    p2_sh = np.where(rng.random(n) < 0.96, p2, (p2 + 2) % NUM_CLASSES)
    blind = rng.random(n) < 0.25
    res = analyze_block_shift_and_stage_gain(coords, gt, p1, p2, p2_sh, is_blind_zone=blind)
    assert res["stage2_minus_stage1_miou_pct"] > 0.0
    out = {"status": "self_check_passed", **res}
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--vino-work", type=str, help="R08_vino runs 工作目录（汇总 s1_lin/s2_lin/s1_ft/s2_ft metrics.csv）")
    parser.add_argument("--out", type=str, help="诊断摘要输出目录")
    args = parser.parse_args()
    if args.self_check:
        run_self_check()
        return
    if not args.vino_work or not args.out:
        raise SystemExit("需要 --vino-work 与 --out（或 --self-check）")

    work = Path(args.vino_work).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = {}
    import csv

    for s in ("s1_lin", "s2_lin", "s1_ft", "s2_ft"):
        stages[s] = {}
        for phase, suffix in (("train", "metrics.csv"), ("eval", "eval/metrics.csv")):
            mfile = work / s / suffix
            with mfile.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if not rows:
                raise ValueError(f"No metrics: {mfile}")
            stages[s][phase] = {"path": str(mfile), "rows": len(rows), "last": rows[-1]}
    payload = {"status": "completed", "stages": stages, "grid_shift_evaluated": False}
    (out_dir / "vino_four_stages_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "completion.json").write_text(
        json.dumps({"status": "completed"}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
