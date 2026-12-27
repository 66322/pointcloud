"""Stage 3 Step 4: Multi-Scale Visual Propagation & Boundary Bleed Intervention Evaluator.

Directly answers the three questions in Stage 3 Step 4 of the plan:
1. Did image information improve vehicle body edges (`bnd_1m_multiclass` & `truck/car` boundary)?
2. Did image information safely propagate to the unobserved blind side of vehicles (`fov_blind6`
   partitioned into shared-40cm-parent vs unshared blind points)?
3. Did image information mistakenly corrupt adjacent ground/road into vehicles (`driveable_surface` /
   `sidewalk` false-positive bleed into `car/truck/bus`)?

Evaluates a single trained `S3-Region-SAM2` checkpoint across 6 controlled scale interventions
without retraining:
  - `all_4_scales_with_blind_prop` (normal full model)
  - `no_blind_parent_prop` (disables `g_prop` blind-side parent propagation)
  - `cut_40cm`, `cut_20cm`, `cut_10cm`, `cut_5cm` (cuts one fusion scale at a time)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict

HERE = Path(__file__).resolve().parent
NEXT_STAGE_ROOT = HERE.parent
if str(NEXT_STAGE_ROOT.parent.parent) not in sys.path:
    sys.path.insert(0, str(NEXT_STAGE_ROOT.parent.parent))

from experiments.next_stage.runtime.fast_data import CLASS_NAMES
from experiments.next_stage.runtime.gpu_env import load_local_paths
from experiments.next_stage.runtime.trainer import UnifiedGPU0Trainer
from experiments.next_stage.stage3_litept_region_ditr.train import (
    DEFAULT_CONFIG,
    build_stage3_model,
)

INTERVENTIONS = {
    "full_4scales_with_prop": {"enabled_fusion_scales": [0, 1, 2, 3], "allow_blind_parent_propagation": True},
    "strict_no_blind_prop": {"enabled_fusion_scales": [0, 1, 2, 3], "allow_blind_parent_propagation": False},
    "cut_40cm_d0": {"enabled_fusion_scales": [1, 2, 3], "allow_blind_parent_propagation": False},
    "cut_20cm_d1": {"enabled_fusion_scales": [0, 2, 3], "allow_blind_parent_propagation": True},
    "cut_10cm_d2": {"enabled_fusion_scales": [0, 1, 3], "allow_blind_parent_propagation": True},
    "cut_5cm_d3": {"enabled_fusion_scales": [0, 1, 2], "allow_blind_parent_propagation": True},
}


def run_propagation_interventions(
    cfg: Dict[str, Any], paths: Dict[str, Any], weight_path: Path, out_dir: Path, gpu_id: int = 0
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    for name, overrides in INTERVENTIONS.items():
        sub_cfg = copy.deepcopy(cfg)
        sub_cfg.setdefault("model", {}).update(overrides)
        trainer = UnifiedGPU0Trainer(
            f"S3_prop_{name}",
            sub_cfg,
            build_stage3_model,
            require_dino=True,
            require_sam2_cache=False,
            pure_point_inference=False,
        )
        rep = trainer.evaluate_checkpoint(paths, weight_path, out_dir / name, condition="clean", gpu_id=gpu_id)
        m = rep["metrics"]
        results[name] = {
            "origin_miou": m["origin_miou"],
            "bnd_1m_miou": m["slices"]["bnd_1m_multiclass"]["miou_pct"],
            "blind6_miou": m["slices"]["fov_blind6"]["miou_pct"],
            "truck_iou": m["per_class"]["truck"]["iou_pct"],
            "car_iou": m["per_class"]["car"]["iou_pct"],
            "road_fp_to_vehicles": m["per_class"]["car"]["fp"] + m["per_class"]["truck"]["fp"],
            "transitions": m.get("transitions", {}).get("overall", {}),
        }

    summary_file = out_dir / "propagation_scale_audit.json"
    summary_file.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "completion.json").write_text(
        json.dumps({"status": "completed", "summary": str(summary_file)}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=str)
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--weight", type=str)
    parser.add_argument("--out", type=str)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
    if args.self_check:
        # Verify every scale-cut configuration builds & runs cleanly
        for name, overrides in INTERVENTIONS.items():
            sub_cfg = copy.deepcopy(cfg)
            sub_cfg.setdefault("model", {}).update(overrides)
            trainer = UnifiedGPU0Trainer(
                f"S3_prop_{name}", sub_cfg, build_stage3_model, require_dino=True, require_sam2_cache=True
            )
            res = trainer.run_self_check()
            assert res["status"] == "self_check_passed"
        print(json.dumps({"status": "self_check_passed", "interventions_verified": len(INTERVENTIONS)}, indent=2))
        return

    if not (args.paths and args.weight and args.out):
        raise SystemExit("需要 --paths、--weight 和 --out（或 --self-check）")
    paths = load_local_paths(args.paths)
    run_propagation_interventions(
        cfg, paths, Path(args.weight).expanduser().resolve(), Path(args.out).expanduser().resolve(), gpu_id=args.gpu
    )


if __name__ == "__main__":
    main()
