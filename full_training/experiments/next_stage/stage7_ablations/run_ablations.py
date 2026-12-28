"""Stage 7 Conditional Ablation & Second-Seed (`24549501`) Runner.

Activated ONLY when Stage 3 / Stage 4 / Stage 5-6 complete models demonstrate positive gains
(or when `--enable-conditional` is passed to `gpu0_queue.py`).
Supports tearing down individual components from the winning composite networks without rewriting code:
  - `s3_no_sam2_supervision` (`w_region = 0.0`)
  - `s3_no_blind_propagation` (`allow_blind_parent_propagation = False`)
  - `s3_seed2_24549501` (`seed = 24549501`)
  - `s4_no_sam2_contour` (`sam2_prob_consistency = 0.0`)
  - `s4_no_vino_prototype` (`vino_prototype_kl = 0.0`)
  - `s4_seed2_24549501` (`seed = 24549501`)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
NEXT_STAGE_ROOT = HERE.parent
if str(NEXT_STAGE_ROOT.parent.parent) not in sys.path:
    sys.path.insert(0, str(NEXT_STAGE_ROOT.parent.parent))

from experiments.next_stage.runtime.trainer import UnifiedGPU0Trainer
from experiments.next_stage.stage3_litept_region_ditr.train import (
    DEFAULT_CONFIG as S3_CFG_PATH,
    build_stage3_model,
)
from experiments.next_stage.stage4_point_teacher_distill.train import (
    DEFAULT_CONFIG as S4_CFG_PATH,
    build_stage4_model,
)

ABLATION_SPECS = (
    ("S7_s3_no_sam2_guidance", "s3", {"loss_weights": {"region": 0.0}, "model": {"require_sam2_cache": False}}),
    ("S7_s3_no_blind_prop", "s3", {"model": {"allow_blind_parent_propagation": False}}),
    ("S7_s3_seed2_24549501", "s3", {"protocol": {"seed": 24549501}}),
    ("S7_s4_no_sam2_contour", "s4", {"loss_weights": {"sam2_prob_consistency": 0.0}, "model": {"require_sam2_cache": False}}),
    ("S7_s4_no_vino_proto", "s4", {"loss_weights": {"vino_prototype_kl": 0.0}}),
    ("S7_s4_seed2_24549501", "s4", {"protocol": {"seed": 24549501}}),
)


def _merge_overrides(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=str)
    parser.add_argument("--out", type=str)
    parser.add_argument("--only", nargs="*", help="可选：只运行指定消融 ID 子集")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    s3_base = json.loads(S3_CFG_PATH.read_text(encoding="utf-8"))
    s4_base = json.loads(S4_CFG_PATH.read_text(encoding="utf-8"))
    selected = set(args.only) if args.only else {item[0] for item in ABLATION_SPECS}

    if not selected.issubset({item[0] for item in ABLATION_SPECS}):
        parser.error("未知消融 ID")
    results: Dict[str, Any] = {}
    for ab_id, family, patch in ABLATION_SPECS:
        if ab_id not in selected:
            continue
        cfg = _merge_overrides(s3_base if family == "s3" else s4_base, patch)
        cfg["id"] = ab_id
        if family == "s3":
            req_sam2 = bool(cfg.get("model", {}).get("require_sam2_cache", True))
            trainer = UnifiedGPU0Trainer(
                ab_id, cfg, build_stage3_model, require_dino=True, require_sam2_cache=req_sam2
            )
        else:
            trainer = UnifiedGPU0Trainer(
                ab_id, cfg, build_stage4_model, require_dino=True,
                require_sam2_cache=cfg["model"].get("require_sam2_cache", True), pure_point_inference=True
            )

        if args.self_check:
            results[ab_id] = trainer.run_self_check()
        else:
            if not args.paths or not args.out:
                raise SystemExit("正式运行消融需要 --paths 与 --out")
            sub_ns = argparse.Namespace(
                paths=args.paths,
                config="",
                out=str(Path(args.out).expanduser().resolve() / ab_id),
                weight=None,
                resume=False,
                probe_batch=None,
                epochs=args.epochs,
                gpu=args.gpu,
                condition="clean",
                eval_only=False,
                self_check=False,
            )
            results[ab_id] = trainer.train(sub_ns)
            if results[ab_id].get("status") != "completed":
                raise RuntimeError(f"消融 {ab_id} 未完成")

    if args.self_check:
        print(json.dumps({"status": "self_check_passed", "ablations_checked": list(results.keys())}, indent=2))
        return

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "completion.json").write_text(
        json.dumps({"status": "completed", "results": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
