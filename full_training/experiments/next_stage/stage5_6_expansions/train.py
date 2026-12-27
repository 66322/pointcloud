"""Unified GPU-0 Training & Evaluation Entrypoint for Stage 5 & Stage 6 Multi-Module Expansions."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

from torch import nn

HERE = Path(__file__).resolve().parent
NEXT_STAGE_ROOT = HERE.parent
if str(NEXT_STAGE_ROOT.parent.parent) not in sys.path:
    sys.path.insert(0, str(NEXT_STAGE_ROOT.parent.parent))

from experiments.next_stage.runtime.trainer import (  # noqa: E402
    UnifiedGPU0Trainer,
    build_standard_argparser,
)
from experiments.next_stage.stage5_6_expansions.models_stage5 import (  # noqa: E402
    E5_1_DetailBlindPropModel,
    E5_2_HiResIPFPFarModel,
)
from experiments.next_stage.stage5_6_expansions.models_stage6 import (  # noqa: E402
    E6_1_CameraFailureSelfDistillModel,
    E6_2_MultiSweepAsyncModel,
    E6_3_BEVSelectiveRefineModel,
)

DEFAULT_CONFIG = HERE / "configs" / "e5_1_detail_blind_prop_50ep.json"

ARCH_REGISTRY = {
    "e5_1_detail_blind_prop": E5_1_DetailBlindPropModel,
    "e5_2_hires_ipfp_far": E5_2_HiResIPFPFarModel,
    "e6_1_camera_failure_selfdistill": E6_1_CameraFailureSelfDistillModel,
    "e6_2_multisweep_async": E6_2_MultiSweepAsyncModel,
    "e6_3_bev_selective_refine": E6_3_BEVSelectiveRefineModel,
}


def build_expansion_model(config: Dict[str, Any], paths: Dict[str, Any], self_check: bool) -> nn.Module:
    arch = str(config.get("model", {}).get("arch", "e5_1_detail_blind_prop"))
    if arch not in ARCH_REGISTRY:
        raise ValueError(f"未知拓展网络架构 {arch!r}，可选：{tuple(ARCH_REGISTRY)}")
    return ARCH_REGISTRY[arch](config, paths, self_check=self_check)


def main() -> None:
    parser = build_standard_argparser(
        "Stage 5 & Stage 6 Multi-Module Expansion Networks 50-Epoch GPU-0 Trainer",
        DEFAULT_CONFIG,
    )
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
    exp_id = str(cfg.get("id", "E5_1_detail_blind_prop_50ep"))
    require_sam2 = bool(cfg.get("model", {}).get("require_sam2_cache", False))
    trainer = UnifiedGPU0Trainer(
        exp_id,
        cfg,
        build_expansion_model,
        require_dino=True,
        require_sam2_cache=require_sam2 and (not args.eval_only),
        pure_point_inference=False,
    )
    trainer.train(args)


if __name__ == "__main__":
    main()
