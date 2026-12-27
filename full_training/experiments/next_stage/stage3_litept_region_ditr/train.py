"""Stage 3 Training, Evaluation & Scale-Cut Propagation Tracing Entrypoint."""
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
from experiments.next_stage.stage3_litept_region_ditr.models import (  # noqa: E402
    LitePTDITRBaseModel,
    LitePTDITRRegionSAM2Model,
)

DEFAULT_CONFIG = HERE / "configs" / "s3_litept_ditr_region_sam2_50ep.json"


def build_stage3_model(config: Dict[str, Any], paths: Dict[str, Any], self_check: bool) -> nn.Module:
    arch = str(config.get("model", {}).get("arch", "region_sam2_full"))
    if arch == "ditr_base_adapter":
        return LitePTDITRBaseModel(config, paths, self_check=self_check)
    return LitePTDITRRegionSAM2Model(config, paths, self_check=self_check)


def main() -> None:
    parser = build_standard_argparser(
        "Stage 3 LitePT-DITR Base & Region-SAM2-Full 50-Epoch GPU-0 Trainer",
        DEFAULT_CONFIG,
    )
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
    exp_id = str(cfg.get("id", "S3_litept_ditr_region_sam2_50ep"))
    require_sam2 = bool(cfg.get("model", {}).get("require_sam2_cache", True))
    trainer = UnifiedGPU0Trainer(
        exp_id,
        cfg,
        build_stage3_model,
        require_dino=True,
        require_sam2_cache=require_sam2,
        pure_point_inference=False,
    )
    trainer.train(args)


if __name__ == "__main__":
    main()
