"""Stage 4 Training & Pure-Point Zero-Image Evaluation Entrypoint."""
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
from experiments.next_stage.stage4_point_teacher_distill.models import (  # noqa: E402
    LitePTSAM2VINOPointTeacherModel,
)

DEFAULT_CONFIG = HERE / "configs" / "s4_litept_sam2_vino_point_teacher_50ep.json"


def build_stage4_model(config: Dict[str, Any], paths: Dict[str, Any], self_check: bool) -> nn.Module:
    return LitePTSAM2VINOPointTeacherModel(config, paths, self_check=self_check)


def main() -> None:
    parser = build_standard_argparser(
        "Stage 4 LitePT + SAM2 Contours + VINO Visual Prototype Distillation (Pure-Point Inference) Trainer",
        DEFAULT_CONFIG,
    )
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
    exp_id = str(cfg.get("id", "S4_litept_sam2_vino_point_teacher_50ep"))
    trainer = UnifiedGPU0Trainer(
        exp_id,
        cfg,
        build_stage4_model,
        require_dino=not args.eval_only,
        require_sam2_cache=not args.eval_only,
        pure_point_inference=True,
    )
    trainer.train(args)


if __name__ == "__main__":
    main()
