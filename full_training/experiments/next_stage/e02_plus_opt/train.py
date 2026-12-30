"""Unified GPU-0 training & multi-condition evaluation entrypoint for E02+ Optimization Suite."""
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

from experiments.next_stage.e02_plus_opt.models import E02PlusMultiViewBoundaryModel  # noqa: E402
from experiments.next_stage.runtime.trainer import (  # noqa: E402
    UnifiedGPU0Trainer,
    build_standard_argparser,
)

DEFAULT_CONFIG = HERE / "configs" / "e02p_full_multiview_50ep.json"


def build_e02_plus_model(config: Dict[str, Any], paths: Dict[str, Any], self_check: bool) -> nn.Module:
    return E02PlusMultiViewBoundaryModel(config, paths, self_check=self_check)


def main() -> None:
    parser = build_standard_argparser(
        "E02+ Multi-View Geometric Boundary & Surface-Bounded Blind-Zone Diffusion Trainer",
        DEFAULT_CONFIG,
    )
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
    exp_id = str(cfg.get("id", "E02P_full_multiview_50ep"))
    trainer = UnifiedGPU0Trainer(
        exp_id,
        cfg,
        build_e02_plus_model,
        require_dino=True,
        require_sam2_cache=False,
        pure_point_inference=False,
    )
    trainer.train(args)


if __name__ == "__main__":
    main()
