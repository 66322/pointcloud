"""Stage 2 Native Pure-Point LitePT-S & LitePT-S* 50-Epoch Training & Cross-Backbone Error Comparison.

Trains both:
1. `S2-LitePT-S` (`decoder_mode="lite"`, 12.7M-class lightweight decoder `dec_depths=(0,0,0,0)`)
2. `S2-LitePT-Star` (`decoder_mode="star"`, strengthened symmetric spatial decoder `dec_depths=(2,2,2,2)`)
under the exact same GPU-0 `BS=12`, 50-epoch, 5 cm representative-point + all-raw-point protocol,
answering Stage 2's core research questions:
- Why does LitePT achieve stronger accuracy with 1/3 the parameters of PTv3?
- Does simplifying the decoder remain optimal once multimodal image fusion is added (Stage 3/5)?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
NEXT_STAGE_ROOT = HERE.parent
if str(NEXT_STAGE_ROOT.parent.parent) not in sys.path:
    sys.path.insert(0, str(NEXT_STAGE_ROOT.parent.parent))
if str(NEXT_STAGE_ROOT.parent / "point" / "geom_modulated_backbone") not in sys.path:
    sys.path.insert(0, str(NEXT_STAGE_ROOT.parent / "point" / "geom_modulated_backbone"))

from geometry_ops import multiclass_lovasz_softmax_loss  # noqa: E402
from experiments.next_stage.common.litept_backbone import MultiScaleLitePTBackbone  # noqa: E402
from experiments.next_stage.runtime.fast_data import NUM_CLASSES  # noqa: E402
from experiments.next_stage.runtime.trainer import (  # noqa: E402
    UnifiedGPU0Trainer,
    build_standard_argparser,
)

DEFAULT_CONFIG = HERE / "configs" / "s2_litept_s_50ep.json"


class PurePointLitePTSegmentor(nn.Module):
    """Pure-point LitePT-S / LitePT-S* 16-class segmentor with zero image dependencies."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        body = cfg.get("protocol", cfg)
        model_cfg = cfg.get("model", {})
        self.decoder_mode = str(model_cfg.get("decoder_mode", "lite"))
        self.backbone = MultiScaleLitePTBackbone(
            in_channels=int(model_cfg.get("in_channels", 4)),
            enc_channels=tuple(model_cfg.get("enc_channels", [36, 72, 144, 252, 504])),
            enc_depths=tuple(model_cfg.get("enc_depths", [2, 2, 2, 6, 2])),
            dec_channels=tuple(model_cfg.get("dec_channels", [252, 144, 72, 72])),
            decoder_mode=self.decoder_mode,
            window_size=int(model_cfg.get("window_size", 64)),
            drop_path=float(model_cfg.get("drop_path", 0.25)),
            base_grid=float(body.get("base_grid", 0.05)),
        )
        self.seg_head = nn.Linear(self.backbone.out_channels, NUM_CLASSES)
        self.last_diagnostics: Dict[str, Any] = {}

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        feats = self.backbone(batch)
        logits = self.seg_head(feats["feat_5cm"])
        out: Dict[str, torch.Tensor] = {"seg_logits": logits}

        if "segment" in batch:
            gt = batch["segment"].reshape(-1).long()
            gt_clean = torch.where((gt >= 0) & (gt < NUM_CLASSES), gt, torch.full_like(gt, -1))
            ce = F.cross_entropy(logits.float(), gt_clean, ignore_index=-1)
            lov = multiclass_lovasz_softmax_loss(logits.float(), gt_clean, ignore_index=-1)
            out["ce_loss"] = ce.detach()
            out["lovasz_loss"] = lov.detach()
            out["loss"] = ce + lov

        with torch.no_grad():
            self.last_diagnostics = {
                "decoder_mode": self.decoder_mode,
                "points_5cm": int(feats["enc_pyramid"][0]["feat"].shape[0]),
                "points_40cm": int(feats["enc_pyramid"][3]["feat"].shape[0]),
                "points_80cm": int(feats["enc_pyramid"][4]["feat"].shape[0]),
                "feat_5cm_norm": round(float(feats["feat_5cm"].detach().float().norm(dim=-1).mean().item()), 4),
            }
        return out


def build_model(config: Dict[str, Any], _paths: Dict[str, Any], _self_check: bool) -> nn.Module:
    return PurePointLitePTSegmentor(config)


def main() -> None:
    parser = build_standard_argparser("Stage 2 Pure-Point LitePT-S / LitePT-S* 50-Epoch Trainer", DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
    exp_id = str(cfg.get("id", "S2_litept_s_50ep"))
    trainer = UnifiedGPU0Trainer(
        exp_id,
        cfg,
        build_model,
        require_dino=False,
        require_sam2_cache=False,
        pure_point_inference=True,
    )
    trainer.train(args)


if __name__ == "__main__":
    main()
