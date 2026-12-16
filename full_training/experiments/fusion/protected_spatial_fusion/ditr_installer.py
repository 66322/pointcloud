"""Drop-in installer connecting ProtectedSpatialFusionModule (`F-Spatial` & `DS-QGate`) to real DITR."""
from __future__ import annotations

from types import MethodType
from typing import Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F

from quality import apply_asymmetric_modality_dropout, extract_camera_quality_maps
from spatial_fusion import FUSION_ARMS, ProtectedSpatialFusionModule


def _point_only_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent.feat = parent.feat + point.feat[inverse]
    if getattr(self, "traceable", False):
        parent["unpooling_parent"] = point
    return parent


def _orig_frame_ids(data: dict, count: int, device: torch.device) -> torch.Tensor:
    offsets = data.get("unmix3d_offset", data["offset"]).long().to(device)
    sizes = torch.diff(offsets, prepend=offsets.new_zeros(1))
    return torch.repeat_interleave(torch.arange(len(offsets), device=device), sizes, output_size=count)


def install_protected_spatial_fusion(
    model: nn.Module,
    api,
    *,
    arm: str = "arm_spatial_strict_cone",
    width: int = 64,
    backend: str = "spconv",
    point_loss_weight: float = 0.5,
    aux_vis_loss_weight: float = 0.15,
    freeze_point_backbone: bool = False,
    use_amd: bool = False,
    amd_seed: int = 24549500,
) -> ProtectedSpatialFusionModule:
    """Install FUSE-SPATIAL-01 / FUSE-QUAL-02 cleanly onto real `_ditr_base` DITR."""
    if arm not in FUSION_ARMS:
        raise ValueError(f"Unknown fusion arm {arm!r}; expected {FUSION_ARMS}")
    backbone = model.backbone
    stages = [m for m in backbone.dec.modules() if isinstance(m, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"Expected 4 SerializedUnpooling stages in DITR, got {len(stages)}")
    for st in stages:
        st.proj_image_feat = nn.Identity()
        st.forward = MethodType(_point_only_unpool, st)

    pt_ch_40 = int(stages[0].proj[0].out_features)
    pt_ch_5 = int(stages[-1].proj[0].out_features)
    img_ch = int(backbone.img_enc.output_channels)
    num_classes = int(model.seg_head.out_features)

    if freeze_point_backbone:
        backbone.requires_grad_(False)
        model.seg_head.requires_grad_(False)

    fusion_mod = ProtectedSpatialFusionModule(
        pt_ch_40=pt_ch_40,
        pt_ch_5=pt_ch_5,
        image_channels=img_ch,
        num_classes=num_classes,
        arm=arm,
        width=width,
        backend=backend,
    )
    model.add_module("lab_spatial_fusion", fusion_mod)
    amd_gen = torch.Generator().manual_seed(int(amd_seed))

    def forward(self, data: dict) -> Dict[str, torch.Tensor]:
        run_data = data
        amd_info = {}
        if self.training and use_amd and "image" in data and "image_mask" in data:
            deg_img, deg_mask, amd_info = apply_asymmetric_modality_dropout(
                data["image"], data["image_mask"], generator=amd_gen
            )
            run_data = dict(data, image=deg_img, image_mask=deg_mask)

        # 1. Run pure-point backbone (100% isolated from vision!)
        pt = api.Point(run_data)
        pt.serialization(order=self.backbone.order, shuffle_orders=self.backbone.shuffle_orders)
        pt.sparsify()
        pt = self.backbone.embedding(pt)
        inverses = []
        for idx, enc_s in enumerate(self.backbone.enc):
            pt = enc_s(pt)
            if idx > 0:
                inverses.append(pt["pooling_inverse"].long())

        dec_pts = []
        for dec_s in self.backbone.dec:
            pt = dec_s(pt)
            dec_pts.append(pt)
        pt40, pt5 = dec_pts[0], dec_pts[-1]
        point_logits = self.seg_head(pt5["feat"])

        # 2. Ancestor mapping 5 cm -> 40 cm
        to10 = inverses[0]
        to20 = inverses[1][to10]
        to40 = inverses[2][to20]
        orig_frame_5 = _orig_frame_ids(run_data, len(pt5["feat"]), pt5["feat"].device)

        # 3. Visual extraction (STRICT 0-cam zero-vision skip!)
        has_any_cam = ("image" in run_data and "image_mask" in run_data and bool(run_data["image_mask"].any()))
        visual_5 = own_valid = view_counts = cam_quality_5 = None
        if has_any_cam:
            maps, _, patch_size = api.get_image_feat(self.backbone.img_enc, run_data)
            uv = run_data["image_coord"].float() / float(patch_size)
            h_tok, w_tok = maps.shape[-2:]
            valid_views = (
                run_data["image_mask"].bool()
                & torch.isfinite(uv).all(-1)
                & (uv[..., 0] >= 0) & (uv[..., 0] < w_tok)
                & (uv[..., 1] >= 0) & (uv[..., 1] < h_tok)
            )
            own_valid = valid_views.any(dim=-1)
            view_counts = valid_views.sum(dim=-1)
            visual_5 = api.assign_image_feat(dict(run_data, image_mask=valid_views), maps, patch_size, None)
            if self.lab_spatial_fusion.use_dual_quality:
                q_maps = extract_camera_quality_maps(run_data["image"], (h_tok, w_tok))
                cam_quality_5 = api.assign_image_feat(dict(run_data, image_mask=valid_views), q_maps, patch_size, None)

        out = self.lab_spatial_fusion(
            pt40["feat"], pt40["grid_coord"], pt40["offset"],
            pt5["feat"], pt5["grid_coord"], pt5["offset"], pt5["coord"],
            to40, orig_frame_5, point_logits,
            visual_5, own_valid, view_counts, cam_quality_5=cam_quality_5,
        )
        if amd_info:
            out["amd_info"] = amd_info

        if self.training and "segment" in run_data:
            target = run_data["segment"].reshape(-1).long()
            fused_loss = self.criteria(out["seg_logits"], target)
            total = fused_loss
            out["lab_fused_loss"] = fused_loss.detach()
            if not freeze_point_backbone:
                pt_loss = self.criteria(out["point_logits"], target)
                total = total + float(point_loss_weight) * pt_loss
                out["lab_point_loss"] = pt_loss.detach()
            if out.get("aux_vis_logits") is not None and own_valid is not None and bool(own_valid.any()):
                valid_lbl = own_valid & (target >= 0)
                if bool(valid_lbl.any()):
                    aux_l = F.cross_entropy(out["aux_vis_logits"][valid_lbl].float(), target[valid_lbl])
                    total = total + float(aux_vis_loss_weight) * aux_l
                    out["lab_aux_vis_loss"] = aux_l.detach()
            out["loss"] = total
        else:
            out["loss"] = out["seg_logits"].new_zeros(())
        return out

    model.forward = MethodType(forward, model)
    return fusion_mod
