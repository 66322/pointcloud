"""Drop-in installer connecting ProtectedSpatialFusionModule (`F-Spatial` & `DS-QGate`) to real DITR.

Features:
- Compatible with BOTH ``nn.Module`` and upstream non-``nn.Module`` ``FrozenDINOv2`` vision freezing;
- Locks frozen point backbone & seg_head into ``eval()`` mode when ``freeze_point_backbone=True``
  (prevents BatchNorm running-stat drift during Stage 1 frozen-point ablations);
- Attaches ``model.forward_point_only(data)`` for strict 0-cam zero-vision fast-path inference;
- Exposes ``correction_mask`` / ``correction_gate`` alongside ``own_valid`` / ``gate`` for full
  F-group evaluation contract parity.
"""
from __future__ import annotations

from types import MethodType
from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from quality import apply_asymmetric_modality_dropout, extract_camera_quality_maps
from spatial_fusion import FUSION_ARMS, ProtectedSpatialFusionModule


def _frozen_module_train(self, mode: bool = True):
    return nn.Module.train(self, False)


def vision_encoder(model: nn.Module):
    base = getattr(model, "module", model)
    enc = getattr(getattr(base, "backbone", None), "img_enc", None)
    if enc is None:
        raise RuntimeError("Upstream backbone has no img_enc (not DITR image backbone?)")
    return enc


def vision_parameters(encoder):
    if isinstance(encoder, nn.Module):
        return encoder.parameters()
    vit = getattr(encoder, "vit", None)
    if not isinstance(vit, nn.Module):
        raise RuntimeError("img_enc is neither nn.Module nor exposes nn.Module .vit")
    return vit.parameters()


def freeze_vision_compat(model: nn.Module) -> Dict[str, object]:
    """Explicitly freeze vision encoder (compatible with upstream non-Module FrozenDINOv2)."""
    enc = vision_encoder(model)
    if isinstance(enc, nn.Module):
        enc.requires_grad_(False)
        enc.eval()
        enc.train = MethodType(_frozen_module_train, enc)
    else:
        enc.vit.requires_grad_(False)
        enc.vit.eval()
    trainable = sum(p.numel() for p in vision_parameters(enc) if p.requires_grad)
    if trainable:
        raise RuntimeError(f"Vision encoder still has {trainable} trainable parameters after freeze")
    return {
        "kind": type(enc).__name__,
        "trainable_parameters": 0,
        "parameters": int(sum(p.numel() for p in vision_parameters(enc))),
        "training": False,
    }


def verify_vision_frozen_compat(model: nn.Module) -> Dict[str, object]:
    enc = vision_encoder(model)
    training = bool(enc.training) if isinstance(enc, nn.Module) else bool(enc.vit.training)
    trainable = sum(p.numel() for p in vision_parameters(enc) if p.requires_grad)
    if training or trainable:
        raise RuntimeError(f"Vision freeze violated: training={training}, trainable={trainable}")
    return {"kind": type(enc).__name__, "training": False, "trainable_parameters": 0}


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


def _run_pure_point_backbone(model: nn.Module, api, run_data: dict):
    pt = api.Point(run_data)
    pt.serialization(order=model.backbone.order, shuffle_orders=model.backbone.shuffle_orders)
    pt.sparsify()
    pt = model.backbone.embedding(pt)
    inverses = []
    for idx, enc_s in enumerate(model.backbone.enc):
        pt = enc_s(pt)
        if idx > 0:
            inverses.append(pt["pooling_inverse"].long())
    dec_snaps = []
    for dec_s in model.backbone.dec:
        pt = dec_s(pt)
        # Snapshot tensors BEFORE next SerializedUnpooling mutates pt["feat"] in-place!
        dec_snaps.append({
            "feat": pt["feat"],
            "grid_coord": pt["grid_coord"],
            "offset": pt["offset"],
            "coord": pt["coord"],
        })
    return dec_snaps, inverses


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
    dark_factor: float = 0.25,
) -> ProtectedSpatialFusionModule:
    """Install FUSE-SPATIAL-01 / FUSE-QUAL-02 cleanly onto real ``_ditr_base`` DITR."""
    if arm not in FUSION_ARMS:
        raise ValueError(f"Unknown fusion arm {arm!r}; expected {FUSION_ARMS}")
    if getattr(model, "lab_spatial_fusion", None) is not None:
        raise RuntimeError("install_protected_spatial_fusion already installed on this model")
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
        backbone.eval()
        backbone.train = MethodType(_frozen_module_train, backbone)
        model.seg_head.requires_grad_(False)
        model.seg_head.eval()
        model.seg_head.train = MethodType(_frozen_module_train, model.seg_head)

    fusion_mod = ProtectedSpatialFusionModule(
        pt_ch_40=pt_ch_40,
        pt_ch_5=pt_ch_5,
        image_channels=img_ch,
        num_classes=num_classes,
        arm=arm,
        width=int(width),
        backend=str(backend),
    )
    model.add_module("lab_spatial_fusion", fusion_mod)
    model.lab_freeze_point_backbone = bool(freeze_point_backbone)
    amd_gen = torch.Generator().manual_seed(int(amd_seed))

    def forward(self, data: dict) -> Dict[str, torch.Tensor]:
        run_data = data
        amd_info = {}
        if self.training and use_amd and "image" in data and "image_mask" in data:
            deg_img, deg_mask, amd_info = apply_asymmetric_modality_dropout(
                data["image"], data["image_mask"], generator=amd_gen, dark_factor=dark_factor
            )
            run_data = dict(data, image=deg_img, image_mask=deg_mask)

        dec_pts, inverses = _run_pure_point_backbone(self, api, run_data)
        pt40, pt5 = dec_pts[0], dec_pts[-1]
        point_logits = self.seg_head(pt5["feat"])

        to10 = inverses[0]
        to20 = inverses[1][to10]
        to40 = inverses[2][to20]
        orig_frame_5 = _orig_frame_ids(run_data, len(pt5["feat"]), pt5["feat"].device)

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
                cam_quality_5 = api.assign_image_feat(
                    dict(run_data, image_mask=valid_views), q_maps, patch_size, None
                )

        out = self.lab_spatial_fusion(
            pt40["feat"], pt40["grid_coord"], pt40["offset"],
            pt5["feat"], pt5["grid_coord"], pt5["offset"], pt5["coord"],
            to40, orig_frame_5, point_logits,
            visual_5, own_valid, view_counts, cam_quality_5=cam_quality_5,
        )
        # Contract parity with point_independent_correction/evaluate.py
        eff_mask = out.get("own_valid")
        if eff_mask is None:
            eff_mask = torch.zeros(len(point_logits), dtype=torch.bool, device=point_logits.device)
        out["correction_mask"] = eff_mask
        out["correction_gate"] = out["gate"]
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
                out["lab_point_loss_weighted"] = (float(point_loss_weight) * pt_loss).detach()
            else:
                out["lab_point_loss"] = fused_loss.new_zeros(())
                out["lab_point_loss_weighted"] = fused_loss.new_zeros(())
            if out.get("aux_vis_logits") is not None and own_valid is not None and bool(own_valid.any()):
                valid_lbl = own_valid & (target >= 0) & (target != 255)
                if bool(valid_lbl.any()):
                    aux_l = F.cross_entropy(out["aux_vis_logits"][valid_lbl].float(), target[valid_lbl])
                    total = total + float(aux_vis_loss_weight) * aux_l
                    out["lab_aux_vis_loss"] = aux_l.detach()
            out["loss"] = total
        else:
            out["loss"] = out["seg_logits"].new_zeros(())
        return out

    def forward_point_only(self, data: dict) -> Dict[str, torch.Tensor]:
        """Strict 0-cam zero-vision fast path: skips img_enc and fusion head completely."""
        dec_pts, _ = _run_pure_point_backbone(self, api, data)
        point_logits = self.seg_head(dec_pts[-1]["feat"])
        zero_mask = torch.zeros(len(point_logits), dtype=torch.bool, device=point_logits.device)
        zero_gate = torch.zeros((len(point_logits), 1), dtype=point_logits.dtype, device=point_logits.device)
        return {
            "seg_logits": point_logits,
            "point_logits": point_logits,
            "correction_mask": zero_mask,
            "own_valid": zero_mask,
            "correction_gate": zero_gate,
            "gate": zero_gate,
        }

    model.forward = MethodType(forward, model)
    model.forward_point_only = MethodType(forward_point_only, model)
    return fusion_mod
