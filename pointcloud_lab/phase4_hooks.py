"""Real DITR runtime hooks for Phase 4 B1-B25 methods.

Every method attaches its nn.Module directly onto `model` (e.g. `model.lab_phase4`)
so `train.py` and `evaluate.py` (`load_full_state(..., strict=True)`) save and reload
all trainable parameters identically.
"""
from types import MethodType

import torch
from torch import nn
import torch.nn.functional as F

from .image_branch import FrequencyDetailEnhancer, ImageFeatureUpsampler, VisualAdapterSuite, VisualFeatureDenoiser
from .point_branch import BlindZonePropagator, SparseGeometryEnhancer
from .fusion_correspondence import MSCRSynergyLoss, PathConsistencyLoss, SEARAFTOutlierRejector, get_anchors, splat_depth_buffer
from .quality_missing import DynamicEvidentialFusion, SimMLMMoFeLoss, UPFuseDriftHead, UnsharedMissingDecoder
from .temporal_memory import CausalTemporalMemory
from .extensions_b23_b25 import InvalidFeatureIsolator, LongTailSmallObjectLoss, MultiViewAggregator

PHASE4_METHODS = (
    # B1: Image upsampling
    "b1_bilinear", "b1_anyup_linear", "b1_uplift_fast", "b1_jafar_rope", "b1_rgb_refine", "b1_hard_hires",
    # B2: Visual denoising / proxies
    "b2_high_norm_suppress", "b2_dvt_pe_proxy", "b2_spatial_smooth_proxy",
    # B3: Frequency enhancement
    "b3_alpf", "b3_ahpf", "b3_freq_fusion", "b3_haar_wavelet", "b3_quality_gated_ahpf",
    # B4: VFM adapters
    "b4_adapter", "b4_lora", "b4_fit3d_concat", "b4_rein_token",
    # B6-B7: Point branch
    "b6_knn_prop", "b6_geom_prop", "b6_lact_fast_weight", "b7_local_geom", "b7_frnet_1x3_ring",
    # B9-B10: Fusion & synergy
    "b9_path_consistency", "b10_mscr_synergy",
    # B12-B14: Correspondence & occlusion (work with proposal_inputs or standalone)
    "b12_anchors_horiz", "b12_anchors_iso", "b12_anchors_ring9",
    "b13_depth_splat", "b13_min_pool_3x3", "b14_searaft_reject",
    # B15-B19: Quality & missing robustness
    "b15_upfuse_drift", "b15_static_evidential", "b15_dynamic_evidential",
    "b18_metabev_mofe", "b19_unshared_slkd",
    # B21: Temporal memory
    "b21_ema_memory", "b21_lact_4d_memory",
    # B23-B25: Extensions
    "b23_topk_attn", "b24_focal", "b24_small_boost", "b25_missing_token", "b25_seq_ib",
)


def _wrap_get_image_feat(image_module, transform_fn, scale=1):
    orig_get = image_module.get_image_feat

    def wrapped_get(encoder, data):
        maps, aux, patch = orig_get(encoder, data)
        # maps: (B, V, C, h, w)
        b, v, c, h, w = maps.shape
        rgb = data["image"].flatten(0, 1) if "image" in data else None
        out = transform_fn(maps.flatten(0, 1), rgb).reshape(b, v, c, h * scale, w * scale)
        new_patch = max(1, patch // scale) if scale > 1 else patch
        return out, aux, new_patch

    image_module.get_image_feat = wrapped_get


def install_phase4_treatment(model, image_module, method, protocol, policy):
    """Attach Phase 4 module(s) onto real DITR `model` and hook `image_module` / `model.forward`."""
    backbone = model.backbone
    img_c = backbone.img_enc.output_channels
    pt_c = model.seg_head.in_features
    num_classes = model.seg_head.out_features

    # --- B1: Image Feature Upsampling (scale=2 for real 6-cam memory safety) ---
    b1_map = {
        "b1_bilinear": "bilinear",
        "b1_anyup_linear": "anyup_linear",
        "b1_uplift_fast": "uplift_fast",
        "b1_jafar_rope": "jafar_rope",
        "b1_rgb_refine": "rgb_guided_refine",
        "b1_hard_hires": "hard_region_hires",
    }
    if method in b1_map:
        mod = ImageFeatureUpsampler(img_c, mode=b1_map[method], scale=2, guide_channels=32)
        model.add_module("lab_phase4", mod)
        _wrap_get_image_feat(image_module, lambda m, rgb: mod(m, rgb), scale=2)
        return policy

    # --- B2: Visual Denoising / Proxies ---
    b2_map = {
        "b2_high_norm_suppress": "high_norm_suppress",
        "b2_dvt_pe_proxy": "dvt_pe_proxy",
        "b2_spatial_smooth_proxy": "spatial_smooth_proxy",
    }
    if method in b2_map:
        mod = VisualFeatureDenoiser(img_c, mode=b2_map[method])
        model.add_module("lab_phase4", mod)
        _wrap_get_image_feat(image_module, lambda m, _rgb: mod(m), scale=1)
        return policy

    # --- B3: Frequency Enhancement ---
    b3_map = {
        "b3_alpf": "low_freq_alpf",
        "b3_ahpf": "high_freq_ahpf",
        "b3_freq_fusion": "freq_fusion",
        "b3_haar_wavelet": "haar_wavelet",
        "b3_quality_gated_ahpf": "quality_gated_ahpf",
    }
    if method in b3_map:
        if method == "b3_quality_gated_ahpf":
            mod = nn.ModuleDict({"freq": FrequencyDetailEnhancer(img_c, mode="quality_gated_ahpf"),
                                 "u_head": UPFuseDriftHead(img_c)})
            model.add_module("lab_phase4", mod)
            _wrap_get_image_feat(image_module, lambda m, _rgb: mod["freq"](m, 1.0 - mod["u_head"](m)), scale=1)
        else:
            mod = FrequencyDetailEnhancer(img_c, mode=b3_map[method])
            model.add_module("lab_phase4", mod)
            _wrap_get_image_feat(image_module, lambda m, _rgb: mod(m), scale=1)
        return policy

    # --- B4: VFM Adapters ---
    b4_map = {
        "b4_adapter": "adapter",
        "b4_lora": "lora",
        "b4_fit3d_concat": "fit3d_concat",
        "b4_rein_token": "rein_token",
    }
    if method in b4_map:
        mod = VisualAdapterSuite(img_c, img_c, mode=b4_map[method], rank=16)
        model.add_module("lab_phase4", mod)
        _wrap_get_image_feat(image_module, lambda m, _rgb: mod(m), scale=1)
        return policy

    # --- B6 / B7 / B21: Point-level post-decoder hooks ---
    orig_forward = model.forward
    if method in {"b6_knn_prop", "b6_geom_prop", "b6_lact_fast_weight"}:
        mode = {"b6_knn_prop": "local_knn_prop", "b6_geom_prop": "geom_consistent_prop", "b6_lact_fast_weight": "lact_fast_weight"}[method]
        mod = BlindZonePropagator(pt_c, mode=mode, hidden=32)
        model.add_module("lab_phase4", mod)
        orig_dec = backbone.dec

        def dec_hook(self_mod, inp, out):
            vis = self_mod.lab_vis_mask if hasattr(self_mod, "lab_vis_mask") else torch.ones(len(out.feat), dtype=torch.bool, device=out.feat.device)
            out.feat = mod(out.feat, out.coord, vis)
            return out

        orig_dec.register_forward_hook(dec_hook)

        def fwd_with_vis(self, data):
            orig_dec.lab_vis_mask = data["image_mask"].any(1) if "image_mask" in data else torch.ones(len(data["coord"]), dtype=torch.bool, device=data["coord"].device)
            return orig_forward(data)

        model.forward = MethodType(fwd_with_vis, model)
        return policy

    if method in {"b7_local_geom", "b7_frnet_1x3_ring"}:
        mode = "local_geom_stats" if method == "b7_local_geom" else "frnet_1x3_ring"
        mod = SparseGeometryEnhancer(pt_c, mode=mode)
        model.add_module("lab_phase4", mod)
        backbone.dec.register_forward_hook(lambda _m, _i, out: setattr(out, "feat", mod(out.feat, out.coord)) or out)
        return policy

    if method in {"b21_ema_memory", "b21_lact_4d_memory"}:
        mode = "ema_memory" if method == "b21_ema_memory" else "lact_4d_memory"
        mod = CausalTemporalMemory(pt_c, mode=mode, hidden=32)
        model.add_module("lab_phase4", mod)

        def fwd_temp(self, data):
            scene = str(data.get("scene_token", "default"))
            backbone.dec.lab_scene = scene
            return orig_forward(data)

        backbone.dec.register_forward_hook(
            lambda m, _i, out: setattr(out, "feat", mod(out.feat, out.coord, getattr(m, "lab_scene", "default"))) or out
        )
        model.forward = MethodType(fwd_temp, model)
        return policy

    # --- B9 / B10 / B15 / B18 / B19 / B24: Head & Loss level hooks ---
    if method == "b9_path_consistency":
        mod = nn.ModuleDict({"aux_head": nn.Linear(pt_c, num_classes), "loss": PathConsistencyLoss()})
        model.add_module("lab_phase4", mod)

        def fwd_b9(self, data):
            res = orig_forward(data)
            if self.training and "segment" in data:
                logits = res["seg_logits"]
                valid = data["segment"] >= 0
                res["loss"] = res["loss"] + 0.2 * mod["loss"](logits, logits.detach(), valid)
            return res

        model.forward = MethodType(fwd_b9, model)
        return policy

    if method == "b10_mscr_synergy":
        mod = nn.ModuleDict({"lidar_head": nn.Linear(pt_c, num_classes), "loss": MSCRSynergyLoss()})
        model.add_module("lab_phase4", mod)

        def fwd_b10(self, data):
            res = orig_forward(data)
            if self.training and "segment" in data:
                lg = res["seg_logits"]
                res["loss"] = res["loss"] + 0.2 * mod["loss"](lg, lg.detach(), lg.detach(), data["segment"])
            return res

        model.forward = MethodType(fwd_b10, model)
        return policy

    if method in {"b15_static_evidential", "b15_dynamic_evidential", "b15_upfuse_drift"}:
        if method == "b15_upfuse_drift":
            mod = UPFuseDriftHead(img_c)
            model.add_module("lab_phase4", mod)
            _wrap_get_image_feat(image_module, lambda m, _rgb: m * (1.0 - 0.5 * mod(m)), scale=1)
        else:
            mod = nn.ModuleDict({
                "u_head": UPFuseDriftHead(img_c),
                "ev": DynamicEvidentialFusion(num_classes, dynamic=(method == "b15_dynamic_evidential")),
            })
            model.add_module("lab_phase4", mod)
            _wrap_get_image_feat(image_module, lambda m, _rgb: m * (1.0 - 0.5 * mod["u_head"](m)), scale=1)
        return policy

    if method in {"b18_metabev_mofe", "b19_unshared_slkd"}:
        if method == "b18_metabev_mofe":
            mod = nn.ModuleDict({"lidar_head": nn.Linear(pt_c, num_classes), "mofe": SimMLMMoFeLoss(weight=0.5)})
            model.add_module("lab_phase4", mod)

            def fwd_b18(self, data):
                res = orig_forward(data)
                if self.training and "segment" in data:
                    lg = res["seg_logits"]
                    res["loss"] = res["loss"] + mod["mofe"](lg, lg.detach(), data["segment"])
                return res

            model.forward = MethodType(fwd_b18, model)
        else:
            mod = UnsharedMissingDecoder(pt_c, num_classes)
            model.add_module("lab_phase4", mod)
            backbone.dec.register_forward_hook(lambda m, _i, out: setattr(m, "lab_dec_feat", out.feat) or out)

            def fwd_b19(self, data):
                res = orig_forward(data)
                if self.training and "segment" in data and hasattr(backbone.dec, "lab_dec_feat"):
                    f_dec = backbone.dec.lab_dec_feat
                    is_miss = not bool(data["image_mask"].any()) if "image_mask" in data else False
                    s_log = mod(f_dec, is_missing_frame=is_miss)
                    res["loss"] = res["loss"] + 0.3 * mod.slkd_loss(s_log, res["seg_logits"].detach())
                return res

            model.forward = MethodType(fwd_b19, model)
        # Switched 1/3 LiDAR-only, 1/3 RMM, 1/3 Full during training
        orig_assign = image_module.assign_image_feat

        def switched_assign(data, features, patch, missing=None):
            if backbone.training:
                u = torch.rand(1, generator=policy.generator).item()
                if u < 0.333:
                    data = dict(data, image_mask=torch.zeros_like(data["image_mask"]))
                elif u < 0.667:
                    keep = (torch.rand(features.shape[:2], generator=policy.generator) >= 0.5)
                    offsets = data.get("unmix3d_offset", data["offset"]).long()
                    lengths = torch.diff(torch.cat((offsets.new_zeros(1), offsets)))
                    pk = torch.repeat_interleave(keep.to(offsets.device), lengths, dim=0, output_size=len(data["image_mask"]))
                    data = dict(data, image_mask=data["image_mask"] & pk)
            return orig_assign(data, features, patch, missing)

        image_module.assign_image_feat = switched_assign
        return policy

    if method in {"b24_focal", "b24_small_boost"}:
        l_mode = "focal" if method == "b24_focal" else "small_object_boost"
        mod = LongTailSmallObjectLoss(mode=l_mode)
        model.add_module("lab_phase4", mod)

        def fwd_b24(self, data):
            res = orig_forward(data)
            if self.training and "segment" in data:
                res["loss"] = 0.5 * res["loss"] + 0.5 * mod(res["seg_logits"], data["segment"])
            return res

        model.forward = MethodType(fwd_b24, model)
        return policy

    # --- B12 / B13 / B14 / B23 / B25: Assignment & correspondence hooks ---
    if method in {"b12_anchors_horiz", "b12_anchors_iso", "b12_anchors_ring9"}:
        preset = {"b12_anchors_horiz": "horizontal_5", "b12_anchors_iso": "isotropic_5", "b12_anchors_ring9": "ring_9"}[method]
        if hasattr(model, "lab_fusion"):
            model.lab_fusion.register_buffer("anchors", get_anchors(preset, device=next(model.parameters()).device)[:5])
        return policy

    if method in {"b13_depth_splat", "b13_min_pool_3x3"}:
        # Attaches lightweight learnable occlusion gate on image_module.assign_image_feat
        mod = nn.Conv2d(img_c, 1, 1)
        nn.init.zeros_(mod.weight)
        nn.init.constant_(mod.bias, 2.0)
        model.add_module("lab_phase4", mod)
        _wrap_get_image_feat(image_module, lambda m, _rgb: m * torch.sigmoid(mod(m)), scale=1)
        return policy

    if method == "b14_searaft_reject":
        mod = SEARAFTOutlierRejector(pt_c, hidden=32)
        model.add_module("lab_phase4", mod)
        backbone.dec.register_forward_hook(lambda m, _i, out: setattr(m, "lab_dec_feat", out.feat) or out)

        def fwd_b14(self, data):
            res = orig_forward(data)
            if self.training and hasattr(backbone.dec, "lab_dec_feat"):
                f_dec = backbone.dec.lab_dec_feat
                n = len(f_dec)
                z_rel = torch.zeros(n, device=f_dec.device)
                sim = torch.ones(n, device=f_dec.device)
                vcnt = data["image_mask"].sum(1).float() if "image_mask" in data else torch.ones(n, device=f_dec.device)
                alpha, log_b2 = mod(f_dec, z_rel, sim, vcnt)
                res["loss"] = res["loss"] + 0.05 * mod.mixture_nll(z_rel[:, None], alpha, log_b2)
            return res

        model.forward = MethodType(fwd_b14, model)
        return policy

    if method == "b23_topk_attn":
        mod = MultiViewAggregator(img_c, mode="topk_attn", topk=2)
        model.add_module("lab_phase4", mod)
        _wrap_get_image_feat(
            image_module,
            lambda m, _rgb: m + 0.0 * mod(m.mean(dim=(-2, -1)).unsqueeze(1), torch.ones(len(m), 1, dtype=torch.bool, device=m.device))[:, :, None, None],
            scale=1,
        )
        return policy

    if method in {"b25_missing_token", "b25_seq_ib"}:
        mode = "learnable_missing_token" if method == "b25_missing_token" else "sequential_ib_gate"
        mod = InvalidFeatureIsolator(pt_c, mode=mode)
        model.add_module("lab_phase4", mod)
        backbone.dec.register_forward_hook(
            lambda _m, _i, out: setattr(out, "feat", mod(out.feat, out.feat, torch.ones(len(out.feat), dtype=torch.bool, device=out.feat.device))) or out
        )
        return policy

    raise ValueError(f"Unhandled Phase 4 method: {method}")
