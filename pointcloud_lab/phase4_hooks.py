"""Real DITR runtime hooks for Phase 4 B1-B25 methods.

Every method attaches its nn.Module directly onto `model` (e.g. `model.lab_phase4`)
so `train.py` and `evaluate.py` (`load_full_state(..., strict=True)`) save and reload
all trainable parameters identically.
"""
from types import MethodType
from time import perf_counter

import torch
from torch import nn
import torch.nn.functional as F

from .image_branch import FrequencyDetailEnhancer, ImageFeatureUpsampler, VisualAdapterSuite, VisualFeatureDenoiser
from .point_branch import BlindZonePropagator, ExactGeometryPropagation, PointVoxelRangeInteraction, SparseGeometryEnhancer
from .quality_missing import UPFuseDriftHead
from .extensions_b23_b25 import LongTailSmallObjectLoss, semantic_boundary
from .phase4_multimodal import METHODS as MULTIMODAL, install_multimodal, model_result
from .phase4_sampling import OCCLUSION, REJECTION, SEARCH, VIEWS, CorrespondenceAssignment
from .sampling import assign_sampled, point_validity
from .validity import VISUAL_ROUTE_METHODS, install_isolated_injection
from .image_branch import install_backbone_image_treatment

from .phase4_methods import (AUTONOMOUS_METHODS, BACKBONE_METHODS, BLOCKED_METHODS, HISTORY_METHODS, POINT_PROBE_METHODS, PTV3_CONFIG_METHODS,
                             REDESIGN_BLUR_METHODS, REDESIGN_POOL_METHODS, SMALL_UPSAMPLING_METHODS,
                             PROPAGATION_METHODS, SPCD_METHODS, UNIMODAL_METHODS, VISUAL_POOL_METHODS)


def record_recovery(encoder, maps, transform):
    audit = getattr(encoder, "lab_recovery_audit", None)
    if audit is None or torch.is_grad_enabled() or len(audit) >= 5:
        return transform()
    if maps.is_cuda:
        torch.cuda.synchronize(maps.device)
    started = perf_counter()
    output = transform()
    if maps.is_cuda:
        torch.cuda.synchronize(maps.device)
    audit.append({"input_hw": list(maps.shape[-2:]), "output_hw": list(output.shape[-2:]),
                  "recovery_ms": 1000 * (perf_counter() - started),
                  "process_peak_allocated_bytes": torch.cuda.max_memory_allocated(maps.device) if maps.is_cuda else None})
    return output


def _wrap_get_image_feat(image_module, transform_fn, scale=1):
    orig_get = image_module.get_image_feat

    def wrapped_get(encoder, data):
        maps, aux, patch = orig_get(encoder, data)
        # maps: (B, V, C, h, w)
        b, v, c, h, w = maps.shape
        if patch % scale:
            raise ValueError(f'Patch size {patch} is not divisible by scale {scale}')
        rgb = data["image"].flatten(0, 1) if "image" in data else None
        out = record_recovery(encoder, maps, lambda: transform_fn(maps.flatten(0, 1), rgb))
        out = out.reshape(b, v, c, h * scale, w * scale)
        new_patch = patch // scale
        return out, aux, new_patch

    image_module.get_image_feat = wrapped_get


def audit_original_visual_grid(encoder, extract):
    """Record the untreated grid using the same shape fields as the recovery arms."""
    encoder.lab_recovery_audit = []

    def original(encoder, data):
        maps, auxiliary, patch = extract(encoder, data)
        if not torch.is_grad_enabled() and len(encoder.lab_recovery_audit) < 5:
            hw = list(maps.shape[-2:])
            encoder.lab_recovery_audit.append({"input_hw": hw, "output_hw": hw, "recovery_ms": 0.,
                                               "process_peak_allocated_bytes": torch.cuda.max_memory_allocated(maps.device)
                                               if maps.is_cuda else None})
        return maps, auxiliary, patch

    return original


def install_phase4_treatment(model, image_module, method, protocol, policy, resources=None, reloading=False,
                             teacher_training=False):
    """Attach Phase 4 module(s) onto real DITR `model` and hook `image_module` / `model.forward`."""
    if method in AUTONOMOUS_METHODS:
        from .autonomous import install_autonomous

        install_autonomous(model, image_module, method, resources or {}, reloading=reloading,
                           generator=policy.generator)
        return policy
    if method in REDESIGN_BLUR_METHODS:
        from .redesign import install_blur_consistency

        install_blur_consistency(model, image_module, method, policy.generator)
        return policy
    if method in SPCD_METHODS:
        from .subpatch import install_subpatch

        install_subpatch(model, image_module, method)
        return policy
    if method in (*VISUAL_POOL_METHODS, *REDESIGN_POOL_METHODS):
        return policy  # installed by the shared B25 validity adapter
    if method in UNIMODAL_METHODS:
        from .unimodal import install_unimodal

        install_unimodal(model, image_module, method, policy)
        return policy
    backbone = model.backbone
    img_c = backbone.img_enc.output_channels
    pt_c = model.seg_head.in_features
    num_classes = model.seg_head.out_features

    if method in SMALL_UPSAMPLING_METHODS:
        from .official_upsamplers import install_small_upsampling

        install_small_upsampling(model, image_module, method, resources or {}, reloading)
        return policy

    if method in POINT_PROBE_METHODS:
        from .point_foundation import install_point_probe

        install_point_probe(model, method, resources or {}, protocol["seed"])
        return policy

    if method in PROPAGATION_METHODS:
        from .propagation import install_decoder_propagation

        install_decoder_propagation(model, image_module, method)
        return policy

    if method in BACKBONE_METHODS:
        from .phase4_multimodal import install_backbone_comparison
        install_backbone_comparison(model, image_module, method, resources or {})
        return policy

    if method in {"b5_dinov2_matched_size", "b5_dinov3_vitl16"} or method in PTV3_CONFIG_METHODS:
        return policy
    if method in {"b1_input_518", "b2_multilayer", "b2_spectral_qkv",
                  "b4_backbone_lora", "b4_full_finetune", "b4_backbone_adapter"}:
        install_backbone_image_treatment(model, image_module, method)
        return policy

    if method == "b1_bilinear":
        image_module.assign_image_feat = lambda data, maps, patch, missing=None: assign_sampled(
            data, maps, patch, missing, mode="bilinear")
        return policy
    if method == "b1_grid_2x_linear":
        backbone.img_enc.lab_recovery_audit = []
        _wrap_get_image_feat(image_module, lambda m, _rgb: F.interpolate(
            m, scale_factor=2, mode="bilinear", align_corners=False), scale=2)
        return policy
    if method == "b1_anchorup_l14_official":
        from .anchorup import anchorup_grid, load_anchorup
        from .training_models import frozen_train

        upsampler = load_anchorup(resources or {}, initialize=not reloading)
        upsampler.train = MethodType(frozen_train, upsampler)
        model.add_module("lab_phase4", upsampler)
        backbone.img_enc.lab_recovery_audit = []
        _wrap_get_image_feat(image_module, lambda maps, rgb: anchorup_grid(upsampler, maps, rgb), scale=2)
        return policy
    if method == "b1_diveup_l14_official":
        from .official_upsamplers import diveup_grid, load_diveup

        upsampler = load_diveup(resources or {}, initialize=not reloading)
        model.add_module("lab_phase4", upsampler)
        _wrap_get_image_feat(image_module, lambda maps, rgb: diveup_grid(upsampler, maps, rgb), scale=2)
        return policy
    if method == "b1_anyup_official":
        from .image_branch import load_anyup, official_anyup_grid
        from .training_models import frozen_train

        upsampler = load_anyup(resources or {}, initialize=not reloading)
        upsampler.train = MethodType(frozen_train, upsampler)
        model.add_module("lab_phase4", upsampler)
        _wrap_get_image_feat(image_module, lambda m, rgb: official_anyup_grid(upsampler, m, rgb), scale=2)
        return policy
    if method in {"b1_local_hires_control", "b1_local_hires_dino"}:
        from .image_branch import local_hires_tokens

        original = image_module.get_image_feat
        image_module.get_image_feat = lambda encoder, data: local_hires_tokens(
            encoder, original, data, refine=method == "b1_local_hires_dino")
        return policy

    # --- B1: Image Feature Upsampling (scale=2 for real 6-cam memory safety) ---
    b1_map = {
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
    if method == "b2_position_field":
        from .image_branch import PositionalArtifactField

        field = PositionalArtifactField(img_c)
        model.add_module("lab_phase4", field)
        original_extract, original_forward = image_module.get_image_feat, model.forward

        def extract(encoder, data):
            raw, aux, patch = original_extract(encoder, data)
            corrected = field(raw)
            if model.training:
                axis = int(torch.randint(2, (), generator=policy.generator)) - 2
                if raw.shape[axis] < 2:
                    raise ValueError("Position-field training requires at least two tokens on the translation axis")
                shifted = torch.roll(data["image"], shifts=patch, dims=axis)
                with torch.no_grad():
                    target, _ = encoder(shifted.flatten(0, 1))
                positive = field(target.reshape_as(raw))
                width = raw.shape[axis] - 1
                left = corrected.narrow(axis, 0, width).float()
                right = positive.narrow(axis, 1, width).float()
                data["lab_position_consistency"] = (F.smooth_l1_loss(left, right)
                                                    + .01 * field.estimate(*raw.shape[-2:]).square().mean())
            return corrected, aux, patch

        def forward(self, data):
            current = dict(data)
            result = original_forward(current)
            if self.training and "loss" in result:
                result["loss"] = result["loss"] + .1 * current["lab_position_consistency"]
            return result

        image_module.get_image_feat = extract
        model.forward = MethodType(forward, model)
        return policy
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
    if method in {"b3_freqfusion_pair_control", "b3_official_freqfusion", "b3_freqfusion_projection_guard"}:
        from .image_branch import PyramidalImageFusion, depth_boundary_gate, load_freqfusion

        layers = (None, False) if method == "b3_freqfusion_pair_control" else load_freqfusion(resources or {})
        mod = PyramidalImageFusion(img_c, *layers)
        model.add_module("lab_phase4", mod)
        backbone.img_enc.lab_recovery_audit = []
        if method == "b3_freqfusion_projection_guard":
            original = image_module.get_image_feat

            def guarded_extract(encoder, data):
                maps, aux, patch = original(encoder, data)
                if patch % 2:
                    raise ValueError("FreqFusion projection guard needs a divisible 2× patch grid")
                def restore():
                    gate = depth_boundary_gate(data, maps, patch, scale=2, suppress=True)
                    return mod(maps.flatten(0, 1), data["image"].flatten(0, 1), gate)

                restored = record_recovery(encoder, maps, restore)
                return restored.reshape(*maps.shape[:3], *restored.shape[-2:]), aux, patch // 2

            image_module.get_image_feat = guarded_extract
        else:
            _wrap_get_image_feat(image_module, mod, scale=2)
        return policy
    if method in {"b3_uniform_detail", "b3_geometry_depth_detail"}:
        from .image_branch import depth_boundary_gate

        original = image_module.get_image_feat
        mod = FrequencyDetailEnhancer(img_c, mode="quality_gated_ahpf")
        model.add_module("lab_phase4", mod)

        def extract(encoder, data):
            maps, aux, patch = original(encoder, data)
            weight = depth_boundary_gate(data, maps, patch) if method == "b3_geometry_depth_detail" else 1.
            output = mod(maps.flatten(0, 1), weight).reshape_as(maps)
            return output, aux, patch

        image_module.get_image_feat = extract
        return policy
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
    if method == "b4_official_rein":
        from .image_branch import install_official_rein

        install_official_rein(model, resources or {})
        return policy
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

    if method in BLOCKED_METHODS:
        raise ValueError(f"{method}: {BLOCKED_METHODS[method]}")
    if method in MULTIMODAL:
        install_multimodal(model, image_module, method, policy, teacher_training=teacher_training)
        return policy

    if method in {"b9_encoder_residual", "b9_decoder_residual_matched"}:
        from .phase4_multimodal import install_position_matched_fusion

        install_position_matched_fusion(model, image_module, encoder=method == "b9_encoder_residual")
        return policy

    if method.startswith(("b9_only_dec", "b9_drop_dec")):
        from .diagnostics_suite import install_stagewise_injection
        stage = int(method[-1])
        stages = [(index == stage) == method.startswith("b9_only_") for index in range(4)]
        install_stagewise_injection(model, image_module, stages)
        return policy

    if method in HISTORY_METHODS:
        mod = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, pt_c))
        nn.init.zeros_(mod[-1].weight)
        nn.init.zeros_(mod[-1].bias)
        model.add_module("lab_phase4", mod)

        def fuse_history(_, inputs, point):
            history = point["lab_history"]
            weight = history[:, :1]
            if method == "b21_pair_lidar_decay":
                weight = weight * (-history[:, 1:2]).exp()
            if method == "b22_pair_static_gate":
                # Geometric consistency proxy. It requires no current GT.
                weight = weight * (-history[:, 1:2]).exp() * (history[:, 2:3] < .30)
            point.feat = point.feat + (weight * mod(history[:, 1:].float())).to(point.feat.dtype)
            return point

        backbone.dec.register_forward_hook(fuse_history)
        return policy

    if method in SEARCH.keys() | OCCLUSION.keys() | REJECTION | VIEWS | {"b13_unchecked"}:
        assignment = CorrespondenceAssignment(method, img_c, point_inputs=4, classes=num_classes)
        model.add_module("lab_phase4", assignment)
        image_module.assign_image_feat = assignment
        if method in OCCLUSION.keys() | REJECTION | VIEWS | {"b13_unchecked"}:
            install_isolated_injection(model, image_module)
        if method in REJECTION:
            def forward(self, data):
                point = self.backbone(data)
                extra = point.get("lab_candidate_loss") if self.training else None
                return model_result(self, self.seg_head(point.feat), data, extra)
            model.forward = MethodType(forward, model)
        return policy

    if method in {"b25_missing_token", "b25_seq_ib", *VISUAL_ROUTE_METHODS}:
        original = image_module.assign_image_feat

        def assign(data, maps, patch, missing=None):
            data["lab_image_valid"] = point_validity(data, maps, patch).any(1)
            return original(data, maps, patch, missing)

        image_module.assign_image_feat = assign
        treatment = {"b25_missing_token": "missing_token", "b25_seq_ib": "point_gate"}.get(method, method)
        install_isolated_injection(model, image_module, treatment=treatment)
        return policy

    if method in {"b6_ssm_memoryless", "b6_ssm_morton", "b6_ssm_hilbert"}:
        from .serialized_ssm import install_serialized_ssm

        install_serialized_ssm(model, image_module, method)
        return policy

    if method.startswith(("b6_", "b7_")):
        is_geometry = method.startswith("b7_")
        is_ring = method in {"b7_frnet_1x3_ring", "b7_point_voxel_range"}
        if method == "b7_point_voxel_range":
            mod = PointVoxelRangeInteraction(pt_c)
        elif is_geometry:
            mode = {"b7_local_geom": "local_geom_stats", "b7_frnet_1x3_ring": "frnet_1x3_ring",
                    "b7_normals_curvature": "normals_curvature", "b7_fourier_xyz": "fourier_xyz"}[method]
            mod = SparseGeometryEnhancer(pt_c, mode=mode)
        elif method == "b6_multiscale_knn":
            mod = ExactGeometryPropagation(pt_c, scales=(4, 16))
        else:
            mode = {"b6_knn_prop": "local_knn_prop", "b6_geom_prop": "geom_consistent_prop",
                    "b6_exact_knn": "exact_knn_prop",
                    "b6_lact_fast_weight": "lact_fast_weight"}[method]
            mod = BlindZonePropagator(pt_c, mode=mode, hidden=32)
        model.add_module("lab_phase4", mod)
        original = image_module.assign_image_feat

        def assign(data, maps, patch, missing=None):
            data["lab_image_valid"] = point_validity(data, maps, patch).any(1)
            return original(data, maps, patch, missing)

        def modify(self_mod, inp, out):
            offsets = out.get("unmix3d_offset", out.offset).tolist()
            values = []
            start = 0
            for end in offsets:
                if end > start:
                    features, coord = out.feat[start:end], out.coord[start:end]
                    if is_ring:
                        output = mod(features, coord, out["lab_ring"][start:end], out["lab_scan_index"][start:end])
                    elif is_geometry:
                        output = mod(features, coord)
                    else:
                        output = mod(features, coord, out["lab_image_valid"][start:end])
                    values.append(output)
                start = end
            out.feat = torch.cat(values) if values else out.feat
            return out

        image_module.assign_image_feat = assign
        backbone.dec.register_forward_hook(modify)
        return policy

    if method.startswith("b24_"):
        mode = {"b24_focal": "focal", "b24_small_boost": "small_object_boost",
                "b24_ce_only": "ce", "b24_class_reweighted": "class_reweighted",
                "b24_boundary_ce": "boundary_weighted", "b24_hard_ce": "hard_ce",
                "b24_within_class_uniform": "within_class_uniform", "b24_within_class_hard": "within_class_hard"}[method]
        mod = LongTailSmallObjectLoss(mode=mode)
        model.add_module("lab_phase4", mod)

        def forward(self, data):
            logits = self.seg_head(self.backbone(data).feat)
            if not self.training or "segment" not in data:
                return model_result(self, logits, data)
            boundary = semantic_boundary(data) if mode == "boundary_weighted" else None
            loss = mod(logits, data["segment"], boundary)
            if mode == "ce":
                return {"seg_logits": logits, "loss": loss}
            return model_result(self, logits, data, .5 * loss)

        model.forward = MethodType(forward, model)
        return policy

    raise ValueError(f"Unhandled Phase 4 method: {method}")
