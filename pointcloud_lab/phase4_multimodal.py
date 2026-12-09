"""Fused, image and LiDAR predictions using the pinned DITR point path."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .fusion_correspondence import MSCRSynergyLoss, PathConsistencyLoss
from .phase4_methods import LIDAR_DISTILL_METHODS, LSS_METHODS, PAST_IMAGE_METHODS, PURE_DETAIL_METHODS, SLOT_METHODS
from .proposal_model import point_only_unpool
from .quality_missing import (
    DynamicEvidentialFusion, SimMLMMoFeLoss, TrueBidirectionalInteraction, UnsharedMissingDecoder, UPFuseDriftHead,
    dirichlet_uncertainty,
)
from .sampling import point_validity
from .training_models import frozen_train, run_point_backbone
from .validity import install_isolated_injection

PATH = {"b9_path_consistency", "b9_lidar_only", "b9_fresh_lidar", *LIDAR_DISTILL_METHODS, *PURE_DETAIL_METHODS}
SYNERGY = {"b10_mscr_synergy", "b16_projected_grad"}
FACTORIZED = {"b10_shared_private", "b10_factorized_control"}
SAM_PAIR = {"b16_sam_joint", "b16_msam"}
PARETO_PAIR = {"b16_mm_joint", "b16_mmpareto"} | SAM_PAIR
DIRICHLET_ABLATIONS = {"b15_aleatoric_discount", "b15_epistemic_discount"}
POINT_QUALITY = {"b15_intensity_control", "b15_point_quality"}
EVIDENCE = {"b15_static_evidential", "b15_static_evidential_dark", "b15_dynamic_evidential", "b15_complement"} | DIRICHLET_ABLATIONS | POINT_QUALITY
BIDIRECTIONAL = {"b17_oneway_matched", "b17_bidirectional", "b17_conflict_suppress",
                 "b17_conflict_reject", "b17_conflict_reconstruct"}
EMA_TEACHERS = {"b19_ema_slkd", "b19_selective_ema_slkd"}
TEACHERS = EMA_TEACHERS | {"b19_fixed_slkd"}
INDEPENDENT_DECODERS = TEACHERS | {"b19_unshared_slkd", "b19_unshared", "b19_feature_kd",
                                   "b19_gap_align", "b19_progressive_independent"}
LOCAL_MISSING = {"b18_local_projected_mask", "b18_local_rgb_occlusion", "b18_local_rgb_stripes"}
MISSING = {"b18_isolated_control", "b18_switch_dropout", "b18_mofe", "b18_metabev_mofe",
           "b18_paired_ce", "b18_switch_paired_ce",
           "b19_shared_head_slkd", "het_b19_shared_decoder"} | PAST_IMAGE_METHODS | INDEPENDENT_DECODERS | LOCAL_MISSING
DARKENED = {"b15_upfuse_drift", "b15_dynamic_evidential", "b15_static_evidential_dark", "b15_corrupt_control"}
METHODS = PATH | SYNERGY | FACTORIZED | PARETO_PAIR | EVIDENCE | BIDIRECTIONAL | MISSING | DARKENED


def model_result(model, logits, data, extra_loss=None):
    output = {"seg_logits": logits}
    if "segment" in data:
        targets = data["segment"].reshape(-1)
        loss = model.criteria(logits, targets) if (targets >= 0).any() else logits.float().sum() * 0
        output["loss"] = loss if extra_loss is None else loss + extra_loss
    return output


def masked_ce(logits, targets, mask):
    valid = mask & (targets >= 0)
    return (F.cross_entropy(logits[valid].float(), targets[valid])
            if valid.any() else logits.float().sum() * 0)


def preserve_rng(tensor):
    devices = [tensor.device.index] if tensor.is_cuda else []
    return torch.random.fork_rng(devices=devices)


@contextmanager
def point_only_context(route):
    token = route.set(False)
    try:
        yield
    finally:
        route.reset(token)


def paired_decode(backbone, api, data, maps, patch):
    inputs = dict(data)
    inputs["image_feat"] = api.assign_image_feat(inputs, maps, patch, backbone.missing_feature_embedding)
    return run_point_backbone(backbone, api.Point, inputs)


def partial_camera_data(data, generator, *, switched, available_views):
    offsets = data.get("unmix3d_offset", data["offset"]).long()
    lengths = offsets.diff(prepend=offsets.new_zeros(1))
    shape = (len(offsets), available_views)
    if data["image_mask"].shape[1] != available_views:
        raise ValueError("Available camera count differs from point-mask columns")
    # With one source view, its only strict subset is empty.
    if available_views < 2:
        keep = torch.zeros(shape, dtype=torch.bool)
    else:
        keep_count = torch.randint(1, available_views, (len(offsets), 1), generator=generator)
        order = torch.rand(shape, generator=generator).argsort(dim=1).argsort(dim=1)
        keep = order < keep_count
    if switched:
        draw = torch.rand((len(offsets), 1), generator=generator)
        keep = (keep & (draw >= 1 / 3)) | (draw >= 2 / 3)
    keep = keep.to(offsets.device).repeat_interleave(lengths, 0, output_size=len(data["coord"]))
    return dict(data, image_mask=data["image_mask"] & keep, lab_camera_keep=keep)


def local_image_condition(data, generator, pattern, fraction=None, *, remove_rgb=True):
    image = data["image"]
    frames, cameras, _, height, width = image.shape
    offsets = data.get("unmix3d_offset", data["offset"]).long()
    if len(offsets) != frames or pattern not in {"box", "stripe"}:
        raise ValueError("Expected aligned local image occlusion geometry")
    samples = torch.rand(frames, cameras, 3, generator=generator)
    area = torch.full_like(samples[..., 0], fraction) if fraction is not None else .15 + .35 * samples[..., 0]
    dx = area.sqrt() if pattern == "box" else area
    dy = area.sqrt() if pattern == "box" else torch.ones_like(area)
    size_x, size_y = (dx * width).round().clamp_min(1), (dy * height).round().clamp_min(1)
    x, y = (samples[..., 1] * (width - size_x)).floor(), (samples[..., 2] * (height - size_y)).floor()
    edges = torch.stack((x, y, x + size_x, y + size_y), -1).to(image.device)
    frame_ends = offsets.diff(prepend=offsets.new_zeros(1))
    x0, y0, x1, y1 = edges.repeat_interleave(frame_ends, 0, output_size=len(data["coord"])).unbind(-1)
    u, v = data["image_coord"].unbind(-1)
    covered = (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    if remove_rgb:
        ix, iy = torch.arange(width, device=image.device), torch.arange(height, device=image.device)
        left, top, right, bottom = edges.unbind(-1)
        mask_x = (ix >= left[..., None]) & (ix < right[..., None])
        mask_y = (iy >= top[..., None]) & (iy < bottom[..., None])
        image = image.masked_fill((mask_y[..., :, None] & mask_x[..., None, :])[:, :, None], 0)
    return dict(data, image=image, image_mask=data["image_mask"] & ~covered)


def point_quality_features(data):
    xyz, strength = data["coord"].float(), data["feat"][:, -1].float()
    offsets = data.get("unmix3d_offset", data["offset"]).long()
    frames = torch.arange(len(offsets), device=xyz.device).repeat_interleave(
        offsets.diff(prepend=offsets.new_zeros(1)), output_size=len(xyz))
    cells = torch.cat((frames[:, None], xyz.floor().long()), 1)
    _, index, counts = torch.unique(cells, dim=0, return_inverse=True, return_counts=True)
    return torch.stack((xyz.norm(dim=-1) / 50, strength, counts[index].float().log1p()), -1)


def feature_gap_loss(student, teacher, labels):
    losses = []
    for label in labels.unique():
        chosen = labels == label
        x = F.normalize(student[chosen].float(), dim=-1)
        y = F.normalize(teacher[chosen].detach().float(), dim=-1)
        spread_x, spread_y = [(values.var(0, unbiased=False) + 1e-6).sqrt() for values in (x, y)]
        losses.append((x.mean(0) - y.mean(0)).square().sum() + (spread_x - spread_y).abs().mean())
    return torch.stack(losses).mean()


def validate_fusion_layers(backbone, api):
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"Expected four DITR decoder injection stages, found {len(stages)}")
    return stages


def install_position_matched_fusion(model, api, *, encoder):
    """Add the same visible-point visual residual before the encoder or after the decoder."""
    backbone = model.backbone
    width = min(16, model.seg_head.in_features)
    projection = nn.Sequential(nn.LayerNorm(backbone.img_enc.output_channels),
                               nn.Linear(backbone.img_enc.output_channels, width, bias=False))
    nn.init.normal_(projection[1].weight, std=.001)
    model.add_module("lab_phase4", projection)
    original_assign = api.assign_image_feat

    def assign(data, maps, patch, missing=None):
        data["lab_position_support"] = point_validity(data, maps, patch).any(1)
        return original_assign(data, maps, patch, missing)

    def inject(point):
        values, features = point.image_feat, point.feat
        residual = projection(values).masked_fill(~point["lab_position_support"][:, None], 0)
        point.feat = features + F.pad(residual.to(features.dtype), (0, features.shape[-1] - width))
        if "sparse_conv_feat" in point:
            point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point

    api.assign_image_feat = assign
    if encoder:
        backbone.enc.register_forward_pre_hook(lambda _, inputs: (inject(inputs[0]),))
    else:
        backbone.dec.register_forward_hook(lambda _, _inputs, point: inject(point))


@torch.no_grad()
def update_teacher(teacher, student, rate):
    parameters = dict(student.named_parameters())
    buffers = dict(student.named_buffers())
    for name, target in teacher.named_parameters():
        target.lerp_(parameters[name].detach(), rate)
    for name, target in teacher.named_buffers():
        target.copy_(buffers[name])


def install_multimodal(model, api, method, policy, *, teacher_training=False):
    backbone = model.backbone
    pt_c, classes = model.seg_head.in_features, model.seg_head.out_features
    img_c = backbone.img_enc.output_channels
    modules = nn.ModuleDict()
    model.add_module("lab_phase4", modules)
    stages = validate_fusion_layers(backbone, api)
    route = ContextVar("enable_visual_injection", default=True)
    if method in TEACHERS:
        # The frozen visual encoder is shared. The point teacher retains its
        # own weights and buffers from the complete-modality initial model.
        teacher = deepcopy(backbone, {id(backbone.img_enc): nn.Identity()})
        teacher_head = deepcopy(model.seg_head)
        for module in (teacher, teacher_head):
            module.requires_grad_(False).eval()
            module.train = MethodType(frozen_train, module)
        modules["teacher"] = teacher
        modules["teacher_head"] = teacher_head
        if method in EMA_TEACHERS:
            def after_update():
                update_teacher(teacher, backbone, .01)
                update_teacher(teacher_head, model.seg_head, .01)
            model.lab_after_update = after_update
    if method in PATH - {"b9_path_consistency"}:
        from .training_models import freeze_dino

        teacher, teacher_head, teacher_encoder = None, None, None
        if method in {"ptv3_b33_absolute", "ptv3_b33_relative"}:
            from .unimodal import ContinuousDetail

            modules["point_detail"] = ContinuousDetail(pt_c, relative=method == "ptv3_b33_relative")
        if method in LSS_METHODS:
            from .redesign import LocalStructureResidual

            modules["local_structure"] = LocalStructureResidual(pt_c, centered=method == "ptv3_redesign_lss")
        if method in SLOT_METHODS:
            from .local_slots import LocalSlotHead

            modules["semantic_slots"] = LocalSlotHead(pt_c, classes, method.removeprefix("ptv3_slots_"))
            nn.init.zeros_(model.seg_head.weight)
            nn.init.zeros_(model.seg_head.bias)
        if method in LIDAR_DISTILL_METHODS and teacher_training:
            teacher_encoder = backbone.img_enc
            if method == "het_lidar_distill":
                teacher = deepcopy(backbone, {id(teacher_encoder): teacher_encoder}).requires_grad_(False).eval()
                teacher_head = deepcopy(model.seg_head).requires_grad_(False).eval()
        if method == "b19_lidar_linear":
            modules["feature_target"] = nn.Linear(pt_c, img_c)
        elif method == "b19_lidar_mlp":
            modules["feature_target"] = nn.Sequential(nn.Linear(pt_c, pt_c), nn.GELU(), nn.Linear(pt_c, img_c))
        backbone.img_enc = nn.Identity()
        freeze_dino(backbone)
        for layer in stages:
            layer.proj_image_feat = nn.Identity()
            layer.forward = MethodType(point_only_unpool, layer)
        def lidar_only(self, data):
            payload = {key: data[key] for key in ("coord", "grid_coord", "feat", "offset")}
            point = run_point_backbone(backbone, api.Point, payload)
            point_features = point.feat
            offsets = data.get("unmix3d_offset", data["offset"])
            if "point_detail" in modules:
                detail = modules["point_detail"](data["coord"], data["feat"], offsets)
                point_features = point_features + detail.to(point_features.dtype)
            if "local_structure" in modules:
                detail = modules["local_structure"](point_features, data["coord"], offsets)
                point_features = point_features + detail.to(point_features.dtype)
            logits = self.seg_head(point_features)
            if "semantic_slots" in modules:
                slot_logits, penalty = modules["semantic_slots"](point, offsets)
                return model_result(self, logits.float() + slot_logits, data, penalty if self.training else None)
            if method == "ptv3_b34_boundary" and self.training and "segment" in data:
                from time import perf_counter
                from .unimodal import boundary_contrast

                stats = {} if data.get("lab_mechanism_stats") else None
                if stats is not None and point_features.is_cuda:
                    torch.cuda.synchronize(point_features.device)
                started = perf_counter() if stats is not None else None
                extra = .1 * boundary_contrast(point_features, data["coord"], data["segment"].reshape(-1), offsets,
                                              research=True, statistics=stats)
                result = model_result(self, logits, data, extra)
                result["lab_boundary_loss"] = extra.detach()
                if stats is not None:
                    if point_features.is_cuda:
                        torch.cuda.synchronize(point_features.device)
                    stats["boundary_forward_ms"] = 1000 * (perf_counter() - started)
                    result["lab_mechanism_stats"] = stats
                if data.get("lab_boundary_gradient_probe"):
                    result["lab_boundary_graph"] = (extra, point_features)
                return result
            if method not in LIDAR_DISTILL_METHODS:
                return model_result(self, logits, data)
            extra = None
            if self.training and "segment" in data:
                if teacher_encoder is None:
                    raise RuntimeError("The training entry must initialize the fixed teacher")
                eligible = (data["segment"].reshape(-1) >= 0) & data["image_mask"].any(1)
                if eligible.any():
                    with torch.no_grad(), preserve_rng(data["coord"]):
                        if next(teacher_encoder.parameters()).device != logits.device:
                            teacher_encoder.to(logits.device)
                        if teacher is not None and next(teacher_head.parameters()).device != logits.device:
                            teacher.to(logits.device)
                            teacher_head.to(logits.device)
                        maps, _, patch = api.get_image_feat(teacher_encoder, data)
                        eligible = eligible & point_validity(data, maps, patch).any(1)
                        reference = None
                        if eligible.any():
                            if method == "het_lidar_distill":
                                reference = teacher_head(paired_decode(teacher, api, data, maps, patch).feat)
                            else:
                                valid = point_validity(data, maps, patch)
                                reference = api.assign_image_feat(dict(data, image_mask=valid), maps, patch, None)
                    if reference is not None:
                        if method == "het_lidar_distill":
                            extra = .3 * UnsharedMissingDecoder.slkd_loss(logits[eligible], reference[eligible])
                        else:
                            predicted = modules["feature_target"](point_features[eligible])
                            extra = .3 * (1 - F.cosine_similarity(predicted.float(), reference[eligible].float())).mean()
            result = model_result(self, logits, data, extra)
            if extra is not None:
                result["lab_distillation_loss"] = extra.detach()
                result["lab_distillation_points"] = eligible.sum()
            return result
        model.forward = MethodType(lidar_only, model)
        return

    if method in MISSING:
        install_isolated_injection(model, api)
        original_assign = api.assign_image_feat

        def assign(data, maps, patch, missing=None):
            data["lab_image_valid"] = point_validity(data, maps, patch).any(1)
            return original_assign(data, maps, patch, missing)

        api.assign_image_feat = assign

    for layer in stages:
        original = layer.forward
        def unpool(self, point, original=original):
            return original(point) if route.get() else point_only_unpool(self, point)
        layer.forward = MethodType(unpool, layer)

    if method == "b9_path_consistency":
        modules["aux_head"] = deepcopy(model.seg_head)
        modules["path"] = PathConsistencyLoss()
    if method in SYNERGY | EVIDENCE:
        modules["image_head"] = nn.Sequential(nn.LayerNorm(img_c), nn.Linear(img_c, classes))
    if method in SYNERGY:
        modules["synergy"] = MSCRSynergyLoss()
    if method in FACTORIZED:
        factor_channels = 32
        modules["point_factor"] = nn.Linear(pt_c, 2 * factor_channels)
        modules["image_factor"] = nn.Linear(img_c, 2 * factor_channels)
        modules["factor_fusion"] = nn.Linear(3 * factor_channels, classes)
        modules["factor_point_head"] = nn.Linear(2 * factor_channels, classes)
        modules["factor_image_head"] = nn.Linear(2 * factor_channels, classes)
        nn.init.zeros_(modules["factor_fusion"].weight)
        nn.init.zeros_(modules["factor_fusion"].bias)
    if method in PARETO_PAIR:
        from .image_branch import VisualAdapterSuite

        modules["modality_image_encoder"] = VisualAdapterSuite(img_c, img_c, mode="adapter", rank=16)
        modules["modality_point_head"] = deepcopy(model.seg_head)
        modules["modality_image_head"] = nn.Linear(img_c, classes)
    if method in EVIDENCE:
        modules["evidence"] = DynamicEvidentialFusion(classes, dynamic=method == "b15_dynamic_evidential")
    if method in POINT_QUALITY:
        modules["point_quality"] = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
    if method in {"b15_upfuse_drift", "b15_dynamic_evidential"}:
        modules["drift"] = UPFuseDriftHead(img_c)
    if method == "b15_complement":
        modules["value"] = nn.Sequential(nn.Linear(2 * classes, 32), nn.GELU(), nn.Linear(32, 1))
    if method in BIDIRECTIONAL:
        modules["interaction"] = TrueBidirectionalInteraction(pt_c, 32)
        modules["reduce"] = nn.Conv2d(img_c, 32, 1)
        modules["image_head"] = nn.Linear(32, classes)
        if method == "b17_conflict_reconstruct":
            modules["reconstruct"] = nn.Linear(pt_c, 32)
    if method in {"b18_mofe", "b18_metabev_mofe"}:
        modules["mofe"] = SimMLMMoFeLoss(weight=.5)
    if method in PAST_IMAGE_METHODS:
        modules["history"] = nn.Sequential(nn.LayerNorm(img_c), nn.Linear(img_c, pt_c))
        nn.init.zeros_(modules["history"][-1].weight)
        nn.init.zeros_(modules["history"][-1].bias)
    if method in INDEPENDENT_DECODERS:
        missing_dec = deepcopy(backbone.dec)
        install_isolated_injection(model, api, decoder=missing_dec)
        modules["missing_decoder"] = missing_dec
        modules["missing_head"] = deepcopy(model.seg_head)
    elif method in {"b19_shared_head_slkd", "het_b19_shared_decoder"}:
        modules["missing_head"] = deepcopy(model.seg_head)

    def lidar(data):
        with point_only_context(route):
            point = run_point_backbone(backbone, api.Point, data)
        return point.feat

    def routed_missing(data, maps, patch):
        keep = data.get("lab_camera_keep")
        if keep is None or keep.all():
            return paired_decode(backbone, api, data, maps, patch).feat, None
        missing = ~keep.all(1)
        if "missing_decoder" not in modules:
            features = lidar(data) if not keep.any() else paired_decode(backbone, api, data, maps, patch).feat
            return features, missing
        point_data = dict(data)
        point_data["image_feat"] = api.assign_image_feat(
            point_data, maps, patch, backbone.missing_feature_embedding)
        point = api.Point(point_data)
        point.serialization(order=backbone.order, shuffle_orders=backbone.shuffle_orders)
        point.sparsify()
        point = backbone.enc(backbone.embedding(point))
        features = modules["missing_decoder"](point).feat
        if not missing.all():
            full = paired_decode(backbone, api, data, maps, patch).feat
            features = torch.where(missing[:, None], features, full)
        return features, missing

    def fuse_past_image(data, current_maps, current_patch, features):
        available = ~point_validity(data, current_maps, current_patch).any(1)
        past_mask = data["lab_past_mask"] & available[:, None]
        keep = data.get("lab_camera_keep")
        if keep is not None and method != "b21_previous_image_transient":
            past_mask = past_mask & keep
        if method == "b22_previous_image_static_gate":
            history = data["lab_history"]
            past_mask = past_mask & ((history[:, :1] > 0) & (history[:, 2:3] < .30))
        if not past_mask.any():
            return features
        past = dict(data, image=data["lab_past_image"], image_coord=data["lab_past_coord"],
                    image_mask=past_mask, lab_extract_history=True)
        maps, _, patch = api.get_image_feat(backbone.img_enc, past)
        age_weight = (-data["lab_past_age"].float()).exp().to(maps.dtype)
        visual = api.assign_image_feat(past, maps, patch)
        age_map = age_weight[..., None, None, None].expand(*maps.shape[:2], 1, *maps.shape[-2:])
        point_weight = api.assign_image_feat(past, age_map, patch)
        valid = past["lab_image_valid"]
        residual = (modules["history"](visual) * point_weight).masked_fill(~valid[:, None], 0)
        return features + residual.to(features.dtype)

    def forward(self, data):
        targets = data.get("segment")
        replay = None
        if self.training and targets is not None and method in SAM_PAIR:
            from .modality_sam import loss_replay

            replay = loss_replay(self, data)
        intensity = None
        if self.training and method in POINT_QUALITY:
            offsets = data.get("unmix3d_offset", data["offset"]).long()
            lengths = offsets.diff(prepend=offsets.new_zeros(1))
            frame_strength = torch.randint(0, 4, (len(offsets),), generator=policy.generator).float() * .25 + .25
            intensity = frame_strength.to(offsets.device).repeat_interleave(lengths, output_size=len(data["coord"]))
            points = data["feat"].clone()
            points[:, -1] = points[:, -1] * intensity.to(points.dtype)
            data = dict(data, feat=points)
        used_images = data
        if self.training and method in LOCAL_MISSING:
            used_images = local_image_condition(data, policy.generator,
                                                "stripe" if method == "b18_local_rgb_stripes" else "box",
                                                remove_rgb=method != "b18_local_projected_mask")
        if self.training and method in DARKENED:
            from .visual_restoration import darken_center

            used_images = dict(data, image=darken_center(data["image"]))
        maps, _, patch = api.get_image_feat(backbone.img_enc, used_images)
        if method in PARETO_PAIR:
            maps = modules["modality_image_encoder"](maps.flatten(0, 1)).reshape_as(maps)
        drift_loss = None
        if "drift" in modules:
            drift = modules["drift"](maps.flatten(0, 1)).reshape(*maps.shape[:2], 1, *maps.shape[-2:])
            if self.training:
                with torch.no_grad():
                    clean, _, _ = api.get_image_feat(backbone.img_enc, data)
                drift_loss = modules["drift"].drift_loss(
                    drift.flatten(0, 1), clean.flatten(0, 1), maps.flatten(0, 1))
        if method in {"b15_upfuse_drift", "b15_corrupt_control"}:
            effective = maps * (1 - .5 * drift) if method == "b15_upfuse_drift" else maps
            logits = self.seg_head(paired_decode(backbone, api, data, effective, patch).feat)
            return model_result(self, logits, data, None if drift_loss is None else .2 * drift_loss)
        if method in MISSING:
            used = used_images if method in LOCAL_MISSING else data
            if self.training and "lab_camera_keep" not in data and method not in LOCAL_MISSING | {"b18_isolated_control"}:
                used = partial_camera_data(data, policy.generator, switched=method in {
                    "b18_switch_dropout", "b18_switch_paired_ce", "b18_metabev_mofe"} | PAST_IMAGE_METHODS,
                    available_views=maps.shape[1])
            features, missing = routed_missing(used, maps, patch)
            if method in PAST_IMAGE_METHODS:
                features = fuse_past_image(used, maps, patch, features)
                return model_result(self, self.seg_head(features), data)
            logits = self.seg_head(features)
            if missing is not None and "missing_head" in modules:
                logits = torch.where(missing[:, None], modules["missing_head"](features), logits)
            extra = None
            if self.training and targets is not None and method not in {"b18_isolated_control", "b18_switch_dropout"}:
                clean_maps = maps
                if method in LOCAL_MISSING - {"b18_local_projected_mask"}:
                    clean_maps, _, _ = api.get_image_feat(backbone.img_enc, data)
                full_feature = paired_decode(backbone, api, data, clean_maps, patch).feat
                full = self.seg_head(full_feature)
                extra = .5 * masked_ce(full, targets, targets >= 0)
                if method.startswith("b18_"):
                    point_logits = self.seg_head(lidar(data))
                    extra = extra + .5 * masked_ce(point_logits, targets, targets >= 0)
                if "mofe" in modules:
                    extra = extra + modules["mofe"](logits, point_logits, targets)
                    extra = extra + modules["mofe"](full, logits, targets)
                elif (method.endswith("slkd") or
                      (method == "b19_progressive_independent" and getattr(self, "lab_training_fraction", .5) >= 1 / 3)):
                    eligible = (targets >= 0) & missing & point_validity(data, maps, patch).any(1)
                    teacher_logits = full
                    if method in TEACHERS and eligible.any():
                        with torch.no_grad():
                            teacher_points = paired_decode(modules["teacher"], api, data, maps, patch)
                            teacher_logits = modules["teacher_head"](teacher_points.feat)
                    if method == "b19_selective_ema_slkd":
                        confidence, predicted = teacher_logits.detach().float().softmax(-1).max(-1)
                        eligible = eligible & (predicted == targets) & (confidence >= .65)
                    if eligible.any():
                        extra = extra + .3 * UnsharedMissingDecoder.slkd_loss(
                            logits[eligible], teacher_logits[eligible])
                elif method in {"b19_feature_kd", "b19_gap_align"}:
                    eligible = (targets >= 0) & missing & point_validity(data, maps, patch).any(1)
                    if eligible.any():
                        if method == "b19_gap_align":
                            extra = extra + .3 * feature_gap_loss(features[eligible], full_feature[eligible], targets[eligible])
                        else:
                            student_feat = F.normalize(features[eligible].float(), dim=-1)
                            teacher_feat = F.normalize(full_feature[eligible].detach().float(), dim=-1)
                            extra = extra + .3 * (student_feat - teacher_feat).square().sum(-1).mean()
            return model_result(self, logits, data, extra)

        if method in EVIDENCE | BIDIRECTIONAL:
            point_feat = lidar(data)
            point_logits = self.seg_head(point_feat)
        if method in BIDIRECTIONAL:
            valid = point_validity(data, maps, patch)
            offsets = data.get("unmix3d_offset", data["offset"]).tolist()
            images = modules["reduce"](maps.flatten(0, 1)).reshape(*maps.shape[:2], 32, *maps.shape[-2:])
            values, image_scores = [], []
            start = 0
            for end, image in zip(offsets, images):
                p = point_feat[start:end]
                accum = torch.zeros_like(p)
                img_accum = point_logits.new_zeros((end - start, classes))
                for cam, grid in enumerate(image):
                    match = valid[start:end, cam]
                    xy = data["image_coord"][start:end, cam].float() / patch
                    xy = xy.masked_fill(~match[:, None], 0).floor()
                    updated, grid = modules["interaction"](p, grid, xy, match,
                                                           bidirectional=method != "b17_oneway_matched")
                    feature = grid[:, xy[:, 1].long(), xy[:, 0].long()].T
                    image_log = modules["image_head"](feature)
                    if "reconstruct" in modules:
                        score = F.cosine_similarity(image_log.float(), point_logits[start:end].float()).sigmoid()
                        replacement = modules["reconstruct"](p)
                        repaired = score[:, None] * feature + (1 - score[:, None]) * replacement
                        updated = p + self.lab_phase4["interaction"].i2p(repaired).to(p.dtype)
                    elif method in {"b17_conflict_suppress", "b17_conflict_reject"}:
                        lidar_logits = point_logits[start:end].float()
                        if method == "b17_conflict_suppress":
                            confidence = F.cosine_similarity(image_log.float(), lidar_logits).sigmoid()
                        else:
                            confidence = image_log.argmax(-1) == lidar_logits.argmax(-1)
                        updated = p + (updated - p) * confidence[:, None].to(updated.dtype)
                    accum = accum + (updated - p).masked_fill(~match[:, None], 0)
                    img_accum = img_accum + image_log.masked_fill(~match[:, None], 0)
                seen = valid[start:end].sum(1, keepdim=True).clamp_min(1)
                values.append(p + accum / seen)
                image_scores.append(img_accum / seen)
                start = end
            logits = self.seg_head(torch.cat(values))
            extra = None if targets is None else .2 * masked_ce(torch.cat(image_scores), targets, valid.any(1))
            return model_result(self, logits, data, extra)

        visible = point_validity(data, maps, patch).any(1)
        if method in EVIDENCE:
            visual = api.assign_image_feat(data, maps, patch, None)
            image_logits = modules["image_head"](visual)
            uncertainty = api.assign_image_feat(data, drift, patch, None) if "drift" in modules else None
            e_img = F.softplus(image_logits.float()) * visible[:, None]
            e_point = F.softplus(point_logits.float())
            if method in DIRICHLET_ABLATIONS:
                conditional, mutual_information = dirichlet_uncertainty(e_img)
                # Expected entropy and mutual information share a common log(K) scale.
                selected = conditional if method == "b15_aleatoric_discount" else mutual_information
                e_img = e_img * (1 - selected / e_img.new_tensor(classes).log()).clamp(.05, 1)
            if method in POINT_QUALITY:
                quality = modules["point_quality"](point_quality_features(data)).float().sigmoid()
                if method == "b15_point_quality":
                    e_point = e_point * (.1 + .9 * quality)
            if method == "b15_complement":
                value = modules["value"](torch.cat((point_logits.detach(), image_logits.detach()), -1)).float()
                e_img = e_img * value.sigmoid()
            probabilities, _, _ = modules["evidence"](e_point, e_img, uncertainty)
            logits = probabilities.clamp_min(1e-8).log()
            extra = None
            if self.training and targets is not None:
                extra = .2 * (masked_ce(point_logits, targets, targets >= 0) + masked_ce(image_logits, targets, visible))
                if drift_loss is not None:
                    extra = extra + .2 * drift_loss
                if intensity is not None:
                    extra = extra + .2 * F.mse_loss(quality[:, 0], intensity)
                if method == "b15_complement":
                    valid = (targets >= 0) & visible
                    if valid.any():
                        with torch.no_grad():
                            combined, _, _ = modules["evidence"](e_point, F.softplus(image_logits.float()) * visible[:, None])
                            point_prob = (e_point + 1) / (e_point + 1).sum(-1, keepdim=True)
                            index = targets[valid, None]
                            improvement = combined[valid].gather(1, index) > point_prob[valid].gather(1, index)
                        extra = extra + .2 * F.binary_cross_entropy_with_logits(value[valid], improvement.float())
            return model_result(self, logits, data, extra)

        if method in FACTORIZED:
            features = paired_decode(backbone, api, data, maps, patch).feat
            point = modules["point_factor"](lidar(data))
            image = modules["image_factor"](api.assign_image_feat(data, maps, patch, None))
            point_shared, point_private = point.chunk(2, dim=-1)
            image_shared, image_private = image.chunk(2, dim=-1)
            shared = torch.where(visible[:, None], .5 * (point_shared + image_shared), point_shared)
            combined = torch.cat((shared, point_private, image_private.masked_fill(~visible[:, None], 0)), -1)
            logits = self.seg_head(features) + modules["factor_fusion"](combined)
            extra = None
            if self.training and targets is not None:
                extra = .2 * (masked_ce(modules["factor_point_head"](point), targets, targets >= 0)
                              + masked_ce(modules["factor_image_head"](image), targets, visible))
                if method == "b10_shared_private" and visible.any():
                    a, b, u, v = [F.normalize(x[visible].float(), dim=-1)
                                  for x in (point_shared, image_shared, point_private, image_private)]
                    alignment = (a - b).square().sum(1)
                    redundancy = (a * u).sum(1).square() + (b * v).sum(1).square() + (u * v).sum(1).square()
                    extra = extra + .05 * (alignment + redundancy).mean()
            return model_result(self, logits, data, extra)

        if method in PARETO_PAIR:
            with preserve_rng(data["coord"]):
                fused = self.seg_head(paired_decode(backbone, api, data, maps, patch).feat)
            output = model_result(self, fused, data)
            if self.training and targets is not None:
                p_logits = modules["modality_point_head"](lidar(data))
                image = api.assign_image_feat(data, maps, patch, None)
                i_logits = modules["modality_image_head"](image)
                primary = output["loss"]
                point_loss = .25 * masked_ce(p_logits, targets, targets >= 0)
                image_loss = .25 * masked_ce(i_logits, targets, visible)
                output["loss"] = primary + point_loss + image_loss
                if method == "b16_mmpareto":
                    output["lab_mmpareto"] = (primary, point_loss, image_loss)
                if replay is not None:
                    from .modality_sam import contribution_weights

                    weights = (contribution_weights(fused, p_logits, i_logits, targets, visible)
                               if method == "b16_msam" else None)
                    output["lab_sam"] = (primary, point_loss + image_loss, weights, replay)
            return output

        # Paired interventions use the same point serialization RNG draw.
        with preserve_rng(data["coord"]):
            features = paired_decode(backbone, api, data, maps, patch).feat
        logits = self.seg_head(features)
        if not self.training or targets is None:
            return model_result(self, logits, data)
        p = lidar(data)
        if method == "b9_path_consistency":
            point_logits = modules["aux_head"](p)
            auxiliary = .5 * masked_ce(point_logits, targets, targets >= 0)
            auxiliary = auxiliary + .2 * modules["path"](logits, point_logits, visible & (targets >= 0))
        else:
            point_logits = self.seg_head(p)
            visual = api.assign_image_feat(data, maps, patch, None)
            image_logits = modules["image_head"](visual)
            auxiliary = .25 * (masked_ce(point_logits, targets, targets >= 0) + masked_ce(image_logits, targets, visible))
            auxiliary = auxiliary + .2 * modules["synergy"](logits, point_logits, image_logits, targets, visible)
        result = model_result(self, logits, data)
        if method == "b16_projected_grad":
            result["lab_primary_loss"], result["lab_aux_loss"] = result["loss"], auxiliary
        result["loss"] = result["loss"] + auxiliary
        return result

    model.forward = MethodType(forward, model)


def install_backbone_comparison(model, api, method, resources):
    """Four-way comparison with one late fusion site and fresh point weights."""
    if "_litept_" in method:
        from .point_backbones import load_litept

        image = model.backbone.img_enc
        backbone = nn.Module()
        backbone.img_enc = image
        backbone.point = load_litept(resources)
        model.backbone = backbone
        channels = 72
    else:
        backbone = model.backbone
        channels = model.seg_head.in_features
        for stage in validate_fusion_layers(backbone, api):
            # The four crossed arms all use a single common late head.
            stage.proj_image_feat = nn.Identity()
            stage.forward = MethodType(point_only_unpool, stage)
    model.lab_phase4 = nn.ModuleDict({
        "point_projection": nn.Linear(channels, 128),
        "vision_projection": nn.Sequential(nn.LayerNorm(backbone.img_enc.output_channels),
                                           nn.Linear(backbone.img_enc.output_channels, 128)),
    })
    model.seg_head = nn.Linear(128, model.seg_head.out_features)
    use_regions = method.startswith("b27_")
    if use_regions:
        from .propagation import RegionPropagation, propagate_frames

        model.lab_phase4["regions"] = RegionPropagation(128)

    def forward(self, data):
        inputs = {key: data[key] for key in ("coord", "grid_coord", "feat", "offset") if key in data}
        if "_litept_" in method:
            point = backbone.point(inputs)
        else:
            point = run_point_backbone(backbone, api.Point, inputs)
        maps, _, patch = api.get_image_feat(backbone.img_enc, data)
        valid = point_validity(data, maps, patch).any(1)
        visual = api.assign_image_feat(data, maps, patch)
        point_feat = self.lab_phase4["point_projection"](point.feat)
        image_feat = self.lab_phase4["vision_projection"](visual).masked_fill(~valid[:, None], 0)
        combined = point_feat + image_feat
        if use_regions:
            combined, _ = propagate_frames(self.lab_phase4["regions"], combined, data["coord"], valid,
                                           data.get("unmix3d_offset", data["offset"]))
        return model_result(self, self.seg_head(combined), data)

    model.forward = MethodType(forward, model)
