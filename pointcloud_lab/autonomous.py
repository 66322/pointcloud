"""Independent point and projected-image paths for the autonomous baseline arms."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .camera_layout import projected_batch, projected_feature_maps, require_finite_visual
from .common import git_state
from .phase4_methods import (AUTONOMOUS_B, AUTONOMOUS_LITE, AUTONOMOUS_PMM, AUTONOMOUS_POINT,
                             AUTONOMOUS_PROPAGATION, AUTONOMOUS_QUERY, AUTONOMOUS_REGION, AUTONOMOUS_SHARED,
                             REDESIGN_FUSION_METHODS)
from .phase4_multimodal import masked_ce, model_result, partial_camera_data, validate_fusion_layers
from .point_lineage import C0_METHODS
from .proposal_model import point_only_unpool
from .sampling import assign_sampled, point_validity
from .training_models import freeze_dino, frozen_train, run_point_backbone


@dataclass(frozen=True)
class UnifiedSample:
    """Pointcept minibatch view. Positions are XY on the unpadded image canvas."""

    points: dict
    original_index: torch.Tensor | None
    images: torch.Tensor | None
    image_coord: torch.Tensor | None
    geometric_mask: torch.Tensor | None
    available: torch.Tensor | None
    image_sizes: torch.Tensor | None
    optical_depth: torch.Tensor | None
    frame_offsets: torch.Tensor

    @classmethod
    def from_pointcept(cls, data):
        points = {key: data[key] for key in ("coord", "grid_coord", "feat", "offset") if key in data}
        return cls(points, data.get("index"), data.get("image"), data.get("image_coord"),
                   data.get("lab_geometric_mask", data.get("image_mask")), data.get("cam_valid_mask"),
                   data.get("lab_image_sizes"), data.get("lab_depth"),
                   data.get("unmix3d_offset", data["offset"]))

    def projected_inputs(self, data, patch):
        return projected_batch(data, self.images, self.image_coord, self.geometric_mask, self.available,
                               self.image_sizes, self.frame_offsets, len(self.points["feat"]), patch)


class AutonomousTiming:
    """Bounded CUDA measurements of model forwards, including test fragments."""

    def __init__(self, model, warmup=5, samples=20):
        self.warmup, self.samples, self.calls = warmup, samples, 0
        self.events = {name: [] for name in ("model", "visual_extract", "assignment")}
        model.lab_autonomous_timing = self
        original = model.forward

        def forward(data):
            self.calls += 1
            with self.measure("model"):
                return original(data)

        model.forward = forward

    @contextmanager
    def measure(self, name):
        if not self.warmup < self.calls <= self.warmup + self.samples:
            yield
            return
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        try:
            yield
        finally:
            stop.record()
            self.events[name].append((start, stop))

    def summary(self):
        torch.cuda.synchronize()
        return {"warmup_forwards": self.warmup, "model_forward_calls": self.calls,
                "cuda_ms_by_forward": {name: [start.elapsed_time(stop) for start, stop in events]
                                       for name, events in self.events.items()}}


def install_sparse_unpool_sync(model, api):
    """Apply only the known PTv3 v1m1 synchronization change after each unpool."""
    for stage in validate_fusion_layers(model.backbone, api):
        def sync(point, original=stage.forward):
            parent = original(point)
            parent.sparse_conv_feat = parent.sparse_conv_feat.replace_feature(parent.feat)
            return parent

        stage.forward = sync


class DualExpert(nn.Module):
    def __init__(self, point_width, image_width, classes, hidden=64):
        super().__init__()
        self.point = nn.Linear(point_width, hidden)
        self.image = nn.Linear(image_width, hidden)
        self.point_interaction = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU())
        self.image_interaction = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU())
        self.classifier = nn.Linear(2 * hidden, classes)
        self.image_head = nn.Linear(hidden, classes)

    def forward(self, point, image, method):
        geom, visual = self.point(point), self.image(image)
        if method in AUTONOMOUS_SHARED:
            geom = visual = geom + visual
        detach = method == "autonomy_b_detach"
        visual_to_geom = (visual.detach() if detach else visual) if method not in {
            "autonomy_b_oneway", *AUTONOMOUS_SHARED} else geom
        geom_to_visual = geom.detach() if detach else geom
        g = self.point_interaction(torch.cat((geom, visual_to_geom), dim=-1))
        v = self.image_interaction(torch.cat((visual, geom_to_visual), dim=-1))
        return self.classifier(torch.cat((g, v), dim=-1)), self.image_head(v)


def query_footprint(data, patch, mode):
    xyz = data["coord"].float()
    if mode == "autonomy_uniform_query":
        return xyz.new_full((len(xyz),), .25 * patch)
    if mode == "autonomy_range_query":
        return (.5 * patch) / (1 + xyz.norm(dim=-1) / 10)
    if mode != "autonomy_density_query":
        return None
    offsets = data.get("unmix3d_offset", data["offset"])
    lengths = offsets.diff(prepend=offsets.new_zeros(1))
    frame = torch.arange(len(offsets), device=xyz.device).repeat_interleave(lengths, output_size=len(xyz))
    cells = torch.cat((frame[:, None], (xyz / .5).floor().long()), dim=-1)
    _, inverse, counts = torch.unique(cells, dim=0, return_inverse=True, return_counts=True)
    return (.5 * patch) / counts[inverse].float().sqrt()


def missing_point_ce(logits, target, mask, balanced):
    target = target.reshape(-1).long()
    selected = mask & (target >= 0)
    # Same selected point set, with either per-point or per-present-class normalization.
    if not balanced:
        return masked_ce(logits, target, selected)
    labels = target[selected]
    losses = F.cross_entropy(logits[selected].float(), labels, reduction="none")
    counts = losses.new_zeros(logits.shape[-1]).index_add_(0, labels, torch.ones_like(losses))
    return (losses / counts[labels]).sum() / (counts > 0).sum().clamp_min(1)


def query_tokens(data, maps, patch, api, mode, upsampler=None):
    """Dense interpolation and sparse sampling share the same 2x-grid centers."""
    valid = point_validity(data, maps, patch)
    if mode == "autonomy_geometric_query":
        from .visual_restoration import projected_range_keep

        valid &= projected_range_keep(dict(data, image_mask=valid), maps, patch)
    height, width = maps.shape[-2:]
    dense_bytes = 0
    if mode in {"autonomy_dense_query", "autonomy_naf"}:
        source = maps.flatten(0, 1).float()
        if upsampler is None:
            dense = F.interpolate(source, scale_factor=2, mode="bilinear", align_corners=False)
        else:
            with torch.no_grad(), torch.autocast(device_type=source.device.type, enabled=False):
                rgb = data["image"].flatten(0, 1)
                active = set(data["lab_projected_camera_indices"].tolist())
                size = (2 * height, 2 * width)
                dense = torch.cat([
                    require_finite_visual(upsampler(image[None].float(), features[None], size), "restored features")
                    if slot in active else source.new_zeros((1, source.shape[1], *size))
                    for slot, (image, features) in enumerate(zip(rgb, source, strict=True))
                ])
        dense = dense.to(maps.dtype).reshape(*maps.shape[:3], 2 * height, 2 * width)
        dense_bytes = dense.numel() * dense.element_size()
        values = api.assign_image_feat(dict(data, image_mask=valid), dense, patch / 2, None)
    else:
        virtual_lattice = (data["image_coord"] / (patch / 2)).floor()
        centers = (virtual_lattice + .5) * (patch / 2) - .5
        values = assign_sampled(dict(data, image_mask=valid, image_coord=centers), maps, patch, mode="bilinear",
                                footprint=query_footprint(data, patch, mode))
    return values, valid, dense_bytes


def load_pinned_hub(resources, prefix, entry, weight_key, initialize):
    repo = Path(resources[f"{prefix}_repo"]).resolve(strict=True)
    state = git_state(repo)
    if state["sha"] != resources[f"{prefix}_commit"] or state["dirty"]:
        raise ValueError(f"{prefix} source must match its configured clean commit")
    model = torch.hub.load(str(repo), entry, source="local", pretrained=False)
    if initialize:
        weight = torch.load(resources[weight_key], map_location="cpu", weights_only=True)
        model.load_state_dict(weight, strict=True)
    return model.requires_grad_(False).eval()


def load_vision_backbone(method, resources, initialize):
    from .image_branch import DinoV3Encoder, load_dinov3

    if method == "autonomy_dinov3_l":
        return load_dinov3(resources, initialize=initialize)
    vit = load_pinned_hub(resources, "dinov2", "dinov2_vitg14_reg", "dinov2_vitg14_reg_weight", initialize)
    encoder = DinoV3Encoder(vit)
    encoder.patch_size, encoder.output_channels = 14, vit.embed_dim
    return encoder


def load_c0(model, resources):
    run = Path(resources["autonomy_c0_pt_run"])
    import hashlib

    proof = resources["c0_source"]
    if proof["train_id"] != run.name or proof["run_id"] != run.parents[1].name:
        raise ValueError("C0 parent path and validated job identity differ")
    with (run / "model/model_last.pth").open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != proof["weight_sha256"]:
            raise ValueError("C0 checkpoint SHA-256 differs from the queue snapshot")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    if (checkpoint.get("lab") != {"method": "b9_fresh_lidar", "protocol": proof["protocol"],
                                  "layout": "weights_only_final"}
            or checkpoint.get("epoch") != proof["protocol"]["epochs"]):
        raise ValueError("C0 checkpoint metadata disagrees with the qualified training receipt")
    state = {name.removeprefix("module."): value for name, value in checkpoint["state_dict"].items()}
    parameters = {name for name in model.state_dict() if name.startswith(("backbone.", "seg_head."))
                  and not name.startswith("backbone.img_enc.")}
    if len(state) != len(checkpoint["state_dict"]) or state.keys() != parameters:
        raise ValueError("C0 has different point-path or segmentation parameters")
    model.load_state_dict({**model.state_dict(), **state}, strict=True)


def missing_visual_loss(predictor, point_features, reference, inputs, encoder, api, *, statistics=None):
    """Predict detached full-input DINO targets at points with no student RGB support."""
    full = UnifiedSample.from_pointcept(reference).projected_inputs(reference, encoder.patch_size)
    if statistics is not None:
        statistics.update(pmm_full_projection_points=0, pmm_missing_student_evidence_points=0,
                          pmm_teacher_valid_points=0, pmm_target_points=0, pmm_teacher_calls=0)
    if full is None:
        if statistics is not None:
            statistics["pmm_missing_student_evidence_points"] = len(point_features)
        return None, None, 0
    has_reference = full["image_mask"].any(-1)
    missing = torch.ones_like(has_reference) if inputs is None else ~inputs["image_mask"].any(-1)
    eligible = has_reference & missing
    if statistics is not None:
        statistics.update(pmm_full_projection_points=has_reference.sum(), pmm_missing_student_evidence_points=missing.sum())
    if not eligible.any():
        return None, None, 0
    with torch.no_grad():
        maps, patch = projected_feature_maps(encoder, full, api.get_image_feat)
        valid = point_validity(full, maps, patch)
        eligible &= valid.any(-1)
        if statistics is not None:
            statistics.update(pmm_teacher_calls=1, pmm_teacher_valid_points=valid.any(-1).sum(),
                              pmm_target_points=eligible.sum())
        if not eligible.any():
            return None, None, 1
        target = api.assign_image_feat(dict(full, image_mask=valid & eligible[:, None]), maps, patch, None)[eligible]
    predicted = predictor(point_features[eligible]).float()
    loss = (1 - F.cosine_similarity(predicted, target.float(), dim=-1)).sum() / eligible.sum().clamp_min(1)
    return loss, eligible.sum().detach(), 1


def install_autonomous(model, api, method, resources, *, reloading, generator):
    if method == "autonomy_a_sync":
        install_sparse_unpool_sync(model, api)
        return
    if method == "autonomy_a_fresh":
        return
    backbone = model.backbone
    classes = model.seg_head.out_features
    if method in AUTONOMOUS_LITE:
        from .point_backbones import load_litept

        channels = getattr(model.backbone.embedding, "in_channels", None)
        backbone = nn.Module()
        backbone.img_enc = model.backbone.img_enc
        backbone.point = load_litept(resources, in_channels=channels)
        model.backbone = backbone
        model.seg_head = nn.Linear(72, classes)
    else:
        for stage in validate_fusion_layers(backbone, api):
            stage.proj_image_feat = nn.Identity()
            stage.forward = MethodType(point_only_unpool, stage)
    if method in C0_METHODS and not reloading:
        load_c0(model, resources)
    if method == "autonomy_c_frozen":
        for module in (backbone, model.seg_head):
            module.requires_grad_(False).eval()
            module.train = MethodType(frozen_train, module)
    upsampler = None
    if method == "autonomy_naf":
        upsampler = load_pinned_hub(resources, "naf", "naf", "naf_weight", not reloading)
        upsampler.train = MethodType(frozen_train, upsampler)
        model.add_module("lab_naf", upsampler)
    if method in AUTONOMOUS_POINT:
        backbone.img_enc = nn.Identity()
        freeze_dino(backbone)
    else:
        point_width, image_width = model.seg_head.in_features, backbone.img_enc.output_channels
        if method in AUTONOMOUS_PROPAGATION:
            from .propagation import VisualEvidencePropagation

            model.lab_visual_propagation = VisualEvidencePropagation(image_width, point_width, method.rsplit("_", 1)[-1])
            image_width = point_width
        if method in AUTONOMOUS_B:
            model.lab_phase4 = DualExpert(point_width, image_width, classes)
        elif method in AUTONOMOUS_REGION:
            from .region_correspondence import RegionalVisualFusion

            model.lab_phase4 = RegionalVisualFusion(point_width, image_width, classes)
        else:
            model.lab_phase4 = nn.Sequential(nn.Linear(point_width + image_width, 64), nn.GELU(), nn.Linear(64, classes))
            nn.init.zeros_(model.lab_phase4[-1].weight)
            nn.init.zeros_(model.lab_phase4[-1].bias)
        model.lab_visual_audit = {"projection_pairs": None, "forwards_with_vision": 0, "max_token_bytes": 0,
                                  "max_dense_grid_bytes": 0, "max_assigned_bytes": 0}
        if method in AUTONOMOUS_PMM:
            model.lab_pmm = nn.Sequential(nn.Linear(point_width, 64), nn.GELU(), nn.Linear(64, image_width))
            model.lab_pmm_teacher_calls = 0

    def forward(self, data):
        withheld = None
        pmm = self.training and method in AUTONOMOUS_PMM and "segment" in data
        reference = data if pmm else None
        if self.training and (pmm or method.startswith("autonomy_c_missing")) and "image_mask" in data:
            observed = data["image_mask"].any(-1)
            data = partial_camera_data(data, generator, switched=True, available_views=data["image_mask"].shape[1])
            withheld = observed & ~data["image_mask"].any(-1)
        sample = UnifiedSample.from_pointcept(data)
        if method in {"autonomy_lite_xyz", "autonomy_lite_ring_id"}:
            features = sample.points["feat"]
            if features.shape[1] != 4:
                raise ValueError("This attribute comparison expects declared [XYZ, intensity] inputs")
            if method == "autonomy_lite_ring_id":
                from .sensor_profile import NUSCENES

                attribute = data["lab_ring"].reshape(-1, 1).to(features) / (NUSCENES.lidar_lines - 1)
            else:
                attribute = torch.zeros_like(features[:, 3:4])
            sample.points["feat"] = torch.cat((features[:, :3], attribute), dim=-1)
        point = (backbone.point(sample.points) if method in AUTONOMOUS_LITE
                 else run_point_backbone(backbone, api.Point, sample.points))
        base = self.seg_head(point.feat)
        if method in AUTONOMOUS_POINT:
            return model_result(self, base, data)
        extra = None
        if withheld is not None and "segment" in data and method.startswith("autonomy_c_missing_"):
            extra = .25 * missing_point_ce(base, data["segment"], withheld,
                                          balanced=method == "autonomy_c_missing_balanced")
        encoder = backbone.img_enc
        inputs = sample.projected_inputs(data, encoder.patch_size)
        capture = data.get("lab_capture_point_reference", False)
        pre_propagation = method in AUTONOMOUS_PROPAGATION and data.get("lab_capture_pre_propagation", False)
        stats = {} if data.get("lab_mechanism_stats") else None
        pmm_loss, pmm_count, teacher_calls = (missing_visual_loss(self.lab_pmm, point.feat, reference, inputs, encoder, api,
                                                                 statistics=stats)
                                             if pmm else (None, None, 0))
        if pmm:
            self.lab_pmm_teacher_calls += teacher_calls
            if stats is not None:
                stats["pmm_teacher_calls_this_invocation"] = self.lab_pmm_teacher_calls
        if pmm_loss is not None:
            extra = .1 * pmm_loss if method == "autonomy_c_pmm" else None

        def attach_evidence(result):
            if pmm_loss is not None:
                result.update(lab_pmm_loss=(extra if extra is not None else pmm_loss.new_zeros(())).detach(),
                              lab_pmm_points=pmm_count)
                if extra is not None and data.get("lab_pmm_gradient_probe"):
                    result["lab_pmm_graph"] = (extra, point.feat)
            if stats:
                result["lab_mechanism_stats"] = stats
            if capture:
                result["point_reference_logits"] = base
            if method in AUTONOMOUS_PROPAGATION and data.get("lab_propagation_gradient_probe"):
                result["lab_propagation_features"] = point.feat
            return result

        def propagation_counts(direct, transferred):
            counts = {"direct_projection_points": direct, "blind_points": len(base) - direct,
                      "propagated_points": transferred}
            if stats is not None:
                stats.update(counts)
            if not self.training:
                for key, count in counts.items():
                    self.lab_visual_audit[key] = self.lab_visual_audit.get(key, 0) + count

        if inputs is None:
            result = model_result(self, base, data, extra)
            if method in AUTONOMOUS_PROPAGATION:
                propagation_counts(0, 0)
            if pre_propagation:
                result["pre_propagation_logits"] = base
                if data.get("lab_capture_propagation_support"):
                    result["lab_direct_support"] = result["lab_propagated_support"] = base.new_zeros(len(base), dtype=torch.bool)
            return attach_evidence(result)
        timing = getattr(self, "lab_autonomous_timing", None)
        with timing.measure("visual_extract") if timing else nullcontext():
            maps, patch = projected_feature_maps(encoder, inputs, api.get_image_feat)
        detail = None
        with timing.measure("assignment") if timing else nullcontext():
            if method in AUTONOMOUS_QUERY:
                visual, valid, dense_bytes = query_tokens(inputs, maps, patch, api, method, upsampler)
            else:
                valid = point_validity(inputs, maps, patch)
                observed = dict(inputs, image_mask=valid)
                visual = api.assign_image_feat(observed, maps, patch, None)
                dense_bytes = 0
                if method in AUTONOMOUS_REGION and method != "autonomy_region_semantic":
                    from .region_correspondence import local_visual_detail

                    detail_maps = local_visual_detail(maps, patch, sample.image_sizes)
                    detail = api.assign_image_feat(observed, detail_maps, patch, None)
                    dense_bytes = detail_maps.numel() * detail_maps.element_size()
        if not self.training:
            audit = self.lab_visual_audit
            count = valid.sum().detach()
            audit["projection_pairs"] = count if audit["projection_pairs"] is None else audit["projection_pairs"] + count
            audit["forwards_with_vision"] += 1
            audit["max_token_bytes"] = max(audit["max_token_bytes"], maps.numel() * maps.element_size())
            audit["max_dense_grid_bytes"] = max(audit["max_dense_grid_bytes"], dense_bytes)
            assigned = visual.numel() * visual.element_size()
            if detail is not None:
                assigned += detail.numel() * detail.element_size()
            audit["max_assigned_bytes"] = max(audit["max_assigned_bytes"], assigned)
        visible = valid.any(-1)
        if method in AUTONOMOUS_PROPAGATION:
            direct = visible
            visual, support = self.lab_visual_propagation(visual, point.feat, data["coord"], visible, sample.frame_offsets)
            if stats is not None or not self.training:
                propagation_counts(direct.sum(), (support & ~direct).sum())
            visible = support
        targets = data.get("segment") if self.training else None
        if method in REDESIGN_FUSION_METHODS:
            from .redesign import residual_logits

            logits = residual_logits(self.lab_phase4, point.feat, visual, base, visible,
                                     isolated=method == REDESIGN_FUSION_METHODS[1])
            if targets is not None:
                result = model_result(self, base, data, .5 * masked_ce(logits, targets.reshape(-1), visible))
                result["seg_logits"] = logits
                return attach_evidence(result)
            return attach_evidence(model_result(self, logits, data))
        if method in AUTONOMOUS_REGION:
            mode = method.removeprefix("autonomy_region_").removesuffix("_aux")
            delta, visual_logits = self.lab_phase4(point.feat, visual, detail, data["coord"],
                                                   sample.frame_offsets, visible, mode, stats=stats)
            combined = base + delta.to(base.dtype)
            if method == "autonomy_region_affinity_aux" and targets is not None:
                labels = targets.reshape(-1)
                extra = .25 * masked_ce(visual_logits, labels, visible)
                if stats is not None:
                    stats["region_supervised_points"] = (visible & (labels >= 0)).sum().detach()
        elif method in AUTONOMOUS_B:
            combined, visual_logits = self.lab_phase4(point.feat, visual, method)
            if method == "autonomy_b_aux" and targets is not None:
                extra = .25 * masked_ce(visual_logits, targets.reshape(-1), visible)
        else:
            protected = method == "autonomy_c_protected"
            geom = point.feat.detach() if protected else point.feat
            delta = self.lab_phase4(torch.cat((geom, visual), dim=-1)).to(base.dtype)
            combined = (base.detach() if protected else base) + delta
            if method in {"autonomy_c_aux", "autonomy_c_protected"} and targets is not None:
                extra = .25 * masked_ce(base, targets.reshape(-1), torch.ones_like(visible))
        result = model_result(self, torch.where(visible[:, None], combined, base), data, extra)
        if pre_propagation:
            result["pre_propagation_logits"] = torch.where(direct[:, None], combined, base)
            if data.get("lab_capture_propagation_support"):
                result.update(lab_direct_support=direct, lab_propagated_support=support & ~direct)
        return attach_evidence(result)

    model.forward = MethodType(forward, model)
