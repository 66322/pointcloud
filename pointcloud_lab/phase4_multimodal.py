"""Fused, image and LiDAR predictions using the pinned DITR point path."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .fusion_correspondence import MSCRSynergyLoss, PathConsistencyLoss
from .proposal_model import point_only_unpool
from .quality_missing import DynamicEvidentialFusion, SimMLMMoFeLoss, TrueBidirectionalInteraction, UPFuseDriftHead
from .sampling import point_validity
from .training_models import run_point_backbone
from .validity import install_isolated_injection

PATH = {"b9_path_consistency", "b9_lidar_only", "b9_fresh_lidar"}
SYNERGY = {"b10_mscr_synergy", "b16_projected_grad"}
EVIDENCE = {"b15_static_evidential", "b15_dynamic_evidential", "b15_complement"}
BIDIRECTIONAL = {"b17_bidirectional", "b17_conflict_reconstruct"}
MISSING = {"b18_isolated_control", "b18_switch_dropout", "b18_mofe", "b18_metabev_mofe",
           "b18_paired_ce", "b18_switch_paired_ce",
           "b19_unshared_slkd", "b19_unshared", "b19_shared_head_slkd"}
METHODS = PATH | SYNERGY | EVIDENCE | BIDIRECTIONAL | MISSING | {"b15_upfuse_drift"}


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
    # The partial arm always has at least one camera and never has all cameras.
    if available_views < 2:
        raise ValueError("Paired missing-view training requires two or more source cameras")
    keep_count = torch.randint(1, available_views, (len(offsets), 1), generator=generator)
    order = torch.rand(shape, generator=generator).argsort(dim=1).argsort(dim=1)
    keep = order < keep_count
    if switched:
        draw = torch.rand((len(offsets), 1), generator=generator)
        keep = (keep & (draw >= 1 / 3)) | (draw >= 2 / 3)
    keep = keep.to(offsets.device).repeat_interleave(lengths, 0, output_size=len(data["coord"]))
    return dict(data, image_mask=data["image_mask"] & keep, lab_camera_keep=keep)


def validate_fusion_layers(backbone, api):
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"Expected four DITR decoder injection stages, found {len(stages)}")
    return stages


def install_multimodal(model, api, method, policy):
    backbone = model.backbone
    pt_c, classes = model.seg_head.in_features, model.seg_head.out_features
    img_c = backbone.img_enc.output_channels
    modules = nn.ModuleDict()
    model.add_module("lab_phase4", modules)
    stages = validate_fusion_layers(backbone, api)
    route = ContextVar("enable_visual_injection", default=True)
    if method in PATH - {"b9_path_consistency"}:
        from .training_models import freeze_dino

        backbone.img_enc = nn.Identity()
        freeze_dino(backbone)
        for layer in stages:
            layer.proj_image_feat = nn.Identity()
            layer.forward = MethodType(point_only_unpool, layer)
        def lidar_only(self, data):
            point = run_point_backbone(backbone, api.Point, data)
            return model_result(self, self.seg_head(point.feat), data)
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
    if method in EVIDENCE:
        modules["evidence"] = DynamicEvidentialFusion(classes, dynamic=method == "b15_dynamic_evidential")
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
    if method in {"b19_unshared", "b19_unshared_slkd"}:
        missing_dec = deepcopy(backbone.dec)
        install_isolated_injection(model, api, decoder=missing_dec)
        modules["missing_decoder"] = missing_dec
        modules["missing_head"] = deepcopy(model.seg_head)
    elif method == "b19_shared_head_slkd":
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

    def forward(self, data):
        targets = data.get("segment")
        maps, _, patch = api.get_image_feat(backbone.img_enc, data)
        drift_loss = None
        if "drift" in modules:
            clean = maps
            if self.training:
                image = data["image"]
                corrupt = image.clone()
                h, w = image.shape[-2:]
                region = corrupt[..., h // 4:3 * h // 4, w // 4:3 * w // 4]
                # Upstream ImageNormalize uses ImageNet RGB mean/std.
                black = image.new_tensor([-2.1179, -2.0357, -1.8044])[None, None, :, None, None]
                region.mul_(.25).add_(.75 * black)
                with torch.no_grad():
                    maps, _, _ = api.get_image_feat(backbone.img_enc, dict(data, image=corrupt))
            drift = modules["drift"](maps.flatten(0, 1)).reshape(*maps.shape[:2], 1, *maps.shape[-2:])
            if self.training:
                drift_loss = modules["drift"].drift_loss(
                    drift.flatten(0, 1), clean.flatten(0, 1), maps.flatten(0, 1))
            if method == "b15_upfuse_drift":
                effective = maps * (1 - .5 * drift)
                logits = self.seg_head(paired_decode(backbone, api, data, effective, patch).feat)
                return model_result(self, logits, data, None if drift_loss is None else .2 * drift_loss)
        if method in MISSING:
            used = data
            if self.training and method != "b18_isolated_control":
                used = partial_camera_data(data, policy.generator, switched=method in {
                    "b18_switch_dropout", "b18_switch_paired_ce", "b18_metabev_mofe"},
                    available_views=maps.shape[1])
            features, missing = routed_missing(used, maps, patch)
            logits = self.seg_head(features)
            if missing is not None and "missing_head" in modules:
                logits = torch.where(missing[:, None], modules["missing_head"](features), logits)
            extra = None
            if self.training and targets is not None and method not in {"b18_isolated_control", "b18_switch_dropout"}:
                full = self.seg_head(paired_decode(backbone, api, data, maps, patch).feat)
                extra = .5 * masked_ce(full, targets, targets >= 0)
                if method.startswith("b18_"):
                    point_logits = self.seg_head(lidar(data))
                    extra = extra + .5 * masked_ce(point_logits, targets, targets >= 0)
                if "mofe" in modules:
                    extra = extra + modules["mofe"](logits, point_logits, targets)
                    extra = extra + modules["mofe"](full, logits, targets)
                elif method.endswith("slkd"):
                    eligible = (targets >= 0) & missing & point_validity(data, maps, patch).any(1)
                    if eligible.any():
                        # The full path is an online teacher and has separate supervision.
                        from .quality_missing import UnsharedMissingDecoder
                        extra = extra + .3 * UnsharedMissingDecoder.slkd_loss(
                            logits[eligible], full[eligible])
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
                    updated, grid = modules["interaction"](p, grid, xy, match)
                    feature = grid[:, xy[:, 1].long(), xy[:, 0].long()].T
                    image_log = modules["image_head"](feature)
                    if "reconstruct" in modules:
                        score = F.cosine_similarity(image_log.float(), point_logits[start:end].float()).sigmoid()
                        replacement = modules["reconstruct"](p)
                        repaired = score[:, None] * feature + (1 - score[:, None]) * replacement
                        updated = p + self.lab_phase4["interaction"].i2p(repaired).to(p.dtype)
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
        import importlib
        from pathlib import Path
        import sys
        from .common import git_state

        root = resources.get("litept_repo")
        if not root or not resources.get("litept_commit"):
            raise ValueError("LitePT requires the local official git checkout and pinned commit")
        checkout = Path(root).resolve(strict=True)
        source = git_state(checkout)
        if source["sha"] != resources["litept_commit"] or source["dirty"]:
            raise ValueError("LitePT checkout must be clean and match its configured commit")
        sys.path.insert(0, str(checkout))
        try:
            official = importlib.import_module("litept.model")
        finally:
            sys.path.remove(str(checkout))
        if not Path(official.__file__).resolve().is_relative_to(checkout):
            raise ValueError("The imported LitePT module differs from the configured checkout")
        image = model.backbone.img_enc
        backbone = nn.Module()
        backbone.img_enc = image
        backbone.point = official.LitePT()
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
        return model_result(self, self.seg_head(point_feat + image_feat), data)

    model.forward = MethodType(forward, model)
