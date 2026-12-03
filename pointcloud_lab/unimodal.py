"""Independent point, image, and decoder treatments for the unimodal transfer suite."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .image_branch import frozen_layer_maps
from .phase4_multimodal import model_result
from .point_branch import exact_neighbors
from .neighbors import research_neighbors


LAYER_MODES = {"b32_visual_mid", "b32_visual_equal", "b32_scale_layer", "b32_static_mix", "b32_cond_layer"}
HEAD_MODES = {"b32_fdr", "b32_deep_ce", "b32_self_kd", "b32_selective_kd"}
DETAIL_MODES = {"b33_point_bypass", "b33_subvoxel_bypass"}


def decoder_stages(backbone, api):
    groups = []
    for stage in backbone.dec.children():
        unpools = [module for module in stage.modules() if isinstance(module, api.SerializedUnpooling)]
        if len(unpools) != 1:
            raise ValueError("Each PTv3 decoder stage must contain one traceable unpool")
        groups.append((stage, unpools[0]))
    if len(groups) != 4:
        raise ValueError("Layer assignment requires the registered four-stage PTv3 decoder")
    return groups


def install_layers(model, api, method):
    encoder = model.backbone.img_enc
    vit = getattr(encoder, "vit", None)
    if vit is None or not hasattr(vit, "forward_intermediates") or len(vit.blocks) < 2:
        raise ValueError("Layer ablation requires the registered frozen timm DINO")
    middle = len(vit.blocks) // 2 - 1
    indices = [middle] if method == "b32_visual_mid" else [middle, len(vit.blocks) - 1]
    bank = method in {"b32_scale_layer", "b32_static_mix", "b32_cond_layer"}

    def extract(encoder, data):
        tokens, maps = frozen_layer_maps(encoder, data["image"], indices)
        if bank:
            # Upstream assignment and all visual max reductions apply independently per channel.
            features = torch.cat(maps, dim=2)
        elif len(maps) == 2:
            features = torch.lerp(maps[0], maps[1], .5)
        else:
            features = maps[0]
        encoder.lab_layer_audit["assignment_input_payload_bytes"] = features.numel() * features.element_size()
        return features, tokens, encoder.patch_size

    api.get_image_feat = extract
    if not bank:
        return
    assign = api.assign_image_feat

    def assign_bank(data, maps, patch, missing=None):
        result = assign(data, maps, patch, None if missing is None else missing.repeat(2))
        encoder.lab_layer_audit["assigned_point_bank_payload_bytes"] = result.numel() * result.element_size()
        return result

    api.assign_image_feat = assign_bank
    for ordinal, (_, unpool) in enumerate(decoder_stages(model.backbone, api)):
        unpool.lab_visual_layer = int(ordinal < 2)  # deep visual map for dec3/2, middle for dec1/0
        unpool.lab_fixed_logit = (2. if unpool.lab_visual_layer else -2.) if method == "b32_static_mix" else None
        if method == "b32_cond_layer":
            width = next(layer.out_features for layer in unpool.proj.modules() if isinstance(layer, nn.Linear))
            gate = nn.Linear(width, 1)
            nn.init.zeros_(gate.weight)
            # Initialize close to the fixed control while retaining a gradient for layer choice.
            nn.init.constant_(gate.bias, 2. if unpool.lab_visual_layer else -2.)
            unpool.lab_layer_gate = gate
        unpool.forward = MethodType(layer_routed_unpool, unpool)


def layer_routed_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    base = parent.feat + point.feat[inverse]
    middle, deep = parent.image_feat.chunk(2, dim=1)
    if hasattr(self, "lab_layer_gate"):
        selected = torch.lerp(middle, deep, self.lab_layer_gate(base).sigmoid().to(middle.dtype))
    elif self.lab_fixed_logit is not None:
        selected = torch.lerp(middle, deep, middle.new_tensor(self.lab_fixed_logit).sigmoid())
    else:
        selected = (middle, deep)[self.lab_visual_layer]
    parent.feat = base + self.proj_image_feat(selected)
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


class StageClassifier(nn.Module):
    def __init__(self, widths, classes, method):
        super().__init__()
        self.method = method
        self.heads = nn.ModuleList(nn.Linear(width, classes) for width in widths)
        if method == "b32_fdr":
            for layer in self.heads:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, stages, inverse, final, target=None):
        # The inverse at stage i maps its output rows to rows in stage i-1.
        if self.method == "b32_fdr":
            coarse = self.heads[0](stages[0])
            for i, head in enumerate(self.heads[1:], 1):
                coarse = coarse[inverse[i]] + head(stages[i])
            return final + coarse[inverse[-1]], None

        valid = target >= 0
        safe = target.clamp_min(0)
        teacher = final.detach().float().softmax(1)
        confidence, predicted = teacher.max(1)
        eligible = valid
        if self.method == "b32_selective_kd":
            eligible = valid & (confidence >= .65) & (predicted == target)
        losses = []
        for i, head in enumerate(self.heads):
            logits = head(stages[i])
            for index in inverse[i + 1:]:
                logits = logits[index]
            ce = F.cross_entropy(logits.float(), safe, reduction="none")
            loss = (ce * valid).sum() / valid.sum().clamp_min(1)
            if self.method != "b32_deep_ce":
                kl = F.kl_div(logits.float().log_softmax(1), teacher, reduction="none").sum(1)
                loss = loss + (kl * eligible).sum() / eligible.sum().clamp_min(1)
            losses.append(loss)
        return final, .25 * torch.stack(losses).mean()


def install_stage_heads(model, api, method):
    groups = decoder_stages(model.backbone, api)
    widths = [next(layer.out_features for layer in unpool.proj.modules() if isinstance(layer, nn.Linear))
              for _, unpool in groups[:-1]]
    classifier = StageClassifier(widths, model.seg_head.out_features, method)
    model.add_module("lab_phase4", classifier)
    active = None

    def before(_layer, args):
        if active is not None:
            active[1].append(args[0]["pooling_inverse"].long())

    def after(_layer, _args, value):
        if active is not None:
            active[0].append(value.feat)

    for i, (stage, unpool) in enumerate(groups):
        unpool.register_forward_pre_hook(before)
        if i < len(groups) - 1:
            stage.register_forward_hook(after)

    def forward(self, data):
        nonlocal active
        record = ([], []) if self.training or method == "b32_fdr" else None
        active = record
        try:
            final = self.seg_head(self.backbone(data).feat)
        finally:
            active = None
        if record is None:
            return model_result(self, final, {})
        target = data["segment"].reshape(-1).long() if self.training else None
        logits, extra = classifier(*record, final, target)
        return model_result(self, logits, data if self.training else {}, extra)

    model.forward = MethodType(forward, model)


class ContinuousDetail(nn.Module):
    def __init__(self, channels, relative):
        super().__init__()
        self.relative = relative
        self.mlp = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, channels))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, coord, raw_features, offsets):
        if raw_features.shape != (len(coord), 4):
            raise ValueError("Continuous bypass uses decoded input order and DITR's XYZ + strength layout")
        coord = coord.float()
        if self.relative:
            # Fine geometric residual conditioned on the points in the same half-metre cell.
            # The frame ID is part of the key so mixed scenes share no centroid.
            counts = torch.diff(offsets, prepend=offsets.new_zeros(1))
            batch = torch.arange(len(offsets), device=coord.device).repeat_interleave(counts, output_size=len(coord))
            cells = torch.cat((batch[:, None], (coord / .5).floor().long()), 1)
            _, inverse, sizes = torch.unique(cells, dim=0, return_inverse=True, return_counts=True)
            total = coord.new_zeros(len(sizes), 3).index_add_(0, inverse, coord)
            coord = (coord - (total / sizes[:, None])[inverse]) / .5
        else:
            coord = coord / 50.
        return self.mlp(torch.cat((coord, raw_features[:, 3:].float()), 1))


def boundary_contrast(feat, coord, target, offsets, *, research=False, statistics=None):
    """Training-only CBL-inspired same/different class neighborhood contrast."""
    ends = offsets.tolist()
    if (coord.shape != (len(feat), 3) or target.shape != (len(feat),) or offsets.ndim != 1
            or (ends[-1] if ends else 0) != len(feat) or ends != sorted(ends) or (ends and ends[0] < 0)):
        raise ValueError("Boundary labels and frame offsets must match decoded points")
    total, count = feat.float().sum() * 0, feat.new_zeros((), dtype=torch.int64)
    search = research_neighbors if research else exact_neighbors
    if statistics is not None:
        totals = feat.new_zeros(5, dtype=torch.float32)
    start = 0
    for end in offsets.tolist():
        if end <= start:
            continue
        labels = target[start:end]
        xyz = coord[start:end]
        _, index = search(xyz, xyz, 5)
        valid = (index != torch.arange(len(xyz), device=xyz.device)[:, None])
        valid &= (labels[:, None] >= 0) & (labels[index] >= 0)
        same = labels[:, None] == labels[index]
        boundary = (valid & ~same).any(1, keepdim=True)
        features = F.normalize(feat[start:end].float(), dim=-1)
        similar = (features[:, None] * features[index]).sum(-1)
        pair_loss = torch.where(same, 1 - similar, (similar - .25).relu())
        selected = valid & boundary
        total = total + (pair_loss * selected).sum()
        count = count + selected.sum()
        if statistics is not None:
            equal, unequal = selected & same, selected & ~same
            totals += torch.stack((selected.any(1).sum(), equal.sum(), unequal.sum(),
                                   similar.detach().masked_fill(~equal, 0).sum(),
                                   similar.detach().masked_fill(~unequal, 0).sum()))
        start = end
    if statistics is not None:
        points, same, different, same_sum, different_sum = totals.unbind()
        statistics.update(boundary_points=points, same_pairs=same, different_pairs=different,
                          same_cosine_sum=same_sum, different_cosine_sum=different_sum)
    return total / count.clamp_min(1)


def install_point_detail(model, method, generator):
    detail = None
    if method in DETAIL_MODES:
        detail = ContinuousDetail(model.seg_head.in_features, method == "b33_subvoxel_bypass")
        model.add_module("lab_phase4", detail)

    def forward(self, data):
        point = self.backbone(data)
        offsets = data.get("unmix3d_offset", data["offset"])
        features = point.feat
        if detail is not None:
            features = features + detail(point.coord, data["feat"], offsets).to(features.dtype)
        logits = self.seg_head(features)
        extra = None
        if self.training and method == "b34_boundary_contrast":
            extra = .1 * boundary_contrast(features, point.coord, data["segment"].reshape(-1), offsets)
        elif self.training and method == "b34_decoder_noise":
            # One feature perturbation. There is no diffusion sampler at inference.
            noise = torch.randn(features.shape, generator=generator).to(device=features.device, dtype=features.dtype)
            scale = features.detach().float().square().mean().sqrt().to(features.dtype)
            student = self.seg_head(features + .05 * scale * noise).float().log_softmax(1)
            kl = F.kl_div(student, logits.detach().float().softmax(1), reduction="none").sum(1)
            valid = data["segment"].reshape(-1) >= 0
            extra = .1 * (kl * valid).sum() / valid.sum().clamp_min(1)
        return model_result(self, logits, data if self.training else {}, extra)

    model.forward = MethodType(forward, model)


def install_unimodal(model, api, method, policy):
    if method in LAYER_MODES:
        install_layers(model, api, method)
    elif method in HEAD_MODES:
        install_stage_heads(model, api, method)
    elif method in DETAIL_MODES or method in {"b34_boundary_contrast", "b34_decoder_noise"}:
        install_point_detail(model, method, policy.generator)
    else:
        from .visual_restoration import install_restoration

        install_restoration(model, api, method)
