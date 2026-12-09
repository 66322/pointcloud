"""Propagate observation support without changing upstream 3D pooling or RNG."""
import torch
from torch import nn
from torch.nn import functional as F
from types import MethodType

from .phase4_methods import REDESIGN_POOL_METHODS

VISUAL_MEAN_METHODS = {
    "b33_mean": "mean",
    "b33_masked_mean": "masked_mean",
    "b33_support_mean": "support_mean",
    "b33_geometry_mean": "geometry_mean",
    "b33_learned_geometry_mean": "geometry_mean",
    "redesign_point_votes": "support_mean",
    "redesign_patch_votes": "unique_camera_patch",
}
POOL_INTERVENTIONS = ("valid_pool", "valid_mask", "valid_both", *REDESIGN_POOL_METHODS, *VISUAL_MEAN_METHODS)
VISUAL_ROUTE_METHODS = ("b25_route_dense", "b25_route_fixed", "b25_route_support")
ROUTE_MASS = "lab_route_mass"
ROUTE_USED = "lab_visual_injected"


def visual_mean(features, inverse, size, support, mode):
    """Keep the visual reduction separate from PTv3's original feature reduction."""
    if mode == "mean":
        weight = torch.ones_like(support)
    elif mode == "masked_mean":
        weight = (support > 0).to(support.dtype)
    else:
        weight = support
    values = features.float().masked_fill(~(weight > 0)[:, None], 0)
    totals = values.new_zeros(size, values.shape[1]).index_add_(0, inverse, values * weight[:, None])
    count = weight.new_zeros(size).index_add_(0, inverse, weight)
    return (totals / count.clamp_min(1)[:, None]).to(features.dtype)


def geometry_weighted_mean(features, inverse, centers, coords, old_mass, strength):
    squared = (coords.float() - centers[inverse].float()).square().sum(-1)
    size = len(centers)
    valid = old_mass > 0
    support = old_mass.new_zeros(size).index_add_(0, inverse, old_mass)
    spacing = old_mass.new_zeros(size).index_add_(0, inverse, squared * old_mass) / support.clamp_min(1e-12)
    normalized = squared / spacing[inverse].clamp_min(1e-8)
    mass = old_mass * (-strength * normalized.clamp_max(8)).exp()
    mass = mass.masked_fill(~valid, 0)
    total = mass.new_zeros(size).index_add_(0, inverse, mass)
    values = features.float().masked_fill(~valid[:, None], 0)
    sums = values.new_zeros(size, values.shape[1]).index_add_(0, inverse, values * mass[:, None])
    return (sums / total.clamp_min(1e-12)[:, None]).to(features.dtype), total


def masked_visual_max(features, inverse, valid, observed):
    # The CSR max backend can leave argmax undefined when every member equals
    # its initialization value. Keep the point CSR path and use the existing
    # inverse indices for visual max, then zero clusters with no observations.
    values = features.masked_fill(~valid[:, None], -torch.inf)
    pooled = features.new_full((len(observed), features.shape[1]), -torch.inf)
    pooled.scatter_reduce_(0, inverse[:, None].expand_as(values), values, reduce="amax")
    return pooled.masked_fill(~observed[:, None], 0)


def assign_patch_votes(data, maps, patch, valid):
    from .redesign import frame_index

    if "unmix3d_offset" in data:
        raise ValueError("Camera-patch pooling requires frame-isolated serialization without Mix3D")
    frames, views, channels, height, width = maps.shape
    offsets = data["offset"].long()
    if len(offsets) != frames:
        raise ValueError("Camera-patch votes require one camera set per serialized frame")
    frame = frame_index(offsets, len(valid))
    camera_ids = torch.arange(views, device=valid.device)
    last = torch.where(valid, camera_ids, -1).amax(dim=1)
    selected = (last >= 0).nonzero(as_tuple=True)[0]
    camera = last[selected]
    x, y = (data["image_coord"][selected, camera] / patch).long().unbind(-1)
    key = ((frame[selected] * views + camera) * height + y) * width + x
    bank = maps.movedim(2, -1).reshape(-1, channels)
    data["lab_patch_lineage"] = (selected, key, bank)
    result = maps.new_zeros(len(valid), channels)
    result[selected] = bank[key]
    return result


def unique_patch_mean(lineage, inverse, clusters):
    rows, key, bank = lineage
    incoming = inverse[rows]
    pairs = torch.unique(torch.stack((incoming, key), dim=1), dim=0)
    rows, key = pairs.unbind(-1)
    votes = bank[key].float()
    totals = votes.new_zeros(clusters, bank.shape[1]).index_add_(0, rows, votes)
    count = rows.new_zeros(clusters).index_add_(0, rows, torch.ones_like(rows))
    return (totals / count.clamp_min(1)[:, None]).to(bank), count, (rows, key, bank)


def validity_pool_forward(self, point):
    if "image_feat" not in point:
        return self.lab_original_forward(point)
    valid = point["lab_image_valid"]
    saved = point.image_feat
    visual_reduce = getattr(self, "lab_visual_reduce", None)
    if self.lab_mask_pool and self.reduce != "max":
        raise ValueError("Validity pooling adapter expects upstream max pooling")
    legacy_max = self.lab_mask_pool and getattr(self, "lab_legacy_visual_csr", False)
    if legacy_max:
        point.image_feat = saved.masked_fill(~valid[:, None], torch.finfo(saved.dtype).min)
    elif visual_reduce is not None or self.lab_mask_pool:
        point.pop("image_feat")
    try:
        result = self.lab_original_forward(point)
    finally:
        point.image_feat = saved
    # Addict recursively copies mappings in upstream Point(Dict(...)).
    # Restore the projection tensor on the copy retained by the decoder too.
    if "pooling_parent" in result:
        result["pooling_parent"]["image_feat"] = saved
    inverse = result["pooling_inverse"].long()
    if visual_reduce == "unique_camera_patch":
        result.image_feat, observed, result["lab_patch_lineage"] = unique_patch_mean(
            point["lab_patch_lineage"], inverse, len(result.feat))
    elif visual_reduce is not None:
        support = point.get("lab_image_support", valid.long())
        observed = support.new_zeros(len(result.feat)).index_add_(0, inverse, support)
        result["lab_image_support"] = observed
        if visual_reduce == "geometry_mean":
            parameter = getattr(self, "lab_geometry_gain", None)
            strength = 1 + parameter.tanh() if parameter is not None else 1.
            mass = point.get("lab_image_mass", valid.float())
            result.image_feat, result["lab_image_mass"] = geometry_weighted_mean(
                saved, inverse, result.coord, point.coord, mass, strength)
        else:
            result.image_feat = visual_mean(saved, inverse, len(result.feat), support, visual_reduce)
    else:
        observed = torch.zeros(len(result.feat), device=valid.device, dtype=torch.int32)
        observed.scatter_reduce_(0, inverse, valid.int(), reduce="amax", include_self=True)
    result["lab_image_valid"] = observed.bool()
    if getattr(self, "lab_route_count", False):
        counts = point.get(ROUTE_MASS)
        if counts is None:
            counts = torch.stack((valid, torch.ones_like(valid)), dim=1).long()
        result[ROUTE_MASS] = counts.new_zeros((len(result.feat), 2)).index_add_(0, inverse, counts)
    if self.lab_mask_pool:
        if legacy_max:
            result.image_feat = result.image_feat.masked_fill(~result["lab_image_valid"][:, None], 0)
        else:
            result.image_feat = masked_visual_max(saved, inverse, valid, result["lab_image_valid"])
        if audit := getattr(self, "_lab_trace_visual", None):
            audit("masked_pool", result.image_feat, result["lab_image_valid"])
    return result


def install_visual_pool(model, api, method):
    pools = unpools = 0
    for layer in model.backbone.modules():
        if isinstance(layer, api.SerializedPooling or ()):
            layer.lab_original_forward = layer.forward
            layer.lab_mask_pool = method in {"valid_pool", "valid_both", "valid_isolated"}
            layer.lab_visual_reduce = VISUAL_MEAN_METHODS.get(method)
            if method == "b33_learned_geometry_mean":
                layer.register_parameter("lab_geometry_gain", nn.Parameter(next(layer.parameters()).new_zeros(())))
            layer.forward = MethodType(validity_pool_forward, layer)
            pools += 1
        elif isinstance(layer, api.SerializedUnpooling):
            if method in REDESIGN_POOL_METHODS:
                layer.forward = MethodType(isolated_unpool_forward, layer)
            elif method in {"valid_mask", "valid_both"}:
                layer.forward = MethodType(validity_unpool_forward, layer)
            unpools += 1
    if (pools, unpools) != (4, 4):
        raise ValueError(f"Expected four pooling/unpooling stages, found {pools}/{unpools}")


def validity_unpool_forward(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    image = self.proj_image_feat(parent["image_feat"])
    image = image.masked_fill(~parent["lab_image_valid"][:, None], 0)
    if audit := getattr(self, "_lab_trace_visual", None):
        audit("post_projection_mask", image, parent["lab_image_valid"])
    parent.feat = parent.feat + point.feat[inverse] + image
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def route_visual_mask(valid, used, counts, *, adaptive, finest):
    if finest:
        return valid & ~used
    if not adaptive:
        return torch.zeros_like(valid)
    observed, total = counts.unbind(-1)
    return valid & ~used & (2 * observed >= total)


def isolated_unpool_forward(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    base = parent.feat + point.feat[inverse]
    valid = parent["lab_image_valid"]
    route = getattr(self, "lab_route_method", None)
    if route and route != "b25_route_dense":
        used = point.get(ROUTE_USED)
        used = used[inverse] if used is not None else torch.zeros_like(valid)
        valid = route_visual_mask(valid, used, parent.get(ROUTE_MASS),
                                  adaptive=route == "b25_route_support", finest=self.lab_route_finest)
        parent[ROUTE_USED] = used | valid
    residual = torch.zeros_like(base)
    selection = parent.image_feat[valid]
    if route and not self.training:
        calls, rows, candidates = self.lab_route_audit
        self.lab_route_audit = (calls + 1, rows + len(selection), candidates + len(valid))
    if len(selection):
        if len(selection) == 1 and self.training:
            # BatchNorm cannot estimate variance from one row. Apply its
            # running statistics without updating them for this case.
            for layer in self.proj_image_feat:
                if isinstance(layer, (nn.BatchNorm1d, nn.SyncBatchNorm)):
                    selection = F.batch_norm(selection, layer.running_mean, layer.running_var,
                                             layer.weight, layer.bias, False, 0., layer.eps)
                else:
                    selection = layer(selection)
        else:
            selection = self.proj_image_feat(selection)
        if hasattr(self, "lab_point_gate"):
            selection = selection * self.lab_point_gate(torch.cat((base[valid], selection), -1))
        residual[valid] = selection.to(residual.dtype)
    if hasattr(self, "lab_missing_token"):
        residual = torch.where(valid[:, None], residual, self.lab_missing_token.to(residual.dtype))
    parent.feat = base + residual
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install_isolated_injection(model, api, treatment=None, decoder=None):
    backbone = model.backbone
    if decoder is None:
        decoder = backbone.dec
        pools = [m for m in backbone.modules() if isinstance(m, api.SerializedPooling)]
        if len(pools) != 4:
            raise ValueError("Expected four DITR pooling stages for visual validity")
        for layer in pools:
            layer.lab_original_forward = layer.forward
            layer.lab_mask_pool = True
            layer.lab_route_count = treatment == "b25_route_support"
            layer.forward = MethodType(validity_pool_forward, layer)
    stages = [m for m in decoder.modules() if isinstance(m, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError("Expected four DITR decoder stages for visual validity")
    for stage, layer in enumerate(stages):
        linear = next(m for m in layer.proj.modules() if isinstance(m, nn.Linear))
        channels = linear.out_features
        if treatment == "point_gate":
            layer.lab_point_gate = nn.Sequential(
                nn.Linear(channels * 2, min(32, channels)), nn.GELU(),
                nn.Linear(min(32, channels), 1), nn.Sigmoid())
        if treatment == "missing_token":
            layer.lab_missing_token = nn.Parameter(linear.weight.new_zeros(channels))
        if treatment in VISUAL_ROUTE_METHODS:
            layer.lab_route_method = treatment
            layer.lab_route_finest = stage == len(stages) - 1
            layer.lab_route_audit = (0, 0, 0)
        layer.forward = MethodType(isolated_unpool_forward, layer)
