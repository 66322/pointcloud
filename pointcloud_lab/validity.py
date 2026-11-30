"""Propagate observation support without changing upstream 3D pooling or RNG."""
import torch
from torch import nn
from torch.nn import functional as F
from types import MethodType


def validity_pool_forward(self, point):
    if "image_feat" not in point:
        return self.lab_original_forward(point)
    valid = point["lab_image_valid"]
    saved = point.image_feat
    if self.lab_mask_pool:
        if self.reduce != "max":
            raise ValueError("Validity pooling adapter expects upstream max pooling")
        # Keep the CUDA reduction input finite, including entirely unobserved
        # clusters. Their output is explicitly zeroed after support propagation.
        point.image_feat = saved.masked_fill(~valid[:, None], torch.finfo(saved.dtype).min)
    try:
        result = self.lab_original_forward(point)
    finally:
        # The traceable skip parent references this same object.
        point.image_feat = saved
    inverse = result["pooling_inverse"].long()
    observed = torch.zeros(len(result.feat), device=valid.device, dtype=torch.int32)
    observed.scatter_reduce_(0, inverse, valid.int(), reduce="amax", include_self=True)
    result["lab_image_valid"] = observed.bool()
    if self.lab_mask_pool:
        result.image_feat = result.image_feat.masked_fill(~observed.bool()[:, None], 0)
    return result


def validity_unpool_forward(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    image = self.proj_image_feat(parent.image_feat)
    image = image.masked_fill(~parent["lab_image_valid"][:, None], 0)
    parent.feat = parent.feat + point.feat[inverse] + image
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def isolated_unpool_forward(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    base = parent.feat + point.feat[inverse]
    valid = parent["lab_image_valid"]
    residual = torch.zeros_like(base)
    selection = parent.image_feat[valid]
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
            layer.forward = MethodType(validity_pool_forward, layer)
    stages = [m for m in decoder.modules() if isinstance(m, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError("Expected four DITR decoder stages for visual validity")
    for layer in stages:
        linear = next(m for m in layer.proj.modules() if isinstance(m, nn.Linear))
        channels = linear.out_features
        if treatment == "point_gate":
            layer.lab_point_gate = nn.Sequential(
                nn.Linear(channels * 2, min(32, channels)), nn.GELU(),
                nn.Linear(min(32, channels), 1), nn.Sigmoid())
        if treatment == "missing_token":
            layer.lab_missing_token = nn.Parameter(linear.weight.new_zeros(channels))
        layer.forward = MethodType(isolated_unpool_forward, layer)
