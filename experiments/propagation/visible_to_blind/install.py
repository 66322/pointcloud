"""B27/B30/B31 可见→盲区传播的安装与接线（本目录自有）。

接线方式：纯点骨干给出逐点特征与 logits；用投影得到的**可见掩码**决定传播源，
再由传播模块把可见区上下文带到盲区，最后用同一个分割头出 logits。

臂：
    b27_grid_region     区域传播（按空间格聚合）
    b30_geo_soft        边界传播，几何软权重
    b30_sem_soft        边界传播，语义软权重
    b31_online          原型传播（在线类别原型 + 余弦拒止）
    b31_global          原型传播（全局可学习原型）
"""
from types import MethodType

import torch
from torch import nn

from propagation import (BOUNDARY_MODES, PROTOTYPE_MODES, BoundaryPropagation,
                         PrototypePropagation, RegionPropagation)

ARMS = ("b27_grid_region", "b30_geo_soft", "b30_sem_soft", "b31_online", "b31_global")


def point_only_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def build_module(arm, channels, classes):
    if arm == "b27_grid_region":
        return RegionPropagation(channels, cell_size=1.0), "region"
    if arm in BOUNDARY_MODES:
        return BoundaryPropagation(channels, BOUNDARY_MODES[arm]), "boundary"
    if arm in PROTOTYPE_MODES:
        return PrototypePropagation(channels, classes, PROTOTYPE_MODES[arm],
                                    minimum=2, confidence=0.5, similarity=0.25), "prototype"
    raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")


def install(model, api, arm, *, point_validity):
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    backbone = model.backbone
    channels = model.seg_head.in_features
    classes = model.seg_head.out_features
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)
    module, kind = build_module(arm, channels, classes)
    model.lab_propagation = module

    def forward(self, data):
        point = api.Point(coord=data["coord"], feat=data["feat"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        features = point["feat"]
        maps, _, patch = api.get_image_feat(self.backbone.img_enc, data)
        single = maps[0] if maps.dim() == 5 else maps
        visible = point_validity(data, single, patch).any(-1)

        scores = self.seg_head(features).detach() if kind in {"boundary", "prototype"} else None
        if kind == "region":
            features = self.lab_propagation(features, data["coord"], visible)
        elif kind == "boundary":
            result = self.lab_propagation(features, data["coord"], visible, scores=scores)
            features = result[0] if isinstance(result, tuple) else result
        else:
            features = self.lab_propagation(features, visible, scores)

        logits = self.seg_head(features)
        out = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        out["loss"] = (self.criteria(logits, targets) if (targets >= 0).any()
                       else logits.float().sum() * 0)
        out["lab_blind_points"] = (~visible).sum().float()
        return out

    model.forward = MethodType(forward, model)
    return model
