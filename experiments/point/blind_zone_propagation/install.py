"""B6 盲区传播的安装与训练接线（本目录自有，不经过 pointcloud_lab 注册表）。

用法：``install(model, api, arm)`` 把 ``branch.BlindZonePropagator`` 接到解码后的逐点特征上，
用"相机可见掩码"作为传播源，把可见区的上下文带到盲区。

臂（来自 branch.py 的 MODES）：
    none                  对照：不传播
    local_knn_prop        局部 kNN 传播
    geom_consistent_prop  几何一致传播
    exact_knn_prop        精确 kNN 传播
    lact_fast_weight      快速权重传播
"""
from types import MethodType

import torch
from torch import nn

from propagation import BlindZonePropagator

ARMS = ("none", "local_knn_prop", "geom_consistent_prop", "exact_knn_prop", "lact_fast_weight")


def point_only_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, api, arm, *, point_validity):
    """纯点骨干 + 盲区传播；可见掩码来自投影（不读取图像特征本身）。"""
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    backbone = model.backbone
    channels = model.seg_head.in_features
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)
    model.lab_propagation = BlindZonePropagator(channels, mode=arm)

    def forward(self, data):
        point = api.Point(coord=data["coord"], feat=data["feat"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        features = point["feat"]
        # 可见掩码只用于决定"从哪些点传播"，不使用图像特征
        maps, _, patch = api.get_image_feat(self.backbone.img_enc, data)
        visible = point_validity(data, maps, patch).any(-1)
        if arm != "none":
            features = self.lab_propagation(features, data["coord"], visible)
        logits = self.seg_head(features)
        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        result["loss"] = (self.criteria(logits, targets) if (targets >= 0).any()
                          else logits.float().sum() * 0)
        result["lab_visible_points"] = visible.sum().float()
        return result

    model.forward = MethodType(forward, model)
