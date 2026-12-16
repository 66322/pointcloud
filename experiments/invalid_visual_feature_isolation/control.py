"""F0 的对照组：``valid_both``（不隔离注入）。

对照组的做法是"掩码池化 + 原生注入后在投影侧再掩一次"：
图像特征仍然经过 ``proj_image_feat`` 投影后才被掩掉无效点，而 F0 是**彻底不让
无效点进入投影**（残差恒 0）。两者的差别正是"无效点是否影响了投影层与后续计算"。

本文件只依赖 torch，不导入 pointcloud_lab。
"""
from types import MethodType

import torch
from torch import nn

try:
    from .model import masked_visual_max
except ImportError:
    from model import masked_visual_max


def validity_unpool_forward(self, point):
    """原生注入 + 投影后掩码（对照）。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    image = self.proj_image_feat(parent.image_feat)
    image = image.masked_fill(~parent["lab_image_valid"][:, None], 0)
    parent.feat = parent.feat + point.feat[inverse] + image
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install_masked_control(model, api):
    """掩码池化 + 投影后掩码注入：与 F0 的唯一差别是"无效点仍进入投影层"。"""
    try:
        from .model import validity_pool_forward
    except ImportError:
        from model import validity_pool_forward

    backbone = model.backbone
    pools = [layer for layer in backbone.modules() if isinstance(layer, api.SerializedPooling)]
    if len(pools) != 4:
        raise ValueError(f"期望 4 级 DITR 池化，实际 {len(pools)}")
    for layer in pools:
        layer.lab_original_forward = layer.forward
        layer.lab_mask_pool = True
        layer.forward = MethodType(validity_pool_forward, layer)
    stages = [m for m in backbone.dec.modules() if isinstance(m, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级 DITR 反池化，实际 {len(stages)}")
    for layer in stages:
        layer.forward = MethodType(validity_unpool_forward, layer)
