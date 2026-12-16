"""B9 纯点部署路径 的安装与接线（本目录自有）。

研究问题
--------
相机不可用时（夜间、故障、隐私场景），模型必须只用点云。此时"什么都不补"够不够？
B33 给出了两种补法：连续细节旁路（逐点 XYZ+强度 -> MLP 残差）与子体素旁路（相对半米格心）。

四臂（唯一变量是"图像不可用时怎么补"）：

    multimodal                有图像（上界参照，不是同条件对照）
    lidar_only                完全不注入图像（朴素部署）
    lidar_only_point_bypass   纯点 + 连续细节旁路（绝对坐标口径）
    lidar_only_subvoxel_bypass纯点 + 子体素旁路（相对半米格心）

三个 lidar_only 臂条件相同，才能回答"补不补、怎么补"。
"""
from types import MethodType

import torch
from torch import nn

try:  # 包方式
    from .unimodal import ContinuousDetail
except ImportError:  # 脚本方式
    from unimodal import ContinuousDetail


ARMS = ("multimodal", "lidar_only", "lidar_only_point_bypass", "lidar_only_subvoxel_bypass")

DETAIL_ARMS = {"lidar_only_point_bypass": False, "lidar_only_subvoxel_bypass": True}


def point_only_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, api, arm, *, point_validity=None):
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    if arm == "multimodal":
        return model                     # 用运行时默认的多模态前向（作为上界参照）

    backbone = model.backbone
    channels = model.seg_head.in_features
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    backbone.img_enc = nn.Identity()
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)

    detail = None
    if arm in DETAIL_ARMS:
        detail = ContinuousDetail(channels, DETAIL_ARMS[arm])
        model.add_module("lab_phase4", detail)

    def forward(self, data):
        point = api.Point(coord=data["coord"], feat=data["feat"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        features = point["feat"]
        if detail is not None:
            offsets = data.get("unmix3d_offset", data["offset"])
            # 真实 DITR 的原始 feat 是 (XYZ, 强度) 四维；mock 里用坐标 + 常数强度重建
            raw = torch.cat((data["coord"].float(),
                             torch.ones(len(data["coord"]), 1, device=data["coord"].device)), dim=1)
            features = features + detail(point["coord"], raw, offsets).to(features.dtype)
        logits = self.seg_head(features)
        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        result["loss"] = (self.criteria(logits, targets) if (targets >= 0).any()
                          else logits.float().sum() * 0)
        return result

    model.forward = MethodType(forward, model)
    return model
