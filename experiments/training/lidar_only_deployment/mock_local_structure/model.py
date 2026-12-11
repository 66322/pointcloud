"""P1：点云局部结构残差 —— 逐点特征 vs 相对簇中心的局部结构（迁移自 12 月分支）。

研究问题
--------
只给点云时，网络怎么知道"局部形状"？PTv3 的 xCPE 用绝对/相对坐标，但每个点感受到的
仍是自己的位置。本实验给每个点补一份**簇内相对结构**：

- ``ptv3_redesign_pointwise``（对照）：只用**小数坐标**（点在其 1m 体素内的位置）+ 平方范数
  + 常数项，共 5 维，与候选**参数完全同量**；这是刻意的等参数量控制。
- ``ptv3_redesign_lss``（候选）：用**相对簇中心**的位移（3 维）+ 局部点数 log1p（1 维）
  + RMS 半径（1 维），同样 5 维。

两者都过同一个 `Linear(5+ C, 64) → GELU → Linear(64, C)`（零初始化），
所以"参数量相同、只换几何输入"，差异只能来自几何量本身。

12 月协议：`REDESIGN-P1-LOCAL-STRUCTURE`，10 轮，
`pairs={ptv3_redesign_pointwise: b9_fresh_lidar, ptv3_redesign_lss: ptv3_redesign_pointwise}`。

**纯点路径**：`img_enc` 换成恒等、`proj_image_feat` 换成恒等、反池化只走
`proj + proj_skip + 点特征上采样`（不做图像注入）—— 这正是"图像不可用时"的部署形态。

本文件只依赖 torch；上游池化/反池化对象由 `api` 注入。
迁移来源：``origin/codex/redesign-202612-implementation:pointcloud_lab/redesign.py`` 的
``LocalStructureResidual`` 与 ``frame_index``（2026-12-10 逐字迁移）。
"""
from types import MethodType

import torch
from torch import nn

ARMS = ("ptv3_redesign_pointwise", "ptv3_redesign_lss")


def frame_index(offsets, count):
    sizes = torch.diff(offsets, prepend=offsets.new_zeros(1))
    return torch.repeat_interleave(torch.arange(len(offsets), device=offsets.device), sizes,
                                   output_size=count)


class LocalStructureResidual(nn.Module):
    """逐帧笛卡尔邻域（局部 scatter，不做全局 KNN）。"""

    def __init__(self, channels, *, centered, cell_size=1.0):
        super().__init__()
        self.centered, self.cell_size = centered, cell_size
        self.net = nn.Sequential(nn.Linear(channels + 5, 64), nn.GELU(), nn.Linear(64, channels))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, xyz, offsets):
        xyz = xyz.float()
        grid = torch.floor(xyz / self.cell_size)
        if self.centered:
            frame = frame_index(offsets.long(), len(xyz))
            cells, inverse, counts = torch.unique(
                torch.cat((frame[:, None], grid.long()), dim=1),
                dim=0, return_inverse=True, return_counts=True)
            mean = xyz.new_zeros(len(cells), 3).index_add_(0, inverse, xyz) / counts[:, None]
            displacement = xyz - mean[inverse]
            squared = displacement.square().sum(-1)
            radius = xyz.new_zeros(len(cells)).index_add_(0, inverse, squared) / counts
            geometry = torch.cat((displacement / self.cell_size,
                                  counts[inverse, None].float().log1p(),
                                  radius[inverse, None].clamp_min(1e-8).sqrt() / self.cell_size), dim=1)
        else:
            # 等参数量的逐点对照：点在自己的体素内的位置 + 平方范数 + 常数
            fractional = xyz / self.cell_size - grid - .5
            geometry = torch.cat((fractional, fractional.square().sum(-1, keepdim=True),
                                  torch.ones_like(fractional[:, :1])), dim=1)
        return self.net(torch.cat((features, geometry.to(features)), dim=1))


def point_only_unpool(self, point):
    """纯点反池化：不做任何图像注入。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, api, arm, *, cell_size=1.0):
    """纯点路径 + 局部结构残差；两臂参数量相同，只有几何输入不同。"""
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    backbone = model.backbone
    channels = model.seg_head.in_features
    backbone.img_enc = nn.Identity()
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)
    model.lab_local_structure = LocalStructureResidual(channels, centered=arm == ARMS[1],
                                                       cell_size=cell_size)

    def forward(self, data):
        point = api.Point(coord=data["coord"], feat=data["feat"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        features = point["feat"]
        features = features + self.lab_local_structure(features, data["coord"], data["offset"])
        logits = self.seg_head(features)
        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        result["loss"] = (self.criteria(logits, targets) if (targets >= 0).any()
                          else logits.float().sum() * 0)
        return result

    model.forward = MethodType(forward, model)
