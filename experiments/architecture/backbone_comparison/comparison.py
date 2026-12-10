"""B8 架构与骨干对比：交叉骨干路由 —— 独立实验实现。

研究问题：点云骨干与图像骨干能否**自由组合**？组合后是热插拔还是必须完整重训？

  - 四种交叉组合臂共用**同一个晚期共同头**（`point_projection` + `vision_projection` → 128 维）；
  - 四层解码器的 `proj_image_feat` 替换为恒等、`forward` 换成纯点 unpool（不注入图像）；
  - 方法名以 `b27_` 开头时再挂 `RegionPropagation`（区域传播，B27 与本组交叉）；
  - `_litept_` 系列换用 LitePT-S 点骨干（`load_litept`），通道数 72。

**依赖**：`validate_fusion_layers`（fusion 实验）、`point_only_unpool`（proposal_model）、
`load_litept`（point_backbones）、`RegionPropagation`/`propagate_frames`（propagation 实验）。

⚠️ 安装逻辑需要真实 DITR 骨干与分配器（`api`），本地无数据只能做签名级检查，
真实前向必须在服务器验证。

迁移来源：`pointcloud_lab/phase4_multimodal.py` 的 `install_backbone_comparison`（2026-12-10，逐字复制）。
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from experiments.fusion.structure_and_interaction.fusion import validate_fusion_layers
from pointcloud_lab.proposal_model import point_only_unpool

def install_backbone_comparison(model, api, method, resources):
    """Four-way comparison with one late fusion site and fresh point weights."""
    if "_litept_" in method:
        from pointcloud_lab.point_backbones import load_litept

        image = model.backbone.img_enc
        backbone = nn.Module()
        backbone.img_enc = image
        backbone.point = load_litept(resources)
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
    use_regions = method.startswith("b27_")
    if use_regions:
        from experiments.propagation.visible_to_blind.propagation import (RegionPropagation,
                                                                        propagate_frames)

        model.lab_phase4["regions"] = RegionPropagation(128)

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
        combined = point_feat + image_feat
        if use_regions:
            combined, _ = propagate_frames(self.lab_phase4["regions"], combined, data["coord"], valid,
                                           data.get("unmix3d_offset", data["offset"]))
        return model_result(self, self.seg_head(combined), data)

    model.forward = MethodType(forward, model)
