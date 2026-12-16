"""B35 图像修复与退化补偿 的安装与接线（本目录自有）。

四条臂，共用同一份合成退化（训练时把图像中心变暗），区别只在"怎么应对退化"：

    control             经退化训练，但不做任何修复（直接融）
    b35_rgb_restore     像素域修复：先增亮/对比修正再提特征
    b35_feature_restore 特征域修复：不修像素，只补偿 DINOv2 特征
    b35_depth_filter    不修，而是用点云深度过滤投影范围外的不可信内容

mock 数据没有真实 RGB：用 ``image_pixels`` 的前 3 个通道当"假 RGB"，其余通道当特征图。
这只用于链路验证，README 已注明。
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from restoration import (darken_center, paired_decode, projected_range_keep,
                         rgb_squared_error)

ARMS = ("control", "b35_rgb_restore", "b35_feature_restore", "b35_depth_filter")

RGB_CHANNELS = 3


def darken_feature_center(maps):
    """特征域的合成退化：把中心区域整体压暗（与 RGB 退化同构，但作用在特征上）。"""
    corrupt = maps.clone()
    height, width = maps.shape[-2:]
    region = corrupt[..., height // 4:3 * height // 4, width // 4:3 * width // 4]
    region.mul_(.25)
    return corrupt


def build_restore(channels):
    restore = nn.Sequential(nn.Conv2d(channels, 16, 3, padding=1), nn.GELU(),
                            nn.Conv2d(16, channels, 1))
    nn.init.zeros_(restore[-1].weight)
    nn.init.zeros_(restore[-1].bias)
    return restore


def install(model, api, arm, *, point_validity):
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    features = arm == "b35_feature_restore"
    channels = model.backbone.img_enc.output_channels
    restore = None if arm in {"control", "b35_depth_filter"} else build_restore(channels if features else RGB_CHANNELS)
    if restore is not None:
        model.add_module("lab_phase4", restore)
    # RGB 臂的图像是 3 通道，需要显式投影到骨干期望的特征通道；安装时创建，参数可训练
    adapter = None if features else nn.Conv2d(RGB_CHANNELS, channels, 1)
    if adapter is not None:
        model.add_module("lab_rgb_adapter", adapter)

    def forward(self, data):
        raw = data["image_pixels"]              # mock：(1, V, C, H, W)
        clean = raw if features else raw[..., :RGB_CHANNELS, :, :]
        image = (darken_feature_center(clean) if features else darken_center(clean))             if self.training else clean
        encoder = self.backbone.img_enc
        extra = None
        if restore is not None and not features:
            flat = image.flatten(0, 1)
            image = image + restore(flat).reshape_as(image)
            if self.training:
                extra = .2 * F.l1_loss(image.float(), clean.float())
            elif "lab_synthetic_clean_rgb" in data:
                error = rgb_squared_error(image, data["lab_synthetic_clean_rgb"]).detach()
                previous, count = getattr(encoder, "lab_rgb_restored_error", (0., 0))
                encoder.lab_rgb_restored_error = (previous + error, count + 1)

        if features:
            feeds = image
        else:  # RGB 3 通道 -> 骨干特征通道（逐视角卷积）
            feeds = adapter(image.flatten(0, 1)).reshape(
                image.shape[0], image.shape[1], -1, *image.shape[-2:])
        maps, _, patch = api.get_image_feat(encoder, dict(data, image_pixels=feeds))
        if features and restore is not None:
            maps = maps + restore(maps.flatten(0, 1)).reshape_as(maps)
            if self.training:
                with torch.no_grad():
                    target, _, _ = api.get_image_feat(encoder, data)
                extra = .2 * F.smooth_l1_loss(maps.float(), target.float())
        elif arm == "b35_depth_filter":
            single = maps[0] if maps.dim() == 5 else maps
            data = dict(data, image_mask=projected_range_keep(data, single, patch))

        digits = paired_decode(self.backbone, api, data, maps, patch)
        logits = self.seg_head(digits.feat)
        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        loss = (self.criteria(logits, targets) if (targets >= 0).any()
                else logits.float().sum() * 0)
        result["loss"] = loss if extra is None else loss + extra
        if extra is not None:
            result["lab_restore_loss"] = extra.detach()
        return result

    model.forward = MethodType(forward, model)
    return model
