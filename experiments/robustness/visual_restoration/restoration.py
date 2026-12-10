"""B35 图像修复与退化补偿 —— 独立实验实现。

研究问题：图像在雨雾/夜间/过曝/运动模糊下退化时，"先修再融"是否优于"直接融"？
三种修复路线：

  - `b35_rgb_restore`：先在 RGB 上做局部中心增亮/对比修正，再提特征（像素域修复）
  - `b35_feature_restore`：不修像素，只对 DINOv2 特征做补偿（特征域修复）
  - `b35_depth_filter`：用点云深度把投影范围外的图像内容过滤掉（不去修，而是排除不可信区域）
另含 `projected_range_keep`（投影范围保持掩码）、`darken_center`（退化模拟，用于配对对照）、
`rgb_squared_error`（修复前后差异度量，防止"修复"把图改成另一张）、`install_restoration` /
`install_dino_skip`（安装与跳过注入）。

**关键对照**：修复必须与"同样的退化但不修复"配对比较，否则无法区分"修复有效"与"退化太轻"。

**依赖**：torch + 共享原语层（`model_result`、`point_validity`）+ 运行时的 `paired_decode`（迁移债 D9）。

迁移来源：`pointcloud_lab/visual_restoration.py`（2026-12-10，逐字复制，计算逻辑未改）。
迁移期由 `tests/test_visual_restoration_consistency.py` 守护。
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

try:  # 脚本方式（experiments/ 在 sys.path）
    from _runtime import point_validity
except ImportError:  # 包方式（仓库根在 sys.path）
    from experiments._runtime import point_validity


def paired_decode(backbone, api, data, maps, patch):
    """把图像特征按投影赋到点上并跑骨干（本实验自带，不再依赖 pointcloud_lab 运行时）。"""
    inputs = dict(data)
    inputs["image_feat"] = api.assign_image_feat(inputs, maps, patch,
                                                 backbone.missing_feature_embedding)
    return api.run_point_backbone(backbone, api.Point, inputs)


def model_result(model, logits, data, extra_loss=None):
    """统一的输出与损失组装（与训练入口的损失口径一致）。"""
    output = {"seg_logits": logits}
    if "segment" in data:
        targets = data["segment"].reshape(-1)
        loss = (model.criteria(logits, targets) if (targets >= 0).any()
                else logits.float().sum() * 0)
        output["loss"] = loss if extra_loss is None else loss + extra_loss
    return output

def darken_center(image):
    """Registered B15 synthetic degradation in ImageNet-normalized space."""
    corrupt = image.clone()
    h, w = image.shape[-2:]
    region = corrupt[..., h // 4:3 * h // 4, w // 4:3 * w // 4]
    black = image.new_tensor([-2.1179, -2.0357, -1.8044])[None, None, :, None, None]
    region.mul_(.25).add_(.75 * black)
    return corrupt


def rgb_squared_error(before, after):
    # The normalized offset cancels. Report RGB in the original [0, 1] scale.
    std = before.new_tensor([.229, .224, .225])[None, None, :, None, None]
    return ((before.float() - after.float()) * std.float()).square().mean()


def projected_range_keep(data, maps, patch, margin_m=1.):
    """Use relative LiDAR range inside a projected token, with no semantic labels."""
    valid = point_validity(data, maps, patch)
    keep = valid.clone()
    xy = data["image_coord"]
    offsets = data.get("unmix3d_offset", data["offset"]).long()
    batch = torch.arange(len(offsets), device=offsets.device).repeat_interleave(
        offsets.diff(prepend=offsets.new_zeros(1)), output_size=len(valid))
    height, width = maps.shape[-2:]
    rows, views = valid.nonzero(as_tuple=True)
    if not len(rows):
        return keep
    x, y = (xy[rows, views].float().clamp_min(0) / patch).long().unbind(-1)
    x, y = x.clamp_max(width - 1), y.clamp_max(height - 1)
    cells = ((batch[rows] * maps.shape[1] + views) * height + y) * width + x
    ranges = data["coord"].float().norm(dim=1)[rows]
    nearest = ranges.new_full((maps.shape[0] * maps.shape[1] * height * width,), float("inf"))
    nearest.scatter_reduce_(0, cells, ranges, reduce="amin")
    keep[rows, views] = ranges <= nearest[cells] + margin_m
    return keep


def point_only_unpool(self, point):
    """不注入图像的纯点反池化。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install_dino_skip(model, api):
    """部署形态：四级都不注入图像（等价于 stagewise injection 全 False）。

    原实现走 ``pointcloud_lab.inference_profile.deploy_path``（共享运行时）；这里用
    ``api`` 原语直接实现同一计算，不再依赖 ``pointcloud_lab``。
    """
    backbone = model.backbone
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)

    def forward(self, data):
        point = api.Point(coord=data["coord"], feat=data["feat"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        return {"seg_logits": self.seg_head(point.feat)}

    model.forward = MethodType(forward, model)


def install_restoration(model, api, method):
    features = method == "b35_feature_restore"
    restore = None
    if method != "b35_depth_filter":
        channels, hidden = (model.backbone.img_enc.output_channels, 16) if features else (3, 16)
        restore = nn.Sequential(nn.Conv2d(channels, hidden, 3, padding=1), nn.GELU(),
                                nn.Conv2d(hidden, channels, 1))
        nn.init.zeros_(restore[-1].weight)
        nn.init.zeros_(restore[-1].bias)
        model.add_module("lab_phase4", restore)

    def forward(self, data):
        clean = data["image"]
        image = darken_center(clean) if self.training else clean
        encoder = self.backbone.img_enc
        extra = None
        if restore is not None and not features:
            image = image + restore(image.flatten(0, 1)).reshape_as(image)
            if self.training:
                extra = .2 * F.l1_loss(image.float(), clean.float())
            elif "lab_synthetic_clean_rgb" in data:
                error = rgb_squared_error(image, data["lab_synthetic_clean_rgb"]).detach()
                previous, count = getattr(encoder, "lab_rgb_restored_error", (0., 0))
                encoder.lab_rgb_restored_error = (previous + error, count + 1)
        maps, _, patch = api.get_image_feat(encoder, dict(data, image=image))
        if features:
            maps = maps + restore(maps.flatten(0, 1)).reshape_as(maps)
            if self.training:
                with torch.no_grad():
                    target, _, _ = api.get_image_feat(encoder, data)
                extra = .2 * F.smooth_l1_loss(maps.float(), target.float())
        elif method == "b35_depth_filter":
            data = dict(data, image_mask=projected_range_keep(data, maps, patch))
        logits = self.seg_head(paired_decode(self.backbone, api, data, maps, patch).feat)
        return model_result(self, logits, data if self.training else {}, extra)

    model.forward = MethodType(forward, model)
