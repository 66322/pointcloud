"""M1：退化图像下的外观一致性 —— 2026-12 重设计机制（迁移自 codex 分支）。

研究问题
--------
真实场景里图像会局部退化（运动模糊、失焦）。如果模型只在"清晰图像"上学过，
退化时特征分布就漂移。M1 的做法：训练时把**中心区域**做固定 31×31 高斯模糊，
并要求"模糊图像的特征"在**同一批投影 patch** 上逼近"清晰图像的特征"（一致性正则）。

三个臂（12 月协议 ``pairs``：exposed↔clean，consistency↔exposed）：

=============== ====================================== ================
臂              做什么                                  角色
=============== ====================================== ================
``redesign_blur_clean``      不做模糊（干净图像）                基线
``redesign_blur_exposed``    随机 50% 批次把中心模糊掉            暴露于退化
``redesign_blur_consistency`` 同 exposed + 外观一致性正则（0.25）    候选
=============== ====================================== ================

另有 ``visual_placebo``：保持掩码、坐标与特征多重集不变，只打乱 token 顺序
（``shuffle``）或把每个视角压成均值（``camera_mean``），用来证明"不是任何扰动都会变好"。

本文件只依赖 torch；上游编码/赋值能力由 ``api`` 注入（``get_image_feat`` /
``assign_image_feat`` / ``run_point_backbone`` / ``Point``）。

迁移来源：``origin/codex/redesign-202612-implementation`` 的 ``pointcloud_lab/redesign.py``
（2026-12-10 逐字迁移 ``center_blur`` / ``TokenResidual`` / ``appearance_consistency`` /
``frame_index`` / ``supported_tokens`` / ``visual_placebo``；``install`` 改为使用实验契约）。
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("redesign_blur_clean", "redesign_blur_exposed", "redesign_blur_consistency")
PLACEBO_MODES = ("real", "shuffle", "camera_mean")


def visual_placebo(extract, mode, seed):
    """安慰剂对照：保持掩码/坐标/特征多重集不变，只破坏与点的对应关系。"""
    def wrapped(encoder, data):
        maps, auxiliary, patch = extract(encoder, data)
        if mode == "real":
            return maps, auxiliary, patch
        flat = maps.flatten(-2)
        if mode == "camera_mean":
            flat = flat.float().mean(-1, keepdim=True).to(maps).expand_as(flat)
        else:
            generator = torch.Generator().manual_seed(seed)
            permutation = torch.stack([
                torch.randperm(flat.shape[-1], generator=generator) for _ in range(maps.shape[1])
            ]).to(maps.device)
            flat = flat.gather(-1, permutation[None, :, None].expand_as(flat))
        return flat.reshape_as(maps), auxiliary, patch
    return wrapped


def center_blur(images):
    """对中心区域施加注册的 31×31 高斯模糊（模型空间 RGB）。"""
    height, width = images.shape[-2:]
    region = images[..., height // 4:3 * height // 4, width // 4:3 * width // 4]
    if min(region.shape[-2:]) <= 15:
        raise ValueError("模糊需要中心区域宽于半径 15")
    channels = images.shape[-3]
    coordinates = torch.arange(-15, 16, device=images.device, dtype=torch.float32)
    kernel = (-coordinates.square() / 128).exp()
    kernel = (kernel / kernel.sum()).to(images.dtype)
    views = region.flatten(0, 1)
    horizontal = F.conv2d(F.pad(views, (15, 15, 0, 0), mode="reflect"),
                          kernel.expand(channels, 1, 1, 31), groups=channels)
    blurred = F.conv2d(F.pad(horizontal, (0, 0, 15, 15), mode="reflect"),
                       kernel.reshape(1, 1, 31, 1).expand(channels, 1, 31, 1), groups=channels)
    output = images.clone()
    output[..., height // 4:3 * height // 4, width // 4:3 * width // 4] = blurred.reshape_as(region)
    return output


class TokenResidual(nn.Module):
    """1×1 卷积残差（零初始化）：让一致性正则作用在"可学习的一层"而不是裸特征。"""

    def __init__(self, channels, width=64):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(channels, width, 1), nn.GELU(), nn.Conv2d(width, channels, 1))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, maps):
        return maps + self.project(maps.flatten(0, 1)).reshape_as(maps)


def appearance_consistency(student, target, support):
    """只在对应投影 patch 行上对齐；参考分支不回流梯度。"""
    left = student.movedim(2, -1)[support].float()
    right = target.movedim(2, -1)[support].detach().float()
    return F.smooth_l1_loss(left, right, reduction="sum") / max(1, left.numel())


def frame_index(offsets, count):
    sizes = torch.diff(offsets, prepend=offsets.new_zeros(1))
    return torch.repeat_interleave(torch.arange(len(offsets), device=offsets.device), sizes,
                                   output_size=count)


def supported_tokens(data, maps, patch, point_validity):
    """每个点投影命中的 (帧, 视角, y, x) patch 集合。"""
    valid = point_validity(data, maps, patch)
    offsets = data.get("unmix3d_offset", data["offset"]).long()
    frame = frame_index(offsets, len(valid))
    if len(offsets) != len(maps):
        raise ValueError("token 一致性要求图像批的 offset 与视角数一致")
    rows, cameras = valid.nonzero(as_tuple=True)
    x, y = (data["image_coord"][rows, cameras] / patch).long().unbind(-1)
    support = torch.zeros((*maps.shape[:2], *maps.shape[-2:]), device=maps.device, dtype=torch.bool)
    support[frame[rows], cameras, y, x] = True
    return support


def install(model, api, arm, *, point_validity, blur_probability=0.5, weight=0.25, seed=20261101):
    """把 M1 装成模型自己的 forward：模糊臂 + 可选一致性正则。"""
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    generator = torch.Generator().manual_seed(seed)
    backbone = model.backbone
    model.lab_token_residual = TokenResidual(backbone.img_enc.output_channels)

    def forward(self, data):
        use_blur = self.training and (data.get("lab_validate_appearance", False)
                                      or torch.rand((), generator=generator).item() < blur_probability)
        use_blur = use_blur and arm != ARMS[0]
        image_data = (dict(data, image_pixels=center_blur(data["image_pixels"]))
                      if use_blur else data)
        with torch.no_grad():
            raw, _, patch = api.get_image_feat(self.backbone.img_enc, image_data)
        maps = self.lab_token_residual(raw)
        inputs = dict(data, image_mask=point_validity(data, maps, patch))
        inputs["image_feat"] = api.assign_image_feat(inputs, maps, patch,
                                                     self.backbone.missing_feature_embedding)
        point = api.run_point_backbone(self.backbone, api.Point, inputs)
        logits = self.seg_head(point.feat)

        extra = None
        if use_blur and arm == ARMS[2]:
            support = supported_tokens(inputs, maps, patch, point_validity)
            with torch.no_grad():
                clean, _, _ = api.get_image_feat(self.backbone.img_enc, data)
                target = self.lab_token_residual(clean)
            extra = weight * appearance_consistency(maps, target, support)

        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        loss = (self.criteria(logits, targets) if (targets >= 0).any()
                else logits.float().sum() * 0)
        result["loss"] = loss if extra is None else loss + extra
        if extra is not None:
            result["lab_appearance_loss"] = extra.detach()
            result["lab_appearance_patches"] = support.sum().detach().float()
        return result

    model.forward = MethodType(forward, model)
