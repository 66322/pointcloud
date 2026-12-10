"""12 月 SPCD 子块解码：最细粒度视觉注入处的低秩子块残差。

迁移自 ``origin/codex/redesign-202612-mechanisms`` 的 ``pointcloud_lab/subpatch.py``
（提交 269f855，2026-12-09，逐字迁移 ``patch_geometry`` 与 ``SubpatchResidual``）。

研究问题
--------
DITR 在解码器最细一级注入图像特征，但一个点落到哪个 patch 是**硬取整**的：patch 内部的
位置（小数坐标）和该 patch 的**投影深度结构**（深度矩、拟合平面斜率）都被丢掉。
SPCD 用低秩残差把这些信息补回特征：

    系数 = MLP([patch 内容特征, 小数坐标, 投影深度几何])
    残差 = basis(系数)        # rank=32 -> 通道数

三臂（唯一变量是"补什么"）：

    patch      只用 patch 内容特征（对照：不补小数坐标、不补几何）
    geom       内容 + 投影深度几何（不补小数坐标）
    subpatch   内容 + 小数坐标 + 投影深度几何（完整 SPCD）

`patch_geometry` 对每个相机 patch 拟合 z = a·x + b·y（最小二乘，带 1e-3 正则），
并给出深度均值/离散度/覆盖率/极差 —— 全部来自点云自身几何，不需要语义标签。

本文件只依赖 torch；骨干与投影由 ``api`` 注入。
"""
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("i1_spcd_patch", "i1_spcd_geom", "i1_spcd_subpatch")


def frame_index(offsets, count):
    sizes = torch.diff(offsets, prepend=offsets.new_zeros(1))
    return torch.repeat_interleave(torch.arange(len(offsets), device=offsets.device), sizes,
                                   output_size=count)


def patch_geometry(uv, depth, patch_id, patch_size):
    """每个相机 patch 的投影深度矩与正则化深度平面。"""
    _, group, count = torch.unique(patch_id, return_inverse=True, return_counts=True)
    moments = torch.cat((uv, depth[:, None]), dim=1)
    mean = moments.new_zeros(len(count), 3).index_add_(0, group, moments) / count[:, None]
    x, y, z = (moments - mean[group]).unbind(1)
    terms = torch.stack((x.square(), y.square(), x * y, x * z, y * z, z.square()), dim=1)
    xx, yy, xy, xz, yz, zz = (terms.new_zeros(len(count), 6).index_add_(0, group, terms)
                              / count[:, None]).unbind(1)
    xx, yy = xx + 1e-3, yy + 1e-3
    divisor = (xx * yy - xy.square()).clamp_min(1e-6) * mean[:, 2].clamp_min(1.)
    slopes = torch.stack(((yy * xz - xy * yz) / divisor, (xx * yz - xy * xz) / divisor), dim=1)
    maximum = depth.new_full((len(count),), -torch.inf).scatter_reduce_(0, group, depth, reduce="amax")
    minimum = depth.new_full((len(count),), torch.inf).scatter_reduce_(0, group, depth, reduce="amin")
    stats = torch.stack((mean[:, 2].log1p(), zz.clamp_min(0).sqrt().log1p(),
                         count.float().div(patch_size ** 2).log1p(), (maximum - minimum).log1p()), dim=1)
    return torch.cat((stats, slopes.clamp(-4, 4)), dim=1)[group]


class SubpatchResidual(nn.Module):
    def __init__(self, channels, out, *, subpatch, use_geometry, rank=32):
        super().__init__()
        self.subpatch, self.use_geometry = subpatch, use_geometry
        self.content = nn.Linear(channels, 16)
        self.coefficients = nn.Sequential(nn.Linear(24, 64), nn.GELU(), nn.Linear(64, rank))
        self.basis = nn.Linear(rank, out, bias=False)
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)
        nn.init.normal_(self.basis.weight, std=.001)

    def encode(self, data, maps, patch, point_validity):
        depth = data["lab_depth"].float()
        valid = point_validity(data, maps, patch) & depth.isfinite() & (depth > 0)
        offsets = data.get("unmix3d_offset", data["offset"])
        if len(offsets) != len(maps):
            raise ValueError("SPCD 需要每帧一张视觉特征图")
        views, height, width = maps.shape[1], *maps.shape[-2:]
        ids = torch.arange(views, device=maps.device)
        last = torch.where(valid, ids, -1).amax(dim=1)
        rows = (last >= 0).nonzero(as_tuple=True)[0]
        if not len(rows):
            return rows, maps.new_zeros(0, self.basis.in_features)
        camera = last[rows]
        frame = frame_index(offsets.long(), len(last))[rows]
        uv = data["image_coord"][rows, camera].float() / patch
        x, y = uv.long().unbind(1)
        fractional = uv - uv.floor() - .5
        patch_id = ((frame * views + camera) * height + y) * width + x
        geometry = (patch_geometry(fractional, depth[rows, camera], patch_id, patch)
                    if self.use_geometry else uv.new_zeros(len(rows), 6))
        coordinates = fractional if self.subpatch else torch.zeros_like(fractional)
        content = self.content(maps.movedim(2, -1))[frame, camera, y, x]
        return rows, self.coefficients(torch.cat((content, coordinates.to(content),
                                                  geometry.to(content)), dim=1))


def point_only_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, api, arm, *, point_validity, rank=32):
    """纯点骨干 + 最细一级注入处的子块残差。"""
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    backbone = model.backbone
    image_encoder = backbone.img_enc          # 先留住编码器，稍后 img_enc 会被替换成恒等
    channels = model.seg_head.in_features
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    backbone.img_enc = nn.Identity()
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)

    adapter = SubpatchResidual(channels, channels,
                               subpatch=arm == "i1_spcd_subpatch",
                               use_geometry=arm != "i1_spcd_patch", rank=rank)
    model.lab_subpatch = adapter

    def forward(self, data):
        maps, _, patch = api.get_image_feat(image_encoder, data)
        if maps.dim() != 5:
            raise ValueError("SPCD 需要 5 维视觉特征 (B, V, C, H, W)")
        if "lab_depth" not in data:
            # mock 没有真实相机系深度：用坐标范数当 stand-in（README 已注明）
            depth = data["coord"].float().norm(dim=1, keepdim=True)
            data = dict(data, lab_depth=depth.expand(-1, maps.shape[1]).contiguous())

        point = api.Point(coord=data["coord"], feat=data["feat"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        features = point["feat"]

        rows, coefficients = self.lab_subpatch.encode(data, maps, patch, point_validity)
        if len(rows):
            features = features.index_add(0, rows, self.lab_subpatch.basis(coefficients).to(features.dtype))
        logits = self.seg_head(features)

        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        valid = targets >= 0
        result["loss"] = (F.cross_entropy(logits[valid].float(), targets[valid]) if valid.any()
                          else logits.float().sum() * 0)
        result["lab_subpatch_rows"] = float(len(rows))
        return result

    model.forward = MethodType(forward, model)
    return model
