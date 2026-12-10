"""F0：无效视觉特征隔离 —— 本实验的模型代码。

研究问题
--------
DITR 把六路相机的 DINOv2 特征按投影赋到点上，再在解码器跳连处注入。
但一个点在某相机里不可见（落在图像外、被遮挡、无掩码）时，图像特征位是占位值。
直接注入 = 把噪声灌进点特征。

F0 的做法：**注入只在有效观测点上发生**，无效点残差为 0（可选用可学习 missing token）。
对照：``valid_both``（不隔离，直接注入 + 掩码池化）。

本文件只依赖 torch，**不导入 pointcloud_lab**。
上游契约由 ``backends.py`` 提供：模型骨干含 4 个 ``SerializedPooling`` 与 4 个
``SerializedUnpooling``；pool 层有 ``.reduce``，unpool 层有 ``.proj`` / ``.proj_skip`` /
``.proj_image_feat`` / ``.traceable``；点字典含 ``image_feat`` 与 ``lab_image_valid``。

迁移来源：``pointcloud_lab/validity.py`` 的隔离注入部分（2026-12-10 逐字抽出），
演练台账见 ``docs/ACCEPTANCE.md``。
"""
from types import MethodType

import torch
from torch import nn
import torch.nn.functional as F

TREATMENTS = ("valid_isolated", "valid_isolated_gate", "valid_isolated_token", "valid_both")


def point_validity(data, features, patch):
    """点在图像上的有效性：投影坐标有限、落在图像内、``image_mask`` 为真。"""
    uv = data["image_coord"] / patch
    height, width = features.shape[-2:]
    return (data["image_mask"].bool() & torch.isfinite(uv).all(-1)
            & (uv[..., 0] >= 0) & (uv[..., 0] < width)
            & (uv[..., 1] >= 0) & (uv[..., 1] < height))


def masked_visual_max(features, inverse, valid, observed):
    """只在有效观测上做 max 归约；全无观测的簇置零。"""
    values = features.masked_fill(~valid[:, None], -torch.inf)
    pooled = features.new_full((len(observed), features.shape[1]), -torch.inf)
    pooled.scatter_reduce_(0, inverse[:, None].expand_as(values), values, reduce="amax")
    return pooled.masked_fill(~observed[:, None], 0)


def validity_pool_forward(self, point):
    """带有效性掩码的池化：视觉特征与点特征分开归约。"""
    if "image_feat" not in point:
        return self.lab_original_forward(point)
    valid = point["lab_image_valid"]
    saved = point.image_feat
    if self.lab_mask_pool and self.reduce != "max":
        raise ValueError("Validity pooling adapter expects upstream max pooling")
    point.pop("image_feat")          # 原生池化不参与视觉归约
    try:
        result = self.lab_original_forward(point)
    finally:
        point.image_feat = saved    # 可追踪的 skip parent 引用同一对象
    inverse = result["pooling_inverse"].long()
    observed = torch.zeros(len(result.coord), device=valid.device, dtype=torch.int32)
    observed.scatter_reduce_(0, inverse, valid.int(), reduce="amax", include_self=True)
    result["lab_image_valid"] = observed.bool()
    result.image_feat = masked_visual_max(saved, inverse, valid, result["lab_image_valid"])
    return result


def isolated_unpool_forward(self, point):
    """隔离注入：只有有效观测点参与投影变换，无效点残差为零。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    base = parent.feat + point.feat[inverse]
    valid = parent["lab_image_valid"]
    residual = torch.zeros_like(base)
    selection = parent.image_feat[valid]
    if len(selection):
        if len(selection) == 1 and self.training:
            # 单行 BatchNorm 无法估方差：用 running stats 且不更新统计量
            layer = self.proj_image_feat
            if isinstance(layer, (nn.BatchNorm1d, nn.SyncBatchNorm)):
                selection = F.batch_norm(selection, layer.running_mean, layer.running_var,
                                        layer.weight, layer.bias, False, 0., layer.eps)
            else:
                selection = layer(selection)
        else:
            selection = self.proj_image_feat(selection)
        if hasattr(self, "lab_point_gate"):
            selection = selection * self.lab_point_gate(torch.cat((base[valid], selection), -1))
        residual[valid] = selection.to(residual.dtype)
    if hasattr(self, "lab_missing_token"):
        residual = torch.where(valid[:, None], residual, self.lab_missing_token.to(residual.dtype))
    parent.feat = base + residual
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, api, treatment):
    """把 F0 装到 4 级池化/反池化上；层级数不符直接报错，不静默降级。"""
    if treatment not in TREATMENTS:
        raise ValueError(f"未知处理: {treatment}（可选 {TREATMENTS}）")
    if treatment == "valid_both":
        # 对照：不隔离注入，只做掩码池化（走原生 unpool 注入 + 掩码）
        try:
            from .control import install_masked_control
        except ImportError:
            from control import install_masked_control
        install_masked_control(model, api)
        return

    backbone = model.backbone
    decoder = backbone.dec
    pools = [layer for layer in backbone.modules() if isinstance(layer, api.SerializedPooling)]
    if len(pools) != 4:
        raise ValueError(f"期望 4 级 DITR 池化，实际 {len(pools)}")
    for layer in pools:
        layer.lab_original_forward = layer.forward
        layer.lab_mask_pool = True
        layer.forward = MethodType(validity_pool_forward, layer)
    stages = [m for m in decoder.modules() if isinstance(m, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级 DITR 反池化，实际 {len(stages)}")
    for layer in stages:
        linear = next(m for m in layer.proj.modules() if isinstance(m, nn.Linear))
        channels = linear.out_features
        if treatment == "valid_isolated_gate":
            layer.lab_point_gate = nn.Sequential(
                nn.Linear(channels * 2, min(32, channels)), nn.GELU(),
                nn.Linear(min(32, channels), 1), nn.Sigmoid())
        if treatment == "valid_isolated_token":
            layer.lab_missing_token = nn.Parameter(linear.weight.new_zeros(channels))
        layer.forward = MethodType(isolated_unpool_forward, layer)
