"""B33 图像特征有效池化（visual pooling）——独立实验实现。

研究问题：DITR 把图像特征在解码器跳连处注入，但多级 max pooling 会**穿过无效投影**
（该点在某相机不可见/落在图像外），把占位值混进池化结果。本机制改为只对"有效观测"
做归约，并提供 mask / mean / 几何加权 / 可学习几何等多种变体。

只依赖 torch，**不导入 `pointcloud_lab`**。上游契约由调用方提供：
  - `model.backbone` 含 4 个 `SerializedPooling`、4 个 `SerializedUnpooling`（DITR 固定结构）
  - pool 层有 `.reduce` 与 `.forward`；unpool 层有 `.proj` / `.proj_skip` /
    `.proj_image_feat` / `.traceable`
  - 点字典需已含 `image_feat` 与 `lab_image_valid`（实验入口写入）

迁移来源：`pointcloud_lab/validity.py`（2026-12-10，计算逻辑未改）。
迁移期由 `tests/test_visual_pooling_consistency.py` 守护与旧实现同口径。

方法名与含义（历史编号保留，便于对照回执）：
  b33_mean                 有效点算术平均
  b33_masked_mean          仅有效点参与（等价 mask 后均值）
  b33_support_mean         以观测支撑度为权
  b33_geometry_mean        以点到池化中心的几何距离衰减为权
  b33_learned_geometry_mean  同上的强度可学习版本
  valid_pool / valid_mask / valid_both  mask 与 unpool 组合的对照
"""
from types import MethodType

import torch
from torch import nn
import torch.nn.functional as F

VISUAL_MEAN_METHODS = {
    "b33_mean": "mean",
    "b33_masked_mean": "masked_mean",
    "b33_support_mean": "support_mean",
    "b33_geometry_mean": "geometry_mean",
    "b33_learned_geometry_mean": "geometry_mean",
}
POOL_INTERVENTIONS = ("valid_pool", "valid_mask", "valid_both", *VISUAL_MEAN_METHODS)


def visual_mean(features, inverse, size, support, mode):
    """把视觉归约与 PTv3 原生的特征归约分开，避免互相污染。"""
    if mode == "mean":
        weight = torch.ones_like(support)
    elif mode == "masked_mean":
        weight = (support > 0).to(support.dtype)
    else:
        weight = support
    values = features.float().masked_fill(~(weight > 0)[:, None], 0)
    totals = values.new_zeros(size, values.shape[1]).index_add_(0, inverse, values * weight[:, None])
    count = weight.new_zeros(size).index_add_(0, inverse, weight)
    return (totals / count.clamp_min(1)[:, None]).to(features.dtype)


def geometry_weighted_mean(features, inverse, centers, coords, old_mass, strength):
    squared = (coords.float() - centers[inverse].float()).square().sum(-1)
    size = len(centers)
    valid = old_mass > 0
    support = old_mass.new_zeros(size).index_add_(0, inverse, old_mass)
    spacing = old_mass.new_zeros(size).index_add_(0, inverse, squared * old_mass) / support.clamp_min(1e-12)
    normalized = squared / spacing[inverse].clamp_min(1e-8)
    mass = old_mass * (-strength * normalized.clamp_max(8)).exp()
    mass = mass.masked_fill(~valid, 0)
    total = mass.new_zeros(size).index_add_(0, inverse, mass)
    values = features.float().masked_fill(~valid[:, None], 0)
    sums = values.new_zeros(size, features.shape[1]).index_add_(0, inverse, values * mass[:, None])
    return (sums / total.clamp_min(1e-12)[:, None]).to(features.dtype), total


def masked_visual_max(features, inverse, valid, observed):
    # CSR max 后端在全等值簇上 argmax 未定义：保留点 CSR 路径，用既有 inverse 做视觉 max，
    # 再把"无任何观测"的簇清零。
    values = features.masked_fill(~valid[:, None], -torch.inf)
    pooled = features.new_full((len(observed), features.shape[1]), -torch.inf)
    pooled.scatter_reduce_(0, inverse[:, None].expand_as(values), values, reduce="amax")
    return pooled.masked_fill(~observed[:, None], 0)


def validity_pool_forward(self, point):
    if "image_feat" not in point:
        return self.lab_original_forward(point)
    valid = point["lab_image_valid"]
    saved = point.image_feat
    visual_reduce = getattr(self, "lab_visual_reduce", None)
    if self.lab_mask_pool and self.reduce != "max":
        raise ValueError("Validity pooling adapter expects upstream max pooling")
    legacy_max = self.lab_mask_pool and getattr(self, "lab_legacy_visual_csr", False)
    if legacy_max:
        point.image_feat = saved.masked_fill(~valid[:, None], torch.finfo(saved.dtype).min)
    elif visual_reduce is not None or self.lab_mask_pool:
        point.pop("image_feat")
    try:
        result = self.lab_original_forward(point)
    finally:
        # traceable skip parent 引用同一个对象
        point.image_feat = saved
    inverse = result["pooling_inverse"].long()
    if visual_reduce is not None:
        support = point.get("lab_image_support", valid.long())
        observed = support.new_zeros(len(result.feat)).index_add_(0, inverse, support)
        result["lab_image_support"] = observed
        if visual_reduce == "geometry_mean":
            parameter = getattr(self, "lab_geometry_gain", None)
            strength = 1 + parameter.tanh() if parameter is not None else 1.
            mass = point.get("lab_image_mass", valid.float())
            result.image_feat, result["lab_image_mass"] = geometry_weighted_mean(
                saved, inverse, result.coord, point.coord, mass, strength)
        else:
            result.image_feat = visual_mean(saved, inverse, len(result.feat), support, visual_reduce)
    else:
        observed = torch.zeros(len(result.feat), device=valid.device, dtype=torch.int32)
        observed.scatter_reduce_(0, inverse, valid.int(), reduce="amax", include_self=True)
    result["lab_image_valid"] = observed.bool()
    if self.lab_mask_pool:
        if legacy_max:
            result.image_feat = result.image_feat.masked_fill(~result["lab_image_valid"][:, None], 0)
        else:
            result.image_feat = masked_visual_max(saved, inverse, valid, result["lab_image_valid"])
        if audit := getattr(self, "_lab_trace_visual", None):
            audit("masked_pool", result.image_feat, result["lab_image_valid"])
    return result


def validity_unpool_forward(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    image = self.proj_image_feat(parent.image_feat)
    image = image.masked_fill(~parent["lab_image_valid"][:, None], 0)
    if audit := getattr(self, "_lab_trace_visual", None):
        audit("post_projection_mask", image, parent["lab_image_valid"])
    parent.feat = parent.feat + point.feat[inverse] + image
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, api, method):
    """把 B33 机制装到 4 级 pooling / unpooling 上；层级数不符直接报错。"""
    pools = unpools = 0
    for layer in model.backbone.modules():
        if isinstance(layer, api.SerializedPooling or ()):
            layer.lab_original_forward = layer.forward
            layer.lab_mask_pool = method in {"valid_pool", "valid_both"}
            layer.lab_visual_reduce = VISUAL_MEAN_METHODS.get(method)
            if method == "b33_learned_geometry_mean":
                layer.register_parameter(
                    "lab_geometry_gain", nn.Parameter(next(layer.parameters()).new_zeros(())))
            layer.forward = MethodType(validity_pool_forward, layer)
            pools += 1
        elif isinstance(layer, api.SerializedUnpooling):
            if method in {"valid_mask", "valid_both"}:
                layer.forward = MethodType(validity_unpool_forward, layer)
            unpools += 1
    if (pools, unpools) != (4, 4):
        raise ValueError(f"Expected four pooling/unpooling stages, found {pools}/{unpools}")
