"""F0 无效视觉特征隔离 —— 真实 DITR 接口下的两种组别实现。

两种组别（12 月 `REDESIGN-F0-ISOLATED` 的配对）：

- ``valid_both``（对照）：池化时对图像特征做**有效性掩码池化**，注入前在投影之后再掩掉无效点。
- ``valid_isolated``（候选）：同样的掩码池化，但注入时**无效点完全不进投影层**（残差恒为 0）。

两者共享池化侧改动，唯一差别是解码侧注入方式 —— 这正是要比较的那一个变量。

逐字迁移自 ``origin/codex/redesign-202612-implementation:pointcloud_lab/validity.py``
（2026-12-10）中的 ``visual_mean`` / ``masked_visual_max`` / ``validity_pool_forward`` /
``validity_unpool_forward`` / ``isolated_unpool_forward`` / ``install_visual_pool``。
本文件只保留 F0 需要的两种组别；目标检测/路由/投票等与 F0 无关的分支未迁。
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

TREATMENTS = ("valid_both", "valid_isolated")


def visual_mean(features, inverse, size, support, mode):
    """按支撑度（或掩码/均值）把逐点视觉特征归约到簇上。"""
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


def masked_visual_max(features, inverse, valid, observed):
    """只在有效观测上做 max 池化；完全没有观测的簇置零。"""
    values = features.masked_fill(~valid[:, None], -torch.inf)
    pooled = features.new_full((len(observed), features.shape[1]), -torch.inf)
    pooled.scatter_reduce_(0, inverse[:, None].expand_as(values), values, reduce="amax")
    return pooled.masked_fill(~observed[:, None], 0)


def validity_pool_forward(self, point):
    """有效性掩码池化：图像特征不把无效点的占位值带到簇上。"""
    if "image_feat" not in point:
        return self.lab_original_forward(point)
    valid = point["lab_image_valid"]
    saved = point.image_feat
    if self.reduce != "max":
        raise ValueError("有效性池化要求上游 max 池化")
    point.pop("image_feat")
    try:
        result = self.lab_original_forward(point)
    finally:
        point.image_feat = saved
    # upstream Point 递归复制 mapping，解码器保留的那份也要还原
    if "pooling_parent" in result:
        result["pooling_parent"]["image_feat"] = saved
    inverse = result["pooling_inverse"].long()
    observed = torch.zeros(len(result.feat), device=valid.device, dtype=torch.int32)
    observed.scatter_reduce_(0, inverse, valid.int(), reduce="amax", include_self=True)
    result["lab_image_valid"] = observed.bool()
    result.image_feat = masked_visual_max(saved, inverse, valid, result["lab_image_valid"])
    return result


def validity_unpool_forward(self, point):
    """对照：正常注入图像特征，投影之后再按有效性掩掉（无效点仍然经过投影层）。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    image = self.proj_image_feat(parent["image_feat"])
    image = image.masked_fill(~parent["lab_image_valid"][:, None], 0)
    parent.feat = parent.feat + point.feat[inverse] + image
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def isolated_unpool_forward(self, point):
    """候选：只有有效点进入投影层；无效点残差恒为 0（不参与该层 BN 统计与梯度）。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    base = parent.feat + point.feat[inverse]
    valid = parent["lab_image_valid"]
    residual = torch.zeros_like(base)
    selection = parent.image_feat[valid]
    if len(selection):
        if len(selection) == 1 and self.training:
            # 单行无法估计 BatchNorm 方差：用 running stats 前向，且不更新它们
            for layer in self.proj_image_feat:
                if isinstance(layer, (nn.BatchNorm1d, nn.SyncBatchNorm)):
                    selection = F.batch_norm(selection, layer.running_mean, layer.running_var,
                                             layer.weight, layer.bias, False, 0., layer.eps)
                else:
                    selection = layer(selection)
        else:
            selection = self.proj_image_feat(selection)
        residual[valid] = selection.to(residual.dtype)
    parent.feat = base + residual
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, image_module, treatment):
    """把 F0 组别装到真实 DITR 骨干上（4 级池化 / 4 级反池化）。"""
    if treatment not in TREATMENTS:
        raise ValueError(f"未知组别：{treatment}（可选 {TREATMENTS}）")
    pools = unpools = 0
    for layer in model.backbone.modules():
        if isinstance(layer, image_module.SerializedPooling):
            layer.lab_original_forward = layer.forward
            layer.lab_mask_pool = True
            layer.forward = MethodType(validity_pool_forward, layer)
            pools += 1
        elif isinstance(layer, image_module.SerializedUnpooling):
            layer.forward = MethodType(validity_unpool_forward if treatment == "valid_both"
                                       else isolated_unpool_forward, layer)
            unpools += 1
    if (pools, unpools) != (4, 4):
        raise ValueError(f"期望 4 级池化/反池化，实际 {pools}/{unpools}")
    return treatment
