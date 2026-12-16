"""区域视觉融合（regional visual fusion）：把投影观测匹配到有界 3D 区域后再做晚期融合。

迁移自 ``origin/codex/redesign-202612-mechanisms`` 的 ``pointcloud_lab/region_correspondence.py``
（2026-12-09，逐字迁移 ``local_visual_detail`` / ``sibling_mean`` / ``RegionalVisualFusion``）。

研究问题
--------
晚期融合只把"该点自己投影到的那个像素 token"注入点特征。但相邻点往往落在同一块
3D 区域、看到的是同一片纹理：**是否该把同区域其他已观测点的视觉证据也拿来用？**
按什么权重拿（等权 vs 几何亲和度）？

四种区域对应方式（同一模块、同一参数量，唯一变量是"取哪些邻居、怎么加权"）：

    point     用**点特征**当上下文（等容量对照：不给图像语义，只给几何）
    semantic  只用该点自己的图像 token（不给邻居）
    mean      自 token + 同 3D 格内其他已观测点（0.4 m 细格、1.2 m 粗格）**等权平均**
    affinity  同样的候选集，按**点特征与候选特征的余弦亲和度**softmax 加权

本文件只依赖 torch；骨干与投影由 ``api`` 注入。
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("point", "semantic", "mean", "affinity")


def local_visual_detail(maps, patch, sizes_hw=None):
    """掩码 3×3 图像邻域均值的残差（token 级局部细节）。"""
    height, width = maps.shape[-2:]
    flat = maps.flatten(0, 1).float()
    if sizes_hw is None:
        local_mean = F.avg_pool2d(flat, 3, stride=1, padding=1, count_include_pad=False)
    else:
        sizes = sizes_hw.flatten(0, 1)
        y = torch.arange(height, device=maps.device) * patch
        x = torch.arange(width, device=maps.device) * patch
        valid = ((y[None, :, None] < sizes[:, 0, None, None])
                 & (x[None, None, :] < sizes[:, 1, None, None]))[:, None].float()
        means = F.avg_pool2d(flat * valid, 3, stride=1, padding=1)
        support = F.avg_pool2d(valid, 3, stride=1, padding=1)
        local_mean = means / support.clamp_min(1 / 9)
    return (flat - local_mean).reshape_as(maps).to(maps.dtype)


def sibling_mean(feature, xyz, frames, visible, size):
    """同一源帧、同一 3D 格内**其他**已观测点的平均特征（不含自己）；不够 2 个时标记无效。"""
    keys = torch.cat((frames[:, None], (xyz.float() / size).floor().long()), dim=1)
    cells, inverse = torch.unique(keys, dim=0, return_inverse=True)
    active = visible.nonzero(as_tuple=True)[0]
    group = inverse[active]
    values = feature.float()[active]
    totals = values.new_zeros((len(cells), feature.shape[1])).index_add_(0, group, values)
    counts = values.new_zeros(len(cells)).index_add_(0, group, torch.ones_like(group, dtype=values.dtype))
    valid = visible & (counts[inverse] > 1)
    numerator = totals[inverse] - torch.where(visible[:, None], feature.float(), 0.)
    pooled = numerator / (counts[inverse] - 1).clamp_min(1)[:, None]
    return pooled.masked_fill(~valid[:, None], 0).to(feature), valid


class RegionalVisualFusion(nn.Module):
    """等容量的 point / semantic / mean / affinity 区域对应探针 + 仅视觉辅助路径。"""

    def __init__(self, point_width, image_width, classes, hidden=64):
        super().__init__()
        self.geometry = nn.Linear(point_width, hidden)
        self.semantic = nn.Linear(image_width, hidden)
        self.detail = nn.Linear(image_width, hidden)
        self.visual_head = nn.Linear(hidden, classes)
        self.fused_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, classes))

    def forward(self, point, semantic, detail, xyz, offsets, visible, mode, stats=None):
        geom = self.geometry(point)
        semantic = self.semantic(semantic)
        detail = self.detail(detail) if detail is not None else torch.zeros_like(semantic)
        visual_only = self.visual_head(F.gelu(semantic + detail))
        if mode in {"semantic", "point"}:
            context = semantic
        else:
            lengths = offsets.diff(prepend=offsets.new_zeros(1))
            frames = torch.arange(len(offsets), device=xyz.device).repeat_interleave(lengths,
                                                                                    output_size=len(xyz))
            fine, fine_valid = sibling_mean(semantic, xyz, frames, visible, .4)
            coarse, coarse_valid = sibling_mean(semantic, xyz, frames, visible, 1.2)
            candidates = torch.stack((semantic, fine, coarse), dim=1)
            mask = torch.stack((torch.ones_like(visible), fine_valid, coarse_valid), dim=1)
            if mode == "mean":
                weights = mask.float() / mask.sum(dim=1, keepdim=True)
            elif mode == "affinity":
                scores = (F.normalize(geom.float(), dim=1)[:, None]
                          * F.normalize(candidates.float(), dim=2)).sum(dim=2) / .2
                weights = scores.masked_fill(~mask, -torch.inf).softmax(dim=1)
            else:
                raise ValueError(f"未知的区域对应方式：{mode}")
            context = (candidates * weights.to(candidates.dtype)[..., None]).sum(1)
            if stats is not None:
                stats.update(region_fine_points=fine_valid.sum().detach(),
                             region_coarse_points=coarse_valid.sum().detach(),
                             region_max_weight=weights.max(dim=1).values.mean().detach())
        visual = F.gelu(context + detail)
        delta = self.fused_head(torch.cat((geom, visual), dim=1)) + self.visual_head(visual)
        return delta, visual_only


def point_only_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, api, arm, *, point_validity, hidden=64):
    """纯点骨干 + 区域视觉融合残差。"""
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    backbone = model.backbone
    image_encoder = backbone.img_enc                 # 先留住编码器，稍后会被替换成恒等
    channels = model.seg_head.in_features
    classes = model.seg_head.out_features
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    backbone.img_enc = nn.Identity()
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)

    fusion = RegionalVisualFusion(channels, channels, classes, hidden)
    model.lab_region_fusion = fusion

    def forward(self, data):
        maps, _, patch = api.get_image_feat(image_encoder, data)
        single = maps[0] if maps.dim() == 5 else maps
        valid = point_validity(data, single, patch).any(-1)
        assign = dict(data)
        semantic = api.assign_image_feat(assign, single, patch, backbone.missing_feature_embedding)
        detail = api.assign_image_feat(dict(data), local_visual_detail(single, patch), patch)

        point = api.Point(coord=data["coord"], feat=data["feat"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        features = point["feat"]

        # point 臂用点特征当上下文（等容量对照）；其余臂用图像语义
        context_input = features.detach() if arm == "point" else semantic
        stats = {}
        delta, visual_only = self.lab_region_fusion(
            features, context_input, detail, data["coord"],
            data.get("unmix3d_offset", data["offset"]), valid, arm, stats)
        logits = self.seg_head(features) + delta.to(features.dtype)

        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        labels = targets >= 0
        result["loss"] = (F.cross_entropy(logits[labels].float(), targets[labels]) if labels.any()
                          else logits.float().sum() * 0)
        result["lab_region_valid_points"] = valid.sum().float()
        for key, value in stats.items():
            result[f"lab_{key}"] = value
        return result

    model.forward = MethodType(forward, model)
    return model
