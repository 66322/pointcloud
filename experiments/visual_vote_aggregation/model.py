"""D1：视角投票聚合 —— 逐点投票 vs 逐 camera-patch 去重投票（迁移自 12 月分支）。

研究问题
--------
把图像特征汇到一个池化簇上时，"投票"按什么单位计？

- ``redesign_point_votes``（对照）：**每个观测点投一票**，权重 = 该点的观测支撑度
  （同一 patch 被多个点命中就重复计数）。
- ``redesign_patch_votes``（候选）：**每个 camera-patch 只投一票**。先取每个点"最后一个
  有效相机"的像素位置，得到 (帧, 相机, y, x) 线性键；池化时对每个簇去重 (簇, 键) 对，
  再对去重后的 patch 特征取平均。

差别在"同一 patch 被很多点踩到时是否被放大"。点密集区域（近距离、地面）会放大逐点投票，
去重投票则让每个真实像素观测等权。

12 月协议：`REDESIGN-D1-VOTES`，10 轮，`pairs={redesign_patch_votes: redesign_point_votes}`，
测试条件 `clean / only_front / none`。

本文件只依赖 torch；上游编码/骨干能力由 ``api`` 注入。
迁移来源：``origin/codex/redesign-202612-implementation`` 的 ``pointcloud_lab/validity.py``
（``assign_patch_votes`` / ``unique_patch_mean`` / ``visual_mean``，2026-12-10 逐字迁移）。
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("redesign_point_votes", "redesign_patch_votes")


def frame_index(offsets, count):
    sizes = torch.diff(offsets, prepend=offsets.new_zeros(1))
    return torch.repeat_interleave(torch.arange(len(offsets), device=offsets.device), sizes,
                                   output_size=count)


def visual_mean(features, inverse, size, support, mode):
    """逐点投票：权重 = 观测支撑度。"""
    weight = support if mode == "support_mean" else (support > 0).to(support.dtype)
    values = features.float().masked_fill(~(weight > 0)[:, None], 0)
    totals = values.new_zeros(size, values.shape[1]).index_add_(0, inverse, values * weight[:, None])
    count = weight.new_zeros(size).index_add_(0, inverse, weight)
    return (totals / count.clamp_min(1)[:, None]).to(features.dtype)


def assign_patch_votes(data, maps, patch, valid, point_validity):
    """给每个点取"最后一个有效相机"的像素键，并记录 patch 特征库供池化去重。"""
    if "unmix3d_offset" in data:
        raise ValueError("相机-patch 投票要求帧隔离序列化（不能用 Mix3D）")
    frames, views, channels, height, width = maps.shape
    offsets = data["offset"].long()
    if len(offsets) != frames:
        raise ValueError("patch 投票要求每帧对应一组相机")
    frame = frame_index(offsets, len(valid))
    camera_ids = torch.arange(views, device=valid.device)
    last = torch.where(valid, camera_ids, -1).amax(dim=1)      # 每个点最后一个有效相机
    selected = (last >= 0).nonzero(as_tuple=True)[0]
    camera = last[selected]
    x, y = (data["image_coord"][selected, camera] / patch).long().unbind(-1)
    key = ((frame[selected] * views + camera) * height + y) * width + x
    bank = maps.movedim(2, -1).reshape(-1, channels)
    data["lab_patch_lineage"] = (selected, key, bank)
    result = maps.new_zeros(len(valid), channels)
    result[selected] = bank[key]
    return result


def unique_patch_mean(lineage, inverse, clusters):
    """对每个簇去重 (簇, patch 键) 对后取平均 —— 每个真实像素观测只投一票。"""
    rows, key, bank = lineage
    incoming = inverse[rows]
    pairs = torch.unique(torch.stack((incoming, key), dim=1), dim=0)
    rows, key = pairs.unbind(-1)
    votes = bank[key].float()
    totals = votes.new_zeros(clusters, bank.shape[1]).index_add_(0, rows, votes)
    count = rows.new_zeros(clusters).index_add_(0, rows, torch.ones_like(rows))
    return (totals / count.clamp_min(1)[:, None]).to(bank), count, (rows, key, bank)


def vote_pool_forward(self, point):
    """池化时按投票单位归约；与 PTv3 原生的特征池化互不干扰。"""
    if "image_feat" not in point:
        return self.lab_original_forward(point)
    valid = point["lab_image_valid"]
    saved = point.image_feat
    if self.reduce != "max":
        raise ValueError("投票聚合要求上游 max 池化")
    point.pop("image_feat")
    try:
        result = self.lab_original_forward(point)
    finally:
        point.image_feat = saved
    inverse = result["pooling_inverse"].long()
    if self.lab_vote_mode == "unique_camera_patch":
        result.image_feat, observed, result["lab_patch_lineage"] = unique_patch_mean(
            point["lab_patch_lineage"], inverse, len(result.feat))
    else:
        support = point.get("lab_image_support", valid.long())
        observed = support.new_zeros(len(result.feat)).index_add_(0, inverse, support)
        result.image_feat = visual_mean(saved, inverse, len(result.feat), support, "support_mean")
        result["lab_image_support"] = observed
    result["lab_image_valid"] = observed.bool()
    return result


def install(model, api, arm, *, point_validity):
    """把 D1 装成模型自己的 forward：先按投票单位赋值/建谱系，再跑骨干与分割头。"""
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    backbone = model.backbone
    pools = [layer for layer in backbone.modules() if isinstance(layer, api.SerializedPooling)]
    if len(pools) != 4:
        raise ValueError(f"期望 4 级池化，实际 {len(pools)}")
    for layer in pools:
        layer.lab_original_forward = layer.forward
        layer.lab_vote_mode = "unique_camera_patch" if arm == ARMS[1] else "support_mean"
        layer.forward = MethodType(vote_pool_forward, layer)

    def forward(self, data):
        maps, _, patch = api.get_image_feat(self.backbone.img_enc, data)
        valid = point_validity(data, maps, patch)
        inputs = dict(data, image_mask=valid)
        if arm == ARMS[1]:
            inputs["image_feat"] = assign_patch_votes(inputs, maps, patch, valid, point_validity)
        else:
            inputs["image_feat"] = api.assign_image_feat(inputs, maps, patch,
                                                         self.backbone.missing_feature_embedding)
            inputs["lab_image_support"] = valid.sum(-1).long()
        point = api.run_point_backbone(self.backbone, api.Point, inputs)
        logits = self.seg_head(point.feat)
        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        result["loss"] = (self.criteria(logits, targets) if (targets >= 0).any()
                          else logits.float().sum() * 0)
        return result

    model.forward = MethodType(forward, model)
