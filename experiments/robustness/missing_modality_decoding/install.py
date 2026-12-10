"""B19 缺失模态解码 的安装与接线（本目录自有）。

研究问题
--------
某些帧的图像整体缺失（相机故障、夜间、存储损坏）。此时**共用**一个分割头是否吃亏？
AdaMM 类做法是给"缺失帧"一个**不共享**的解码头，并把完整模态头的输出当作教师做蒸馏（SLKD）。

三臂（唯一变量是缺失帧怎么解码）：

    shared          所有帧共用一个头（对照）
    unshared        缺失帧走独立头（`UnsharedMissingDecoder.head_missing`）
    unshared_slkd   缺失帧走独立头 + 从完整头蒸馏（`slkd_loss`，教师 detach）

缺失的模拟方式：把该批的图像置零（投影全部失效），骨干拿到的是 missing 嵌入。
哪些批缺失由种子确定（每 3 批缺 1 批），可复现。
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from missing_decoder import UnsharedMissingDecoder

ARMS = ("shared", "unshared", "unshared_slkd")

MISSING_PERIOD = 3          # 每 3 批缺 1 批
SLKD_WEIGHT = 1.0


def _missing(index):
    return index % MISSING_PERIOD == 0


def install(model, api, arm, *, point_validity):
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    backbone = model.backbone
    channels = model.seg_head.in_features
    classes = model.seg_head.out_features
    decoder = UnsharedMissingDecoder(channels, classes)
    with torch.no_grad():                      # 两个头都从同一个预训练头出发
        decoder.head_full.weight.copy_(model.seg_head.weight)
        decoder.head_full.bias.copy_(model.seg_head.bias)
        decoder.head_missing.weight.copy_(model.seg_head.weight)
        decoder.head_missing.bias.copy_(model.seg_head.bias)
    model.lab_decoder = decoder
    model.lab_batch_index = 0

    def forward(self, data):
        missing = _missing(self.lab_batch_index)
        self.lab_batch_index += 1

        batch = dict(data)
        if missing:                            # 图像整体缺失：全部投影失效
            batch["image_mask"] = torch.zeros_like(data["image_mask"])
            batch["image_pixels"] = torch.zeros_like(data["image_pixels"])

        maps, _, patch = api.get_image_feat(self.backbone.img_enc, batch)
        inputs = dict(batch)
        inputs["image_feat"] = api.assign_image_feat(inputs, maps, patch,
                                                     self.backbone.missing_feature_embedding)
        single = maps[0] if maps.dim() == 5 else maps
        inputs["lab_image_valid"] = point_validity(batch, single, patch).any(-1)
        features = api.run_point_backbone(self.backbone, api.Point, inputs).feat

        if arm == "shared":
            logits = self.seg_head(features)
        else:
            logits = self.lab_decoder(features, is_missing_frame=missing)

        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        valid = targets >= 0
        loss = (F.cross_entropy(logits[valid].float(), targets[valid]) if valid.any()
                else logits.float().sum() * 0)
        if arm == "unshared_slkd" and missing:
            teacher = self.lab_decoder.head_full(features).detach()
            extra = SLKD_WEIGHT * UnsharedMissingDecoder.slkd_loss(logits, teacher)
            loss = loss + extra
            result["lab_slkd_loss"] = extra.detach()
        result["loss"] = loss
        result["lab_frame_missing"] = float(missing)
        return result

    model.forward = MethodType(forward, model)
    return model
