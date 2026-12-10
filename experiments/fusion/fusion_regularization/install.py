"""B9 融合正则 的安装与接线（本目录自有）。

研究问题
--------
融合模型除了逐点交叉熵，还该加什么正则？B9 的路径一致性（PathFusion 思路）要求：
**融合预测**不要偏离**纯 3D 预测**太远（KL，纯 3D 侧 detach）。

两臂（唯一变量是训练目标）：

    ce_only           只用逐点交叉熵（对照）
    path_consistency  逐点交叉熵 + 路径一致性正则（权重 0.1）

实现要点：同一批数据跑两遍骨干 —— 一遍带图像特征（融合 logits），一遍把图像投影全部置零
（纯 3D logits，作为 KL 的教师）。两臂的骨干、数据、种子完全相同，差异只能来自目标函数。
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from objectives import PathConsistencyLoss

ARMS = ("ce_only", "path_consistency")

CONSISTENCY_WEIGHT = 0.1


def install(model, api, arm, *, point_validity):
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    consistency = PathConsistencyLoss() if arm == "path_consistency" else None

    def decode(self, maps, patch, data):
        inputs = dict(data)
        inputs["image_feat"] = api.assign_image_feat(inputs, maps, patch,
                                                     self.backbone.missing_feature_embedding)
        single = maps[0] if maps.dim() == 5 else maps
        inputs["lab_image_valid"] = point_validity(data, single, patch).any(-1)
        return api.run_point_backbone(self.backbone, api.Point, inputs).feat

    def forward(self, data):
        maps, _, patch = api.get_image_feat(self.backbone.img_enc, data)
        fused = self.seg_head(decode(self, maps, patch, data))

        result = {"seg_logits": fused}
        targets = data["segment"].reshape(-1)
        valid = targets >= 0
        loss = (F.cross_entropy(fused[valid].float(), targets[valid]) if valid.any()
                else fused.float().sum() * 0)

        if consistency is not None:
            # 纯 3D 辅助路径：同一骨干、图像投影全部置零
            blind = dict(data, image_mask=torch.zeros_like(data["image_mask"]),
                         image_pixels=torch.zeros_like(data["image_pixels"]))
            blind_maps, _, blind_patch = api.get_image_feat(self.backbone.img_enc, blind)
            plain = self.seg_head(decode(self, blind_maps, blind_patch, blind))
            extra = CONSISTENCY_WEIGHT * consistency(fused, plain, valid)
            loss = loss + extra
            result["lab_path_consistency_loss"] = extra.detach()

        result["loss"] = loss
        return result

    model.forward = MethodType(forward, model)
    return model
