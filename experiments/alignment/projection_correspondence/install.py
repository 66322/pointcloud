"""B12 点-图对应搜索的安装与接线（本目录自有）。

把 ``assignment.CorrespondenceAssignment`` 当作"图像特征赋值器"接进模型：
骨干只提供特征图，**取哪儿、取几个锚点、怎么加权**都由本实验决定。

可用臂（不需要深度图的搜索类方法）：
    b12_center             单点坐标（对照）
    b12_anchors_vert       垂直 5 锚点
    b12_anchors_horiz      水平 5 锚点
    b12_anchors_iso        各向同性 5 锚点
    b12_anchors_ring9      环形 9 锚点
    b12_dynamic            锚点偏移可学习
    b12_coarse_to_fine     粗到细两级搜索

（``b13_*`` 遮挡判定需要逐点相机系深度 ``lab_depth``，真实训练由数据管道提供；
mock 后端不构造该字段，因此不在本实验的 mock 臂里。）
"""
from types import MethodType

import torch
from torch import nn

import _runtime as rt
from assignment import SEARCH, CorrespondenceAssignment

ARMS = ("b12_center", "b12_anchors_vert", "b12_anchors_horiz", "b12_anchors_iso",
        "b12_anchors_ring9", "b12_dynamic", "b12_coarse_to_fine")
assert set(ARMS) == set(SEARCH), (set(ARMS) ^ set(SEARCH))


def point_only_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, api, arm, *, channels=None, point_inputs=None):
    """对应搜索作为赋值器；骨干侧不注入图像（对应关系完全由本实验决定）。"""
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    backbone = model.backbone
    channels = channels or model.seg_head.in_features
    point_inputs = point_inputs or model.seg_head.in_features
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    # 保留标准注入路径：赋值结果作为 image_feat 进入骨干，随各级池化/反池化注入
    model.lab_assignment = CorrespondenceAssignment(arm, channels, point_inputs,
                                                    model.seg_head.out_features)

    def forward(self, data):
        maps, _, patch = api.get_image_feat(self.backbone.img_enc, data)
        inputs = dict(data)
        assigned = self.lab_assignment(inputs, maps, patch)
        single = maps[0] if maps.dim() == 5 else maps
        valid = rt.point_validity(data, single, patch).any(-1)
        inputs["image_feat"] = assigned.masked_fill(~valid[:, None], 0)
        inputs["lab_image_valid"] = valid
        point = api.run_point_backbone(self.backbone, api.Point, inputs)
        logits = self.seg_head(point.feat)
        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        result["loss"] = (self.criteria(logits, targets) if (targets >= 0).any()
                          else logits.float().sum() * 0)
        return result

    model.forward = MethodType(forward, model)
    return model
