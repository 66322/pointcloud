"""F2：跨模态残差头的梯度隔离 —— 视觉残差该不该把梯度回传给几何分支（迁移自 12 月分支）。

研究问题
--------
晚期融合的一种做法是：点云分支给出**点头部 logits**，再用一个残差头
``head([几何特征, 视觉特征])`` 给出**只作用于可见点**的修正量：

```
logits = point_logits                      # 全部点（同一目标，两臂相同）
logits[visible] = point_logits[visible].detach() + delta   # 修正只加在可见点
```

关键变量是**几何特征是否 detach**：

- ``autonomy_redesign_residual_joint``（对照）：几何特征带梯度 → 残差头的误差会回传进
  点云/几何分支，两个分支联合训练。
- ``autonomy_redesign_residual_isolated``（候选）：几何特征 ``detach()`` → 残差头只能学
  "如何修正"，不能反过来推动几何分支；点分支只由自己的逐点目标驱动。

12 月协议：`REDESIGN-F2-RESIDUAL`，10 轮，
`pairs={autonomy_redesign_residual_isolated: autonomy_redesign_residual_joint}`，
测试条件 `clean / only_front / none`。

本文件只依赖 torch；上游骨干/编码/赋值能力由 ``api`` 注入。
迁移来源：``origin/codex/redesign-202612-implementation:pointcloud_lab/redesign.py`` 的
``residual_logits``（2026-12-10 逐字迁移）。
"""
from types import MethodType

import torch
from torch import nn

ARMS = ("autonomy_redesign_residual_joint", "autonomy_redesign_residual_isolated")


def residual_logits(head, geometry, visual, point_logits, visible, *, isolated):
    """可见点用"点 logits(detach) + 残差头"，其余点保持点 logits。"""
    conditioning = geometry.detach() if isolated else geometry
    delta = head(torch.cat((conditioning[visible], visual[visible]), dim=1))
    logits = point_logits.clone()
    # 点头的逐点目标在两臂完全相同
    logits[visible] = point_logits[visible].detach() + delta.to(point_logits.dtype)
    return logits


def point_only_unpool(self, point):
    """点云侧反池化：不做图像注入（几何分支保持纯点）。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, api, arm, *, point_validity):
    """纯点几何分支 + 视觉残差头；两臂唯一差别是几何特征是否 detach。"""
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    isolated = arm == ARMS[1]
    backbone = model.backbone
    channels = model.seg_head.in_features
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)
    model.lab_residual_head = nn.Sequential(
        nn.Linear(channels * 2, 64), nn.GELU(), nn.Linear(64, model.seg_head.out_features))

    def forward(self, data):
        # 几何分支：纯点骨干（不含图像注入）
        point = api.Point(coord=data["coord"], feat=data["feat"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        geometry = point["feat"]
        point_logits = self.seg_head(geometry)

        # 视觉分支：图像特征按投影取到点上，并标记可见点
        maps, _, patch = api.get_image_feat(self.backbone.img_enc, data)
        valid = point_validity(data, maps, patch)
        inputs = dict(data, image_mask=valid)
        visual = api.assign_image_feat(inputs, maps, patch, self.backbone.missing_feature_embedding)
        visible = valid.any(-1)

        logits = residual_logits(self.lab_residual_head, geometry, visual, point_logits,
                                 visible, isolated=isolated)
        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        loss = (self.criteria(logits, targets) if (targets >= 0).any()
                else logits.float().sum() * 0)
        result["loss"] = loss
        result["lab_visible_points"] = visible.sum().float()
        # 供梯度探针使用：只对"可见点的融合 logits"反传，检验几何分支是否被推动
        result["lab_visible_logits"] = logits[visible]
        return result

    model.forward = MethodType(forward, model)
