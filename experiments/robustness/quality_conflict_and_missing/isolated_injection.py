"""B18 隔离注入：让图像特征只在有效观测点上生效 —— 独立实验实现。

研究问题：某点在某相机不可见时，图像特征位是占位值。直接注入等于把噪声灌进点特征。
隔离注入的做法是：**只有有效观测点参与投影变换，无效点用零残差（或可学习 missing token）**。

  - `isolated_unpool_forward`：解码头注入时按 `lab_image_valid` 掩码，无效点残差为 0；
    训练态遇到单行 BatchNorm 无法估方差时，用 running stats 且不更新（避免污染统计量）。
  - `install_isolated_injection`：装到 4 级 pooling / unpooling 上；可挂
    `point_gate`（点-图门控）与 `missing_token`（缺失可学习向量）。

与 `decoder/visual_pooling` 的区别：那边改的是**池化归约**（B33），这边改的是**注入路径**（B18）。

**依赖**：只依赖 torch；上游 `api` 参数注入。

迁移来源：`pointcloud_lab/validity.py`（2026-12-10，逐字复制，计算逻辑未改）。
迁移期由 `tests/test_isolated_injection_consistency.py` 守护。
"""
from types import MethodType

import torch
from torch import nn
import torch.nn.functional as F

# B18 的隔离注入复用 B33 的有效池化适配器（真实依赖，不是重复代码）
from experiments.decoder.visual_pooling.hook import validity_pool_forward

def isolated_unpool_forward(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    base = parent.feat + point.feat[inverse]
    valid = parent["lab_image_valid"]
    residual = torch.zeros_like(base)
    selection = parent.image_feat[valid]
    if len(selection):
        if len(selection) == 1 and self.training:
            # BatchNorm cannot estimate variance from one row. Apply its
            # running statistics without updating them for this case.
            for layer in self.proj_image_feat:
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


def install_isolated_injection(model, api, treatment=None, decoder=None):
    backbone = model.backbone
    if decoder is None:
        decoder = backbone.dec
        pools = [m for m in backbone.modules() if isinstance(m, api.SerializedPooling)]
        if len(pools) != 4:
            raise ValueError("Expected four DITR pooling stages for visual validity")
        for layer in pools:
            layer.lab_original_forward = layer.forward
            layer.lab_mask_pool = True
            layer.forward = MethodType(validity_pool_forward, layer)
    stages = [m for m in decoder.modules() if isinstance(m, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError("Expected four DITR decoder stages for visual validity")
    for layer in stages:
        linear = next(m for m in layer.proj.modules() if isinstance(m, nn.Linear))
        channels = linear.out_features
        if treatment == "point_gate":
            layer.lab_point_gate = nn.Sequential(
                nn.Linear(channels * 2, min(32, channels)), nn.GELU(),
                nn.Linear(min(32, channels), 1), nn.Sigmoid())
        if treatment == "missing_token":
            layer.lab_missing_token = nn.Parameter(linear.weight.new_zeros(channels))
        layer.forward = MethodType(isolated_unpool_forward, layer)
