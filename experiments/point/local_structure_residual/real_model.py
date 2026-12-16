"""P1 纯点局部结构残差 —— 真实 DITR/PTv3 接口下的实现。

三个组别（12 月 `REDESIGN-P1-LOCAL-STRUCTURE`，全部是**纯点**路径，图像分支被移除）：

| 组别 | 点骨干初始化 | 局部结构残差 |
|---|---|---|
| `b9_fresh_lidar`（对照方法） | **随机初始化**（seed 20261101，PTv3 结构） | 无（纯 PTv3 基线） |
| `ptv3_redesign_pointwise`（实验组 1） | **随机初始化**（同上） | pointwise 几何编码（体素内分数坐标 + 平方和 + 常数） |
| `ptv3_redesign_lss`（实验组 2） | **随机初始化**（同上） | 按帧体素均值中心化的局部结构编码（位移 + log 点数 + 半径） |

初始化依据（原始执行版本 `9c08646`）：

```python
LSS_METHODS = ("ptv3_redesign_pointwise", "ptv3_redesign_lss")
PURE_DETAIL_METHODS = frozenset({..., *LSS_METHODS})
FRESH_POINT_METHODS = frozenset({..., *PURE_DETAIL_METHODS})    # 全为随机初始化
```

`pointcloud_lab/train.py` 对 `FRESH_POINT_METHODS` **不加载** DITR 权重，因此三个组别都是从头训练；
三组之间唯一的结构差异就是是否加局部结构残差、以及 pointwise / lss 的几何口径不同。

机制逐字迁移自 ``origin/codex/redesign-202612-implementation:pointcloud_lab/redesign.py``
的 ``LocalStructureResidual`` / ``frame_index``，以及
``phase4_multimodal.py`` 的 ``point_only_unpool`` / ``lidar_only`` 前向与 ``model_result``。

三组**都不加载**任何预训练权重（原版 `FRESH_POINT_METHODS` 行为），这是历史"仅点云训练"方式。
服务器回执证据：`REDESIGN-P1-LOCAL-STRUCTURE__b9_fresh_lidar_train` 的 provenance 记录
`point_initialization = {"kind": "random", "family": "ptv3", "seed": 20261101}`；
`pointwise` / `lss` 的 provenance 在 2026-12-11 快照时尚未上传（两组仍在运行/待执行），
按同一份代码（`9c08646`）应同为随机初始化，**待该组回执上传后确认**。
（早期迁移误把 FRESH 缩减为只有 `b9_fresh_lidar`，本轮已按原始代码纠正。）
"""
from types import MethodType

import torch
from torch import nn

POINTWISE = "ptv3_redesign_pointwise"
LSS = "ptv3_redesign_lss"
FRESH = "b9_fresh_lidar"
METHODS = (FRESH, POINTWISE, LSS)
LSS_METHODS = (POINTWISE, LSS)
FRESH_POINT_METHODS = METHODS      # 9c08646：PURE_DETAIL_METHODS ⊂ FRESH_POINT_METHODS


def frame_index(offsets, count):
    """把每个点映射到它所属的帧下标（batch 内多帧拼接）。"""
    sizes = torch.diff(offsets, prepend=offsets.new_zeros(1))
    return torch.repeat_interleave(torch.arange(len(offsets), device=offsets.device),
                                   sizes, output_size=count)


class LocalStructureResidual(nn.Module):
    """每帧笛卡尔邻域内的局部几何编码，用体素 scatter 代替全局 KNN。

    最后一层零初始化：训练开始时残差为 0，模型与基线完全相同。
    """

    def __init__(self, channels, *, centered, cell_size=1.0):
        super().__init__()
        self.centered, self.cell_size = centered, cell_size
        self.net = nn.Sequential(nn.Linear(channels + 5, 64), nn.GELU(), nn.Linear(64, channels))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, xyz, offsets):
        xyz = xyz.float()
        grid = torch.floor(xyz / self.cell_size)
        if self.centered:
            frame = frame_index(offsets.long(), len(xyz))
            cells, inverse, counts = torch.unique(
                torch.cat((frame[:, None], grid.long()), dim=1),
                dim=0, return_inverse=True, return_counts=True)
            mean = xyz.new_zeros(len(cells), 3).index_add_(0, inverse, xyz) / counts[:, None]
            displacement = xyz - mean[inverse]
            squared = displacement.square().sum(-1)
            radius = xyz.new_zeros(len(cells)).index_add_(0, inverse, squared) / counts
            geometry = torch.cat((displacement / self.cell_size,
                                  counts[inverse, None].float().log1p(),
                                  radius[inverse, None].clamp_min(1e-8).sqrt() / self.cell_size),
                                 dim=1)
        else:
            # 与 centered 版参数完全相同，仅几何量不同（pointwise 对照）
            fractional = xyz / self.cell_size - grid - .5
            geometry = torch.cat((fractional, fractional.square().sum(-1, keepdim=True),
                                  torch.ones_like(fractional[:, :1])), dim=1)
        return self.net(torch.cat((features, geometry.to(features)), dim=1))


def model_result(model, logits, data, extra_loss=None):
    """与原版一致：训练态返回 loss，评测态返回 seg_logits。"""
    output = {"seg_logits": logits}
    if "segment" in data:
        targets = data["segment"].reshape(-1)
        loss = (model.criteria(logits, targets) if (targets >= 0).any()
                else logits.float().sum() * 0)
        output["loss"] = loss if extra_loss is None else loss + extra_loss
    return output


def point_only_unpool(self, point):
    """纯点解码：去掉图像注入，只保留点特征跳连。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    coarse = self.proj(point)
    parent = self.proj_skip(parent)
    parent.feat = parent.feat + coarse.feat[inverse]
    if self.traceable:
        parent["unpooling_parent"] = coarse
    return parent


def install(model, api, method):
    """把纯点组别装到真实骨干上：移除图像分支 + （可选）局部结构残差。"""
    if method not in METHODS:
        raise ValueError(f"未知组别：{method}（可选 {METHODS}）")
    backbone = model.backbone
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级解码注入，实际 {len(stages)}")
    modules = nn.ModuleDict()
    model.add_module("lab_phase4", modules)
    if method in LSS_METHODS:
        modules["local_structure"] = LocalStructureResidual(
            model.seg_head.in_features, centered=method == LSS)

    def lidar_only(self, data):
        payload = {key: data[key] for key in ("coord", "grid_coord", "feat", "offset")}
        point_features = run_point_backbone(backbone, api.Point, payload).feat
        offsets = data.get("unmix3d_offset", data["offset"])
        if "local_structure" in modules:
            detail = modules["local_structure"](point_features, data["coord"], offsets)
            point_features = point_features + detail.to(point_features.dtype)
        return model_result(self, self.seg_head(point_features), data)

    backbone.img_enc = nn.Identity()
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)
    model.forward = MethodType(lidar_only, model)
    model.lab_treatment = method
    return model


def run_point_backbone(backbone, point_type, data):
    """按 DITR f66d1da 的点云路径跑骨干（无图像赋值边界）。"""
    point = point_type(data)
    point.serialization(order=backbone.order, shuffle_orders=backbone.shuffle_orders)
    point.sparsify()
    point = backbone.enc(backbone.embedding(point))
    return point if backbone.cls_mode else backbone.dec(point)


def load_full_state(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = {key.removeprefix("module."): value for key, value in checkpoint["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    return checkpoint
