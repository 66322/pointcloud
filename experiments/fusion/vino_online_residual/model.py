"""VINO 在线视觉残差（online visual residual）。

迁移自 ``origin/codex/redesign-202612-implementation`` 的 ``pointcloud_lab/vino_fusion.py``
（提交 4a32aff「Enable matched project VINO fine-tuning with a Batch-6 gate」，2026-12-06），
**逐字迁移 ``OnlineVisualResidual`` 的计算逻辑**；改动只有两处，均为可测性：
  * 图像边长 ``SIZE`` 与视角数改为构造参数（默认 224 / 6，与原实现一致）
  * 编码器由外部注入（原实现内部用 timm 加载 DINOv2 权重）

研究问题
--------
native 点云模型（Volt/PTv3）已经训练好，部署时想利用**实时 RGB** 补充细粒度视觉信息。
VINO 的做法：冻结点云骨干与视觉编码器，只学一个**零初始化投影**，把「该点在各相机里
采样到的视觉 token」加到点特征上。这样起点与 native 完全等价（残差为零），可以安全地在线微调。

两臂（唯一变量是有没有这条在线残差）：

    native_only          只用 native 点特征（对照）
    vino_online_residual 点特征 + 冻结编码器采样的视觉残差（零初始化投影）

**权重加载不在本实验**：``load_visual_encoder`` / ``strict_author_backbone`` 需要 timm 与真实
VINO/DINOv2 权重，属服务器侧；本实验只验证「残差通路真的接到计算图上、真的会更新」。
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("native_only", "vino_online_residual")


class OnlineVisualResidual(nn.Module):
    """冻结视觉编码器 + 零初始化投影，把逐点采样的视觉 token 加到点特征上。"""

    def __init__(self, encoder, width, *, size=224, views=6):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.size, self.views = size, views
        self.project = nn.Linear(encoder.num_features, width, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, points, data):
        rgb, uv, visible = data["lab_rgb"], data["lab_uv"], data["lab_visible"]
        if (rgb.ndim != 5 or rgb.shape[1] != self.views
                or uv.shape != (*visible.shape, 2)
                or visible.shape != (len(points), self.views)
                or len(data["offset"]) != len(rgb)):
            raise ValueError("VINO RGB 输入必须按 native fragment 与帧顺序排列")
        offsets = [0, *data["offset"].tolist()]
        if offsets[-1] != len(points) or any(b <= a for a, b in zip(offsets, offsets[1:])):
            raise ValueError("VINO RGB 源帧 offsets 非法")

        visits = [(b, c, torch.where(visible[a:end, c])[0] + a)
                  for b, (a, end) in enumerate(zip(offsets, offsets[1:])) for c in range(rgb.shape[1])]
        visits = [(b, c, rows) for b, c, rows in visits if len(rows)]
        if not visits:
            # 零相机批次也要让残差留在计算图里（与上游实现一致）
            return points + self.project.weight.sum().to(points.dtype) * 0.

        active = torch.stack([rgb[b, c] for b, c, _ in visits]).float().div(255.)
        mean = active.new_tensor([.485, .456, .406])[None, :, None, None]
        std = active.new_tensor([.229, .224, .225])[None, :, None, None]
        self.encoder.eval()
        with torch.no_grad():
            # 去掉编码器的 prefix token，只保留 patch token（与上游实现一致）
            tokens = torch.cat([self.encoder.forward_features((chunk - mean) / std)
                                [:, self.encoder.num_prefix_tokens:]
                                for chunk in active.split(self.views)])
        side = self.size // 14
        maps = tokens.transpose(1, 2).reshape(len(visits), self.encoder.num_features, side, side)

        total = points.new_zeros((len(points), self.encoder.num_features), dtype=torch.float32)
        count = points.new_zeros((len(points), 1), dtype=torch.float32)
        for grid, (_, camera, rows) in zip(maps, visits, strict=True):
            query = ((uv[rows, camera].float() + .5) * (2. / self.size) - 1.).view(1, 1, -1, 2)
            values = F.grid_sample(grid[None].float(), query, align_corners=False, padding_mode="border")
            total.index_add_(0, rows, values[0, :, 0].T)
            count.index_add_(0, rows, count.new_ones((len(rows), 1)))
        return points + self.project(total / count.clamp_min(1.)).to(points.dtype)


class MockVisualEncoder(nn.Module):
    """mock 视觉编码器：小卷积下采样 + 线性投影，产出 patch token（无真实语义）。"""

    def __init__(self, num_features, *, patch=14, prefix_tokens=1):
        super().__init__()
        self.num_features, self.patch, self.num_prefix_tokens = num_features, patch, prefix_tokens
        self.stem = nn.Conv2d(3, num_features, kernel_size=patch, stride=patch)
        self.prefix = nn.Parameter(torch.zeros(1, prefix_tokens, num_features))

    def forward_features(self, images):
        tokens = self.stem(images).flatten(2).transpose(1, 2)
        return torch.cat((self.prefix.expand(len(tokens), -1, -1), tokens), dim=1)


def point_only_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def _visual_inputs(data, size, views):
    """mock 没有真实 RGB/uv：用合成张量补齐 VINO 需要的四个字段（README 已注明）。"""
    points = len(data["coord"])
    if "lab_rgb" in data:
        return data
    generator = torch.Generator().manual_seed(20261101)
    return dict(data,
                lab_rgb=torch.randint(0, 256, (len(data["offset"]), views, 3, size, size),
                                      generator=generator, dtype=torch.uint8),
                lab_uv=data["image_coord"] * (size / max(1, data["image_pixels"].shape[-1])),
                lab_visible=data["image_mask"].bool()[:, :views])


def install(model, api, arm, *, size=224, views=6, num_features=32):
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    backbone = model.backbone
    channels = model.seg_head.in_features
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    backbone.img_enc = nn.Identity()
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)

    # 对照臂不创建残差模块：保证"没有这条通路"是字面意义上的没有（参数为 0）
    if arm == "vino_online_residual":
        model.lab_vino = OnlineVisualResidual(MockVisualEncoder(num_features), channels,
                                              size=size, views=views)

    def forward(self, data):
        point = api.Point(coord=data["coord"], feat=data["feat"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        features = point["feat"]
        if arm == "vino_online_residual":
            features = self.lab_vino(features, _visual_inputs(data, size, views))
        logits = self.seg_head(features)
        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        valid = targets >= 0
        result["loss"] = (F.cross_entropy(logits[valid].float(), targets[valid]) if valid.any()
                          else logits.float().sum() * 0)
        return result

    model.forward = MethodType(forward, model)
    return model
