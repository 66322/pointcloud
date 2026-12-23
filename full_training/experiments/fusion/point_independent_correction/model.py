"""F 组：点云始终给出完整预测，图像只修正**自己看得到**的点（§6.2 五步）。

研究问题
--------
DITR 把图像特征直接加到每一级解码点特征上：没有图像的点和没有覆盖的区域也会被改写，
历史 F2 净改对 127,255 点，但区域融合在仅前视下锥外 −3.554（`docs/RESEARCH_PLAN.md` §23.5）。
F 组把"点云决策"与"图像证据"拆开：

```
z   = seg_head(纯点解码特征)                     # 全部点都有，编码/解码一起训练
δ   = 修正头(四层 点/图 32+32 拼接 256 -> 64 -> 16)   # 末层零初始化
g   = sigmoid(门控([64 维隐向量, 点头熵(stop-grad), 有效视角数]))  # 偏置初始 0
F   = z + m · g · δ                              # m = 本点自身有效掩码
```

- ``m = 0``（本点没有图像）时 ``F`` 与 ``z`` **逐位相同**，不是"恰好很小"；
- 修正不跨点传播；父格有图不等于子点有图；
- 训练损失 = 全点融合分割损失 + ``weight`` × 全点纯点分割损失，两项均为上游 CE + Lovász
  （``model.criteria``，各权重 1）。``weight`` 默认 0.5，属候选权重，可配置并在配置与 README 标注。

§6.2 五步与本文件的对应
-----------------------
1. 关闭对点解码特征的直接图像加法（4 个 ``SerializedUnpooling`` 的 ``proj_image_feat`` 换恒等、
   ``forward`` 换纯点 unpool），保留完整纯点解码路径得到 ``z``；编码/解码参数一起训练。
2. 从 40/20/10/5 cm 四层（解码器四级输出）取点特征；按原帧与原始点对应取逐点视觉特征
   （``assign_image_feat`` 的最新有效视角语义），父格做**掩码最大池化**、空集合为零；
   各层点/图分别投影到 32 维（**逐行 LayerNorm**，只对有效行投影）；按真实父子索引映回最细层。
3. 四对 32 维拼 256 维 → ``256→64→16`` GELU 修正头得 δ（末层零初始化）；单点 sigmoid 门控
   用 64 维隐向量 + 点头熵（stop-grad）+ 有效视角数，偏置初始 0。**不含**传播/生成/相机掉线增强。
4. 只对 ``m=1`` 的点用 ``z + m·g·δ``；修正后不跨点传播。分片与原始点回填的"先保留纯点概率、
   再按原点自身掩码选择"在 ``evaluate.py`` 实现（十组 TTA 每组同样约束）。
5. 双损失（见上）。分别记录两项原值与加权值（``train.py`` 的 epochs.csv 列）。

上游字段来源（对 DITR f66d1da 快照核对，不猜字段名）
--------------------------------------------------
- 解码通道：``dec_channels=(64,64,128,256)+[512]``，``for s in reversed(range(num_stages-1))``
  → dec 第 0/1/2/3 级输出分别是 40/20/10/5 cm，通道 256/128/64/64；
- ``SerializedPooling`` 在粗层点上写 ``pooling_inverse``（子点 → 父格）与 ``pooling_parent``，
  ``SerializedUnpooling`` 用它们做上采样；``Point`` 全程保留 ``offset``；
- 视觉编码器：作者配置 ``dinov2_frozen=True`` 时 ``img_enc`` 是 ``FrozenDINOv2``
  （**不是 nn.Module**），``get_image_feat`` 返回 ``(B,V,1024,H,W)`` 与 ``patch_size``；
- ``_ditr_base/pipeline.freeze_vision`` 只支持 nn.Module，所以本文件提供兼容两者的冻结/复核。

接口
----
``install(model, api, ...)`` 把 F 装到真实 DITR 骨干（``api`` 为
``pointcept.models.point_transformer_v3.point_transformer_v3m1_image`` 模块）；
``PointIndependentCorrection`` 本身只依赖 torch，``smoke.py`` 用合成层级 Point 在 CPU 上验证。
"""
import importlib
import math
from pathlib import Path
import sys
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

# 解码器四层（粗 → 细）：40 / 20 / 10 / 5 cm。
LEVELS_CM = (40, 20, 10, 5)
LEVEL_NAMES = ("40cm", "20cm", "10cm", "5cm")
IMAGE_CHANNELS = 1024          # DINOv2 ViT-L/14 输出宽度（上游 img_enc.output_channels）
WIDTH = 32                     # 每层点/图各投影到 32 维
HIDDEN = 64                    # 修正头隐层；同时是门控的 64 维输入
VIEWS = 6                      # nuScenes 六路相机（协议固定，不在实现里自适应）
GATE_BINS = 10                 # 门控直方图分箱（evaluate.py 用）


def _v3_masks():
    """V3 公共掩码定义（full_training 根目录显式入 sys.path，避免依赖 cwd）。"""
    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module("experiments.v3.masks")


# ---------------------------------------------------------------- 有效性 / 池化 / 祖先索引
def point_validity(image_coord, image_mask, features, patch_size):
    """逐视角有效掩码（V3）：相机掩码 & 坐标有限 & 落在特征图内。

    与 V3 公共定义 ``experiments.v3.masks.legal_views`` 同一口径；显式要求 5 维视觉特征
    ``(B, V, C, H, W)``（上游 ``get_image_feat`` 契约），不静默接受别的形状。

    - 逐视角判断：掩码关闭的相机即使含 NaN/inf 也只在该列非法，不连坐同点其它有效相机；
    - ``u = coord_x / patch`` 必须在 ``[0, W)``、``v = coord_y / patch`` 必须在 ``[0, H)``；
      u=672、u<0、v=378 等越界视角判非法，(671.99, 377.99) 仍在图内；
    - 返回 (N, V) 布尔，供 F05a 自身修正掩码 ``m = any(-1)`` 与逐票回退共用。
    """
    if features.dim() != 5:
        raise ValueError(f"视觉特征必须是 5 维 (B,V,C,H,W)，实际 {tuple(features.shape)}")
    height, width = features.shape[-2:]
    return _v3_masks().legal_views(image_coord, image_mask.bool(), patch_size,
                                   (int(height), int(width)))


def ticket_common_views(origin_views, rep_views):
    """每票原点/代表点的共同合格视角（逐视角交集）。

    ``origin_views``/``rep_views``: (N, V) 布尔（同一票/同一 TTA 变换下）。返回 (N,) 布尔：
    本点自身在该票是否**可写**——至少有一个视角同时是本点合法且代表点合法。空交集时禁止
    借代表点写入（evaluate 的逐票回退据此改用同一票的点头概率）。
    """
    if origin_views.shape != rep_views.shape or origin_views.dim() != 2:
        raise ValueError(f"origin_views{tuple(origin_views.shape)} 与 rep_views{tuple(rep_views.shape)} "
                         "形状必须一致的 (N,V)")
    return (origin_views.bool() & rep_views.bool()).any(-1)


def masked_max_to_cells(values, valid, cells, size):
    """逐点视觉特征按父格做**掩码最大池化**；没有任何有效子点的格严格为 0。

    ``values``: (N, C) 逐点视觉特征；``valid``: (N,) 本点是否有图；
    ``cells``: (N,) 每个点所属父格索引；``size``: 父格数。
    """
    if values.shape[0] != len(cells) or valid.shape != (len(cells),):
        raise ValueError("掩码池化的点/掩码/父格索引长度不一致")
    # 保持输入 dtype（AMP 下是 fp16）：掩码最大池化只做比较，不需要额外一份 fp32 拷贝
    masked = values.masked_fill(~valid[:, None], -torch.inf)
    pooled = masked.new_full((size, masked.shape[1]), -torch.inf)
    pooled.scatter_reduce_(0, cells[:, None].expand_as(masked), masked, reduce="amax")
    observed = torch.zeros(size, dtype=torch.int32, device=values.device)
    observed.scatter_reduce_(0, cells, valid.to(torch.int32), reduce="amax")
    observed = observed.bool()
    pooled = pooled.masked_fill(~observed[:, None], 0)
    if not bool(torch.isfinite(pooled).all()):
        raise RuntimeError("掩码最大池化产生了非有限值（空集合应已置零）")
    return pooled, observed


def ancestor_cells(inverses, sizes):
    """按真实父子索引把 5 cm 点映到四层（40/20/10/5），并核对索引范围。

    ``inverses``: 编码器 4 次池化的 child→parent 索引（5→10、10→20、20→40、40→80）；
    ``sizes``: 解码器四层（40/20/10/5）的行数。返回 ``[to40, to20, to10, to5]``。
    """
    if len(inverses) != 4:
        raise ValueError(f"需要 4 个池化逆索引，实际 {len(inverses)}")
    fine, n10 = sizes[3], sizes[2]
    n20 = sizes[1]
    if len(inverses[0]) != fine:
        raise RuntimeError(f"5→10 逆索引长度 {len(inverses[0])} 与最细层点数 {fine} 不一致")
    if len(inverses[1]) != n10 or len(inverses[2]) != n20:
        raise RuntimeError("池化逆索引长度与解码层行数不对应（层级顺序假设不成立）")
    to10 = inverses[0].long()
    to20 = inverses[1].long()[to10]
    to40 = inverses[2].long()[to20]
    to5 = torch.arange(fine, device=to10.device, dtype=torch.int64)
    cells = [to40, to20, to10, to5]
    for cell, size in zip(cells, sizes):
        if int(cell.max()) >= size or int(cell.min()) < 0:
            raise RuntimeError(f"祖先索引越界：max={int(cell.max())} size={size}")
    return cells


# ---------------------------------------------------------------- 只对有效行投影
def row_projection(in_channels, width):
    """逐行 LayerNorm + 线性：LayerNorm 是逐样本统计，缺图行不参与任何批统计。"""
    return nn.Sequential(nn.LayerNorm(in_channels), nn.Linear(in_channels, width))


def project_valid_rows(module, values, observed, width):
    """只对 ``observed`` 为真的行投影，其余行严格为 0。

    无有效行时仍把参数留在计算图里（乘 0 后丢弃），避免 DDP 在极端批次上把新投影
    判成未使用参数；数值上该分支输出严格为 0，不产生修正。

    输出固定 **float32**：视觉特征是 DINOv2 的 fp16，投影后再升到 fp32 参与 256 维拼接，
    避免在修正头里混 dtype，也避免为 N×1024 的整张量复制 fp32。
    """
    projected = torch.zeros((values.shape[0], width), dtype=torch.float32,
                            device=values.device)
    rows = observed.nonzero(as_tuple=True)[0]
    if len(rows):
        projected = projected.index_copy(0, rows, module(values[rows]).float())
    else:
        projected = projected + module(values[:1] * 0).float().sum() * 0
    return projected


def point_head_entropy(point_logits):
    """点头概率的归一化熵（[0,1]），**停止梯度**后进入门控。"""
    probabilities = point_logits.float().softmax(-1)
    classes = point_logits.shape[-1]
    entropy = -(probabilities.clamp_min(1e-8).log() * probabilities).sum(-1, keepdim=True)
    return (entropy / math.log(classes)).detach()


# ---------------------------------------------------------------- 修正模块
class PointIndependentCorrection(nn.Module):
    """四层点/图投影 + ``256→64→16`` 修正头 + 单点门控。

    只依赖 torch；真实骨干侧的四层点特征、逐点视觉特征、祖先索引与有效掩码由
    ``install`` 里的前向收集后传进来。``encode`` 返回隐向量与各投影，便于 smoke 检查
    "无效行投影严格为零""形状/参数量"。
    """

    def __init__(self, point_channels, *, image_channels=IMAGE_CHANNELS, width=WIDTH,
                 hidden=HIDDEN, classes=16, views=VIEWS, gradient_cut=False):
        super().__init__()
        if len(point_channels) != len(LEVELS_CM):
            raise ValueError(f"需要 4 层点特征通道，实际 {len(point_channels)}")
        self.views = int(views)
        self.width = int(width)
        # F05a-G：只断开四级点特征 → point_proj 的反向路径；前向逐位不变，保留经 z 的直通梯度。
        self.gradient_cut = bool(gradient_cut)
        self.point_channels = tuple(int(value) for value in point_channels)
        self.point_proj = nn.ModuleList([row_projection(channels, self.width)
                                         for channels in self.point_channels])
        self.image_proj = nn.ModuleList([row_projection(image_channels, self.width)
                                         for _ in LEVELS_CM])
        self.hidden = nn.Linear(len(LEVELS_CM) * 2 * self.width, hidden)
        self.delta = nn.Linear(hidden, int(classes))
        nn.init.zeros_(self.delta.weight)      # 末层零初始化：起点 δ ≡ 0
        nn.init.zeros_(self.delta.bias)
        self.gate = nn.Linear(hidden + 2, 1)   # 隐向量 + 熵 + 有效视角数
        nn.init.zeros_(self.gate.bias)         # 偏置初始 0（起点 g = 0.5）

    def encode(self, level_feats, pooled_images, observed, cells):
        """四层点/图各投 32 维，按祖先索引映回最细层，返回 (隐向量, 各投影)。

        整个修正分支强制 **float32**：视觉特征来自 DINOv2（AMP 下是 fp16），逐行 LayerNorm
        与四层回溯在半精度下会丢尾数；这里用 ``autocast(enabled=False)`` 显式关闭，
        只在最后把修正量 cast 回点 logits 的 dtype。数值影响列入 README「未验证」。
        """
        if len(level_feats) != len(LEVELS_CM) or len(pooled_images) != len(LEVELS_CM):
            raise ValueError("四层点特征/视觉特征数量不是 4")
        # 投影在 AMP 的 dtype 下跑（省显存），投影输出统一升到 fp32 再拼 256 维。
        point_parts = [module(feat.detach() if self.gradient_cut else feat).float()
                       for module, feat in zip(self.point_proj, level_feats)]
        image_parts = [project_valid_rows(module, pooled, observed[index], self.width)
                       for index, (module, pooled)
                       in enumerate(zip(self.image_proj, pooled_images))]
        columns = []
        for index, cell in enumerate(cells):
            columns.append(point_parts[index][cell])
            columns.append(image_parts[index][cell])
        concat = torch.cat(columns, dim=1)
        with torch.autocast(concat.device.type, enabled=False):
            hidden = F.gelu(self.hidden(concat))
        return hidden, {"point": point_parts, "image": image_parts, "concat": concat}
    def forward(self, level_feats, pooled_images, observed, cells, mask, view_counts,
                point_logits):
        """返回 ``(修正量 m·g·δ, δ, g, 投影缓存)``；修正量逐点独立，不跨点传播。"""
        hidden, parts = self.encode(level_feats, pooled_images, observed, cells)
        with torch.autocast(hidden.device.type, enabled=False):
            delta = self.delta(hidden)
            entropy = point_head_entropy(point_logits).to(hidden.dtype)
            views = (view_counts.float() / self.views).clamp(0.0, 1.0).unsqueeze(-1)
            gate = torch.sigmoid(self.gate(torch.cat(
                (hidden, entropy, views.detach().to(hidden.dtype)), dim=1)))
            correction = delta * gate * mask.float().unsqueeze(-1)
        return correction, delta, gate, parts


# ---------------------------------------------------------------- 纯点解码路径
def point_only_unpool(self, point):
    """上游 ``SerializedUnpooling.forward`` 去掉图像加法（不读 ``image_feat``）。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent.feat = parent.feat + point.feat[inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def _run_point_backbone(model, api, data):
    """按上游 ``PointTransformerV3.forward`` 的点云段重放：serialization → embedding → enc → dec。

    收集编码器 4 次池化的 child→parent 逆索引（解码器会把它们从粗层点上 pop 掉，必须先取），
    以及解码器四级输出（40/20/10/5 cm）的点特征。``api.Point`` 指向上游真实 ``Point``。
    """
    backbone = model.backbone
    point = api.Point(data)
    point.serialization(order=backbone.order, shuffle_orders=backbone.shuffle_orders)
    point.sparsify()
    point = backbone.embedding(point)
    inverses = []
    for index, stage in enumerate(backbone.enc):
        point = stage(point)
        if index > 0:
            inverses.append(point["pooling_inverse"].long())
    level_feats = []
    for stage in backbone.dec:
        point = stage(point)
        level_feats.append(point["feat"])
    if len(inverses) != 4 or len(level_feats) != 4:
        raise RuntimeError(f"期望 4 次池化/4 级解码，实际 {len(inverses)}/{len(level_feats)}")
    return level_feats, inverses


def _collect_visual(api, backbone, data, point_count, image_channels, runtime=None):
    """逐点视觉特征与自身有效掩码（m）；只保留真正有效的视角，无效点特征为 0。

    V3：赋值前把无效视角的坐标（NaN/inf/越界）替换成安全值 0 并保持 ``image_mask`` 为假，
    避免上游 ``assign_image_feat`` 在索引前被 NaN/越界坐标破坏；合法视角坐标原样传入。
    """
    if runtime is not None:
        maps, _, patch_size = runtime.get_image_feat(backbone.img_enc, data, api.get_image_feat)
        visual, valid_views, increments = runtime.visual_readout(api.assign_image_feat, data, maps, patch_size, None)
        runtime.increments = increments
        return visual, valid_views.any(-1), valid_views.sum(-1), valid_views
    maps, _, patch_size = api.get_image_feat(backbone.img_enc, data)
    valid_views = point_validity(data["image_coord"], data["image_mask"], maps, patch_size)
    if valid_views.shape[1] != VIEWS:
        raise ValueError(f"协议要求六路相机，实际 {valid_views.shape[1]} 路")
    own = valid_views.any(-1)
    view_counts = valid_views.sum(-1)
    if len(own) != point_count:
        raise RuntimeError(f"视觉特征点数 {len(own)} 与点云 {point_count} 不一致")
    coord = data["image_coord"]
    safe_coord = torch.where(valid_views.unsqueeze(-1) & torch.isfinite(coord),
                             coord, torch.zeros_like(coord))
    # missing=None：无图点严格取 0（不引入可达上游 missing 嵌入），并只让有效视角写入
    visual = api.assign_image_feat(
        dict(data, image_coord=safe_coord, image_mask=valid_views), maps, patch_size, None)
    if visual.shape != (point_count, image_channels):
        raise RuntimeError(f"视觉特征形状异常：{tuple(visual.shape)}")
    return visual, own, view_counts, valid_views


def vision_parameters(encoder):
    """视觉编码器的参数迭代器：兼容 nn.Module 与上游 ``FrozenDINOv2``（不是 nn.Module）。"""
    if isinstance(encoder, nn.Module):
        return encoder.parameters()
    vit = getattr(encoder, "vit", None)
    if not isinstance(vit, nn.Module):
        raise RuntimeError("视觉编码器既不是 nn.Module，也没有 nn.Module 的 .vit（上游版本不符）")
    return vit.parameters()


def vision_encoder(model):
    """取视觉编码器对象本身（``dinov2_frozen=True`` 时是 ``FrozenDINOv2``，不是 nn.Module）。"""
    base = getattr(model, "module", model)
    encoder = getattr(getattr(base, "backbone", None), "img_enc", None)
    if encoder is None:
        raise RuntimeError("上游骨干没有 img_enc（不是 DITR image 版骨干？）")
    return encoder


def frozen_module_train(self, mode=True):
    """保持原注册模块名与权重名，但 train() 不会把冻结编码器切回训练态。"""
    return nn.Module.train(self, False)


def freeze_vision(model):
    """显式冻结视觉编码器，兼容 nn.Module 与 ``FrozenDINOv2``（后者本就不是可训练模块）。

    D0 的 ``_ditr_base/pipeline.freeze_vision`` 只支持 nn.Module，而作者配置
    ``dinov2_frozen=True`` 走的是非 nn.Module 的 ``FrozenDINOv2``；这里两种都处理，
    不改变上游结构。
    """
    encoder = vision_encoder(model)
    if isinstance(encoder, nn.Module):
        encoder.requires_grad_(False)
        encoder.eval()
        encoder.train = MethodType(frozen_module_train, encoder)
    else:
        vit = getattr(encoder, "vit", None)
        if not isinstance(vit, nn.Module):
            raise RuntimeError("视觉编码器不是 nn.Module 且没有 .vit，无法冻结")
        vit.requires_grad_(False)
        vit.eval()
    trainable = sum(parameter.numel() for parameter in vision_parameters(encoder)
                    if parameter.requires_grad)
    if trainable:
        raise RuntimeError(f"冻结后视觉编码器仍有 {trainable} 个可训练参数")
    return {"kind": type(encoder).__name__, "trainable_parameters": trainable,
            "parameters": sum(parameter.numel() for parameter in vision_parameters(encoder)),
            "training": False}


def verify_vision_frozen(model):
    """每个 epoch 的 model.train() 之后复核：编码器仍在 eval 且没有任何可训练参数。"""
    encoder = vision_encoder(model)
    if isinstance(encoder, nn.Module):
        training = bool(encoder.training)
    else:
        vit = getattr(encoder, "vit", None)
        training = True if not isinstance(vit, nn.Module) else bool(vit.training)
    trainable = sum(parameter.numel() for parameter in vision_parameters(encoder)
                    if parameter.requires_grad)
    if training or trainable:
        raise RuntimeError(
            f"冻结失效：img_enc training={training} 可训练参数={trainable}"
            "（model.train() 之后必须保持 eval 且 requires_grad=False）")
    return {"training": False, "trainable_parameters": 0,
            "kind": type(encoder).__name__}


def _pool_visual(visual, own, cells, sizes):
    """四层视觉特征：父格掩码最大池化（空集合为零），最细层用本点特征。"""
    pooled, observed = [], []
    for index, cell in enumerate(cells):
        if index == len(cells) - 1:
            # 最细层：本点视觉特征（无图点由 assign 严格置 0），保持 dtype，不复制整张 fp32
            pooled.append(visual.masked_fill(~own[:, None], 0))
            observed.append(own)
        else:
            value, valid = masked_max_to_cells(visual, own, cell, sizes[index])
            pooled.append(value)
            observed.append(valid)
    return pooled, observed


# ---------------------------------------------------------------- 装载到真实 DITR
def install(model, api, *, loss_weight=0.5, views=VIEWS, width=WIDTH, hidden=HIDDEN,
            image_channels=None, conditions=(), protocol=None):
    """把 F 组装到真实 DITR：纯点解码路径 + 四层视觉收集 + 逐点修正 + 双损失。"""
    loss_weight = float(loss_weight)
    if loss_weight < 0:
        raise ValueError(f"纯点损失权重必须 >= 0，实际 {loss_weight}")
    conditions = tuple(conditions)
    unknown_conditions = set(conditions) - {"F05a-G", "F05a-Z", "P10c", "C0", "I-continuous", "I08a",
                                             "I-layer", "PI", "I+D2", "F07a", "B3", "D2", "I-control", "P-control"}
    if unknown_conditions:
        raise ValueError(f"F05a 入口未接线的条件模块：{sorted(unknown_conditions)}（不静默忽略）")
    if set(conditions) - {"F05a-G"} and protocol is None:
        raise ValueError(f"F05a 条件模块需要完整 V3 协议（未接线调用）：{list(conditions)}")
    gradient_cut = "F05a-G" in conditions
    backbone = model.backbone
    stages = [layer for layer in backbone.dec.modules()
              if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    for layer in stages:
        layer.proj_image_feat = nn.Identity()          # 直接图像加法彻底去掉
        layer.forward = MethodType(point_only_unpool, layer)
    point_channels = tuple(int(layer.proj[0].out_features) for layer in stages)
    if image_channels is None:
        image_channels = int(backbone.img_enc.output_channels)
        if image_channels != IMAGE_CHANNELS:
            raise ValueError(f"F 组按 DINOv2-L 的 {IMAGE_CHANNELS} 维设计，"
                             f"实际 {image_channels} 维（合成数据请显式传 image_channels）")
    image_channels = int(image_channels)
    correction = PointIndependentCorrection(
        point_channels, image_channels=image_channels, width=width, hidden=hidden,
        classes=int(model.seg_head.out_features), views=views, gradient_cut=gradient_cut)
    model.lab_correction = correction
    model.lab_point_loss_weight = loss_weight
    model.lab_image_channels = image_channels
    model.lab_fusion = {
        "levels_cm": list(LEVELS_CM), "level_names": list(LEVEL_NAMES),
        "point_channels": list(point_channels), "image_channels": image_channels,
        "projection_width": int(width), "hidden_width": int(hidden),
        "point_loss_weight": loss_weight, "views": int(views),
        "conditions": list(conditions), "gradient_cut": gradient_cut,
        "point_path": "SerializedUnpooling 去掉 image_feat 加法（proj_image_feat=Identity）",
        "mask": "本点自身有效掩码（image_mask & finite & 图内），父格有图不等于子点有图",
    }

    def forward(self, data):
        level_feats, inverses = _run_point_backbone(self, api, data)
        point_logits = self.seg_head(level_feats[-1])
        point_count = int(len(data["coord"]))
        if level_feats[-1].shape[0] != point_count:
            raise RuntimeError(
                f"最细层解码特征 {level_feats[-1].shape[0]} != 输入点 {point_count}："
                "逐点对应假设不成立，不能按本点掩码修正")
        sizes = [int(feat.shape[0]) for feat in level_feats]
        cells = ancestor_cells(inverses, sizes)
        runtime = getattr(self, "v3_conditions", None)
        visual, own, view_counts, valid_views = _collect_visual(
            api, self.backbone, data, point_count, self.lab_image_channels, runtime)
        pooled, observed = _pool_visual(visual, own, cells, sizes)
        if runtime is not None:
            for level, increment in runtime.increments.items():
                index = LEVEL_NAMES.index(level)
                if index == 3:
                    pooled[index] = pooled[index] + increment.to(pooled[index].dtype)
                else:
                    value, _ = masked_max_to_cells(increment, own, cells[index], sizes[index])
                    pooled[index] = pooled[index] + value.to(pooled[index].dtype)

        correction, delta, gate, _ = self.lab_correction(
            level_feats, pooled, observed, cells, own, view_counts, point_logits)
        if runtime is not None and runtime.reliability_gate is not None:
            gate = runtime.gate(data, valid_views, point_logits, gate)
            correction = delta * gate * own.float().unsqueeze(-1)
        fused_logits = point_logits + correction.to(point_logits.dtype)

        # 锥外硬校验：m=0 的点 F 与 z 逐位相同，argmax 必不可能改变
        changed = fused_logits.detach().argmax(-1) != point_logits.detach().argmax(-1)
        inside = (changed & own).sum()
        outside = (changed & ~own).sum()
        # 只在这里做一次必要的非法写入安全同步；其余统计保持设备标量，交 V3 设备端累加器。
        if bool(outside.detach()):
            raise RuntimeError(f"锥外点被改动 {int(outside.detach())} 个（违反 m=0 约束）")

        result = {
            "seg_logits": fused_logits,
            "point_logits": point_logits,
            "correction_mask": own.detach(),
            # V3：逐视角合法掩码（N,V），供评测逐票回退判断"本点自身在该票是否可写"。
            "correction_views": valid_views.detach(),
            "correction_gate": gate.detach(),
            "lab_corrected_points": inside.detach(),
            "lab_outside_changes": outside.detach(),
            "lab_gate_mean": gate.detach().mean(),
            "lab_valid_points": own.detach().sum().float(),
        }
        for index, (rows, valid) in enumerate(zip(sizes, observed)):
            result[f"lab_layer_rows_{LEVEL_NAMES[index]}"] = torch.as_tensor(
                float(rows), device=fused_logits.device)
            result[f"lab_layer_valid_{LEVEL_NAMES[index]}"] = valid.detach().sum().float()
        if self.training:
            target = data["segment"].reshape(-1)
            fused_loss = self.criteria(fused_logits, target)
            point_loss = self.criteria(point_logits, target)
            loss = fused_loss + self.lab_point_loss_weight * point_loss
            result["loss"] = loss
            result["lab_fused_loss"] = fused_loss.detach()
            result["lab_point_loss"] = point_loss.detach()
            result["lab_point_loss_weighted"] = (
                self.lab_point_loss_weight * point_loss).detach()
        else:
            result["loss"] = fused_logits.new_zeros(())
        return result

    def forward_point_only(self, data):
        """无图直接输出 z：跳过视觉编码与修正分支（结构上与 m=0 的 F 同值）。"""
        runtime = getattr(self, "v3_conditions", None)
        if runtime is not None:
            if self.training:
                raise RuntimeError("V3 point-only shortcut is for evaluation only")
            runtime.start(data)
        level_feats, _ = _run_point_backbone(self, api, data)
        point_logits = self.seg_head(level_feats[-1])
        result = {"seg_logits": point_logits, "point_logits": point_logits,
                  "correction_mask": torch.zeros(len(point_logits), dtype=torch.bool,
                                                 device=point_logits.device)}
        return runtime.finish(result, False) if runtime is not None else result

    model.forward = MethodType(forward, model)
    model.forward_point_only = MethodType(forward_point_only, model)
    if protocol is not None:
        from experiments.v3.host_conditions import install_host_conditions

        install_host_conditions(model, api, protocol, late=True)
    return correction
