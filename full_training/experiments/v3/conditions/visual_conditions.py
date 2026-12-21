"""V3 视觉侧条件模块（I 支路）与 F04b / PI 可组合入口。

口径来源：``01_八次探索与方法卡.md`` 的「I 的三种接法」、``v3_protocol.json``、
``03_代码改动与验收.md`` §T11 与 E 节。本文件只提供**默认关闭**的纯 PyTorch 模块与
组合入口，不修改旧模型（``experiments/fusion/scale_division/model.py`` 等保持原样），
也不读取标签、类别或任何真值字段；推理时只接收图像 / UV / 有效性 / 冻结 DINO 空间特征。

三类视觉条件（``VISUAL_CONDITIONS``，各两种变体）
-------------------------------------------------
``shallow_rgb``（连续浅层 RGB；块内同值率高时用）
    两层 3×3、步长 2、padding 1 的卷积 3→16→32（GELU），378×672 输入得到
    [B,32,95,168]。按**卷积中心口径**（两次 stride 2 后输出 j 的中心在原图 4j）
    对处理后的连续 UV 双线性回读，不按 14 px 块取整。
    - ``variant="split"``（默认，全量）：拼 [原浅层值 S, S − 3×3 均值 L]（各 32 维，
      共 64 维；L 用复制边界 3×3 均值低通），接 64 维隐层（Linear+GELU），
      末投影 Linear(64→输出宽) **权重与偏置零初始化**。
    - ``variant="copy"``（同宽原值复制首对照，保留全部参数量）：两个槽都填原浅层值
      [S, S]，仍经同一 64 维隐层与同一零末投影；与 split 逐参数同形同量。

``i08a``（DINO 中层频带细节；块内同值率低时用）
    冻结 DINOv2-L/14（24 个 block）第 12、18 个 block（1-based）的空间 token，
    去掉非空间 token 后核实 27×48。每个 block 先 1×1 降到 64 维得 R，再取
    复制边界的 3×3 低通 L 与 R−L，拼成 128 维后经 1×1 压回 64；两层拼 128 维，
    经 64 维隐层与零初始化末投影得同宽增量。
    - ``variant="split"``（默认）：每层频带为 [L, R−L]。
    - ``variant="rr"``（同宽 [R,R] 首对照）：每层两个槽都填原值 R，仍过同一 1×1
      merge 与同一末投影；与 split 参数量逐位相同，只换送入 merge 的张量。
    先比同宽 [R,R]；与多层 H 组合默认只写 5 cm（见 :func:`build_f04b_entry`）。

``hierarchy``（I08a 的分层供给：可见同类碎裂时用）
    末层 block 24 供 40 cm 粗语义，block 12 供 5 cm 细粒度；两级各自 1×1 降到
    64 再零初始化投影回原宽，20/10 cm 不变（调用方不得在其余级注入）。
    - ``variant="hierarchical"``（默认）：粗 24 / 细 12。
    - ``variant="both24"``（首对照）：粗 24 / 细 24，两级投影宽度与参数量一致，
      只把细层输入从 block 12 换成 block 24，用来区分层位匹配与额外宽度。

DINO 空间特征入口
-----------------
:class:`DinoIntermediateTap` 在冻结编码器 ``encoder.vit.blocks[i-1]`` 上挂 forward
hook（一次前向抓取所需全部层，并记录每层实际调用次数），去掉
``vit.num_prefix_tokens`` 个非空间 token，核实 ``(batch, 27*48, channels)``，按
``vit.norm`` 归一化后 reshape 成 ``[batch, channels, 27, 48]``。本机没有 DINO 权重，
测试用等价接口的轻量假编码器验证 hook、前缀去除、27×48 核实与调用次数；真实
DINO 权重前向属于未验证项。

所有增量的零初值等价
--------------------
- 训练开始时末投影权重/偏置为 0 → 增量**严格**为 0；宿主特征 ``h + inc`` 与 ``h``
  逐位相同（``torch.equal``）。
- 不合法行（``valid`` 为假、UV 非有限或不在 ``0<=u<W, 0<=v<H``）输出严格 0，
  不会把边界复制值写进无效点；``(671.99, 377.99)`` 合法，``u=672`` / ``v=378`` 非法。
- 关闭条件（:class:`OffVisualCondition` / ``build_visual_condition()`` 默认）没有
  任何参数、不执行卷积/采样，输出全零张量。

F04b 可组合入口
---------------
:func:`build_f04b_entry` 返回 :class:`F04BEntry`：默认（visual=off）保持现有
F04b ``coarse_semantic_fine_detail`` 的四层计划 ``(upstream, none, none, detail)``；
打开视觉条件后**不改变** F04b 的 40 cm 上游语义与 5 cm 跨块 detail 计划，只登记
哪些层附加哪个视觉增量。5 cm 的视觉增量必须继续受 F04b 跨块分组约束：
:func:`combine_f04b_fine_residual` 只在 F04b 目标行上加视觉增量，非目标行严格保留
原 detail 残差，不构成绕过跨块门控的旁路；:func:`combine_f04b_coarse_features`
用于 40 cm 父格特征上的粗语义增量。

PI 组合开关
-----------
:class:`PIComposition` 组合 P（点侧/几何条件，如 P10c；任意 callable/nn.Module）与
I（本文件视觉条件）。默认两者皆关：不注册子模块、不调用、返回 ``total=None``
（零增量等价）；只开一侧时只调用该侧；两侧都开时输出按结构相加（张量或同键字典）。

边界与不变量
------------
- ``shallow_rgb`` 卷积中心映射：``g = u/4``（原图像素坐标）；``i08a``/``hierarchy``
  的 27×48 粗网格用像素中心口径（与 ``experiments/image/_rgb_base/model.py`` 的
  ``normalize_coords`` 一致）。
- 所有 ``forward`` 只接受图像/特征/UV/有效性，不含标签、类别、框或评测点参数。
- 输出宽度默认 1024（DITR 视觉特征宽度）；可用 ``out_width`` 覆盖用于轻量测试。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# 协议常量（与 v3_protocol.json / 方法卡一致）
# ---------------------------------------------------------------------------
INPUT_HW = (378, 672)
PATCH_SIZE = 14
DINO_GRID = (27, 48)
DINO_CHANNELS = 1024
OUT_WIDTH = 1024
REDUCED_DIM = 64
HIDDEN_DIM = 64

#: 连续浅层 RGB：两层 3×3 / stride 2 / padding 1，3→16→32；64 维隐层。
SHALLOW_MID_CHANNELS = 16
SHALLOW_OUT_CHANNELS = 32
SHALLOW_HIDDEN = 64
SHALLOW_KERNEL = 3
SHALLOW_STRIDE = 2
SHALLOW_PADDING = 1
SHALLOW_TOTAL_STRIDE = SHALLOW_STRIDE * SHALLOW_STRIDE  # 4：两次 stride 2 的累计中心间距
LOWPASS_KERNEL = 3

#: 1-based DINO block 编号。
I08A_BLOCKS = (12, 18)
HIERARCHY_COARSE_BLOCK = 24          # 末层
HIERARCHY_FINE_BLOCK = 12
HIERARCHY_CONTROL_FINE_BLOCK = 24    # both24 首对照：两级均用 24 块

LEVELS_CM = (40, 20, 10, 5)
LEVEL_NAMES = ("40cm", "20cm", "10cm", "5cm")
F04B_TREATMENT = "coarse_semantic_fine_detail"
#: 与 ``experiments/fusion/scale_division/model.py:TREATMENT_PLANS`` 同值（只读参照，不导入旧模型）。
F04B_PLAN = ("upstream", "none", "none", "detail")

OFF = "off"
SHALLOW_RGB = "shallow_rgb"
I08A = "i08a"
HIERARCHY = "hierarchy"
VISUAL_CONDITIONS = (SHALLOW_RGB, I08A, HIERARCHY)
VARIANTS = {
    SHALLOW_RGB: ("split", "copy"),
    I08A: ("split", "rr"),
    HIERARCHY: ("hierarchical", "both24"),
}
DEFAULT_VARIANTS = {
    SHALLOW_RGB: "split",
    I08A: "split",
    HIERARCHY: "hierarchical",
}


# ---------------------------------------------------------------------------
# 小工具：零初始化、低通、坐标与连续采样
# ---------------------------------------------------------------------------
def zero_init_(module: nn.Module) -> nn.Module:
    """把线性/卷积层的权重与偏置都置零（末投影零初始化）。"""
    with torch.no_grad():
        if getattr(module, "weight", None) is not None:
            module.weight.zero_()
        if getattr(module, "bias", None) is not None:
            module.bias.zero_()
    return module


def count_parameters(module: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in module.parameters()))


def lowpass_3x3(features: torch.Tensor, *, padding_mode: str = "replicate") -> torch.Tensor:
    """3×3 归一化均值低通 L（stride 1，默认复制边界），通道与空间尺寸不变。"""
    if features.dim() != 4:
        raise ValueError(f"lowpass_3x3 期望 [B,C,H,W]，实际 {tuple(features.shape)}")
    if padding_mode not in ("replicate", "reflect"):
        raise ValueError(f"低通边界只支持 replicate/reflect，实际 {padding_mode!r}")
    if features.shape[-2] < 2 or features.shape[-1] < 2:
        raise ValueError(f"低通需要空间尺寸 >=2，实际 {tuple(features.shape[-2:])}")
    padded = F.pad(features, (1, 1, 1, 1), mode=padding_mode)
    return F.avg_pool2d(padded, kernel_size=LOWPASS_KERNEL, stride=1)


def conv_output_size(size: int, kernel_size: int = SHALLOW_KERNEL,
                     stride: int = SHALLOW_STRIDE, padding: int = SHALLOW_PADDING) -> int:
    """单层卷积输出尺寸 ``floor((in + 2p - k)/s) + 1``（向上取整口径）。"""
    size = int(size)
    if size <= 0:
        raise ValueError(f"输入尺寸必须为正：{size}")
    return (size + 2 * int(padding) - int(kernel_size)) // int(stride) + 1


def shallow_feature_hw(input_hw: Sequence[int] = INPUT_HW) -> tuple[int, int]:
    """两层连续浅层卷积的输出高宽：378×672 → 189×336 → 95×168。"""
    height, width = (int(input_hw[0]), int(input_hw[1]))
    once = (conv_output_size(height), conv_output_size(width))
    return (conv_output_size(once[0]), conv_output_size(once[1]))


def conv_center_coords(uv: torch.Tensor, feature_hw: Sequence[int],
                       stride: int = SHALLOW_TOTAL_STRIDE) -> torch.Tensor:
    """原像素连续 UV → 卷积中心口径的 ``grid_sample`` 坐标（``align_corners=False``）。

    两次 3×3、步长 2、padding 1 的卷积后，输出栅格 j 的卷积中心落在原图 ``2·(2j)=4j``
    （不是 resize 口径的 ``4j+1.5``）。因此原像素 u 对应特征栅格坐标 ``g = u/stride``；
    ``grid_sample`` 在尺寸 S 的特征图上把归一化坐标 z 映到 ``g=(z+1)/2·S−0.5``，故
    ``z = 2·(g+0.5)/S − 1``。必须用特征图自己的 S（378/4=94.5 而实际有 95 行）。
    """
    if uv.dim() != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv 必须是 [B,N,2]，实际 {tuple(uv.shape)}")
    if not uv.is_floating_point():
        raise ValueError("uv 必须是浮点张量")
    height, width = int(feature_hw[0]), int(feature_hw[1])
    stride = int(stride)
    if height <= 0 or width <= 0 or stride <= 0:
        raise ValueError(f"feature_hw/stride 非法：{feature_hw}/{stride}")
    x = (uv[..., 0] / stride + 0.5) / width * 2.0 - 1.0
    y = (uv[..., 1] / stride + 0.5) / height * 2.0 - 1.0
    return torch.stack((x, y), dim=-1)


def dino_coords(uv: torch.Tensor, input_hw: Sequence[int] = INPUT_HW) -> torch.Tensor:
    """原像素连续 UV → 27×48 粗网格的像素中心口径 ``grid_sample`` 坐标。

    与 ``experiments/image/_rgb_base/model.py:normalize_coords`` 相同：粗 token k 的
    中心在原像素 ``14k+6.5``，``x=2(u+0.5)/W−1``（``align_corners=False``）。
    """
    if uv.dim() != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv 必须是 [B,N,2]，实际 {tuple(uv.shape)}")
    if not uv.is_floating_point():
        raise ValueError("uv 必须是浮点张量")
    height, width = int(input_hw[0]), int(input_hw[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"input_hw 非法：{input_hw}")
    x = (uv[..., 0] + 0.5) / width * 2.0 - 1.0
    y = (uv[..., 1] + 0.5) / height * 2.0 - 1.0
    return torch.stack((x, y), dim=-1)


def legal_uv_mask(uv: torch.Tensor, input_hw: Sequence[int] = INPUT_HW) -> torch.Tensor:
    """V3 合法像素口径：有限且 ``0<=u<W, 0<=v<H``（``u=671.99`` 合法，``u=672`` 非法）。"""
    if uv.dim() != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv 必须是 [B,N,2]，实际 {tuple(uv.shape)}")
    if not uv.is_floating_point():
        raise ValueError("uv 必须是浮点张量")
    height, width = int(input_hw[0]), int(input_hw[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"input_hw 非法：{input_hw}")
    finite = torch.isfinite(uv).all(dim=-1)
    inside = ((uv[..., 0] >= 0) & (uv[..., 0] < width)
              & (uv[..., 1] >= 0) & (uv[..., 1] < height))
    return finite & inside


def _row_mask(uv: torch.Tensor, valid: torch.Tensor | None,
              input_hw: Sequence[int]) -> torch.Tensor:
    """逐行有效掩码 = 合法 UV ∧ 调用方给定的合法/可见掩码（默认全真）。"""
    mask = legal_uv_mask(uv, input_hw)
    if valid is not None:
        if not torch.is_tensor(valid):
            valid = torch.as_tensor(valid, device=uv.device)
        if tuple(valid.shape) != tuple(uv.shape[:2]):
            raise ValueError(f"valid 形状 {tuple(valid.shape)} 与 uv {tuple(uv.shape[:2])} 不一致")
        mask = mask & valid.to(device=uv.device).bool()
    return mask


def sample_conv_center(features: torch.Tensor, uv: torch.Tensor, *,
                       stride: int = SHALLOW_TOTAL_STRIDE,
                       input_hw: Sequence[int] = INPUT_HW,
                       valid: torch.Tensor | None = None,
                       padding_mode: str = "border") -> torch.Tensor:
    """卷积中心口径连续双线性回读：[B,C,h,w] + [B,N,2] → [B,N,C]（float32）。

    不合法/不可见行输出严格 0；合法行在特征图上用 ``padding_mode`` 补边（默认 border，
    因合法 UV 已保证 g 落在特征图范围内，补边只影响浮点末位之外的极端舍入）。
    """
    if features.dim() != 4:
        raise ValueError(f"features 必须是 [B,C,h,w]，实际 {tuple(features.shape)}")
    if uv.dim() != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv 必须是 [B,N,2]，实际 {tuple(uv.shape)}")
    if uv.shape[0] != features.shape[0]:
        raise ValueError("features 与 uv 的 batch 不一致")
    mask = _row_mask(uv, valid, input_hw)
    if uv.shape[1] == 0:
        return features.new_zeros((features.shape[0], 0, features.shape[1]), dtype=torch.float32)
    # 无效行的 UV（NaN/Inf/越界）先替换为安全值 0 再送 grid_sample：输出由 mask 严格置零，
    # 且避免 NaN 坐标进入 grid_sample 反向（本机 torch 2.7.1+cpu 会触发访问冲突）。
    safe_uv = torch.where(mask.unsqueeze(-1), uv, torch.zeros_like(uv))
    grid = conv_center_coords(safe_uv.float(), features.shape[-2:], stride).unsqueeze(1)
    sampled = F.grid_sample(features.float(), grid, mode="bilinear",
                            padding_mode=padding_mode, align_corners=False)
    sampled = sampled.squeeze(2).transpose(1, 2)                   # [B,N,C]
    return sampled * mask.unsqueeze(-1).to(sampled.dtype)


def sample_dino(features: torch.Tensor, uv: torch.Tensor, *,
                input_hw: Sequence[int] = INPUT_HW,
                valid: torch.Tensor | None = None,
                padding_mode: str = "border") -> torch.Tensor:
    """27×48 粗网格的连续双线性回读：[B,C,27,48] + [B,N,2] → [B,N,C]（float32）。

    像素中心口径（:func:`dino_coords`）；不合法/不可见行输出严格 0。
    """
    if features.dim() != 4:
        raise ValueError(f"features 必须是 [B,C,h,w]，实际 {tuple(features.shape)}")
    if uv.dim() != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv 必须是 [B,N,2]，实际 {tuple(uv.shape)}")
    if uv.shape[0] != features.shape[0]:
        raise ValueError("features 与 uv 的 batch 不一致")
    mask = _row_mask(uv, valid, input_hw)
    if uv.shape[1] == 0:
        return features.new_zeros((features.shape[0], 0, features.shape[1]), dtype=torch.float32)
    # 同 sample_conv_center：非法/不可见行的 NaN/Inf/越界 UV 先替换为 0，mask 负责严格置零。
    safe_uv = torch.where(mask.unsqueeze(-1), uv, torch.zeros_like(uv))
    grid = dino_coords(safe_uv.float(), input_hw).unsqueeze(1)     # [B,1,N,2]
    sampled = F.grid_sample(features.float(), grid, mode="bilinear",
                            padding_mode=padding_mode, align_corners=False)
    sampled = sampled.squeeze(2).transpose(1, 2)
    return sampled * mask.unsqueeze(-1).to(sampled.dtype)


def _check_uv_and_width(uv: torch.Tensor, valid: torch.Tensor | None,
                        batch: int, input_hw: Sequence[int]) -> torch.Tensor:
    """各分支共用的 UV 校验；返回 [B,N] 行掩码。"""
    if uv.dim() != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv 必须是 [B,N,2]，实际 {tuple(uv.shape)}")
    if int(uv.shape[0]) != int(batch):
        raise ValueError(f"uv batch {int(uv.shape[0])} 与输入 batch {int(batch)} 不一致")
    return _row_mask(uv, valid, input_hw)


# ---------------------------------------------------------------------------
# 连续浅层 RGB（I 支路之一）
# ---------------------------------------------------------------------------
class ShallowRGBIncrement(nn.Module):
    """连续浅层 RGB 增量：``[B,3,H,W] + [B,N,2] → [B,N,out_width]``。

    两层 3×3/stride 2/pad 1：3→16→32（GELU），输出 [B,32,95,168]；卷积中心口径
    连续回读；``split`` 拼 [S, S−L]（L=复制边界 3×3 均值），``copy`` 拼 [S, S]；
    64 维隐层（Linear+GELU）；末投影 Linear(64→out_width) 零初始化。
    """

    condition = SHALLOW_RGB

    def __init__(self, variant: str = "split", *, out_width: int = OUT_WIDTH,
                 hidden: int = SHALLOW_HIDDEN, input_hw: Sequence[int] = INPUT_HW,
                 in_channels: int = 3, mid_channels: int = SHALLOW_MID_CHANNELS,
                 out_channels: int = SHALLOW_OUT_CHANNELS):
        super().__init__()
        variant = str(variant)
        if variant not in VARIANTS[SHALLOW_RGB]:
            raise ValueError(f"shallow_rgb 变体未知：{variant!r}（可选 {VARIANTS[SHALLOW_RGB]}）")
        if int(out_width) <= 0 or int(hidden) <= 0:
            raise ValueError("out_width/hidden 必须为正")
        if len(tuple(input_hw)) != 2 or min(int(v) for v in input_hw) <= 0:
            raise ValueError(f"input_hw 非法：{input_hw}")
        self.variant = variant
        self.out_width = int(out_width)
        self.hidden_dim = int(hidden)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.in_channels = int(in_channels)
        self.mid_channels = int(mid_channels)
        self.out_channels = int(out_channels)
        self.act = nn.GELU()
        self.conv1 = nn.Conv2d(self.in_channels, self.mid_channels, kernel_size=SHALLOW_KERNEL,
                               stride=SHALLOW_STRIDE, padding=SHALLOW_PADDING)
        self.conv2 = nn.Conv2d(self.mid_channels, self.out_channels, kernel_size=SHALLOW_KERNEL,
                               stride=SHALLOW_STRIDE, padding=SHALLOW_PADDING)
        self.hidden = nn.Linear(2 * self.out_channels, self.hidden_dim)
        self.out_proj = zero_init_(nn.Linear(self.hidden_dim, self.out_width))

    # -- 组件 ---------------------------------------------------------------
    def shallow_map(self, image: torch.Tensor) -> torch.Tensor:
        """归一化 RGB → 浅层特征 [B,32,95,168]。"""
        if image.dim() != 4 or int(image.shape[1]) != self.in_channels:
            raise ValueError(f"image 必须是 [B,{self.in_channels},H,W]，实际 {tuple(image.shape)}")
        if tuple(image.shape[-2:]) != self.input_hw:
            raise ValueError(f"输入图像尺寸 {tuple(image.shape[-2:])} != {self.input_hw}")
        return self.act(self.conv2(self.act(self.conv1(image))))

    def band_inputs(self, shallow: torch.Tensor, uv: torch.Tensor, *,
                    valid: torch.Tensor | None = None) -> torch.Tensor:
        """拼层输入（隐层之前）：split → [S, S−L]；copy → [S, S]；形状 [B,N,64]。"""
        if shallow.dim() != 4 or int(shallow.shape[1]) != self.out_channels:
            raise ValueError(f"shallow 特征必须是 [B,{self.out_channels},h,w]，实际 {tuple(shallow.shape)}")
        sample = sample_conv_center(shallow, uv, stride=SHALLOW_TOTAL_STRIDE,
                                    input_hw=self.input_hw, valid=valid)
        if self.variant == "split":
            low = lowpass_3x3(shallow)
            residual = sample_conv_center(shallow - low, uv, stride=SHALLOW_TOTAL_STRIDE,
                                          input_hw=self.input_hw, valid=valid)
            return torch.cat((sample, residual), dim=-1)
        return torch.cat((sample, sample), dim=-1)

    # -- 前向 ---------------------------------------------------------------
    def forward(self, image: torch.Tensor, uv: torch.Tensor,
                valid: torch.Tensor | None = None) -> torch.Tensor:
        batch = int(image.shape[0]) if torch.is_tensor(image) and image.dim() >= 1 else -1
        mask = _check_uv_and_width(uv, valid, batch, self.input_hw)
        if uv.shape[1] == 0:
            return torch.zeros((batch, 0, self.out_width), dtype=torch.float32, device=uv.device)
        shallow = self.shallow_map(image)
        band = self.band_inputs(shallow, uv)
        hidden = F.gelu(self.hidden(band))
        out = self.out_proj(hidden)
        return out * mask.unsqueeze(-1).to(out.dtype)

    # -- 审计 ---------------------------------------------------------------
    def output_projections(self) -> tuple[nn.Module, ...]:
        """零初始化末投影（测试把它改为非零以验证梯度路径）。"""
        return (self.out_proj,)

    def describe(self) -> dict[str, Any]:
        return {
            "condition": SHALLOW_RGB,
            "variant": self.variant,
            "enabled": True,
            "input_hw": list(self.input_hw),
            "shallow_hw": list(shallow_feature_hw(self.input_hw)),
            "rgb_conv": [
                {"in": self.in_channels, "out": self.mid_channels, "kernel": SHALLOW_KERNEL,
                 "stride": SHALLOW_STRIDE, "padding": SHALLOW_PADDING, "activation": "GELU"},
                {"in": self.mid_channels, "out": self.out_channels, "kernel": SHALLOW_KERNEL,
                 "stride": SHALLOW_STRIDE, "padding": SHALLOW_PADDING, "activation": "GELU"},
            ],
            "sampling": "conv-center: g=u/4, z=2(g+0.5)/S-1, bilinear, align_corners=False",
            "band": ("[S, S-lowpass3x3(S)]（原浅层值 + 3×3 均值残差）" if self.variant == "split"
                     else "[S, S]（同宽原值复制首对照，保留参数量）"),
            "lowpass": "3×3 均值，复制边界（replicate）",
            "hidden": {"in": 2 * self.out_channels, "out": self.hidden_dim, "activation": "GELU"},
            "out_proj": {"in": self.hidden_dim, "out": self.out_width,
                         "zero_init": True, "bias_zero_init": True},
            "parameter_count": count_parameters(self),
        }


# ---------------------------------------------------------------------------
# 冻结 DINO 中间层抓取（去掉非空间 token、核实 27×48）
# ---------------------------------------------------------------------------
class DinoIntermediateTap:
    """在冻结编码器的 ``vit.blocks[number-1]`` 上抓空间 token（一次前向抓多层）。

    与 ``experiments/image/rgb_feature_variants/model.py:IntermediateLayerExtractor``
    同口径：层号 1-based；去掉 ``vit.num_prefix_tokens`` 个特殊 token；断言空间 token
    数 = 27×48 = 1296、通道 = 编码器通道；经 ``vit.norm``（若是 nn.Module）后转 fp32，
    按行优先 reshape 回 ``[batch, channels, 27, 48]``。``calls`` 记录每个所需层在一次
    抓取里被实际执行了几次。
    """

    def __init__(self, encoder: Any, layers: Sequence[int] = I08A_BLOCKS, *,
                 grid: Sequence[int] = DINO_GRID, channels: int = DINO_CHANNELS,
                 input_hw: Sequence[int] = INPUT_HW):
        self.encoder = encoder
        numbers = tuple(int(number) for number in layers)
        if not numbers:
            raise ValueError("至少需要一个 DINO 层号")
        if len(set(numbers)) != len(numbers):
            raise ValueError(f"DINO 层号重复：{numbers}")
        if min(numbers) < 1:
            raise ValueError(f"DINO 层号 1-based 必须 >=1：{numbers}")
        self.layers = numbers
        self.indices = tuple(number - 1 for number in numbers)
        self.vit = getattr(encoder, "vit", None)
        if self.vit is None:
            raise ValueError("编码器没有 vit 子模块，无法挂 forward hook（需要 timm ViT/DINOv2 结构）")
        self.blocks = getattr(self.vit, "blocks", None)
        if self.blocks is None:
            raise ValueError("编码器的 vit 没有 blocks（timm ViT 结构不符）")
        block_count = len(self.blocks)
        if max(self.indices) >= block_count:
            raise ValueError(f"层号 {numbers} → 下标 {self.indices} 超出 {block_count} 个 block")
        self.grid = (int(grid[0]), int(grid[1]))
        if min(self.grid) <= 0:
            raise ValueError(f"grid 非法：{self.grid}")
        reported_grid = getattr(encoder, "grid", None)
        if reported_grid is not None and tuple(int(v) for v in reported_grid) != self.grid:
            raise ValueError(f"编码器自报 grid {tuple(reported_grid)} != 期望 {self.grid}")
        reported_channels = getattr(encoder, "channels", None)
        self.channels = int(reported_channels) if reported_channels is not None else int(channels)
        if self.channels != int(channels):
            raise ValueError(f"编码器通道 {self.channels} != 期望 {int(channels)}")
        reported_hw = getattr(encoder, "input_hw", None)
        if reported_hw is not None and tuple(int(v) for v in reported_hw) != tuple(int(v) for v in input_hw):
            raise ValueError(f"编码器自报 input_hw {tuple(reported_hw)} != 期望 {tuple(input_hw)}")
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.calls = {number: 0 for number in self.layers}
        self._active_buffer: dict[int, torch.Tensor] | None = None

    def _recorder(self, number: int, store: dict[int, torch.Tensor]):
        def hook(module, inputs, output):                          # noqa: ARG001 - hook 签名
            self.calls[number] = self.calls.get(number, 0) + 1
            store[number] = output if torch.is_tensor(output) else None
        return hook

    @contextmanager
    def capture(self):
        """挂 hook → 调用方跑一次 ``encoder(...)`` → 退出时自动摘 hook。"""
        store: dict[int, torch.Tensor] = {}
        handles = []
        for number, index in zip(self.layers, self.indices):
            handles.append(self.blocks[index].register_forward_hook(self._recorder(number, store)))
        self.calls = {number: 0 for number in self.layers}
        self._active_buffer = store
        try:
            yield store
        finally:
            self._active_buffer = None
            for handle in handles:
                handle.remove()

    def _spatial(self, tokens: torch.Tensor, batch: int, number: int) -> torch.Tensor:
        prefix = int(getattr(self.vit, "num_prefix_tokens", 1) or 1)
        if tokens.dim() != 3:
            raise ValueError(f"第 {number} 层输出应为 [B,T,C] token，实际 {tuple(tokens.shape)}")
        if int(tokens.shape[0]) != int(batch):
            raise ValueError(f"第 {number} 层 batch {int(tokens.shape[0])} != {int(batch)}")
        if int(tokens.shape[1]) <= prefix:
            raise ValueError(f"第 {number} 层 token 数 {int(tokens.shape[1])} 不足以去掉 {prefix} 个特殊 token")
        spatial = tokens[:, prefix:]
        rows, columns = self.grid
        expected = (int(batch), rows * columns, self.channels)
        if tuple(spatial.shape) != expected:
            raise ValueError(f"第 {number} 层去掉 {prefix} 个非空间 token 后形状 {tuple(spatial.shape)} "
                             f"!= {expected}（应核实为 {rows}×{columns} 空间 token）")
        spatial = spatial.float()
        norm = getattr(self.vit, "norm", None)
        if isinstance(norm, nn.Module):
            spatial = norm(spatial)
        return spatial.reshape(int(batch), rows, columns, self.channels).permute(0, 3, 1, 2).contiguous()

    def read(self, buffer: Mapping[int, torch.Tensor | None], batch: int) -> dict[int, torch.Tensor]:
        """buffer → ``{层号: [B,channels,27,48]}``（fp32）；缺层、重复调用或形状不符即报错。"""
        features: dict[int, torch.Tensor] = {}
        for number in self.layers:
            tokens = buffer.get(number)
            if tokens is None:
                raise RuntimeError(f"第 {number} 层没有抓到前向输出：编码器前向未经过 "
                                   f"blocks[{number - 1}]，或该 block 被跳过/返回非张量")
            if self.calls.get(number, 0) != 1:
                raise RuntimeError(f"第 {number} 层在一次抓取中被调用 {self.calls.get(number, 0)} 次，"
                                   "预期恰好 1 次（请只跑一次编码器前向）")
            features[number] = self._spatial(tokens, batch, number)
        return features

    def run(self, images: torch.Tensor) -> dict[int, torch.Tensor]:
        """跑一次 ``encoder(images)`` 并返回 ``{层号: [B,C,27,48]}``（不改变梯度模式）。"""
        batch = int(images.shape[0])
        with self.capture() as store:
            self.encoder(images)
        return self.read(store, batch)


def extract_dino_intermediates(encoder: Any, images: torch.Tensor,
                               layers: Sequence[int] = I08A_BLOCKS, *,
                               grid: Sequence[int] = DINO_GRID,
                               channels: int = DINO_CHANNELS,
                               input_hw: Sequence[int] = INPUT_HW,
                               no_grad: bool = True) -> tuple[dict[int, torch.Tensor], dict[int, int]]:
    """便利入口：返回 ``({层号: [B,C,27,48]}, 每层实际调用次数)``。只读图像。"""
    tap = DinoIntermediateTap(encoder, layers, grid=grid, channels=channels, input_hw=input_hw)
    if no_grad:
        with torch.no_grad():
            features = tap.run(images)
    else:
        features = tap.run(images)
    return features, dict(tap.calls)


# ---------------------------------------------------------------------------
# I08a：DINO 第 12、18 块的低通 L 与 R−L（[R,R] 同宽对照）
# ---------------------------------------------------------------------------
class I08aIncrement(nn.Module):
    """I08a 频带细节增量：``{block: [B,C,27,48]} + [B,N,2] → [B,N,out_width]``。

    每层：R = 1×1 reduce(feat)（C→64）；split → [L, R−L]（L=复制边界 3×3 均值），
    rr → [R, R]；同一 1×1 merge 压回 64；各层 64 维在特征通道维拼接 → 采样 →
    64 维隐层（Linear+GELU）→ 零初始化末投影（hidden→out_width）。
    ``split`` 与 ``rr`` 的 reduce/merge/hidden/out_proj 形状与数量逐位相同。
    """

    condition = I08A

    def __init__(self, variant: str = "split", *, out_width: int = OUT_WIDTH,
                 hidden: int = HIDDEN_DIM, blocks: Sequence[int] = I08A_BLOCKS,
                 reduced: int = REDUCED_DIM, encoder_channels: int = DINO_CHANNELS,
                 grid: Sequence[int] = DINO_GRID, input_hw: Sequence[int] = INPUT_HW):
        super().__init__()
        variant = str(variant)
        if variant not in VARIANTS[I08A]:
            raise ValueError(f"i08a 变体未知：{variant!r}（可选 {VARIANTS[I08A]}）")
        resolved = tuple(int(block) for block in blocks)
        if not resolved or min(resolved) < 1 or len(set(resolved)) != len(resolved):
            raise ValueError(f"i08a blocks 非法：{blocks}")
        if int(out_width) <= 0 or int(hidden) <= 0 or int(reduced) <= 0 or int(encoder_channels) <= 0:
            raise ValueError("out_width/hidden/reduced/encoder_channels 必须为正")
        if len(tuple(grid)) != 2 or min(int(v) for v in grid) <= 0:
            raise ValueError(f"grid 非法：{grid}")
        self.variant = variant
        self.out_width = int(out_width)
        self.hidden_dim = int(hidden)
        self.blocks = resolved
        self.reduced = int(reduced)
        self.encoder_channels = int(encoder_channels)
        self.grid = (int(grid[0]), int(grid[1]))
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.reduce = nn.ModuleDict({
            str(block): nn.Conv2d(self.encoder_channels, self.reduced, kernel_size=1)
            for block in self.blocks})
        self.merge = nn.ModuleDict({
            str(block): nn.Conv2d(2 * self.reduced, self.reduced, kernel_size=1)
            for block in self.blocks})
        self.hidden = nn.Linear(len(self.blocks) * self.reduced, self.hidden_dim)
        self.out_proj = zero_init_(nn.Linear(self.hidden_dim, self.out_width))

    def required_blocks(self) -> tuple[int, ...]:
        """本模块需要 DINO 抓取的 block 号（1-based）。"""
        return self.blocks

    def _feature(self, features: Mapping[Any, torch.Tensor], block: int, batch: int) -> torch.Tensor:
        key = block if block in features else str(block)
        if key not in features:
            raise ValueError(f"DINO 特征缺少第 {block} 块；需要 {self.blocks}，实际键 {sorted(map(str, features))}")
        tensor = features[key]
        if not torch.is_tensor(tensor) or tensor.dim() != 4:
            raise ValueError(f"第 {block} 块特征必须是 [B,C,H,W]，实际 "
                             f"{tuple(tensor.shape) if torch.is_tensor(tensor) else type(tensor).__name__}")
        expected = (int(batch), self.encoder_channels, self.grid[0], self.grid[1])
        if tuple(tensor.shape) != expected:
            raise ValueError(f"第 {block} 块特征形状 {tuple(tensor.shape)} != {expected}"
                             f"（去掉非空间 token 后应为 {self.grid[0]}×{self.grid[1]}）")
        return tensor

    def band_inputs(self, feature: torch.Tensor, block: int) -> torch.Tensor:
        """送入该层 1×1 merge 的 128 维频带：split → [L, R−L]；rr → [R, R]。"""
        key = str(int(block))
        if key not in self.reduce:
            raise ValueError(f"block {block} 不在本模块的 {self.blocks}")
        released = self.reduce[key](feature.float())                 # [B,64,27,48]
        if self.variant == "split":
            low = lowpass_3x3(released)
            return torch.cat((low, released - low), dim=1)
        return torch.cat((released, released), dim=1)

    def merged_map(self, feature: torch.Tensor, block: int) -> torch.Tensor:
        """频带经该层 1×1 merge 压回 64 维：``[B,64,27,48]``。"""
        key = str(int(block))
        if key not in self.merge:
            raise ValueError(f"block {block} 不在本模块的 {self.blocks}")
        return self.merge[key](self.band_inputs(feature, block))

    def forward(self, features: Mapping[Any, torch.Tensor], uv: torch.Tensor,
                valid: torch.Tensor | None = None) -> torch.Tensor:
        if uv.dim() != 3 or uv.shape[-1] != 2:
            raise ValueError(f"uv 必须是 [B,N,2]，实际 {tuple(uv.shape)}")
        batch = int(uv.shape[0])
        mask = _check_uv_and_width(uv, valid, batch, self.input_hw)
        resolved = {block: self._feature(features, block, batch) for block in self.blocks}
        if uv.shape[1] == 0:
            return torch.zeros((batch, 0, self.out_width), dtype=torch.float32, device=uv.device)
        parts = []
        for block in self.blocks:
            merged = self.merged_map(resolved[block], block)
            parts.append(sample_dino(merged, uv, input_hw=self.input_hw))
        stacked = torch.cat(parts, dim=-1)                           # [B,N,len(blocks)*64]
        hidden = F.gelu(self.hidden(stacked))
        out = self.out_proj(hidden)
        return out * mask.unsqueeze(-1).to(out.dtype)

    def forward_from_encoder(self, encoder: Any, image: torch.Tensor, uv: torch.Tensor,
                             valid: torch.Tensor | None = None, *,
                             tap: DinoIntermediateTap | None = None) -> torch.Tensor:
        """冻结编码器单次前向（no_grad）抓所需 block 后调用 :meth:`forward`；分支参数仍可训练。"""
        layers = self.required_blocks()
        if tap is None:
            tap = DinoIntermediateTap(encoder, layers, grid=self.grid,
                                      channels=self.encoder_channels, input_hw=self.input_hw)
        else:
            if tuple(tap.layers) != tuple(layers):
                raise ValueError(f"tap 抓取层 {tap.layers} != 本模块所需 {layers}")
        with torch.no_grad():
            features = tap.run(image)
        out = self.forward(features, uv, valid)
        self.last_tap_calls = dict(tap.calls)
        return out

    def output_projections(self) -> tuple[nn.Module, ...]:
        return (self.out_proj,)

    def describe(self) -> dict[str, Any]:
        return {
            "condition": I08A,
            "variant": self.variant,
            "enabled": True,
            "blocks": list(self.blocks),
            "dino_layers_tapped": list(self.blocks),
            "dino_grid": list(self.grid),
            "encoder_channels": self.encoder_channels,
            "input_hw": list(self.input_hw),
            "reduce": f"每层 1×1 Conv2d({self.encoder_channels}→{self.reduced})",
            "band": ("[L, R−L]：L 为复制边界 3×3 均值低通（split）" if self.variant == "split"
                     else "[R, R]：原值同时喂两个频带槽（同宽首对照）"),
            "merge": f"每层 1×1 Conv2d({2 * self.reduced}→{self.reduced})，两种变体共用同形参数",
            "sampling": "27×48 像素中心口径，bilinear，align_corners=False",
            "hidden": {"in": len(self.blocks) * self.reduced, "out": self.hidden_dim,
                       "activation": "GELU"},
            "out_proj": {"in": self.hidden_dim, "out": self.out_width,
                         "zero_init": True, "bias_zero_init": True},
            "parameter_count": count_parameters(self),
        }


# ---------------------------------------------------------------------------
# 分层语义供给（I08a 的分层版：24 块末层 → 40 cm；12 块 → 5 cm；both24 对照）
# ---------------------------------------------------------------------------
class HierarchicalIncrement(nn.Module):
    """分层语义增量：``{block: [B,C,27,48]} + [B,N,2] → {"40cm": [B,N,W], "5cm": [B,N,W]}``。

    粗层（40 cm）：block 24（末层）→ 1×1 降到 64 → 采样 → 零初始化 Linear(64→W)。
    细层（5 cm）：hierarchical 用 block 12；both24 首对照用 block 24；同形投影。
    20/10 cm 不产出增量（其余级不变由调用方保证）。两级共享同一输入 UV 与有效掩码。
    """

    condition = HIERARCHY

    def __init__(self, variant: str = "hierarchical", *, out_width: int = OUT_WIDTH,
                 reduced: int = REDUCED_DIM, encoder_channels: int = DINO_CHANNELS,
                 grid: Sequence[int] = DINO_GRID, input_hw: Sequence[int] = INPUT_HW):
        super().__init__()
        variant = str(variant)
        if variant not in VARIANTS[HIERARCHY]:
            raise ValueError(f"hierarchy 变体未知：{variant!r}（可选 {VARIANTS[HIERARCHY]}）")
        if int(out_width) <= 0 or int(reduced) <= 0 or int(encoder_channels) <= 0:
            raise ValueError("out_width/reduced/encoder_channels 必须为正")
        if len(tuple(grid)) != 2 or min(int(v) for v in grid) <= 0:
            raise ValueError(f"grid 非法：{grid}")
        self.variant = variant
        self.out_width = int(out_width)
        self.reduced = int(reduced)
        self.encoder_channels = int(encoder_channels)
        self.grid = (int(grid[0]), int(grid[1]))
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.coarse_block = int(HIERARCHY_COARSE_BLOCK)
        self.fine_block = (int(HIERARCHY_FINE_BLOCK) if variant == "hierarchical"
                           else int(HIERARCHY_CONTROL_FINE_BLOCK))
        self.reduce_coarse = nn.Conv2d(self.encoder_channels, self.reduced, kernel_size=1)
        self.reduce_fine = nn.Conv2d(self.encoder_channels, self.reduced, kernel_size=1)
        self.coarse_proj = zero_init_(nn.Linear(self.reduced, self.out_width))
        self.fine_proj = zero_init_(nn.Linear(self.reduced, self.out_width))

    def required_blocks(self) -> tuple[int, ...]:
        """hierarchical 需要 {12, 24}；both24 只需 {24}（同一末层供两级）。"""
        return tuple(sorted({self.coarse_block, self.fine_block}))

    def level_blocks(self) -> dict[str, int]:
        return {"40cm": self.coarse_block, "5cm": self.fine_block}

    def _feature(self, features: Mapping[Any, torch.Tensor], block: int, batch: int) -> torch.Tensor:
        key = block if block in features else str(block)
        if key not in features:
            raise ValueError(f"DINO 特征缺少第 {block} 块；需要 {self.required_blocks()}，"
                             f"实际键 {sorted(map(str, features))}")
        tensor = features[key]
        if not torch.is_tensor(tensor) or tensor.dim() != 4:
            raise ValueError(f"第 {block} 块特征必须是 [B,C,H,W]，实际 "
                             f"{tuple(tensor.shape) if torch.is_tensor(tensor) else type(tensor).__name__}")
        expected = (int(batch), self.encoder_channels, self.grid[0], self.grid[1])
        if tuple(tensor.shape) != expected:
            raise ValueError(f"第 {block} 块特征形状 {tuple(tensor.shape)} != {expected}")
        return tensor

    def forward(self, features: Mapping[Any, torch.Tensor], uv: torch.Tensor,
                valid: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if uv.dim() != 3 or uv.shape[-1] != 2:
            raise ValueError(f"uv 必须是 [B,N,2]，实际 {tuple(uv.shape)}")
        batch = int(uv.shape[0])
        mask = _check_uv_and_width(uv, valid, batch, self.input_hw)
        resolved = {block: self._feature(features, block, batch) for block in self.required_blocks()}
        if uv.shape[1] == 0:
            zeros = torch.zeros((batch, 0, self.out_width), dtype=torch.float32, device=uv.device)
            return {"40cm": zeros, "5cm": zeros.clone()}
        weight = mask.unsqueeze(-1).float()
        coarse_map = self.reduce_coarse(resolved[self.coarse_block].float())   # [B,64,27,48]
        fine_map = self.reduce_fine(resolved[self.fine_block].float())
        coarse = sample_dino(coarse_map, uv, input_hw=self.input_hw)          # [B,N,64]
        fine = sample_dino(fine_map, uv, input_hw=self.input_hw)
        return {
            "40cm": self.coarse_proj(coarse) * weight.to(self.coarse_proj.weight.dtype),
            "5cm": self.fine_proj(fine) * weight.to(self.fine_proj.weight.dtype),
        }

    def forward_from_encoder(self, encoder: Any, image: torch.Tensor, uv: torch.Tensor,
                             valid: torch.Tensor | None = None, *,
                             tap: DinoIntermediateTap | None = None) -> dict[str, torch.Tensor]:
        """冻结编码器单次前向抓所需 block；both24 只抓 24 块（一次 hook、一次前向）。"""
        layers = self.required_blocks()
        if tap is None:
            tap = DinoIntermediateTap(encoder, layers, grid=self.grid,
                                      channels=self.encoder_channels, input_hw=self.input_hw)
        else:
            if tuple(tap.layers) != tuple(layers):
                raise ValueError(f"tap 抓取层 {tap.layers} != 本模块所需 {layers}")
        with torch.no_grad():
            features = tap.run(image)
        out = self.forward(features, uv, valid)
        self.last_tap_calls = dict(tap.calls)
        return out

    def output_projections(self) -> tuple[nn.Module, ...]:
        return (self.coarse_proj, self.fine_proj)

    def describe(self) -> dict[str, Any]:
        return {
            "condition": HIERARCHY,
            "variant": self.variant,
            "enabled": True,
            "coarse_block": self.coarse_block,
            "fine_block": self.fine_block,
            "level_blocks": {"40cm": self.coarse_block, "5cm": self.fine_block},
            "untouched_levels": ["20cm", "10cm"],
            "dino_layers_tapped": list(self.required_blocks()),
            "dino_grid": list(self.grid),
            "encoder_channels": self.encoder_channels,
            "input_hw": list(self.input_hw),
            "supply": "40cm=末层 block24 粗语义；5cm=block12 细粒度（both24 首对照两级均 block24）",
            "reduce": f"两级各 1×1 Conv2d({self.encoder_channels}→{self.reduced})",
            "projection": f"两级各 Linear({self.reduced}→{self.out_width})，零初始化，宽度一致",
            "sampling": "27×48 像素中心口径，bilinear，align_corners=False",
            "parameter_count": count_parameters(self),
        }


# ---------------------------------------------------------------------------
# 关闭条件与工厂
# ---------------------------------------------------------------------------
class OffVisualCondition(nn.Module):
    """默认关闭：无参数、不访问图像/特征，输出全零增量（与参照零增量等价）。"""

    condition = OFF

    def __init__(self, out_width: int = OUT_WIDTH):
        super().__init__()
        self.out_width = int(out_width)
        self.variant = None

    def forward(self, image: torch.Tensor | None = None, uv: torch.Tensor | None = None,
                valid: torch.Tensor | None = None, *,
                features: Mapping[Any, torch.Tensor] | None = None) -> torch.Tensor:
        if uv is not None:
            if uv.dim() != 3 or uv.shape[-1] != 2:
                raise ValueError(f"uv 必须是 [B,N,2]，实际 {tuple(uv.shape)}")
            batch, rows, device = int(uv.shape[0]), int(uv.shape[1]), uv.device
        elif image is not None and torch.is_tensor(image):
            batch, rows, device = int(image.shape[0]), 0, image.device
        elif features is not None:
            if not features:
                raise ValueError("OffVisualCondition 的 features 不能为空映射")
            first = next(iter(features.values()))
            batch, rows, device = int(first.shape[0]), 0, first.device
        else:
            raise ValueError("OffVisualCondition 需要 uv 或 image/features 以确定输出形状")
        if valid is not None and tuple(valid.shape) != (batch, rows):
            raise ValueError(f"valid 形状 {tuple(valid.shape)} 与 {(batch, rows)} 不一致")
        return torch.zeros((batch, rows, self.out_width), dtype=torch.float32, device=device)

    def output_projections(self) -> tuple[nn.Module, ...]:
        return ()

    def describe(self) -> dict[str, Any]:
        return {"condition": OFF, "variant": None, "enabled": False, "out_width": self.out_width,
                "parameter_count": 0, "note": "默认关闭：无参数、无计算、增量严格为 0"}


def _normalise_visual(visual: Any, variant: Any = None) -> tuple[str, str | None]:
    """规范化条件名与变体；默认（None/off）→ ("off", None)。"""
    if visual is None:
        visual = OFF
    if not isinstance(visual, str):
        raise ValueError(f"视觉条件名必须是字符串或 None，实际 {type(visual).__name__}")
    name = visual.strip().lower()
    if name in ("", OFF, "none", "false"):
        if variant not in (None, OFF, ""):
            raise ValueError(f"关闭条件不应指定变体 {variant!r}")
        return OFF, None
    if name not in VARIANTS:
        raise ValueError(f"未知视觉条件 {visual!r}（可选 off / {', '.join(VISUAL_CONDITIONS)}）")
    chosen = DEFAULT_VARIANTS[name] if variant is None else str(variant).strip().lower()
    if chosen not in VARIANTS[name]:
        raise ValueError(f"{name} 的变体未知：{variant!r}（可选 {VARIANTS[name]}）")
    return name, chosen


def build_visual_condition(visual: Any = None, variant: Any = None, *,
                           out_width: int = OUT_WIDTH,
                           hidden: int | None = None,
                           blocks: Sequence[int] = I08A_BLOCKS,
                           reduced: int = REDUCED_DIM,
                           encoder_channels: int = DINO_CHANNELS,
                           grid: Sequence[int] = DINO_GRID,
                           input_hw: Sequence[int] = INPUT_HW) -> nn.Module:
    """视觉条件工厂：**默认 ``visual=None`` → 关闭**（:class:`OffVisualCondition`）。

    ``visual`` ∈ {"off", "shallow_rgb", "i08a", "hierarchy"}；变体见 ``VARIANTS``。
    ``shallow_rgb`` 输出 [B,N,out_width]；``i08a`` 输出 [B,N,out_width]；
    ``hierarchy`` 输出 {"40cm": [B,N,out_width], "5cm": [B,N,out_width]}。
    """
    name, chosen = _normalise_visual(visual, variant)
    if name == OFF:
        return OffVisualCondition(out_width=out_width)
    if name == SHALLOW_RGB:
        return ShallowRGBIncrement(chosen, out_width=out_width,
                                   hidden=SHALLOW_HIDDEN if hidden is None else hidden,
                                   input_hw=input_hw)
    if name == I08A:
        return I08aIncrement(chosen, out_width=out_width,
                             hidden=HIDDEN_DIM if hidden is None else hidden,
                             blocks=blocks, reduced=reduced, encoder_channels=encoder_channels,
                             grid=grid, input_hw=input_hw)
    if name == HIERARCHY:
        if hidden is not None:
            raise ValueError("hierarchy 只有 1×1 降维 + 线性回投，不接受 hidden 参数")
        return HierarchicalIncrement(chosen, out_width=out_width, reduced=reduced,
                                     encoder_channels=encoder_channels, grid=grid, input_hw=input_hw)
    raise AssertionError(f"未处理的视觉条件 {name!r}")  # pragma: no cover


#: 便于阅读的别名。
build_condition = build_visual_condition


# ---------------------------------------------------------------------------
# F04b coarse_semantic_fine_detail 可组合入口
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class F04BSlot:
    """F04b 某个解码层的最终注入登记。"""

    level: str
    index: int
    mode: str
    row_selection: str
    f04b_residual: bool
    visual_sources: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"level": self.level, "index": self.index, "mode": self.mode,
                "row_selection": self.row_selection, "f04b_residual": self.f04b_residual,
                "visual_sources": list(self.visual_sources)}


@dataclass(frozen=True)
class F04BEntry:
    """F04b ``coarse_semantic_fine_detail`` 的可组合入口描述。

    ``plan`` 恒为 ``("upstream", "none", "none", "detail")``（与现有 F04b 一致）；
    视觉条件只新增 ``visual_sources`` 登记，不改变 F04b 的 40/20/10/5 cm 注入计划，
    也不放宽 5 cm 的跨块行约束。
    """

    treatment: str
    plan: tuple[str, ...]
    slots: tuple[F04BSlot, ...]
    visual: str
    variant: str | None
    p_enabled: bool
    i_enabled: bool

    def slot(self, level: str) -> F04BSlot:
        for item in self.slots:
            if item.level == level:
                return item
        raise KeyError(f"未知层 {level!r}（可选 {LEVEL_NAMES}）")

    def visual_levels(self) -> tuple[str, ...]:
        return tuple(item.level for item in self.slots if item.visual_sources)

    def as_dict(self) -> dict[str, Any]:
        return {
            "treatment": self.treatment,
            "plan": list(self.plan),
            "slots": [item.as_dict() for item in self.slots],
            "visual": self.visual,
            "variant": self.variant,
            "pi": {"p_enabled": self.p_enabled, "i_enabled": self.i_enabled},
            "row_gate": ("5cm 视觉增量与 F04b 原 detail 残差共用同一批跨块目标行"
                         "（父格, 原帧, 相机）内有效子点 ≥2 个视觉块；不得用同一增量绕过分组。"),
            "note": "visual=off 时与现有 F04b coarse_semantic_fine_detail 计划逐项相同；"
                    "P 开关只登记点侧条件，不改变视觉槽位。",
        }


def _visual_sources(visual: str, variant: str | None) -> dict[str, tuple[str, ...]]:
    """各视觉条件把增量写到哪些层（F04b 组合时的登记口径）。"""
    if visual == OFF:
        return {}
    if visual == SHALLOW_RGB:
        return {"5cm": (f"shallow_rgb:{variant}",)}
    if visual == I08A:
        return {"5cm": (f"i08a:{variant}(blocks={','.join(str(b) for b in I08A_BLOCKS)})",)}
    if visual == HIERARCHY:
        fine_block = HIERARCHY_FINE_BLOCK if variant == "hierarchical" else HIERARCHY_CONTROL_FINE_BLOCK
        return {
            "40cm": (f"hierarchy:{variant}(coarse=block{HIERARCHY_COARSE_BLOCK})",),
            "5cm": (f"hierarchy:{variant}(fine=block{fine_block})",),
        }
    raise AssertionError(f"未处理的视觉条件 {visual!r}")  # pragma: no cover


def build_f04b_entry(visual: Any = None, variant: Any = None, *,
                     p_enabled: bool = False) -> F04BEntry:
    """构造 F04b ``coarse_semantic_fine_detail`` 的可组合入口。

    - ``visual=None/"off"``（默认）：计划与现有 F04b 完全一致，无视觉增量。
    - ``visual="shallow_rgb"``：按方法卡「多层 H 写到 5 cm 对应点」，只登记 5 cm；
      在 F04b 下与 detail 残差共用跨块目标行。
    - ``visual="i08a"``：默认只写 5 cm（先比同宽 [R,R]），且保持 F04b 跨块分组；
      规则化「不得用同一视觉增量绕过其限制」。
    - ``visual="hierarchy"``：40 cm 收 24 块末层粗语义、5 cm 收 12 块（both24 对照为
      24 块）细粒度；20/10 cm 不变；5 cm 仍只落在 F04b 跨块目标行。
    - ``p_enabled``：只登记点侧 P 开关（P10c 等由点侧模块负责），不新增/不替换视觉槽。
    """
    visual_name, chosen = _normalise_visual(visual, variant)
    sources = _visual_sources(visual_name, chosen)
    slots: list[F04BSlot] = []
    for index, (level, mode) in enumerate(zip(LEVEL_NAMES, F04B_PLAN)):
        if level == "40cm":
            row_selection, f04b_residual = "valid_rows", True
        elif level == "5cm":
            row_selection, f04b_residual = "cross_block_rows", True
        else:
            row_selection, f04b_residual = "none", False
        if level in ("20cm", "10cm") and sources.get(level):
            raise AssertionError("F04b 的 20/10 cm 不接收视觉增量")  # pragma: no cover
        slots.append(F04BSlot(level=level, index=index, mode=mode,
                              row_selection=row_selection, f04b_residual=f04b_residual,
                              visual_sources=sources.get(level, ())))
    return F04BEntry(treatment=F04B_TREATMENT, plan=tuple(F04B_PLAN), slots=tuple(slots),
                     visual=visual_name, variant=chosen, p_enabled=bool(p_enabled),
                     i_enabled=visual_name != OFF)


#: 便于阅读的别名。
f04b_entry = build_f04b_entry


def _row_vector(mask: Any, rows: int, name: str, device: torch.device) -> torch.Tensor:
    """把布尔/0-1 行掩码规范成设备上的 [rows] bool 张量。"""
    tensor = torch.as_tensor(mask, device=device)
    if tuple(tensor.shape) != (int(rows),):
        raise ValueError(f"{name} 形状 {tuple(tensor.shape)} != ({int(rows)},)")
    return tensor.bool()


def combine_f04b_fine_residual(detail_residual: torch.Tensor, visual_increment: torch.Tensor,
                               target_rows: Any, *,
                               valid_rows: Any = None) -> torch.Tensor:
    """F04b 5 cm：原跨块 detail 残差 + **只在同一批跨块目标行上**的视觉增量。

    参数
    ----
    detail_residual : [N,C] F04b 原最细层残差（非目标行应已是 0）。
    visual_increment : [N,C] 视觉条件给出的同宽增量（可对所有有效行非零）。
    target_rows : [N] bool，F04b 跨块目标行（同一 (父格, 原帧, 相机) 内有效子点跨 ≥2
        个视觉块；由 ``scale_division/model.py:cell_group_block_span`` 给出）。
    valid_rows : 可选 [N] bool，再交有效行；与 ``target_rows`` 取交集。

    返回新张量；非目标行的视觉增量严格不生效（逐位等于 ``detail_residual``），
    不会绕过 F04b 的跨块分组；目标行残差 = 原 detail 残差 + 视觉增量。
    """
    if detail_residual.dim() != 2 or visual_increment.dim() != 2:
        raise ValueError("detail_residual 与 visual_increment 必须是 [N,C]")
    if tuple(detail_residual.shape) != tuple(visual_increment.shape):
        raise ValueError(f"detail_residual {tuple(detail_residual.shape)} 与 "
                         f"visual_increment {tuple(visual_increment.shape)} 形状不一致")
    if not torch.is_floating_point(detail_residual) or not torch.is_floating_point(visual_increment):
        raise ValueError("detail_residual 与 visual_increment 必须是浮点张量")
    rows = int(detail_residual.shape[0])
    selected = _row_vector(target_rows, rows, "target_rows", detail_residual.device)
    if valid_rows is not None:
        selected = selected & _row_vector(valid_rows, rows, "valid_rows", detail_residual.device)
    composed = detail_residual.clone()
    if bool(selected.any()):
        composed[selected] = (detail_residual[selected].float()
                              + visual_increment[selected].float()).to(detail_residual.dtype)
    return composed


def combine_f04b_coarse_features(coarse_features: torch.Tensor, coarse_increment: torch.Tensor,
                                 valid_rows: Any = None) -> torch.Tensor:
    """F04b 40 cm：父格池化视觉特征 + 层级粗语义增量（只在有效父格行上）。

    ``coarse_features`` / ``coarse_increment`` 形状 [M,C]；``valid_rows`` 缺省表示全部行
    有效（M 为父格行）。返回新张量；无效父格行逐位保留原特征，不写入增量。
    """
    if coarse_features.dim() != 2 or coarse_increment.dim() != 2:
        raise ValueError("coarse_features 与 coarse_increment 必须是 [M,C]")
    if tuple(coarse_features.shape) != tuple(coarse_increment.shape):
        raise ValueError(f"coarse_features {tuple(coarse_features.shape)} 与 "
                         f"coarse_increment {tuple(coarse_increment.shape)} 形状不一致")
    if not torch.is_floating_point(coarse_features) or not torch.is_floating_point(coarse_increment):
        raise ValueError("coarse_features 与 coarse_increment 必须是浮点张量")
    rows = int(coarse_features.shape[0])
    if valid_rows is None:
        selected = torch.ones(rows, dtype=torch.bool, device=coarse_features.device)
    else:
        selected = _row_vector(valid_rows, rows, "valid_rows", coarse_features.device)
    composed = coarse_features.clone()
    if bool(selected.any()):
        composed[selected] = (coarse_features[selected].float()
                              + coarse_increment[selected].float()).to(coarse_features.dtype)
    return composed


# ---------------------------------------------------------------------------
# PI 组合开关
# ---------------------------------------------------------------------------
def add_increments(left: Any, right: Any) -> Any:
    """按结构相加两个增量：张量、同键字典或 None（None 表示该侧关闭/无增量）。"""
    if left is None:
        return right
    if right is None:
        return left
    if torch.is_tensor(left) and torch.is_tensor(right):
        if tuple(left.shape) != tuple(right.shape):
            raise ValueError(f"增量形状不一致：{tuple(left.shape)} vs {tuple(right.shape)}")
        return left + right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            raise ValueError(f"增量字典键不一致：{sorted(left)} vs {sorted(right)}")
        return {key: add_increments(left[key], right[key]) for key in left}
    raise TypeError(f"无法相加的增量类型：{type(left).__name__} / {type(right).__name__}")


def _describe_child(child: Any) -> dict[str, Any] | None:
    if child is None:
        return None
    info = getattr(child, "describe", None)
    described = info() if callable(info) else None
    return {"type": type(child).__name__, "describe": described}


class PIComposition(nn.Module):
    """P（点侧/几何，如 P10c）与 I（视觉侧）可组合开关；**默认两侧均关**。

    - ``PIComposition()``：无参数、无调用、``total=None``（不改变宿主，零增量等价）。
    - 只给 ``point_condition``：只调用 P，``visual=None``，``total=point``。
    - 只给 ``visual_condition``：只调用 I，``point=None``，``total=visual``。
    - 两者都给：先 P 后 I，两侧各调用一次，``total = add_increments(point, visual)``
      （张量逐元素相加；hierarchy 的 {"40cm","5cm"} 字典须与 P 同键同形）。
    - 显式 ``enable_point=False`` / ``enable_visual=False`` 可关闭即使已传入的一侧：
      关闭的一侧不注册为子模块（不产生参数、不参与优化器），也不会被调用。
    - P 侧若是一个**容器**而非可直接调用的 forward（例如 condpoint 的
      ``PointConditions`` 只暴露 ``p10c_residual`` 等代理方法），传
      ``point_method="p10c_residual"`` 即按 ``getattr(point_condition, point_method)(**inputs)``
      调用；不传时直接调用 ``point_condition(**inputs)``。

    ``forward`` 参数是两侧的关键字输入字典（如 P 用点特征，I 用
    ``{"image":..., "uv":..., "valid":...}`` 或 ``{"features":..., "uv":...}``）；
    调用方只传前向可得的输入，不传标签/真值。返回 ``{"point", "visual", "total",
    "enabled": {"P": bool, "I": bool}}``。
    """

    def __init__(self, point_condition: Any = None, visual_condition: Any = None, *,
                 enable_point: bool | None = None, enable_visual: bool | None = None,
                 point_method: str | None = None):
        super().__init__()
        if enable_point is None:
            enable_point = point_condition is not None
        if enable_visual is None:
            enable_visual = visual_condition is not None
        enable_point, enable_visual = bool(enable_point), bool(enable_visual)
        if enable_point and point_condition is None:
            raise ValueError("enable_point=True 需要提供 point_condition")
        if enable_visual and visual_condition is None:
            raise ValueError("enable_visual=True 需要提供 visual_condition")
        for name, child in (("point_condition", point_condition), ("visual_condition", visual_condition)):
            if child is not None and not callable(child):
                # 指定 point_method 时允许点侧是“带代理方法的容器对象”（不必自身可调用）。
                if name == "point_condition" and point_method is not None:
                    continue
                raise TypeError(f"{name} 必须可调用（nn.Module 或函数），实际 {type(child).__name__}")
        if point_method is not None:
            if not enable_point:
                raise ValueError("point_method 需要点侧启用（enable_point=True 且提供 point_condition）")
            if not callable(getattr(point_condition, str(point_method), None)):
                raise TypeError(f"point_condition 没有可调用方法 {point_method!r}")
        self.p_enabled = enable_point
        self.i_enabled = enable_visual
        self._point_method = str(point_method) if point_method is not None else None
        # 关闭的一侧不注册子模块：不产生参数、不被优化器看到、不会被调用。
        self.point_condition = point_condition if enable_point else None
        self.visual_condition = visual_condition if enable_visual else None

    def forward(self, point_inputs: Mapping[str, Any] | None = None,
                visual_inputs: Mapping[str, Any] | None = None) -> dict[str, Any]:
        point_out: Any = None
        visual_out: Any = None
        if self.p_enabled:
            point_kwargs = dict(point_inputs) if point_inputs else {}
            if self._point_method is not None:
                point_out = getattr(self.point_condition, self._point_method)(**point_kwargs)
            else:
                point_out = self.point_condition(**point_kwargs)
        if self.i_enabled:
            visual_out = self.visual_condition(**(dict(visual_inputs) if visual_inputs else {}))
        total = add_increments(point_out, visual_out)
        return {"point": point_out, "visual": visual_out, "total": total,
                "enabled": {"P": bool(self.p_enabled), "I": bool(self.i_enabled)}}

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": {"P": bool(self.p_enabled), "I": bool(self.i_enabled)},
            "point": _describe_child(self.point_condition),
            "point_method": self._point_method,
            "visual": _describe_child(self.visual_condition),
            "parameter_count": count_parameters(self),
            "note": "默认全关；关闭侧不注册、不调用；两侧都开时 total = P + I（按结构相加）",
        }


__all__ = [
    "INPUT_HW", "PATCH_SIZE", "DINO_GRID", "DINO_CHANNELS", "OUT_WIDTH", "REDUCED_DIM",
    "HIDDEN_DIM", "SHALLOW_MID_CHANNELS", "SHALLOW_OUT_CHANNELS", "SHALLOW_HIDDEN",
    "SHALLOW_KERNEL", "SHALLOW_STRIDE", "SHALLOW_PADDING", "SHALLOW_TOTAL_STRIDE",
    "I08A_BLOCKS", "HIERARCHY_COARSE_BLOCK", "HIERARCHY_FINE_BLOCK",
    "HIERARCHY_CONTROL_FINE_BLOCK", "LEVELS_CM", "LEVEL_NAMES", "F04B_TREATMENT",
    "F04B_PLAN", "OFF", "SHALLOW_RGB", "I08A", "HIERARCHY", "VISUAL_CONDITIONS",
    "VARIANTS", "DEFAULT_VARIANTS",
    "zero_init_", "count_parameters", "lowpass_3x3", "conv_output_size", "shallow_feature_hw",
    "conv_center_coords", "dino_coords", "legal_uv_mask", "sample_conv_center", "sample_dino",
    "ShallowRGBIncrement", "I08aIncrement", "HierarchicalIncrement", "OffVisualCondition",
    "DinoIntermediateTap", "extract_dino_intermediates", "build_visual_condition",
    "build_condition", "F04BSlot", "F04BEntry", "build_f04b_entry", "f04b_entry",
    "combine_f04b_fine_residual", "combine_f04b_coarse_features",
    "add_increments", "PIComposition",
]
