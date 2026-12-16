"""特征：冻结 DINOv2-L/14 → 128 维视觉特征；稀疏深度/强度/掩码四层卷积 → 128 维几何特征；
在投影位置双线性采样（含越界规则）。两方法共用这一份特征（§5.2「两种可选解法」）。

    image 378×672 ──(冻结 ViT-L/14, patch 14)──▶ 27×48×1024 ──1×1 卷积──▶ 27×48×128
    稀疏深度/强度/掩码 3×378×672 ──4×3×3 卷积(步幅 2,2,2,1；32/64/96/128)──▶ 128×48×84
    两者都在**网络输入像素坐标**上用 ``grid_sample`` 双线性回采（``align_corners=False``）。

复用（不重写）
    * ``experiments/image/_rgb_base/model.py``：``FrozenDino``（timm 构建、取空间 token、冻结审计）与
      ``sample_at`` / ``normalize_coords``（粗特征在连续原像素坐标上双线性回采）。
      该文件 import 时执行 ``import paths as pathmod``；本包也有 ``paths.py``，为避免它读到本包的
      常量，加载期间把 ``sys.modules['paths']`` 临时指向 ``_rgb_base/paths.py``，退出后原样恢复。
      这是一次性别名，不是配置继承。**smoke 不构造 FrozenDino**（本机没有 timm 缓存）。
    * 新层（1×1 投影、四层卷积）随机初始化，按 §5.2「新层随机初始化」。

越界规则：采样一律 ``padding_mode="border"``——图外坐标钳到最近的边界像素（不置零、不外插）。
因此「点被扰动推出画面」时几何特征仍有定义，方法 A 的拒绝头才有东西可学；这也是
``evaluate`` 里「图外率」与「超出搜索窗口比例」分列的原因。
"""
from __future__ import annotations

import sys

import torch
from torch import nn

import paths as pathmod

_RGB_API: dict[str, object] = {}


def rgb_api():
    """按文件加载 ``_rgb_base/model.py``（FrozenDino / sample_at / normalize_coords）。"""
    if "module" in _RGB_API:
        return _RGB_API["module"]
    base = pathmod.RGB_BASE_DIR
    sibling_paths = pathmod.load_module("rgb_base_paths", base / "paths.py")
    saved = sys.modules.get("paths")
    sys.modules["paths"] = sibling_paths
    try:
        module = pathmod.load_module("rgb_base_model", base / "model.py")
    finally:
        if saved is None:
            sys.modules.pop("paths", None)
        else:
            sys.modules["paths"] = saved
    _RGB_API["module"] = module
    return module


def sample_at(feature_map, uv, input_hw=None):
    """特征图 [B,C,R,Cc] 在**网络输入像素坐标** uv [B,N,2] 处双线性回采 → [B,N,C]。"""
    return rgb_api().sample_at(feature_map, uv, tuple(input_hw or pathmod.INPUT_HW))


def model_input_hw():
    return tuple(pathmod.INPUT_HW)


class SparseGeometryNet(nn.Module):
    """稀疏深度/强度/掩码 → 128 维几何特征：四层 3×3 卷积，步幅 2、2、2、1。"""

    def __init__(self, channels=None, strides=None, kernel=3, input_channels=3):
        super().__init__()
        channels = tuple(channels or pathmod.GEOMETRY_CHANNELS)
        strides = tuple(strides or pathmod.GEOMETRY_STRIDES)
        if len(channels) != len(strides):
            raise ValueError("通道数与步幅数必须一致")
        layers, previous = [], int(input_channels)
        for channel, stride in zip(channels, strides):
            layers += [nn.Conv2d(previous, int(channel), kernel_size=int(kernel),
                                 stride=int(stride), padding=int(kernel) // 2),
                       nn.GELU()]
            previous = int(channel)
        self.layers = nn.Sequential(*layers)
        self.channels = tuple(int(value) for value in channels)

    def forward(self, raster):
        return self.layers(raster)


class FeatureExtractor(nn.Module):
    """冻结视觉编码器 + 1×1 投影 + 几何卷积；对外只暴露「特征图」与「逐点采样」。"""

    def __init__(self, encoder=None, hidden=None, image_channels=None):
        super().__init__()
        self.hidden = int(hidden or pathmod.HIDDEN)
        self.encoder = rgb_api().FrozenDino() if encoder is None else encoder
        self.encoder.eval()
        self.encoder.requires_grad_(False)
        self.projection = nn.Conv2d(int(image_channels or pathmod.DINO_CHANNELS),
                                    self.hidden, kernel_size=1)
        self.geometry = SparseGeometryNet()
        # 训练器按协议 AMP 打开：冻结编码器前向用 bf16 autocast，头部（像素/坐标回归）保持 fp32，
        # 避免 bf16 的 8 位尾数影响厘米级坐标监督。evaluate / smoke 保持关闭。
        self.amp = False

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()                 # 冻结编码器永远是 eval
        return self

    def image_features(self, image):
        """[B,3,H,W] → 视觉特征 [B,128,27,48]（编码器 no_grad + 可选 bf16，投影层可训练）。"""
        if tuple(image.shape[-2:]) != model_input_hw():
            raise ValueError(f"图像输入期望 {model_input_hw()}，实际 {tuple(image.shape[-2:])}")
        with torch.no_grad():
            if self.amp and image.is_cuda:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    tokens = self.encoder(image)
            else:
                tokens = self.encoder(image)
        return self.projection(tokens.float())

    def geometry_features(self, raster):
        """[B,3,H,W] → 几何特征 [B,128,H/8,W/8]。"""
        return self.geometry(raster)

    def point_features(self, image_map, geometry_map, uv, input_hw=None):
        """在**失准投影**位置采样两路特征 → ``(image_feat, geometry_feat)``，各 [B,N,128]。"""
        return (sample_at(image_map, uv, input_hw), sample_at(geometry_map, uv, input_hw))

    def describe(self):
        trainable = [parameter for parameter in self.parameters() if parameter.requires_grad]
        return {"dino": getattr(self.encoder, "name", None),
                "dino_frozen": not any(parameter.requires_grad
                                       for parameter in self.encoder.parameters()),
                "dino_grid": list(getattr(self.encoder, "grid", pathmod.GRID)),
                "hidden": self.hidden,
                "geometry_channels": list(self.geometry.channels),
                "geometry_strides": list(pathmod.GEOMETRY_STRIDES),
                "trainable_parameters": int(sum(parameter.numel() for parameter in trainable)),
                "encoder_amp": bool(self.amp),
                "sampling": "grid_sample bilinear, align_corners=False, padding_mode=border"}
