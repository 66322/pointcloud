"""原块语义基线（§4.1 组一）与 §4.2 三个变体的接口桩。

模型（协议原文）：冻结 DINOv2-L/14 末层 1024 维，线性降至 128，GELU 后 16 类，双线性回到原坐标。

    image 378×672 ──(冻结 ViT-L/14, patch 14)──▶ 27×48×1024
                  ──1×1 卷积 1024→128──▶ GELU ──1×1 卷积 128→16──▶ 27×48×16 粗 logits
                  ──「双线性回原坐标」：在连续原像素坐标上双线性回采（:func:`sample_at`）

**关于「双线性回原坐标」的实现**：不物化 378×672 的全图 logits（16×378×672 张量对训练没有
额外信息），而是把 27×48 的粗 logits 用 ``grid_sample(align_corners=False)`` 在**同一批连续
原像素坐标**上双线性回采（§4.1「先在连续原像素上定义同一批评测点，再回采不同分辨率的预测」）。
两件事在数学上等价：粗 logits 第 k 列对应输入栅格列 ``14k+6.5``，归一化坐标
``x = 2(u+0.5)/672 - 1`` 与 ``F.interpolate(..., align_corners=False)`` 的上采样口径一致，
且与预测分辨率无关——换成 54×96 的输出只需换粗 logits 的网格，评测点仍是同一批。

**AMP**：编码器冻结且不需要梯度，训练时包在 ``torch.no_grad()`` + ``autocast(bfloat16)`` 里；
分类头在 fp32 计算。因此没有 GradScaler，也不需要梯度缩放（见 setup.py）。

**§4.2 变体（多层等容量 / 语义与细节 / 块内 RGB 细化）不在本包实现**：只保留三个接口桩，
构造即 ``NotImplementedError`` 并写明由哪个后续包实现，避免与后续包重复实现。
"""
import hashlib
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import paths as pathmod                                     # noqa: E402

PATCH = pathmod.PATCH
INPUT_HW = pathmod.INPUT_HW
FEATURE_CHANNELS = pathmod.DINO_CHANNELS
GRID = pathmod.GRID
VARIANT_MESSAGES = {
    "multilayer_equal_capacity": (
        "§4.2 多层等容量组（第 12/18/24 层空间 token、降维 + 门控 + 残差、输入原特征不分频）"
        "由后续包 experiments/image/_rgb_multilayer 实现；本包只留接口位置，不实现具体变体。"),
    "semantic_detail": (
        "§4.2 语义与细节组（中间层 3×3 低通取低频主体、原值减低频得局部差异、输出给相同分类头）"
        "由后续包 experiments/image/_rgb_multilayer 实现；本包只留接口位置。"),
    "intra_patch_rgb": (
        "§4.2 块内 RGB 细化组（归一化后 3×3 卷积两次步幅 2 → 16→32 通道、拼块内横纵相对坐标 34 维、"
        "末层零初始化增量）由后续包 experiments/image/_rgb_multilayer 实现；本包只留接口位置。"),
}
HEAD_SEED = pathmod.SEED          # 分类头初值种子：§4.2 各组必须共用同一分类头初值


# ---------------------------------------------------------------- 冻结 DINOv2-L/14
def _create_vit(timm, name, input_hw):
    """timm 构建 DINOv2-L/14；``dynamic_img_size`` / ``img_size`` 按 timm 版本逐条回退。

    ``pretrained=True`` 走 ``HF_HOME``（paths.hf_cache）+ ``HF_HUB_OFFLINE=1`` 的本地缓存：
    缓存缺失时 timm 会直接报错，不会静默给出随机权重（也不会联网）。
    """
    attempts = (
        dict(pretrained=True, num_classes=0, img_size=input_hw, dynamic_img_size=True),
        dict(pretrained=True, num_classes=0, img_size=input_hw),
        dict(pretrained=True, num_classes=0, dynamic_img_size=True),
        dict(pretrained=True, num_classes=0),
    )
    errors = []
    for kwargs in attempts:
        try:
            return timm.create_model(name, **kwargs)
        except Exception as error:                          # noqa: BLE001 - 记录后换下一组参数
            errors.append(f"{kwargs}: {type(error).__name__}: {error}")
    raise RuntimeError(f"timm 无法构建 {name}（离线加载请核对 paths.hf_cache 与 HF_HUB_OFFLINE）："
                       f"逐条尝试记录：{errors}")


class FrozenDino(nn.Module):
    """冻结的 DINOv2-L/14：输入归一化 RGB，输出 27×48×1024 的末层空间 token。"""

    def __init__(self, name=pathmod.DINO_NAME, input_hw=INPUT_HW,
                 channels=FEATURE_CHANNELS, patch=PATCH):
        super().__init__()
        import timm
        self.name = name
        self.patch = int(patch)
        self.channels = int(channels)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        if self.input_hw[0] % self.patch or self.input_hw[1] % self.patch:
            raise ValueError(f"输入 {self.input_hw} 必须能被 patch {self.patch} 整除")
        self.grid = (self.input_hw[0] // self.patch, self.input_hw[1] // self.patch)
        self.vit = _create_vit(timm, name, self.input_hw)
        self.vit.eval()
        self.vit.requires_grad_(False)
        trainable = [key for key, value in self.vit.named_parameters() if value.requires_grad]
        if trainable:                       # 冻结审计：构造时就断言，不留到训练中途
            raise RuntimeError(f"编码器参数未全部冻结：{trainable[:4]}")
        self.extractor = None

    def train(self, mode=True):
        """冻结模块永远是 eval（避免上层 ``model.train()`` 把它切回训练态）。"""
        return super().train(False)

    @torch.no_grad()
    def forward(self, image):
        """``image`` [B,3,H,W] → [B,1024,27,48]（float32，量化交给调用方的 autocast）。"""
        if tuple(image.shape[-2:]) != self.input_hw:
            raise ValueError(f"编码器输入期望 {self.input_hw}，实际 {tuple(image.shape[-2:])}")
        tokens, extractor = self._patch_tokens(image)
        if self.extractor is None:
            self.extractor = extractor
        batch = image.shape[0]
        rows, columns = self.grid
        tokens = tokens.reshape(batch, rows, columns, self.channels)
        return tokens.permute(0, 3, 1, 2).contiguous().float()

    def _patch_tokens(self, image):
        expected = (image.shape[0], self.grid[0] * self.grid[1], self.channels)
        errors = []
        for name in ("forward_features", "get_intermediate_layers"):
            function = getattr(self, f"_{name}", None)
            try:
                tokens = function(self.vit, image)
            except Exception as error:                      # noqa: BLE001 - 逐条降级后统一报错
                errors.append(f"{name}: {type(error).__name__}: {error}")
                continue
            # timm may return patch-only tokens or include CLS/register tokens.
            prefix = int(getattr(self.vit, "num_prefix_tokens", 1))
            if (prefix and torch.is_tensor(tokens) and
                    tuple(tokens.shape) == (expected[0], expected[1] + prefix, expected[2])):
                tokens = tokens[:, prefix:]
            if tokens is not None and tuple(tokens.shape) == expected:
                return tokens, name
            errors.append(f"{name}: 形状 {None if tokens is None else tuple(tokens.shape)}")
        raise RuntimeError(f"无法从 timm DINOv2 取到 {expected} 的空间 token；尝试记录：{errors}")

    def _forward_features(self, vit, image):
        output = vit.forward_features(image)
        if isinstance(output, dict):
            return output.get("x_norm_patchtokens", output.get("x_patchtokens"))
        return output if torch.is_tensor(output) else None

    def _get_intermediate_layers(self, vit, image):
        if not hasattr(vit, "get_intermediate_layers"):
            return None
        layers = vit.get_intermediate_layers(image, n=1, reshape=False, norm=True)
        return layers[-1] if isinstance(layers, (list, tuple)) else layers

    def fingerprint(self):
        """抽样权重指纹（首层卷积 + 最后一层 block 的 qkv），用于核对各次运行同一份冻结权重。"""
        digest = hashlib.sha256()
        state = self.vit.state_dict()
        for key in sorted(state)[:1] + sorted(state)[-1:]:
            digest.update(key.encode("utf-8"))
            digest.update(state[key].detach().float().cpu().numpy().reshape(-1)[:4096].tobytes())
        return digest.hexdigest()[:16]


# ---------------------------------------------------------------- 分类头（原块语义）
def initialize_head(head, seed=HEAD_SEED):
    """固定种子的确定性初值；§4.2 三个变体必须复用同一初值（协议原文）。"""
    generator = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        for module in head.modules():
            if isinstance(module, nn.Conv2d):
                fan_in = module.in_channels * module.kernel_size[0] * module.kernel_size[1]
                bound = 1.0 / (fan_in ** 0.5)
                module.weight.uniform_(-bound, bound, generator=generator)
                if module.bias is not None:
                    module.bias.uniform_(-bound, bound, generator=generator)
    return head


class OriginalPatchHead(nn.Module):
    """1024 → 128 → GELU → 16（对应 §4.1 的「线性降至 128」）。"""

    def __init__(self, channels=FEATURE_CHANNELS, hidden=pathmod.HIDDEN,
                 classes=pathmod.CLASSES):
        super().__init__()
        self.project = nn.Conv2d(channels, hidden, kernel_size=1)
        self.activate = nn.GELU()
        self.classify = nn.Conv2d(hidden, classes, kernel_size=1)

    def forward(self, features):
        return self.classify(self.activate(self.project(features)))


# ---------------------------------------------------------------- 回采不同分辨率的预测
def normalize_coords(uv, input_hw=INPUT_HW):
    """连续原像素坐标 → ``grid_sample`` 的 [-1,1] 归一化坐标（``align_corners=False``）。

    只依赖原像素坐标与输入栅格尺寸，与预测分辨率无关：这就是「同一批评测点回采不同分辨率
    预测」的实现。
    """
    height, width = int(input_hw[0]), int(input_hw[1])
    x = (uv[..., 0] + 0.5) / width * 2.0 - 1.0
    y = (uv[..., 1] + 0.5) / height * 2.0 - 1.0
    return torch.stack((x, y), dim=-1)


def sample_at(logits, uv, input_hw=INPUT_HW):
    """粗 logits [B,C,R,Cc] 在连续原像素坐标 [B,N,2] 上双线性回采 → [B,N,C]。"""
    if logits.dim() != 4 or uv.dim() != 3:
        raise ValueError(f"期望 logits [B,C,R,Cc] 与 uv [B,N,2]，实际 {tuple(logits.shape)} / "
                         f"{tuple(uv.shape)}")
    if uv.shape[1] == 0:                     # 空图/整批无监督：不调用 grid_sample
        return logits.new_zeros((logits.shape[0], 0, logits.shape[1]), dtype=torch.float32)
    grid = normalize_coords(uv, input_hw).unsqueeze(1)       # [B,1,N,2]
    sampled = F.grid_sample(logits.float(), grid, mode="bilinear",
                            padding_mode="border", align_corners=False)
    expected = (logits.shape[0], logits.shape[1], 1, uv.shape[1])
    if tuple(sampled.shape) != expected:
        raise ValueError(f"回采形状异常：{tuple(sampled.shape)} != {expected}")
    return sampled.squeeze(2).transpose(1, 2)                # [B,N,C]


# ---------------------------------------------------------------- §4.2 接口桩
class MultilayerEqualCapacity(nn.Module):
    """§4.2 组二「多层等容量」的接口桩（不实现）。"""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(VARIANT_MESSAGES["multilayer_equal_capacity"])


class SemanticDetail(nn.Module):
    """§4.2 组三「语义与细节」的接口桩（不实现）。"""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(VARIANT_MESSAGES["semantic_detail"])


class IntraPatchRGB(nn.Module):
    """§4.2 组四「块内 RGB 细化」的接口桩（不实现）。"""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(VARIANT_MESSAGES["intra_patch_rgb"])


VARIANT_MODULES = {"multilayer_equal_capacity": MultilayerEqualCapacity,
                   "semantic_detail": SemanticDetail,
                   "intra_patch_rgb": IntraPatchRGB}


# ---------------------------------------------------------------- 整网
class RGBSparseSegmentor(nn.Module):
    """原块语义基线：冻结编码器 + 线性头；提供回采接口与变体工厂（变体未实现）。"""

    def __init__(self, encoder, hidden=pathmod.HIDDEN, classes=pathmod.CLASSES,
                 head_seed=HEAD_SEED):
        super().__init__()
        self.encoder = encoder
        self.classes = int(classes)
        self.head = initialize_head(
            OriginalPatchHead(getattr(encoder, "channels", FEATURE_CHANNELS), hidden, classes),
            head_seed)

    @classmethod
    def build(cls, hidden=pathmod.HIDDEN, classes=pathmod.CLASSES, variant=None):
        """建整网。``variant`` 只用于明确拒绝 §4.2 的四个组（本包不实现）。"""
        if variant is not None:
            return cls.build_variant(variant, hidden=hidden, classes=classes)
        return cls(FrozenDino(), hidden=hidden, classes=classes)

    @staticmethod
    def build_variant(name, **kwargs):
        if name not in VARIANT_MODULES:
            raise ValueError(f"未知变体 {name}；§4.1 原块语义基线请用 variant=None")
        raise NotImplementedError(VARIANT_MESSAGES[name])

    def forward(self, image):
        """[B,3,H,W] → 粗 logits [B,16,27,48]（回采由 :func:`sample_at` 完成）。"""
        return self.head(self.encoder(image))

    def features(self, image):
        """编码器特征 [B,1024,27,48]；训练时调用方用 ``no_grad + autocast`` 包住它。"""
        return self.encoder(image)

    def logits_from_features(self, features, uv):
        """冻结特征（bf16/fp32）→ fp32 分类头 → 在连续原像素坐标处回采 [B,N,16]。"""
        return sample_at(self.head(features.float()), uv,
                         getattr(self.encoder, "input_hw", INPUT_HW))

    def logits_at(self, image, uv):
        """一步得到连续原像素坐标处的 logits：[B,3,H,W] + [B,N,2] → [B,N,16]。"""
        return self.logits_from_features(self.encoder(image), uv)

    def trainable_state_dict(self):
        """只含可训练部分（不含冻结编码器）：检查点保持 MB 级，评测重新离线加载 DINO。"""
        return {key: value for key, value in self.state_dict().items()
                if not key.startswith("encoder.")}

    def load_trainable_state(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or any(not key.startswith("encoder.") for key in missing):
            raise ValueError(f"可训练权重不匹配：missing={missing[:4]} unexpected={unexpected[:4]}")
        return self

    def describe(self):
        return {
            "treatment": pathmod.TREATMENT,
            "encoder": getattr(self.encoder, "name", None),
            "encoder_frozen": True,
            "encoder_channels": getattr(self.encoder, "channels", None),
            "patch": getattr(self.encoder, "patch", None),
            "grid": list(getattr(self.encoder, "grid", GRID)),
            "input_hw": list(getattr(self.encoder, "input_hw", INPUT_HW)),
            "head": f"{FEATURE_CHANNELS}->{pathmod.HIDDEN}->GELU->{pathmod.CLASSES}",
            "head_seed": HEAD_SEED,
            "trainable_parameters": int(sum(p.numel() for p in self.parameters()
                                            if p.requires_grad)),
            "total_parameters": int(sum(p.numel() for p in self.parameters())),
            "frozen_parameters": int(sum(p.numel() for p in self.parameters()
                                         if not p.requires_grad)),
            "resample": "粗 logits 在连续原像素坐标上 grid_sample 双线性回采（align_corners=False）",
            "variants": {name: "未实现（接口桩，见 model.VARIANT_MESSAGES）" for name in VARIANT_MODULES},
        }
