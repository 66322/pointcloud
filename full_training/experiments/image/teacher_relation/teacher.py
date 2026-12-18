"""冻结 DINOv2-L/14 教师：前视图像 → `(S, 1296, 1024)` 逐块 L2 归一化向量。

口径（§7）
    * 模型 `vit_large_patch14_reg4_dinov2`，timm 构建，`pretrained=True` 走 `hf_cache` 本地缓存
      （调用方已设 `HF_HOME` / `HF_HUB_OFFLINE=1`）；
    * `eval()` + `torch.no_grad()`，**所有参数 requires_grad=False**（构造时断言），
      `train()` 被覆盖为恒 eval（即使外部误调 `model.train()` 也不会解冻）；
    * 只用 `CAM_FRONT`，输入 378×672 → 27×48 = 1296 个 patch token，去掉 cls/register
      特殊 token；形状不符直接报错，不静默降级；
    * 输入按预训练口径归一化：数值由 `setup.set_pretraining_normalization` 在上游
      `ImageNormalize` 上固定（DINOv2 = ImageNet 均值方差），这里**不再做第二次归一化**；
    * 特征**不落盘**：训练步内对当前 batch 的前视图像做一次冻结前向；T1 不调用本模块。

timm 的 DINOv2 在不同版本里 `forward_features` 的返回形式不同（dict / 前置 token 张量），
所以按 `dict -> get_intermediate_layers -> forward_intermediates -> 手写 patch 前向` 依次尝试，
最后**强制断言** token 形状是 `(S, 1296, 1024)`。
"""
import torch
from torch import nn
from torch.nn import functional as F

EXTRACTORS = ("forward_features_dict", "get_intermediate_layers", "forward_intermediates",
              "manual_patch_forward")


class BlockTeacher(nn.Module):
    """冻结的图像块教师（只在训练期、只有 T2/T3 调用）。"""

    def __init__(self, protocol, device="cuda"):
        super().__init__()
        import timm

        config = protocol["teacher"]
        self.name = config["model"]
        self.height, self.width = (int(value) for value in config["input_hw"])
        self.rows, self.columns = (int(value) for value in config["grid"])
        self.patch = int(config["patch"])
        self.channels = int(config["channels"])
        self.tokens = self.rows * self.columns
        if self.tokens != int(config["tokens"]):
            raise ValueError(f"网格 {self.rows}x{self.columns} 与协议登记的 token 数 "
                             f"{config['tokens']} 不一致")
        self.autocast = str(config.get("autocast", "bfloat16")) != "none"
        self.normalization = dict(config.get("normalization") or {})
        self.extractor = None
        self.vit = _create_vit(timm, self.name, (self.height, self.width))
        self.vit.eval()
        self.vit.requires_grad_(False)
        for parameter in self.vit.parameters():
            if parameter.requires_grad:
                raise RuntimeError("教师参数必须全部 requires_grad=False")
        self.eval()
        self.to(device)

    def train(self, mode=True):
        """教师恒为 eval：权重冻结、特征不带 BatchNorm 训练态，也不进优化器。"""
        return super().train(False)

    @torch.no_grad()
    def forward(self, image, front_slot):
        """`image` 形状 [S, V, 3, H, W]（S = Mix3D 之后的帧槽位数）→ [S, 1296, C]。"""
        if image.dim() != 5:
            raise ValueError(f"批内 image 期望 [S,V,3,H,W]，实际 {tuple(image.shape)}")
        if not image.is_floating_point():
            raise ValueError(f"图像是整数张量 {image.dtype}：说明没有经过上游 ImageNormalize，"
                             "教师输入必须先按预训练口径归一化")
        if image.shape[-2:] != (self.height, self.width):
            raise ValueError(f"教师输入期望 {self.height}x{self.width}，实际 "
                             f"{tuple(image.shape[-2:])}；请核对上游 ImageResize 的目标尺寸")
        views = image.shape[1]
        if not 0 <= front_slot < views:
            raise ValueError(f"CAM_FRONT 下标 {front_slot} 超出批内相机数 {views}")
        camera = image[:, front_slot].float()
        enabled = self.autocast and camera.is_cuda
        with torch.autocast(device_type=camera.device.type, dtype=torch.bfloat16,
                            enabled=enabled):
            tokens, extractor = self._patch_tokens(camera)
        if self.extractor is None:
            self.extractor = extractor
        tokens = tokens.float()
        expected = (len(camera), self.tokens, self.channels)
        if tuple(tokens.shape) != expected:
            raise RuntimeError(f"教师 token 形状 {tuple(tokens.shape)} != 期望 {expected}；"
                               f"实际使用的提取路径 {extractor}")
        return F.normalize(tokens, dim=-1)

    def _patch_tokens(self, camera):
        vit = self.vit
        order = (EXTRACTORS if self.extractor is None
                 else (self.extractor, *[name for name in EXTRACTORS
                                         if name != self.extractor]))
        errors = []
        for name in order:
            function = getattr(self, f"_{name}", None)
            if function is None:
                continue
            try:
                tokens = function(vit, camera)
            except Exception as error:                      # noqa: BLE001 - 逐条降级后统一报错
                errors.append(f"{name}: {type(error).__name__}: {error}")
                continue
            if tokens is not None and tuple(tokens.shape) == (
                    len(camera), self.tokens, self.channels):
                return tokens, name
            errors.append(f"{name}: 形状 {None if tokens is None else tuple(tokens.shape)}")
        raise RuntimeError("无法用 timm 的 DINOv2 拿到 (S,1296,1024) 的 patch token；"
                           f"逐条尝试记录：{errors}")

    # --- 四条提取路径 -----------------------------------------------------------
    def _forward_features_dict(self, vit, camera):
        output = vit.forward_features(camera)
        if not isinstance(output, dict):
            return None
        tokens = output.get("x_norm_patchtokens", output.get("x_patchtokens"))
        return tokens

    def _get_intermediate_layers(self, vit, camera):
        if not hasattr(vit, "get_intermediate_layers"):
            return None
        layers = vit.get_intermediate_layers(camera, n=1, reshape=False, norm=True)
        tokens = layers[-1] if isinstance(layers, (list, tuple)) else layers
        prefix = int(getattr(vit, "num_prefix_tokens", 1))
        return tokens[:, prefix:]

    def _forward_intermediates(self, vit, camera):
        if not hasattr(vit, "forward_intermediates"):
            return None
        tokens, maps = vit.forward_intermediates(
            camera, indices=[len(vit.blocks) - 1], norm=True, output_fmt="NCHW")
        feature_map = maps[-1] if isinstance(maps, (list, tuple)) else maps
        if feature_map.shape[1] != self.channels:
            raise ValueError(f"中间层通道 {feature_map.shape[1]} != {self.channels}")
        return feature_map.flatten(2).transpose(1, 2)

    def _manual_patch_forward(self, vit, camera):
        """最后兜底：按 timm ViT 的 patch 嵌入 + 位置编码 + 24 层 block 手写前向。"""
        if not all(hasattr(vit, name) for name in ("patch_embed", "blocks", "norm")):
            return None
        tokens = vit.patch_embed(camera)
        if hasattr(vit, "_pos_embed"):
            tokens = vit._pos_embed(tokens)
        if hasattr(vit, "patch_drop"):
            tokens = vit.patch_drop(tokens)
        if hasattr(vit, "norm_pre"):
            tokens = vit.norm_pre(tokens)
        for block in vit.blocks:
            tokens = block(tokens)
        tokens = vit.norm(tokens)
        prefix = int(getattr(vit, "num_prefix_tokens", 1))
        return tokens[:, prefix:]


def _create_vit(timm, name, input_hw):
    """timm 构建 DINOv2-L/14；`dynamic_img_size` 与 `img_size` 按版本回退。"""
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
    raise RuntimeError(f"timm 无法构建 {name}（本地缓存/离线加载请核对 HF_HOME 与 HF_HUB_OFFLINE）；"
                       f"逐条尝试记录：{errors}")


def describe(protocol):
    """写进回执的教师口径（每次训练只读这一个来源）。"""
    config = protocol["teacher"]
    return {"model": config["model"], "input_hw": list(config["input_hw"]),
            "grid": list(config["grid"]), "tokens": config["tokens"],
            "patch": config["patch"], "channels": config["channels"],
            "camera": config["camera"], "frozen": True, "requires_grad": False,
            "mode": "eval + torch.no_grad()（train() 被覆盖为恒 eval）",
            "persist_features": False,
            "features_in_step": "训练步内对当前 batch 前视图像前向（仅 T2/T3）",
            "t1_reads_images": False,
            "normalization": config.get("normalization"),
            "autocast": config.get("autocast")}
