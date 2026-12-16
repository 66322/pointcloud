"""B1–B5 图像分支：上采样、视觉质量与频域细节 —— 独立实验实现。

研究问题：DITR 用冻结的 DINOv2-L 提供图像特征，但它是 **patch 14、无高分辨率细节**，
且在多相机拼接/低照度/压缩伪影下会退化。本实验研究四类改进：

  **B1 上采样**（`ImageFeatureUpsampler`）：双线性 / 引导式 / 官方 ANYUP / LoftUp /
      UPLift / JAFAR / DiVeUp 等把 14×14 patch 特征放大到像素级，含 `official_anyup_grid`、
      `local_hires_tokens`（局部高分辨率 token）。
  **B2 视觉质量**（`VisualFeatureDenoiser`）：逐层幅值裁剪 / 高范数抑制 / 空间平滑代理 / 谱域 QKV，
      目的不是"更好看"，而是让退化图像的特征分布不塌。
  **B3 频域与融合**（`FrequencyDetailEnhancer`、`PyramidalImageFusion`、`depth_boundary_gate`、
      `load_freqfusion`）：频谱细节增强、金字塔式多尺度融合、按深度边界门控。
  **B4 适配器**（`VisualAdapterSuite`、`LowRankWeight`、`SpectralWeightAttenuation`、
      `install_official_rein`）：冻结骨干下的轻量适配（LoRA / 残差 / 官方 REIN token）。
  **B5 骨干规格**（`IMAGE_BACKBONE_SPECS`、`DinoV3Encoder`、`load_dinov3`）：换骨干的规格登记与封装。

**只依赖 math/torch**：上游能力（编码器实例、资源路径、API 类）全部通过参数注入，
不在模块里 import 上游 —— 这是"自足型"实验的正确写法。

迁移来源：`pointcloud_lab/image_branch.py`（2026-12-10，逐字复制，计算逻辑未改）。
迁移期由 `tests/test_image_branch_consistency.py` 守护。
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

IMAGE_BACKBONE_SPECS = {
    "dinov2_vitl14": {"channels": 1024, "patch_size": 14, "compatible_with_ditr": True, "source": "facebookresearch/dinov2"},
    "dinov3_vitl16": {"channels": 1024, "patch_size": 16, "compatible_with_ditr": False, "source": "facebookresearch/dinov3 (arXiv:2508.10104)"},
    "dinov3_vitb16": {"channels": 768, "patch_size": 16, "compatible_with_ditr": False, "source": "facebookresearch/dinov3 (arXiv:2508.10104)"},
}


class ImageFeatureUpsampler(nn.Module):
    """B1: Image feature super-resolution / upsampling (nearest, bilinear, AnyUp-style, UPLiFT-style, JAFAR-RoPE, RGB-guided)."""

    MODES = ("nearest", "bilinear", "anyup_linear", "uplift_fast", "jafar_rope", "rgb_guided_refine", "hard_region_hires")

    def __init__(self, feat_channels, mode="bilinear", scale=4, guide_channels=32):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported upsampler mode: {mode}")
        self.mode = mode
        self.scale = scale
        if mode in {"anyup_linear", "uplift_fast", "jafar_rope", "rgb_guided_refine", "hard_region_hires"}:
            self.rgb_proj = nn.Sequential(
                nn.Conv2d(3, guide_channels, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(guide_channels, guide_channels, 3, padding=1),
            )
            if mode in {"anyup_linear", "jafar_rope"}:
                self.feat_key = nn.Conv2d(feat_channels, guide_channels, 1)
            self.refine = nn.Sequential(
                nn.Conv2d(feat_channels + guide_channels, guide_channels, 1),
                nn.GELU(),
                nn.Conv2d(guide_channels, guide_channels, 3, padding=1, groups=guide_channels),
                nn.GELU(),
                nn.Conv2d(guide_channels, feat_channels, 1),
            )
            nn.init.zeros_(self.refine[-1].weight)
            nn.init.zeros_(self.refine[-1].bias)
        if mode == "hard_region_hires":
            self.hard_gate = nn.Sequential(nn.Conv2d(guide_channels, 1, 1), nn.Sigmoid())

    def forward(self, feat, rgb):
        """feat: (B, C, h, w), rgb: (B, 3, H, W) -> (B, C, h*scale, w*scale)."""
        target_hw = (feat.shape[-2] * self.scale, feat.shape[-1] * self.scale)
        if self.mode == "nearest":
            return F.interpolate(feat, size=target_hw, mode="nearest")
        base = F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)
        if self.mode == "bilinear":
            return base

        rgb_resized = F.interpolate(rgb, size=target_hw, mode="bilinear", align_corners=False)
        g = self.rgb_proj(rgb_resized)
        if self.mode == "anyup_linear":
            # Manifold-preserving local linear residual conditioned on RGB guide & feature keys
            k = self.feat_key(base)
            affinity = (g * k).sum(dim=1, keepdim=True) / math.sqrt(g.shape[1])
            w_attn = torch.sigmoid(affinity)
            delta = self.refine(torch.cat((base, g), dim=1))
            return base + w_attn * delta
        if self.mode == "uplift_fast":
            # Progressive 2x step-wise local refinement (O(nT) linear scaling)
            g_coarse = F.interpolate(g, size=feat.shape[-2:], mode="bilinear", align_corners=False)
            cur = feat + self.refine(torch.cat((feat, g_coarse), dim=1))
            steps = max(1, int(math.log2(self.scale)))
            for _ in range(steps):
                cur = F.interpolate(cur, scale_factor=2, mode="bilinear", align_corners=False)
                g_step = F.interpolate(g, size=cur.shape[-2:], mode="bilinear", align_corners=False)
                cur = cur + self.refine(torch.cat((cur, g_step), dim=1))
            if cur.shape[-2:] != target_hw:
                cur = F.interpolate(cur, size=target_hw, mode="bilinear", align_corners=False)
            return cur
        if self.mode == "jafar_rope":
            k = self.feat_key(base)
            # Apply lightweight 2D sinusoidal rotary modulation on keys
            _, c, hh, ww = k.shape
            yy = torch.linspace(-1, 1, hh, device=k.device)[None, None, :, None]
            xx = torch.linspace(-1, 1, ww, device=k.device)[None, None, None, :]
            phase = (yy + xx) * 3.14159
            k_rot = k * torch.cos(phase)
            attn = torch.sigmoid((g * k_rot).sum(dim=1, keepdim=True) / math.sqrt(c))
            return base + attn * self.refine(torch.cat((base, g), dim=1))
        if self.mode == "hard_region_hires":
            gate = self.hard_gate(g)
            return base + gate * self.refine(torch.cat((base, g), dim=1))
        # rgb_guided_refine
        return base + self.refine(torch.cat((base, g), dim=1))


class VisualFeatureDenoiser(nn.Module):
    """B2: Visual feature denoising & artifact suppression.

    Note: 'spatial_smooth_proxy' is a simplified 3x3 depthwise smoothing proxy, NOT SINDER's
    singular-value optimization (which requires tuning DINOv2 early-layer singular vectors).
    'dvt_pe_proxy' is a simplified 1x1 PE-residual proxy, NOT full DVT periodic decomposition.
    """

    MODES = ("none", "high_norm_suppress", "dvt_pe_proxy", "spatial_smooth_proxy", "multilayer_agg")

    def __init__(self, channels, mode="none", num_layers=4, norm_cap=3.0):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported denoiser mode: {mode}")
        self.mode = mode
        self.norm_cap = norm_cap
        if mode == "dvt_pe_proxy":
            self.pe_estimator = nn.Conv2d(channels, channels, 1)
            nn.init.zeros_(self.pe_estimator.weight)
            nn.init.zeros_(self.pe_estimator.bias)
        elif mode == "spatial_smooth_proxy":
            self.smooth_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
            nn.init.constant_(self.smooth_conv.weight, 1.0 / 9.0)
            self.mix = nn.Parameter(torch.tensor(0.0))
        elif mode == "multilayer_agg":
            self.layer_weights = nn.Parameter(torch.zeros(num_layers))

    def forward(self, feat):
        """feat: (B, C, H, W) or list of (B, C, H, W) for multilayer_agg."""
        if self.mode == "none":
            return feat
        if self.mode == "multilayer_agg":
            if not isinstance(feat, (list, tuple)):
                return feat
            w = torch.softmax(self.layer_weights[:len(feat)], dim=0)
            return sum(wi * fi for wi, fi in zip(w, feat))
        if self.mode == "high_norm_suppress":
            norms = torch.linalg.norm(feat, dim=1, keepdim=True).clamp_min(1e-6)
            med = norms.median(dim=-1, keepdim=True).values.median(dim=-2, keepdim=True).values
            cap = med * self.norm_cap
            scale = torch.clamp(cap / norms, max=1.0)
            return feat * scale
        if self.mode == "dvt_pe_proxy":
            return feat - self.pe_estimator(feat)
        if self.mode == "spatial_smooth_proxy":
            alpha = torch.sigmoid(self.mix)
            return (1 - alpha) * feat + alpha * self.smooth_conv(feat)
        return feat


class FrequencyDetailEnhancer(nn.Module):
    """B3: Frequency decomposition (ALPF/AHPF FreqFusion, Haar wavelet, quality-gated AHPF, 3D-guided boundary)."""

    MODES = ("none", "low_freq_alpf", "high_freq_ahpf", "freq_fusion", "haar_wavelet", "quality_gated_ahpf")

    def __init__(self, channels, mode="none"):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported frequency mode: {mode}")
        self.mode = mode
        if mode not in {"none", "haar_wavelet"}:
            self.lpf = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
            nn.init.constant_(self.lpf.weight, 1.0 / 9.0)
        if mode in {"high_freq_ahpf", "haar_wavelet", "quality_gated_ahpf", "freq_fusion"}:
            self.alpha = nn.Parameter(torch.tensor(0.0))
        if mode == "freq_fusion":
            self.low_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, feat, quality_weight=None):
        if self.mode == "none":
            return feat
        if self.mode == "haar_wavelet":
            # 2x2 Haar low/high decomposition and re-synthesis
            b, c, h, w = feat.shape
            pad_h, pad_w = h % 2, w % 2
            x = F.pad(feat, (0, pad_w, 0, pad_h), mode="replicate")
            ll = 0.25 * (x[:, :, 0::2, 0::2] + x[:, :, 0::2, 1::2] + x[:, :, 1::2, 0::2] + x[:, :, 1::2, 1::2])
            ll_up = F.interpolate(ll, size=x.shape[-2:], mode="nearest")[:, :, :h, :w]
            hf = feat - ll_up
            return ll_up + (1.0 + torch.tanh(self.alpha)) * hf
        low = self.lpf(feat)
        if self.mode == "low_freq_alpf":
            return low
        high = feat - low
        if self.mode == "high_freq_ahpf":
            return (1.0 + torch.tanh(self.alpha)) * high
        if self.mode == "quality_gated_ahpf":
            if quality_weight is None:
                raise ValueError("Quality-gated frequency fusion requires a quality estimate")
            return low + quality_weight * (1.0 + torch.tanh(self.alpha)) * high
        return (1.0 + self.low_scale.tanh()) * low + (1.0 + self.alpha.tanh()) * high


class VisualAdapterSuite(nn.Module):
    """B4: VFM adaptation (frozen, adapter, lora, fit3d_concat, rein_token)."""

    MODES = ("frozen", "adapter", "lora", "fit3d_concat", "rein_token")

    def __init__(self, in_channels, out_channels, mode="frozen", rank=16):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported adapter mode: {mode}")
        self.mode = mode
        if mode == "adapter":
            self.down = nn.Conv2d(in_channels, rank, 1)
            self.up = nn.Conv2d(rank, in_channels, 1)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)
        elif mode in {"lora", "fit3d_concat"}:
            self.lora_a = nn.Conv2d(in_channels, rank, 1, bias=False)
            self.lora_b = nn.Conv2d(rank, in_channels, 1, bias=False)
            nn.init.zeros_(self.lora_b.weight)
            if mode == "fit3d_concat":
                self.concat_proj = nn.Conv2d(in_channels * 2, out_channels, 1)
        elif mode == "rein_token":
            self.token_mlp = nn.Sequential(nn.Linear(in_channels, rank), nn.GELU(), nn.Linear(rank, in_channels))
            nn.init.zeros_(self.token_mlp[-1].weight)
            nn.init.zeros_(self.token_mlp[-1].bias)
        if mode != "fit3d_concat" and in_channels != out_channels:
            self.out_proj = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.out_proj = None

    def forward(self, feat):
        if self.mode == "frozen":
            out = feat
        elif self.mode == "adapter":
            out = feat + self.up(F.gelu(self.down(feat)))
        elif self.mode == "lora":
            out = feat + self.lora_b(self.lora_a(feat))
        elif self.mode == "fit3d_concat":
            adapted = feat + self.lora_b(self.lora_a(feat))
            return self.concat_proj(torch.cat((feat, adapted), dim=1))
        elif self.mode == "rein_token":
            b, c, h, w = feat.shape
            flat = feat.flatten(2).transpose(1, 2)
            out = (flat + self.token_mlp(flat)).transpose(1, 2).reshape(b, c, h, w)
        return self.out_proj(out) if self.out_proj is not None else out


class LowRankWeight(nn.Module):
    """Registered low-rank residual on the frozen attention QKV matrix."""

    def __init__(self, out_channels, in_channels, rank=8):
        super().__init__()
        self.left = nn.Parameter(torch.zeros(out_channels, rank))
        self.right = nn.Parameter(torch.empty(rank, in_channels))
        nn.init.kaiming_uniform_(self.right, a=math.sqrt(5))

    def forward(self, weight):
        return weight + (self.left @ self.right).to(weight.dtype)


class SpectralWeightAttenuation(nn.Module):
    """Learned attenuation along a fixed leading singular component."""

    def __init__(self, weight, seed):
        super().__init__()
        matrix = weight.detach().float()
        generator = torch.Generator(device=matrix.device).manual_seed(seed)
        direction = F.normalize(torch.randn(matrix.shape[1], generator=generator, device=matrix.device), dim=0)
        for _ in range(16):
            output = F.normalize(matrix @ direction, dim=0)
            direction = F.normalize(matrix.T @ output, dim=0)
        output = matrix @ direction
        self.register_buffer("left", output)
        self.register_buffer("right", direction)
        self.strength = nn.Parameter(torch.zeros(()))

    def forward(self, weight):
        delta = self.left[:, None] * self.right[None, :]
        return weight - (.25 * self.strength.tanh() * delta).to(weight.dtype)


class PositionalArtifactField(nn.Module):
    """Shared image-position field estimated with patch-aligned translated pairs."""

    def __init__(self, channels):
        super().__init__()
        self.field = nn.Parameter(torch.zeros(1, channels, 27, 48))

    def estimate(self, h, w):
        field = F.interpolate(self.field, size=(h, w), mode="bilinear", align_corners=False)
        return field - field.mean((-1, -2), keepdim=True)

    def forward(self, maps):
        b, v, c, h, w = maps.shape
        field = self.estimate(h, w).to(maps.dtype)
        return (maps.reshape(b * v, c, h, w) - field).reshape_as(maps)


def install_official_rein(model, resources):
    from pathlib import Path
    from types import ModuleType
    from .common import git_state

    try:
        repo = Path(resources["rein_repo"]).resolve(strict=True)
        pin = resources["rein_commit"]
        source = (repo / "simple_reins/reins.py").resolve(strict=True)
    except (KeyError, FileNotFoundError) as error:
        raise ValueError("Rein requires a local official git checkout and pinned commit") from error
    state = git_state(repo)
    if state["sha"] != pin or state["dirty"] or source.parent != repo / "simple_reins":
        raise ValueError("Rein requires the clean official pinned source layout")
    module = ModuleType("official_rein")
    module.__file__ = str(source)
    exec(compile(source.read_bytes(), str(source), "exec"), vars(module))
    encoder = model.backbone.img_enc
    vit = encoder.vit
    prefix = getattr(vit, "num_prefix_tokens", 1)
    adaptation = module.LoRAReins(num_layers=len(vit.blocks), embed_dims=encoder.output_channels,
                                  patch_size=encoder.patch_size, token_length=100, lora_dim=16)
    model.add_module("lab_phase4", adaptation)

    def hook(_block, _inputs, output, layer):
        prefixes, patches = output[:, :prefix], output[:, prefix:]
        return torch.cat((prefixes, adaptation(patches, layer, batch_first=True, has_cls_token=False)), dim=1)

    for layer, block in enumerate(vit.blocks):
        block.register_forward_hook(lambda m, inp, out, layer=layer: hook(m, inp, out, layer))


def frozen_layer_maps(encoder, image, indices):
    """Read normalized, spatially aligned maps in one frozen transformer pass."""
    with torch.no_grad():
        tokens, maps = encoder.vit.forward_intermediates(
            image.flatten(0, 1), indices=indices, norm=True, output_fmt="NCHW")
    batch, views = image.shape[:2]
    maps = [value.reshape(batch, views, *value.shape[1:]) for value in maps]
    encoder.lab_layer_audit = {
        "indices": list(indices), "encoder_passes_per_extraction": 1,
        "extractions": getattr(encoder, "lab_layer_audit", {}).get("extractions", 0) + 1,
        "map_shapes": [list(value.shape) for value in maps],
        "retained_map_payload_bytes": sum(value.numel() * value.element_size() for value in maps),
    }
    return tokens[:, 0].reshape(batch, views, -1), maps


def install_backbone_image_treatment(model, api, method):
    encoder = model.backbone.img_enc
    if method == "b1_input_518":
        return  # The upstream ImageResize transform owns this condition.
    if method == "b4_full_finetune":
        del encoder.train
        encoder.requires_grad_(True)
        return
    vit = getattr(encoder, "vit", None)
    if vit is None or len(vit.blocks) < 2:
        raise ValueError(f"{method} requires a timm ViT with registered transformer blocks")
    if method == "b4_backbone_lora":
        from torch.nn.utils.parametrize import register_parametrization

        for block in vit.blocks:
            qkv = block.attn.qkv
            update = LowRankWeight(qkv.out_features, qkv.in_features)
            register_parametrization(qkv, "weight", update.to(qkv.weight))
        return
    if method == "b2_spectral_qkv":
        from torch.nn.utils.parametrize import register_parametrization

        for i, block in enumerate(vit.blocks):
            qkv = block.attn.qkv
            register_parametrization(qkv, "weight", SpectralWeightAttenuation(qkv.weight, 20261101 + i))
        return
    if method == "b4_backbone_adapter":
        for block in vit.blocks:
            channels = block.attn.qkv.in_features
            adapter = nn.Sequential(nn.Linear(channels, 16), nn.GELU(), nn.Linear(16, channels))
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)
            block.add_module("lab_adapter", adapter.to(block.attn.qkv.weight))
            block.register_forward_hook(lambda current, _inputs, x: x + current.lab_adapter(x))
        return
    if not hasattr(vit, "forward_intermediates"):
        raise ValueError("Multilayer DINO requires timm VisionTransformer.forward_intermediates")
    module = VisualFeatureDenoiser(encoder.output_channels, mode="multilayer_agg", num_layers=2)
    model.add_module("lab_phase4", module)

    def extract(_encoder, data):
        image = data["image"]
        tokens, maps = frozen_layer_maps(encoder, image, [len(vit.blocks) // 2 - 1, len(vit.blocks) - 1])
        features = module(maps)
        return features, tokens, encoder.patch_size

    api.get_image_feat = extract


class DinoV3Encoder(nn.Module):
    patch_size = 16
    output_channels = 1024

    def __init__(self, vit):
        super().__init__()
        self.vit = vit

    def forward(self, image):
        h, w = image.shape[-2:]
        if h % self.patch_size or w % self.patch_size:
            raise ValueError("DINOv3 inputs must be divisible by its patch size")
        output = self.vit.forward_features(image)
        tokens = output["x_norm_patchtokens"]
        b = len(image)
        maps = tokens.transpose(1, 2).reshape(b, self.output_channels, h // self.patch_size, w // self.patch_size)
        return maps, output["x_norm_clstoken"]


def load_anyup(resources, initialize=True):
    from pathlib import Path
    from .common import git_state

    try:
        repo = Path(resources["anyup_repo"]).resolve(strict=True)
        pin = resources["anyup_commit"]
        weight = Path(resources["anyup_paper_weight"]).resolve(strict=initialize)
    except (KeyError, FileNotFoundError) as error:
        raise ValueError("AnyUp requires a local official git checkout, pinned commit and paper checkpoint") from error
    source = git_state(repo)
    if source["sha"] != pin or source["dirty"]:
        raise ValueError("AnyUp checkout must be clean and match its configured commit")
    model = torch.hub.load(str(repo), "anyup", source="local", pretrained=False, use_natten=False, device="cpu")
    if initialize:
        model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    return model.requires_grad_(False).eval()


def official_anyup_grid(model, features, rgb):
    target = (features.shape[-2] * 2, features.shape[-1] * 2)
    if rgb is None or features.shape[0] != rgb.shape[0]:
        raise ValueError("Official AnyUp needs an aligned ImageNet-normalized RGB crop per DINO grid")
    with torch.no_grad(), torch.autocast(device_type=features.device.type, enabled=False):
        output = [model(image[None].float(), values[None].float(), output_size=target, q_chunk_size=1024)
                  for image, values in zip(rgb, features)]
    return torch.cat(output, 0).to(features.dtype)


def local_hires_tokens(encoder, original, data, refine):
    """Re-encode unresampled high-input crops with the same frozen DINO weights."""
    image = data["image"]
    batch, views, channels, height, width = image.shape
    patch = encoder.patch_size
    if height % (2 * patch) or width % (2 * patch):
        raise ValueError("High-resolution input must align with two DINO patch grids")
    coarse = F.interpolate(image.flatten(0, 1), size=(height // 2, width // 2),
                           mode="bilinear", align_corners=False, antialias=True)
    maps, cls, _ = original(encoder, dict(data, image=coarse.reshape(batch, views, channels, height // 2, width // 2)))
    h, w = height // patch, width // patch
    maps = F.interpolate(maps.flatten(0, 1), size=(h, w), mode="bilinear", align_corners=False)
    if refine:
        offsets = data.get("unmix3d_offset", data["offset"]).long()
        if len(offsets) != batch:
            raise ValueError("High-resolution crop selection requires original-frame point offsets")
        steps = offsets.diff(prepend=offsets.new_zeros(1))
        frame = torch.arange(batch, device=image.device).repeat_interleave(steps, output_size=len(data["coord"]))
        grid = (data["image_coord"].float() / patch).floor().long()
        x, y = grid.unbind(-1)
        valid = data["image_mask"] & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        unique = (frame[:, None] * views + torch.arange(views, device=image.device)) * h * w + y * w + x
        point_weight = 1 + data["coord"].float().norm(dim=1).clamp_max(60) / 60
        votes = torch.zeros(batch * views * h * w, device=image.device).index_add_(
            0, unique[valid], point_weight[:, None].expand_as(valid)[valid])
        tile = min(8, h, w)
        windows = F.avg_pool2d(votes.reshape(batch * views, 1, h, w), tile, stride=1).squeeze(1)
        peak, index = windows.flatten(1).max(-1)
        anchors, crops = [], []
        flat = image.flatten(0, 1)
        for frame_id, (value, choice) in enumerate(zip(peak.tolist(), index.tolist())):
            if value > 0:
                top, left = divmod(choice, windows.shape[-1])
                anchors.append((frame_id, top, left))
                crops.append(flat[frame_id, :, top * patch:(top + tile) * patch, left * patch:(left + tile) * patch])
        if crops:
            with torch.no_grad():
                detail, _ = encoder(torch.stack(crops))
            if detail.shape[-2:] != (tile, tile) or detail.shape[1] != maps.shape[1]:
                raise ValueError("Local DINO output and registered high-resolution token grid disagree")
            for pixels, (frame_id, top, left) in zip(detail, anchors):
                maps[frame_id, :, top:top + tile, left:left + tile] = pixels
    return maps.reshape(batch, views, maps.shape[1], h, w), cls, patch


def depth_boundary_gate(data, maps, patch):
    from .sampling import point_validity

    batch, views, _, height, width = maps.shape
    count = batch * views * height * width
    depths = data["lab_depth"].float()
    valid = point_validity(data, maps, patch) & torch.isfinite(depths) & (depths > 0)
    offsets = data.get("unmix3d_offset", data["offset"]).long()
    lengths = offsets.diff(prepend=offsets.new_zeros(1))
    batch_index = torch.arange(batch, device=maps.device).repeat_interleave(lengths, output_size=len(depths))
    x, y = (data["image_coord"].float() / patch).floor().long().unbind(-1)
    cells = (batch_index[:, None] * views + torch.arange(views, device=maps.device)) * height * width + y * width + x
    near = depths.new_full((count,), torch.inf)
    far = depths.new_full((count,), -torch.inf)
    near.scatter_reduce_(0, cells[valid], depths[valid], reduce="amin")
    far.scatter_reduce_(0, cells[valid], depths[valid], reduce="amax")
    near = -F.max_pool2d(-near.reshape(batch * views, 1, height, width), 3, stride=1, padding=1)
    far = F.max_pool2d(far.reshape_as(near), 3, stride=1, padding=1)
    spread = torch.where(near.isfinite() & far.isfinite(), (far - near) / (.8 + .04 * near), 0)
    return (1 + .5 * spread.clamp(0, 1)).to(maps.dtype)


class PyramidalImageFusion(nn.Module):
    """Fuse a learned high-resolution RGB stream with a coarse DINO stream."""

    def __init__(self, channels, frequency=None, cuda_carafe=False):
        super().__init__()
        hidden = 32
        self.high = nn.Sequential(nn.Conv2d(3, hidden, 3, padding=1), nn.GELU())
        self.low = nn.Conv2d(channels, hidden, 1)
        self.project = nn.Conv2d(hidden * 2, channels, 1)
        nn.init.normal_(self.project.weight, std=.001)
        nn.init.zeros_(self.project.bias)
        self.frequency = frequency
        self.cuda_carafe = cuda_carafe

    def forward(self, features, rgb):
        size = (features.shape[-2] * 2, features.shape[-1] * 2)
        low, high = self.low(features), self.high(F.adaptive_avg_pool2d(rgb, size))
        base = F.interpolate(features, size=size, mode="bilinear", align_corners=False)
        if self.frequency is None:
            low = F.interpolate(low, size=size, mode="bilinear", align_corners=False)
        else:
            if rgb.is_cuda and not self.cuda_carafe:
                raise RuntimeError("Official FreqFusion on CUDA requires the compiled MMCV CARAFE operator")
            # Use FP32 inside the external operators and checkpoint each small
            # camera batch to bound saved activations.
            high_parts, low_parts = [], []
            with torch.autocast(device_type=features.device.type, enabled=False):
                for h, l in zip(high.split(2), low.split(2)):
                    _, refined, lifted = self.frequency(h.float(), l.float(), use_checkpoint=self.training and rgb.is_cuda)
                    high_parts.append(refined)
                    low_parts.append(lifted)
            high, low = torch.cat(high_parts), torch.cat(low_parts)
        return base + self.project(torch.cat((high, low), dim=1)).to(base.dtype)


def load_freqfusion(resources):
    from pathlib import Path
    from types import ModuleType
    from .common import git_state

    try:
        repo = Path(resources["freqfusion_repo"]).resolve(strict=True)
        pin = resources["freqfusion_commit"]
        source = (repo / "FreqFusion.py").resolve(strict=True)
    except (KeyError, FileNotFoundError) as error:
        raise ValueError("FreqFusion requires a local official git checkout and pinned commit") from error
    revision = git_state(repo)
    if revision["sha"] != pin or revision["dirty"] or source.parent != repo:
        raise ValueError("FreqFusion requires the clean official pinned source layout")
    module = ModuleType("official_freqfusion")
    module.__file__ = str(source)
    exec(compile(source.read_bytes(), str(source), "exec"), vars(module))
    freq = module.FreqFusion(hr_channels=32, lr_channels=32, compressed_channels=32,
                             feature_resample=True, semi_conv=True, comp_feat_upsample=True)
    return freq, module.carafe.__module__.startswith("mmcv.")


def load_dinov3(resources, initialize=True):
    from pathlib import Path
    from .common import git_state

    try:
        repository = Path(resources["dinov3_repo"]).resolve(strict=True)
        pin = resources["dinov3_commit"]
        weights = Path(resources["dinov3_vitl16_weight"]).resolve(strict=initialize)
    except (KeyError, FileNotFoundError) as error:
        raise ValueError("DINOv3 requires a local official git checkout, pinned commit and initial weights") from error
    source = git_state(repository)
    if source["sha"] != pin or source["dirty"]:
        raise ValueError("DINOv3 checkout must be clean and match its configured commit")
    vit = torch.hub.load(str(repository), "dinov3_vitl16", source="local", pretrained=initialize,
                         weights=str(weights))
    return DinoV3Encoder(vit)
