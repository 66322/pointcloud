"""IMG-FREQ-01: Controlled multi-position frequency guidance models on _rgb_base.

Directly compares six structurally distinct positions under identical frozen DINOv2-L/14
weights, identical head initialization (HEAD_SEED=24549500), identical nuScenes sparse
projection labels, and strict step-0 identity equivalence (zero-initialized output layers):

- ``ctrl_equal_capacity_nofreq``:
    Aligned (12, 18, 24) layers, NO frequency split (fixes the slot-asymmetry confound in
    the older ``rgb_feature_variants`` where multilayer used 3 slots vs 2 for semantic_detail).
- ``pos_a_pre_input_wavelet``:
    Position A (Pre-Encoding): 2D Haar DWT high-frequency residual modulation applied directly
    to input RGB BEFORE frozen ``vit.patch_embed`` (supports ViT gradient checkpointing).
- ``pos_b_patch_embed_evp``:
    Position B (Patch Embedding, EVP-style): Extracts pre-patchification 2D rFFT + 2-level
    Haar DWT high-frequency cues from full-res RGB and injects a zero-init residual into the
    patch tokens immediately AFTER ``vit.patch_embed + pos_embed`` (before block 0).
- ``pos_c_shallow_vit_adapter``:
    Position C (Shallow/Mid ViT Encoder): Content-adaptive frequency bottleneck adapters
    hooked onto ViT blocks [2, 5, 11] (1-based layers 3/6/12), registered on ``self.freq_adapters``
    (outside ``encoder.vit.blocks``) to prevent the historical ``img_enc|block`` 0.1x LR trap.
- ``pos_d_post_alpf_ahpf``:
    Position D (Post-Encoding): Pure-PyTorch Content-Adaptive ALPF + AHPF + Offset Resampling
    applied to aligned (12, 18, 24) frozen ViT layer maps (zero backprop through ViT).
- ``pos_e_parallel_hires_wavelet_fusion``:
    Position E (Parallel Pre-Encoding High-Res Wavelet Stream + Cross-Scale Semantic-Gated
    Fusion): Extracts 2-level lossless Haar DWT high-frequency features at 1/2 and 1/4 RGB
    resolution BEFORE patchification, then gates them at continuous query coordinates ``uv``
    using deep ALPF-smoothed DINOv2 semantic context + sub-patch relative coordinates.
    Zero backprop through the 24 frozen ViT blocks!
"""
from __future__ import annotations

import importlib.util
import math
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
RGB_BASE = HERE.parent / "_rgb_base"
if str(RGB_BASE) not in sys.path:
    sys.path.insert(0, str(RGB_BASE))


def _load_rgb_base_mod(filename: str, unique_name: str):
    if unique_name in sys.modules:
        return sys.modules[unique_name]
    spec = importlib.util.spec_from_file_location(unique_name, RGB_BASE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = mod
    spec.loader.exec_module(mod)
    return mod


base_model = _load_rgb_base_mod("model.py", "_img_freq_rgb_base_model")
pathmod = _load_rgb_base_mod("paths.py", "_img_freq_rgb_base_paths")

from operators import (  # noqa: E402
    ContentAdaptiveFreqFilter,
    FFTBandDecomposer,
    HaarWavelet2D,
    InverseHaarWavelet2D,
)

PATCH = pathmod.PATCH
INPUT_HW = pathmod.INPUT_HW
GRID = pathmod.GRID
FEATURE_CHANNELS = pathmod.DINO_CHANNELS
HIDDEN = pathmod.HIDDEN
CLASSES = pathmod.CLASSES
HEAD_SEED = base_model.HEAD_SEED

ALIGNED_LAYERS = (12, 18, 24)  # 1-based; ALL multilayer/post arms share identical 3 slots!
SHALLOW_ADAPTER_LAYERS = (3, 6, 12)  # 1-based blocks [2, 5, 11] for Position C
REDUCED = 64
HIRES_CHANNELS = 32
COORD_CHANNELS = 2

VARIANTS = (
    "ctrl_equal_capacity_nofreq",
    "pos_a_pre_input_wavelet",
    "pos_b_patch_embed_evp",
    "pos_c_shallow_vit_adapter",
    "pos_d_post_alpf_ahpf",
    "pos_e_parallel_hires_wavelet_fusion",
)

GRAD_THROUGH_VIT_VARIANTS = frozenset({
    "pos_a_pre_input_wavelet",
    "pos_b_patch_embed_evp",
    "pos_c_shallow_vit_adapter",
})

TREATMENTS = {name: f"img_freq_{name}" for name in VARIANTS}


def zero_init(module: nn.Module) -> nn.Module:
    with torch.no_grad():
        if getattr(module, "weight", None) is not None:
            module.weight.zero_()
        if getattr(module, "bias", None) is not None:
            module.bias.zero_()
    return module


def sample_grid_feature(feature: torch.Tensor, uv: torch.Tensor, input_hw: Tuple[int, int]) -> torch.Tensor:
    """Bilinear sample ``feature [B,C,h,w]`` at continuous original pixel coords ``uv [B,N,2]``."""
    if uv.shape[1] == 0:
        return feature.new_zeros((feature.shape[0], 0, feature.shape[1]))
    grid = base_model.normalize_coords(uv, input_hw).unsqueeze(1)
    sampled = F.grid_sample(feature.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled.squeeze(2).transpose(1, 2)


def subpatch_relative_coords(
    uv: torch.Tensor,
    input_hw: Tuple[int, int] = INPUT_HW,
    patch: int = PATCH,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(patch_row, patch_col, rx, ry)`` with ``rx, ry in [-0.5, 0.5]``."""
    h, w = int(input_hw[0]), int(input_hw[1])
    rows_n, cols_n = h // patch, w // patch
    u = uv[..., 0].clamp(0.0, float(w - 1))
    v = uv[..., 1].clamp(0.0, float(h - 1))
    cols = torch.clamp(torch.floor((u + 0.5) / patch), 0, cols_n - 1).long()
    rows = torch.clamp(torch.floor((v + 0.5) / patch), 0, rows_n - 1).long()
    cu = cols.to(u.dtype) * patch + (patch - 1) / 2.0
    cv = rows.to(v.dtype) * patch + (patch - 1) / 2.0
    return rows, cols, (u - cu) / patch, (v - cv) / patch


# ---------------------------------------------------------------- Position-specific sub-modules
class PreInputWaveletModulator(nn.Module):
    """Position A: Pre-encoding Haar DWT high-frequency input modulation.

    Computes ``I_tilde = I + tanh(gamma) * IDWT(0, Delta_HF(LL, HF))`` where the output
    convolution of ``Delta_HF`` is strictly zero-initialized, guaranteeing ``I_tilde == I``
    at step 0 while providing immediate non-zero gradient to ``Delta_HF`` at step 1.
    """

    def __init__(self, hidden: int = 24):
        super().__init__()
        self.dwt = HaarWavelet2D()
        self.idwt = InverseHaarWavelet2D()
        self.net = nn.Sequential(
            nn.Conv2d(12, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 9, kernel_size=1),
        )
        zero_init(self.net[-1])
        # Non-zero scale init (0.5 -> tanh ~ 0.46) avoids bilinear dead-gate saddle!
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.last_delta_abs = 0.0

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        target_hw = (image.shape[-2], image.shape[-1])
        ll, lh, hl, hh = self.dwt(image)
        subbands = torch.cat((ll, lh, hl, hh), dim=1)  # (B, 12, H/2, W/2)
        delta_hf = self.net(subbands)
        d_lh, d_hl, d_hh = delta_hf.chunk(3, dim=1)
        zero_ll = torch.zeros_like(ll)
        delta_img = torch.tanh(self.scale) * self.idwt(zero_ll, d_lh, d_hl, d_hh, target_hw=target_hw)
        self.last_delta_abs = float(delta_img.detach().abs().mean())
        return image + delta_img


class PatchEmbedEVPPrompter(nn.Module):
    """Position B: Explicit high-frequency prompt injected immediately after patch_embed.

    Extracts pre-patchification FFT radial high-frequency + Haar DWT high-frequency from
    full-resolution RGB, encodes to the ViT token grid ``(H/p, W/p)``, and outputs a
    zero-initialized 1024-d residual added to the patch tokens before Transformer block 0.
    """

    def __init__(self, embed_dim: int = FEATURE_CHANNELS, hidden: int = 64, cutoff: float = 0.15):
        super().__init__()
        self.fft = FFTBandDecomposer(cutoff=cutoff, sharpness=12.0, learnable_cutoff=False)
        self.dwt = HaarWavelet2D()
        self.stem = nn.Sequential(
            nn.Conv2d(12, hidden, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.to_tokens = nn.Conv2d(hidden, embed_dim, kernel_size=1)
        zero_init(self.to_tokens)
        self.last_delta_abs = 0.0

    def forward(self, image: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
        """Return patch-token additive prompt of shape ``(B, H_g * W_g, D)``."""
        _, img_hf = self.fft(image)
        _, lh, hl, hh = self.dwt(image)
        hf_down = F.interpolate(img_hf, size=lh.shape[-2:], mode="bilinear", align_corners=False)
        cue = torch.cat((hf_down, lh, hl, hh), dim=1)  # (B, 12, H/2, W/2)
        feat = self.stem(cue)
        aligned = F.adaptive_avg_pool2d(feat, grid_hw)
        prompt_map = self.to_tokens(aligned)  # (B, D, H_g, W_g)
        self.last_delta_abs = float(prompt_map.detach().abs().mean())
        return prompt_map.flatten(2).transpose(1, 2)


class ShallowViTFreqAdapter(nn.Module):
    """Position C: Content-adaptive spatial-frequency bottleneck adapter for a ViT block."""

    def __init__(self, embed_dim: int = FEATURE_CHANNELS, rank: int = 48):
        super().__init__()
        self.down = nn.Conv2d(embed_dim, rank, kernel_size=1)
        self.freq = ContentAdaptiveFreqFilter(rank, use_offset=False, use_depth_barrier=False)
        self.mix = nn.Sequential(
            nn.Conv2d(rank * 2, rank, kernel_size=1),
            nn.GELU(),
        )
        self.up = nn.Conv2d(rank, embed_dim, kernel_size=1)
        zero_init(self.up)
        self.last_delta_abs = 0.0

    def forward(self, patch_tokens: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
        b, n, d = patch_tokens.shape
        gh, gw = grid_hw
        fmap = patch_tokens.transpose(1, 2).reshape(b, d, gh, gw)
        z = self.down(fmap)
        z_low, z_high = self.freq(z)
        delta = self.up(self.mix(torch.cat((z_low, z_high), dim=1)))
        self.last_delta_abs = float(delta.detach().abs().mean())
        return patch_tokens + delta.flatten(2).transpose(1, 2)


class ParallelWaveletDetailEncoder(nn.Module):
    """Position E frontend: 2-level lossless Haar DWT high-res detail stream (ZERO ViT backprop).

    Extracts true sub-patch high-frequency structures directly from input RGB at 1/2 and 1/4
    resolutions before 14x14 patchification, producing a 32-d high-res detail map at ~1/4 scale.
    """

    def __init__(self, out_channels: int = HIRES_CHANNELS):
        super().__init__()
        self.dwt = HaarWavelet2D()
        # Level 1 HF (9ch at 1/2 scale) -> stride 2 -> 1/4 scale
        self.hf1_proj = nn.Sequential(
            nn.Conv2d(9, 16, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        # Level 2 HF (9ch at 1/4 scale) + LL2 (3ch) -> 1/4 scale
        self.hf2_proj = nn.Sequential(
            nn.Conv2d(12, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        ll1, lh1, hl1, hh1 = self.dwt(image)  # (B, 3, ceil(H/2), ceil(W/2))
        hf1 = torch.cat((lh1, hl1, hh1), dim=1)  # (B, 9, H/2, W/2)
        ll2, lh2, hl2, hh2 = self.dwt(ll1)  # (B, 3, ceil(H/4), ceil(W/4))
        hf2 = torch.cat((ll2, lh2, hl2, hh2), dim=1)  # (B, 12, H/4, W/4)

        f1 = self.hf1_proj(hf1)
        f2 = self.hf2_proj(hf2)
        if f1.shape[-2:] != f2.shape[-2:]:
            f1 = F.interpolate(f1, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((f1, f2), dim=1))


# ---------------------------------------------------------------- ViT Forward Helpers
def _vit_forward_with_hooks(
    encoder: nn.Module,
    image: torch.Tensor,
    *,
    capture_layers: Tuple[int, ...],
    requires_grad: bool,
    patch_prompt: Optional[torch.Tensor] = None,
    block_adapters: Optional[Dict[int, ShallowViTFreqAdapter]] = None,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """Run ``encoder.vit`` with optional Patch-Embed prompt and/or Shallow Block adapters.

    Strictly preserves frozen ViT parameter immutability (``requires_grad=False`` on ViT
    weights) while allowing input/prompt/adapter gradients to flow when ``requires_grad=True``.
    Compatible with standard timm ViT AND synthetic mock ViTs used in CPU/CUDA smoke tests.
    """
    vit = getattr(encoder, "vit", None)
    if vit is None or not hasattr(vit, "blocks"):
        raise ValueError("Encoder must expose a timm-compatible `.vit` with `.blocks`")
    grid_hw = tuple(int(v) for v in getattr(encoder, "grid", GRID))
    channels = int(getattr(encoder, "channels", FEATURE_CHANNELS))
    prefix = int(getattr(vit, "num_prefix_tokens", 1) or 1)
    batch = image.shape[0]

    captured: Dict[int, torch.Tensor] = {}
    handles = []
    adapter_map = block_adapters or {}

    def make_block_hook(layer_1based: int):
        adapter = adapter_map.get(layer_1based)
        want_capture = layer_1based in capture_layers

        def _hook(_mod, _inp, out):
            modified = out
            if adapter is not None:
                pref, spatial = out[:, :prefix], out[:, prefix:]
                spatial = adapter(spatial.float(), grid_hw).to(out.dtype)
                modified = torch.cat((pref, spatial), dim=1)
            if want_capture:
                captured[layer_1based] = modified
            return modified
        return _hook

    # Patch prompt hook attaches as a pre-hook on block 0 so pos_embed + cls_token are already added!
    if patch_prompt is not None:
        def _pre_block0(_mod, inputs):
            x = inputs[0]
            if x.shape[1] == patch_prompt.shape[1] + prefix:
                x = torch.cat((x[:, :prefix], x[:, prefix:] + patch_prompt.to(x.dtype)), dim=1)
            elif x.shape[1] == patch_prompt.shape[1]:
                x = x + patch_prompt.to(x.dtype)
            else:
                raise RuntimeError(f"Unexpected block 0 input shape {tuple(x.shape)}")
            return (x, *inputs[1:])

        handles.append(vit.blocks[0].register_forward_pre_hook(_pre_block0))

    needed_layers = sorted(set(capture_layers) | set(adapter_map.keys()))
    for layer_num in needed_layers:
        idx = layer_num - 1
        if not 0 <= idx < len(vit.blocks):
            raise ValueError(f"Layer {layer_num} out of range for {len(vit.blocks)} ViT blocks")
        handles.append(vit.blocks[idx].register_forward_hook(make_block_hook(layer_num)))

    try:
        # Never override an outer torch.no_grad() / inference_mode() context during validation or eval!
        effective_grad = bool(requires_grad and torch.is_grad_enabled())
        ctx = torch.enable_grad() if effective_grad else torch.no_grad()
        with ctx:
            if hasattr(vit, "forward_features"):
                out = vit.forward_features(image)
                if isinstance(out, dict):
                    last_tokens = out.get("x_norm_patchtokens", out.get("x_patchtokens"))
                else:
                    last_tokens = out[:, prefix:]
            else:
                # Fallback to encoder.forward when mock encoder does not return dict
                last_map = encoder(image)
                last_tokens = None
    finally:
        for h in handles:
            h.remove()

    norm = getattr(vit, "norm", None)

    def _to_map(tokens: torch.Tensor) -> torch.Tensor:
        spatial = tokens[:, prefix:].float()
        if isinstance(norm, nn.Module):
            spatial = norm(spatial)
        return spatial.reshape(batch, grid_hw[0], grid_hw[1], channels).permute(0, 3, 1, 2).contiguous()

    if last_tokens is not None:
        last_map = last_tokens.float().reshape(batch, grid_hw[0], grid_hw[1], channels).permute(0, 3, 1, 2).contiguous()
    layer_maps = {k: _to_map(v) for k, v in captured.items()}
    return last_map, layer_maps


# ---------------------------------------------------------------- Unified Multi-Position Segmentor
class FrequencyPositionSegmentor(nn.Module):
    """Unified controlled segmentor for IMG-FREQ-01 (Positions A / B / C / D / E + No-Freq Ctrl).

    Compatible with ``full_training/experiments/image/_rgb_base`` training & evaluation loops.
    Exposes ``features(image)`` and ``logits_from_features(features, uv)``, plus explicit
    ``requires_vit_grad`` flag so ``train.py`` knows when to keep autograd active across ViT
    (with optional gradient checkpointing) vs pure frozen ``no_grad`` pass.
    """

    def __init__(
        self,
        encoder: nn.Module,
        variant: str,
        *,
        hidden: int = HIDDEN,
        classes: int = CLASSES,
        head_seed: int = HEAD_SEED,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
        self.encoder = encoder
        self.variant = variant
        self.requires_vit_grad = variant in GRAD_THROUGH_VIT_VARIANTS
        self.grad_checkpointing = bool(grad_checkpointing)
        self.head_hidden = int(hidden)
        self.classes = int(classes)
        self.head_seed = int(head_seed)
        self.patch = int(getattr(encoder, "patch", PATCH))
        self.input_hw = tuple(int(v) for v in getattr(encoder, "input_hw", INPUT_HW))
        self.model_grid = tuple(int(v) for v in getattr(encoder, "grid", GRID))
        self.channels = int(getattr(encoder, "channels", FEATURE_CHANNELS))

        # Enable grad checkpointing on ViT if requested and supported (critical for A/B/C VRAM)
        vit = getattr(encoder, "vit", None)
        if self.requires_vit_grad and self.grad_checkpointing and vit is not None:
            if hasattr(vit, "set_grad_checkpointing"):
                vit.set_grad_checkpointing(True)

        # Shared baseline head (exact same class & deterministic seed initialization)
        self.head = base_model.initialize_head(
            base_model.OriginalPatchHead(self.channels, self.head_hidden, self.classes),
            self.head_seed,
        )

        # Position-specific modules
        self.pre_input_mod: Optional[PreInputWaveletModulator] = None
        self.patch_evp: Optional[PatchEmbedEVPPrompter] = None
        self.freq_adapters: Optional[nn.ModuleDict] = None
        self.reduce: Optional[nn.Conv2d] = None
        self.slot_filters: Optional[nn.ModuleDict] = None
        self.slot_merge: Optional[nn.Conv2d] = None
        self.parallel_wavelet: Optional[ParallelWaveletDetailEncoder] = None
        self.hires_denoise_gate: Optional[nn.Sequential] = None
        self.post_hidden: Optional[nn.Linear] = None
        self.post_gate: Optional[nn.Linear] = None
        self.post_delta: Optional[nn.Linear] = None

        if variant == "pos_a_pre_input_wavelet":
            self.pre_input_mod = PreInputWaveletModulator(hidden=24)
        elif variant == "pos_b_patch_embed_evp":
            self.patch_evp = PatchEmbedEVPPrompter(embed_dim=self.channels, hidden=64, cutoff=0.15)
        elif variant == "pos_c_shallow_vit_adapter":
            # Stored OUTSIDE encoder.vit.blocks -> immune to regex `img_enc|block` 0.1x LR bug!
            num_blocks = len(getattr(getattr(encoder, "vit", None), "blocks", ()))
            adapter_layers = tuple(l for l in SHALLOW_ADAPTER_LAYERS if l <= num_blocks)
            if not adapter_layers:
                adapter_layers = (1,)
            self.adapter_layers = adapter_layers
            self.freq_adapters = nn.ModuleDict({
                str(l): ShallowViTFreqAdapter(embed_dim=self.channels, rank=48)
                for l in adapter_layers
            })
        elif variant in ("ctrl_equal_capacity_nofreq", "pos_d_post_alpf_ahpf", "pos_e_parallel_hires_wavelet_fusion"):
            num_blocks = len(getattr(getattr(encoder, "vit", None), "blocks", ()))
            self.capture_layers = tuple(l for l in ALIGNED_LAYERS if l <= num_blocks)
            if not self.capture_layers:
                self.capture_layers = (num_blocks,)
            self.reduce = nn.Conv2d(self.channels, REDUCED, kernel_size=1)
            if variant in ("pos_d_post_alpf_ahpf", "pos_e_parallel_hires_wavelet_fusion"):
                self.slot_filters = nn.ModuleDict({
                    str(l): ContentAdaptiveFreqFilter(REDUCED, use_offset=True, max_offset_px=1.0)
                    for l in self.capture_layers
                })
                self.slot_merge = nn.Conv2d(REDUCED * 2, REDUCED, kernel_size=1)
            else:
                # Matched-capacity non-frequency 3x3 + 1x1 conv for strict no-freq control
                self.slot_filters = nn.ModuleDict({
                    str(l): nn.Sequential(
                        nn.Conv2d(REDUCED, REDUCED, kernel_size=3, padding=1, groups=REDUCED),
                        nn.GELU(),
                        nn.Conv2d(REDUCED, REDUCED, kernel_size=1),
                    )
                    for l in self.capture_layers
                })
                self.slot_merge = nn.Conv2d(REDUCED * 2, REDUCED, kernel_size=1)

            side_dim = 0
            if variant == "pos_e_parallel_hires_wavelet_fusion":
                self.parallel_wavelet = ParallelWaveletDetailEncoder(out_channels=HIRES_CHANNELS)
                self.hires_denoise_gate = nn.Sequential(
                    nn.Linear(REDUCED + HIRES_CHANNELS + COORD_CHANNELS, HIRES_CHANNELS),
                    nn.GELU(),
                    nn.Linear(HIRES_CHANNELS, HIRES_CHANNELS),
                    nn.Sigmoid(),
                )
                side_dim = HIRES_CHANNELS + COORD_CHANNELS

            hidden_in = REDUCED * (1 + len(self.capture_layers)) + side_dim
            self.post_hidden = nn.Linear(hidden_in, REDUCED)
            self.post_gate = nn.Linear(REDUCED, self.channels)
            self.post_delta = zero_init(nn.Linear(REDUCED, self.channels))

        self.last_stats: Dict[str, float] = {}

    def parameter_groups(self, base_lr: float, weight_decay: float = 0.01) -> List[Dict]:
        """Explicit, audited parameter groups (never relies on brittle regex matching)."""
        head_params = [p for p in self.head.parameters() if p.requires_grad]
        freq_params = [
            p for name, p in self.named_parameters()
            if p.requires_grad and not name.startswith("head.") and not name.startswith("encoder.")
        ]
        # Verify frozen encoder truly has 0 trainable params
        enc_trainable = [n for n, p in self.encoder.named_parameters() if p.requires_grad]
        if enc_trainable:
            raise RuntimeError(f"Frozen encoder leaked trainable params: {enc_trainable[:4]}")
        groups = [{"name": "head", "params": head_params, "lr": base_lr, "weight_decay": weight_decay}]
        if freq_params:
            groups.append({"name": f"freq_{self.variant}", "params": freq_params, "lr": base_lr, "weight_decay": weight_decay})
        return groups

    def features(self, image: torch.Tensor) -> Dict[str, object]:
        """Extract features cleanly supporting both ViT-grad (A/B/C) and ViT-frozen (D/E/Ctrl)."""
        if self.variant == "pos_a_pre_input_wavelet":
            mod_img = self.pre_input_mod(image)
            last_map, _ = _vit_forward_with_hooks(
                self.encoder, mod_img, capture_layers=(), requires_grad=True
            )
            return {"last": last_map, "layers": {}, "image": image}

        if self.variant == "pos_b_patch_embed_evp":
            prompt = self.patch_evp(image, self.model_grid)
            last_map, _ = _vit_forward_with_hooks(
                self.encoder, image, capture_layers=(), requires_grad=True, patch_prompt=prompt
            )
            return {"last": last_map, "layers": {}, "image": image}

        if self.variant == "pos_c_shallow_vit_adapter":
            adapter_dict = {int(k): mod for k, mod in self.freq_adapters.items()}
            last_map, _ = _vit_forward_with_hooks(
                self.encoder, image, capture_layers=(), requires_grad=True, block_adapters=adapter_dict
            )
            return {"last": last_map, "layers": {}, "image": image}

        # D / E / Ctrl: ZERO gradients through frozen ViT!
        last_map, layer_maps = _vit_forward_with_hooks(
            self.encoder, image, capture_layers=self.capture_layers, requires_grad=False
        )
        return {"last": last_map, "layers": layer_maps, "image": image}

    def _head_points(self, points: torch.Tensor) -> torch.Tensor:
        b, n, c = points.shape
        if n == 0:
            return points.new_zeros((b, 0, self.classes))
        gridded = points.transpose(1, 2).reshape(b, c, n, 1)
        return self.head(gridded).reshape(b, self.classes, n).transpose(1, 2)

    def logits_from_features(self, features: Dict[str, object], uv: torch.Tensor) -> torch.Tensor:
        last = features["last"].float()
        logits = base_model.sample_at(self.head(last), uv, self.input_hw)

        if self.variant in GRAD_THROUGH_VIT_VARIANTS:
            delta_abs = 0.0
            if self.pre_input_mod is not None:
                delta_abs = self.pre_input_mod.last_delta_abs
            elif self.patch_evp is not None:
                delta_abs = self.patch_evp.last_delta_abs
            elif self.freq_adapters is not None:
                delta_abs = sum(m.last_delta_abs for m in self.freq_adapters.values()) / len(self.freq_adapters)
            self.last_stats = {"delta_abs_mean": delta_abs, "gate_mean": 1.0}
            return logits

        if uv.shape[1] == 0:
            self.last_stats = {"delta_abs_mean": 0.0, "gate_mean": 0.5}
            return logits

        # Post-encoding / Parallel Wavelet residual refinement at continuous coordinates uv
        sem_map = self.reduce(last)
        sem_pts = sample_grid_feature(sem_map, uv, self.input_hw)  # (B, N, 64)
        layer_maps: Dict[int, torch.Tensor] = features["layers"]
        slot_pts = []
        hf_ratios = []
        for layer_num in self.capture_layers:
            red = self.reduce(layer_maps[layer_num].float())
            filt = self.slot_filters[str(layer_num)]
            if self.variant == "ctrl_equal_capacity_nofreq":
                processed = filt(red)
                merged = self.slot_merge(torch.cat((red, processed), dim=1))
            else:
                f_low, f_high = filt(red)
                merged = self.slot_merge(torch.cat((f_low, f_high), dim=1))
                hf_ratios.append(filt.last_diagnostics.get("high_to_low_energy_ratio", 0.0))
            slot_pts.append(sample_grid_feature(merged, uv, self.input_hw))

        parts = [sem_pts, *slot_pts]
        denoise_gate_mean = None
        if self.parallel_wavelet is not None:
            hires_map = self.parallel_wavelet(features["image"].float())
            hires_pts = sample_grid_feature(hires_map, uv, self.input_hw)  # (B, N, 32)
            _, _, rx, ry = subpatch_relative_coords(uv, self.input_hw, self.patch)
            rel_xy = torch.stack((rx, ry), dim=-1)
            # Semantic-conditioned denoising gate suppresses nuisance road/shadow high-freq!
            denoise_g = self.hires_denoise_gate(torch.cat((sem_pts, hires_pts, rel_xy), dim=-1))
            gated_hires = hires_pts * denoise_g
            parts.append(torch.cat((gated_hires, rel_xy), dim=-1))
            denoise_gate_mean = float(denoise_g.detach().mean())

        h = F.gelu(self.post_hidden(torch.cat(parts, dim=-1)))
        g = torch.sigmoid(self.post_gate(h))
        inc = g * self.post_delta(h)  # Strictly 0 at step 0!

        fp = sample_grid_feature(last, uv, self.input_hw)
        correction = self._head_points(fp + inc) - self._head_points(fp)
        logits = logits + correction

        self.last_stats = {
            "delta_abs_mean": float(inc.detach().abs().mean()),
            "gate_mean": float(g.detach().mean()),
            "hf_to_lf_ratio_mean": (sum(hf_ratios) / len(hf_ratios)) if hf_ratios else 0.0,
            "denoise_gate_mean": denoise_gate_mean,
        }
        return logits

    def logits_at(self, image: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        return self.logits_from_features(self.features(image), uv)

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}

    def load_trainable_state(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Strictly load trainable parameters without touching frozen encoder weights."""
        expected = set(self.trainable_state_dict().keys())
        incoming = set(state_dict.keys())
        missing = sorted(expected - incoming)
        unexpected = sorted(incoming - expected)
        if missing or unexpected:
            raise ValueError(
                f"Trainable checkpoint key mismatch for variant={self.variant}: "
                f"missing={missing[:6]} unexpected={unexpected[:6]}"
            )
        self.load_state_dict(state_dict, strict=False)

    def parameters_by_part(self) -> Dict[str, int]:
        out = {}
        for name, mod in self.named_children():
            if name == "encoder":
                continue
            out[name] = int(sum(p.numel() for p in mod.parameters()))
        return out

    def describe(self) -> Dict[str, object]:
        return {
            "treatment": TREATMENTS[self.variant],
            "variant": self.variant,
            "requires_vit_grad": self.requires_vit_grad,
            "grad_checkpointing": self.grad_checkpointing,
            "trainable_parameters": int(sum(p.numel() for p in self.parameters() if p.requires_grad)),
            "frozen_parameters": int(sum(p.numel() for p in self.parameters() if not p.requires_grad)),
            "parameter_parts": self.parameters_by_part(),
        }


def build(
    variant: str,
    *,
    hidden: int = HIDDEN,
    classes: int = CLASSES,
    head_seed: int = HEAD_SEED,
    encoder: Optional[nn.Module] = None,
    grad_checkpointing: bool = False,
) -> FrequencyPositionSegmentor:
    enc = base_model.FrozenDino() if encoder is None else encoder
    return FrequencyPositionSegmentor(
        enc, variant, hidden=hidden, classes=classes, head_seed=head_seed,
        grad_checkpointing=grad_checkpointing,
    )


def loop_shim(variant: str, grad_checkpointing: bool = False):
    """Drop-in shim for `_rgb_base` evaluation loop (for ViT-frozen arms D/E/Ctrl)."""
    return SimpleNamespace(
        RGBSparseSegmentor=SimpleNamespace(
            build=partial(build, variant, grad_checkpointing=grad_checkpointing)
        )
    )
