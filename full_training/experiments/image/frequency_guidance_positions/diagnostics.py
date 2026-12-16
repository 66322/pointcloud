"""Mechanism diagnostic suite for IMG-FREQ-01 / 02 / 03 (DEPTH_STANDARD §6.2 #4, #5, #7, #8).

Lightweight, deterministic, tensor-level probes designed to verify *why* a frequency
intervention helps or fails (never relying on final mIoU alone):

1. ``radial_fft_band_profile``: Low / Mid / High 2D FFT power-spectrum energy ratios.
2. ``pretrained_feature_drift``: Cosine similarity & relative L2 drift vs unmodified frozen ViT.
3. ``intrapatch_mixed_class_separation``: Measures whether two points inside the SAME 14x14
   patch (especially with different ground-truth labels) actually receive distinct logits.
4. ``edge_vs_noise_selectivity``: Tests response ratio on structured step edges vs isotropic
   high-frequency Gaussian noise (catches nuisance texture/noise amplification!).
5. ``gradient_and_update_audit``: Records per-parameter-group gradient norms, LR, and real
   weight delta norms across steps 1..k (catches dead-gate saddles & regex LR traps).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def radial_fft_band_profile(
    fmap: torch.Tensor,
    low_cut: float = 0.2,
    high_cut: float = 0.5,
) -> Dict[str, float]:
    """Compute Low / Mid / High 2D radial power-spectrum energy shares of ``(B, C, H, W)``."""
    if fmap.dim() == 5:
        b, v, c, h, w = fmap.shape
        fmap = fmap.reshape(b * v, c, h, w)
    x = fmap.detach().float()
    x = x - x.mean(dim=(-2, -1), keepdim=True)  # remove DC offset
    h, w = x.shape[-2:]
    spec = torch.fft.rfft2(x, norm="ortho")
    power = spec.real.square() + spec.imag.square()

    fy = torch.fft.fftfreq(h, device=x.device, dtype=torch.float32) * 2.0
    fx = torch.fft.rfftfreq(w, device=x.device, dtype=torch.float32) * 2.0
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    radius = torch.sqrt(yy.square() + xx.square()) / 1.41421356

    non_dc = radius > 0.0
    min_nonzero = float(radius[non_dc].min()) if bool(non_dc.any()) else 0.0
    eff_low_cut = max(float(low_cut), min_nonzero * 1.05)
    eff_high_cut = max(float(high_cut), eff_low_cut + 0.1)

    low_m = non_dc & (radius <= eff_low_cut)
    mid_m = non_dc & (radius > eff_low_cut) & (radius < eff_high_cut)
    high_m = non_dc & (radius >= eff_high_cut)

    total = float(power[:, :, non_dc].sum().clamp_min(1e-12))
    e_low = float(power[:, :, low_m].sum())
    e_mid = float(power[:, :, mid_m].sum())
    e_high = float(power[:, :, high_m].sum())
    return {
        "low_band_share": e_low / total,
        "mid_band_share": e_mid / total,
        "high_band_share": e_high / total,
        "high_to_low_ratio": e_high / max(e_low, 1e-12),
    }


@torch.no_grad()
def pretrained_feature_drift(
    modified_map: torch.Tensor,
    baseline_map: torch.Tensor,
) -> Dict[str, float]:
    """Quantify representation drift of modified ViT output vs unmodified frozen ViT."""
    m = modified_map.detach().float()
    b = baseline_map.detach().float()
    cos = F.cosine_similarity(m, b, dim=1).mean()
    rel_l2 = (m - b).norm(dim=1).mean() / b.norm(dim=1).mean().clamp_min(1e-8)
    max_abs = (m - b).abs().max()
    return {
        "cosine_sim_to_frozen": float(cos),
        "relative_l2_drift": float(rel_l2),
        "max_abs_drift": float(max_abs),
    }


@torch.no_grad()
def intrapatch_mixed_class_separation(
    logits: torch.Tensor,
    uv: torch.Tensor,
    labels: torch.Tensor,
    *,
    patch: int = 14,
    input_hw: Tuple[int, int] = (378, 672),
    ignore_index: int = -1,
) -> Dict[str, Optional[float]]:
    """Measure feature/logit separation inside the SAME 14x14 patch for mixed-class vs pure patches.

    Args:
        logits: ``(B, N, C)`` predicted logits at continuous pixel coordinates ``uv``.
        uv: ``(B, N, 2)`` original image pixel coordinates.
        labels: ``(B, N)`` integer semantic labels (``ignore_index`` excluded).
    """
    b, n, c = logits.shape
    h, w = int(input_hw[0]), int(input_hw[1])
    cols_n = w // patch
    rows_n = h // patch
    probs = logits.detach().float().softmax(dim=-1)

    mixed_divs = []
    pure_divs = []
    mixed_patches = 0
    total_multi_patches = 0

    for bi in range(b):
        valid = labels[bi] != ignore_index
        if int(valid.sum()) < 2:
            continue
        u = uv[bi, valid, 0].clamp(0.0, float(w - 1))
        v = uv[bi, valid, 1].clamp(0.0, float(h - 1))
        col = torch.clamp(torch.floor((u + 0.5) / patch), 0, cols_n - 1).long()
        row = torch.clamp(torch.floor((v + 0.5) / patch), 0, rows_n - 1).long()
        pid = row * cols_n + col
        lbl = labels[bi, valid]
        pr = probs[bi, valid]

        uniq, inv, cnt = torch.unique(pid, return_inverse=True, return_counts=True)
        for idx_u in range(len(uniq)):
            if int(cnt[idx_u]) < 2:
                continue
            total_multi_patches += 1
            sel = inv == idx_u
            p_sub = pr[sel]
            # Mean L2 deviation from patch mean probability vector
            div = float((p_sub - p_sub.mean(dim=0, keepdim=True)).norm(dim=-1).mean())
            if len(torch.unique(lbl[sel])) > 1:
                mixed_patches += 1
                mixed_divs.append(div)
            else:
                pure_divs.append(div)

    return {
        "multi_point_patches": float(total_multi_patches),
        "mixed_class_patches": float(mixed_patches),
        "mixed_patch_prob_divergence": (sum(mixed_divs) / len(mixed_divs)) if mixed_divs else None,
        "pure_patch_prob_divergence": (sum(pure_divs) / len(pure_divs)) if pure_divs else None,
    }


@torch.no_grad()
def edge_vs_noise_selectivity(
    model_fn,
    *,
    input_hw: Tuple[int, int] = (378, 672),
    device: torch.device = torch.device("cpu"),
    seed: int = 24549500,
) -> Dict[str, float]:
    """Probe sensitivity of a frequency module to clean step-edges vs pure Gaussian HF noise.

    A healthy semantic-gated / content-adaptive frequency module should respond more strongly
    (or preserve cleaner separation) on structured geometric step-edges than on isotropic
    high-frequency noise added to flat surfaces.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    h, w = int(input_hw[0]), int(input_hw[1])
    flat = torch.zeros((1, 3, h, w), dtype=torch.float32)
    edge = flat.clone()
    edge[:, :, :, w // 2 :] = 1.0
    noise = torch.randn((1, 3, h, w), generator=gen, dtype=torch.float32) * 0.25

    out_flat = model_fn(flat.to(device)).detach().float()
    out_edge = model_fn(edge.to(device)).detach().float()
    out_noise = model_fn(noise.to(device)).detach().float()

    edge_resp = float((out_edge - out_flat).norm())
    noise_resp = float((out_noise - out_flat).norm())
    return {
        "edge_response_l2": edge_resp,
        "noise_response_l2": noise_resp,
        "edge_to_noise_ratio": edge_resp / max(noise_resp, 1e-8),
    }


def gradient_and_update_audit(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    before_params: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, object]:
    """Snapshot per-param-group LR, gradient norm, nonzero grad ratio, and weight update norm."""
    group_report = []
    for idx, group in enumerate(optimizer.param_groups):
        params = [p for p in group["params"] if p.requires_grad]
        g_norms = [float(p.grad.detach().float().norm()) for p in params if p.grad is not None]
        nz = sum(1 for v in g_norms if v > 0.0)
        group_report.append({
            "group_index": idx,
            "name": group.get("name", f"group_{idx}"),
            "lr": float(group["lr"]),
            "num_tensors": len(params),
            "num_params": int(sum(p.numel() for p in params)),
            "tensors_with_nonzero_grad": nz,
            "grad_l2_total": float(sum(v * v for v in g_norms) ** 0.5),
        })

    update_norm = None
    if before_params is not None:
        sq = 0.0
        for name, p in model.named_parameters():
            if name in before_params:
                diff = (p.detach().float() - before_params[name].to(p.device).float())
                sq += float(diff.square().sum())
        update_norm = sq ** 0.5

    return {"param_groups": group_report, "total_param_update_l2": update_norm}
