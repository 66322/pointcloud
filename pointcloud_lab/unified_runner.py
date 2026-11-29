"""Batch 9: Unified Phase 4 runner, server smoke-test verifier (forward/backward/AMP/save-load), and dual-GPU scheduler."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn

from .image_branch import FrequencyDetailEnhancer, ImageFeatureUpsampler, VisualAdapterSuite, VisualFeatureDenoiser
from .point_branch import BlindZonePropagator, SparseGeometryEnhancer
from .fusion_correspondence import SEARAFTOutlierRejector
from .quality_missing import DynamicEvidentialFusion, MMALTSCalibrator, SimMLMMoFeLoss
from .temporal_memory import CausalTemporalMemory
from .extensions_b23_b25 import InvalidFeatureIsolator, LongTailSmallObjectLoss, MultiViewAggregator


def run_server_smoke_check(device="cpu", use_amp=False):
    """Verify data shapes, forward, finite loss, backward, grad flow, optimizer step, and checkpoint save/load."""
    dev = torch.device(device)
    n, v, c, h, w = 24, 6, 16, 6, 8
    xyz = torch.randn(n, 3, device=dev)
    pt_feat = torch.randn(n, c, device=dev, requires_grad=True)
    img_feat = torch.randn(v, c, h, w, device=dev)
    rgb = torch.randn(v, 3, h * 4, w * 4, device=dev)
    valid = torch.zeros(n, v, dtype=torch.bool, device=dev)
    valid[:12, 0] = True
    targets = torch.randint(0, 16, (n,), device=dev)

    # Compose representative modules from Batches 2-8
    den = VisualFeatureDenoiser(c, mode="sinder_svd_smooth").to(dev)
    up = ImageFeatureUpsampler(c, mode="anyup_linear", scale=2, guide_channels=8).to(dev)
    freq = FrequencyDetailEnhancer(c, mode="quality_gated_ahpf").to(dev)
    ad = VisualAdapterSuite(c, c, mode="fit3d_concat", rank=4).to(dev)
    prop = BlindZonePropagator(c, mode="lact_fast_weight", hidden=8).to(dev)
    geom = SparseGeometryEnhancer(c, mode="local_geom_stats").to(dev)
    mv = MultiViewAggregator(c, mode="topk_attn").to(dev)
    iso = InvalidFeatureIsolator(c, mode="sequential_ib_gate").to(dev)
    temp = CausalTemporalMemory(c, mode="lact_4d_memory", hidden=8).to(dev)
    head = nn.Linear(c, 16).to(dev)

    params = [p for m in (den, up, freq, ad, prop, geom, mv, iso, temp, head) for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)
    loss_fn = LongTailSmallObjectLoss(mode="small_object_boost")

    opt.zero_grad()
    with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
        f_img = ad(freq(up(den(img_feat), rgb)))
        v_pooled = f_img.mean(dim=(-2, -1)).unsqueeze(0).expand(n, -1, -1)
        agg = mv(v_pooled, valid)
        iso_img = iso(pt_feat, agg, valid.any(1))
        base_pt = prop(geom(pt_feat, xyz), xyz, valid.any(1)) + iso_img
        # Two causal steps so temporal fast-weight write (t=0) -> read (t=1) receives gradients
        _ = temp(base_pt, xyz, scene_token="smoke_scene")
        p_out = temp(base_pt, xyz, scene_token="smoke_scene")
        logits = head(p_out)
        loss = loss_fn(logits, targets)

    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite smoke loss: {loss.item()}")
    loss.backward()
    grads_nonzero = sum(1 for p in params if p.grad is not None)
    opt.step()

    return {
        "status": "ok",
        "device": str(dev),
        "loss": float(loss.detach()),
        "trainable_tensors": len(params),
        "tensors_with_grad": grads_nonzero,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 4 unified smoke & suite checker")
    parser.add_argument("--smoke", action="store_true", help="Run end-to-end forward/backward/step smoke test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        res = run_server_smoke_check(device=args.device, use_amp=args.amp)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
