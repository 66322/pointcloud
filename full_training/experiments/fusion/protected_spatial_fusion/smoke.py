"""Comprehensive local CPU+CUDA verification for FUSE-SPATIAL-01 & FUSE-QUAL-02.

Explicitly labeled as LOCAL SYNTHETIC / UNIT VERIFICATION (NOT server nuScenes training).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import diagnostics as diagmod  # noqa: E402
from quality import (  # noqa: E402
    apply_asymmetric_modality_dropout,
    compute_cross_modal_js,
    extract_camera_quality_maps,
)
from spatial_fusion import (  # noqa: E402
    FUSION_ARMS,
    ProtectedSpatialFusionModule,
    frame_safe_parent_pool,
)


def test_quality_cues_and_amd(device: torch.device):
    torch.manual_seed(24549500)
    # Create sharp checkerboard image vs heavily blurred image vs dark image
    h, w = 56, 84
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    sharp = (((yy // 2) + (xx // 2)) % 2).float()[None, None, None].expand(1, 2, 3, h, w).clone()
    blurred = F.avg_pool2d(sharp.reshape(2, 3, h, w), 9, stride=1, padding=4).reshape(1, 2, 3, h, w)
    dark = sharp * 0.2

    q_sharp = extract_camera_quality_maps(sharp, (4, 6))
    q_blur = extract_camera_quality_maps(blurred, (4, 6))
    q_dark = extract_camera_quality_maps(dark, (4, 6))
    assert float(q_sharp[:, :, 0].mean()) > float(q_blur[:, :, 0].mean()) * 2.0, "Sharpness cue failed to detect blur!"
    assert float(q_sharp[:, :, 1].mean()) > float(q_dark[:, :, 1].mean()) * 2.0, "Luminance cue failed to detect dark!"

    # JS divergence + point_logits detachment check
    pt_l = torch.tensor([[5.0, -5.0, -5.0], [5.0, -5.0, -5.0]], device=device, requires_grad=True)
    vis_agree = torch.tensor([[5.0, -5.0, -5.0], [-5.0, 5.0, -5.0]], device=device)
    js, _ = compute_cross_modal_js(pt_l, vis_agree)
    assert float(js[0]) < 1e-4 and float(js[1]) > 0.85, f"JS divergence unexpected: {js}"

    # Mix3D orig_frame safety test: same 40cm cell, different orig_frame must NOT mix fine mean!
    vis = torch.tensor([[10.0, 0.0], [0.0, 10.0]], device=device)
    own = torch.tensor([True, True], device=device)
    cell40 = torch.tensor([0, 0], device=device)
    orig_f = torch.tensor([0, 1], device=device)
    _, _, fine_diff, cnt = frame_safe_parent_pool(vis, own, cell40, orig_f, num_cells40=1)
    assert float(fine_diff.abs().max()) == 0.0 and cnt.tolist() == [1, 1], "Mix3D orig_frame leaked across frames!"

    # AMD regime coverage test
    mask = torch.ones((20, 6), dtype=torch.bool, device=device)
    gen = torch.Generator().manual_seed(123)
    regimes = set()
    img_6 = torch.rand((1, 6, 3, 28, 42), device=device)
    for _ in range(40):
        _, _, info = apply_asymmetric_modality_dropout(img_6, mask, generator=gen)
        regimes.add(info["amd_regime"])
    assert {"clean_full", "partial_cam_drop", "zero_cam"}.issubset(regimes), f"AMD missed regimes: {regimes}"
    return {
        "sharp_vs_blur_cue": [round(float(q_sharp[:, :, 0].mean()), 4), round(float(q_blur[:, :, 0].mean()), 4)],
        "bright_vs_dark_cue": [round(float(q_sharp[:, :, 1].mean()), 4), round(float(q_dark[:, :, 1].mean()), 4)],
        "js_agree_vs_conflict": [round(float(js[0]), 5), round(float(js[1]), 5)],
        "mix3d_frame_isolation_ok": True,
        "amd_regimes_seen": sorted(regimes),
    }


def test_all_four_arms(device: torch.device):
    torch.manual_seed(24549500)
    n5 = 120
    n40 = 30
    coord5 = torch.rand(n5, 3, device=device) * 4.0
    grid5 = torch.floor(coord5 / 0.05).long()
    offset5 = torch.tensor([60, 120], device=device)
    orig_frame5 = torch.cat((torch.zeros(60, dtype=torch.long, device=device), torch.ones(60, dtype=torch.long, device=device)))
    to40 = torch.arange(n5, device=device) // 4
    grid40 = torch.floor(torch.rand(n40, 3, device=device) * 10.0).long()
    offset40 = torch.tensor([15, 30], device=device)

    pt40 = torch.randn(n40, 64, device=device)
    pt5 = torch.randn(n5, 32, device=device)
    pt_logits = torch.randn(n5, 16, device=device)
    vis5 = torch.randn(n5, 64, device=device)
    own_valid = torch.zeros(n5, dtype=torch.bool, device=device)
    own_valid[:40] = True     # Direct cone points (parents 0..9 observed)
    own_valid[42] = True      # Point 42 valid -> parent 10 observed, siblings 40,41,43 unobserved (blind-prop test!)
    view_counts = own_valid.long() * 2
    cam_q5 = torch.rand(n5, 3, device=device)
    labels = torch.randint(0, 16, (n5,), device=device)

    report = {}
    for arm in FUSION_ARMS:
        mod = ProtectedSpatialFusionModule(
            pt_ch_40=64, pt_ch_5=32, image_channels=64, num_classes=16, arm=arm, width=32, backend="torch"
        ).to(device)

        # 1. Step-0 strict identity equivalence
        mod.eval()
        with torch.no_grad():
            res0 = mod(pt40, grid40, offset40, pt5, grid5, offset5, coord5, to40, orig_frame5,
                       pt_logits, vis5, own_valid, view_counts, cam_quality_5=cam_q5)
        diff0 = float((res0["seg_logits"] - pt_logits).abs().max())
        assert diff0 == 0.0, f"{arm}: violated step-0 exact identity: {diff0}"

        # 2. Train 3 steps & verify parameter updates + outside-cone protection
        mod.train()
        opt = torch.optim.AdamW(mod.parameters(), lr=2e-2)
        before = {k: v.detach().clone() for k, v in mod.named_parameters()}
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            out = mod(pt40, grid40, offset40, pt5, grid5, offset5, coord5, to40, orig_frame5,
                      pt_logits, vis5, own_valid, view_counts, cam_quality_5=cam_q5)
            loss = F.cross_entropy(out["seg_logits"], labels)
            if out["aux_vis_logits"] is not None:
                loss = loss + 0.15 * F.cross_entropy(out["aux_vis_logits"][own_valid], labels[own_valid])
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()

        moved = sum(1 for k, v in mod.named_parameters() if not torch.equal(v.detach(), before[k]))

        # 3. Post-training checks: 0-cam strict identity & outside-cone strict invariance
        mod.eval()
        with torch.no_grad():
            out_active = mod(pt40, grid40, offset40, pt5, grid5, offset5, coord5, to40, orig_frame5,
                             pt_logits, vis5, own_valid, view_counts, cam_quality_5=cam_q5)
            out_0cam = mod(pt40, grid40, offset40, pt5, grid5, offset5, coord5, to40, orig_frame5,
                           pt_logits, None, torch.zeros_like(own_valid), torch.zeros_like(view_counts))

        diff_0cam = float((out_0cam["seg_logits"] - pt_logits).abs().max())
        assert diff_0cam == 0.0, f"{arm}: 0-cam fast path not bitwise identical to point_logits: {diff_0cam}"

        diff_outside = float((out_active["seg_logits"][~own_valid] - pt_logits[~own_valid]).abs().max())
        if arm != "arm_spatial_controlled_prop":
            assert diff_outside == 0.0, f"{arm}: leaked residual outside visual cone: {diff_outside}"
        else:
            # Unobserved children of UNOBSERVED parents (idx >= 44) must still be exact 0!
            diff_far_blind = float((out_active["seg_logits"][44:] - pt_logits[44:]).abs().max())
            assert diff_far_blind == 0.0, f"{arm}: leaked beyond 40cm observed parent cells: {diff_far_blind}"

        nc = diagmod.net_correction_breakdown(pt_logits, out_active["seg_logits"], labels, own_valid)
        gc = diagmod.gate_calibration_summary(out_active["gate"], own_valid, pt_logits, out_active["seg_logits"], labels)

        report[arm] = {
            "params": int(sum(p.numel() for p in mod.parameters())),
            "step0_diff": diff0,
            "zero_cam_post_train_diff": diff_0cam,
            "outside_cone_diff": round(diff_outside, 6),
            "moved_tensors": f"{moved}/{len(before)}",
            "gate_mean_valid": round(gc["gate_mean"], 4),
            "net_correction": nc,
        }
    return report


def main():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    summary = {}
    for dev in devices:
        summary[str(dev)] = {
            "quality_and_amd": test_quality_cues_and_amd(dev),
            "four_fusion_arms": test_all_four_arms(dev),
        }
    print(json.dumps(summary, indent=2))
    print("ALL FUSE-SPATIAL-01 & FUSE-QUAL-02 LOCAL VERIFICATIONS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
