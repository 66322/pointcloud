"""Comprehensive local CPU+CUDA verification for PT-GEOM-01, PT-GEOM-02, and PT-GEOM-03.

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

from blocks import (  # noqa: E402
    BoundaryCompetitiveUnpoolHead,
    GeoModLocalBlock,
    PointROPERegionAttention,
)
from geometry_ops import (  # noqa: E402
    apply_point_rope_3d,
    compute_local_anisotropy,
    gpu_multiscale_boundary_loss,
)
from standalone_geolitept import GeoLitePTNet  # noqa: E402


def test_geometric_invariants_and_rope(device: torch.device):
    """Verify 3D covariance invariants truly separate Linear (pole), Planar (road), Spherical (bush)."""
    torch.manual_seed(28024989)
    # 1. Vertical pole (high linearity, |n_z| ~ 0) inside a single 20cm neighborhood cell
    z_line = torch.linspace(0.01, 0.18, 20, device=device)
    pole = torch.stack((
        0.05 + torch.randn(20, device=device) * 0.002,
        0.05 + torch.randn(20, device=device) * 0.002,
        z_line,
    ), dim=-1)
    # 2. Horizontal road patch (high planarity, |n_z| ~ 1)
    gx, gy = torch.meshgrid(torch.linspace(0.5, 0.59, 5, device=device), torch.linspace(0.5, 0.59, 5, device=device), indexing="ij")
    road = torch.stack((gx.reshape(-1), gy.reshape(-1), 0.05 + torch.randn(25, device=device) * 0.001), dim=-1)
    # 3. Isotropic bush cluster (high sphericity)
    bush = torch.tensor([1.5, 1.5, 1.5], device=device) + torch.randn(40, 3, device=device) * 0.03

    coord = torch.cat((pole, road, bush), dim=0)
    grid_coord = torch.floor(coord / 0.05).long()
    offset = torch.tensor([len(coord)], device=device)
    desc, _ = compute_local_anisotropy(coord, grid_coord, offset, grid_size=0.05, neighborhood_stride=4)

    pole_lin = float(desc[:20, 3].mean())
    road_pln = float(desc[20:45, 4].mean())
    road_nz = float(desc[20:45, 6].mean())
    bush_sph = float(desc[45:, 5].mean())
    assert pole_lin > 0.85, f"Pole linearity too low: {pole_lin}"
    assert road_pln > 0.80 and road_nz > 0.98, f"Road planarity/normal failed: {road_pln}, {road_nz}"
    assert bush_sph > 0.35, f"Bush sphericity too low: {bush_sph}"

    # Verify 3D PointROPE preserves exact L2 norm
    x = torch.randn(32, 4, 24, device=device)
    c = torch.randn(32, 4, 3, device=device) * 20.0
    x_rot = apply_point_rope_3d(x, c)
    norm_diff = float((x.norm(dim=-1) - x_rot.norm(dim=-1)).abs().max())
    assert norm_diff < 1e-4, f"PointROPE broke L2 norm conservation: {norm_diff}"
    return {
        "pole_linearity": round(pole_lin, 4),
        "road_planarity": round(road_pln, 4),
        "road_abs_nz": round(road_nz, 4),
        "bush_sphericity": round(bush_sph, 4),
        "point_rope_norm_max_diff": norm_diff,
    }


def test_blocks_step0_and_grads(device: torch.device):
    torch.manual_seed(11)
    n = 160
    coord = torch.rand(n, 3, device=device) * 2.0
    grid = torch.floor(coord / 0.05).long()
    offset = torch.tensor([80, 160], device=device)
    feat = torch.randn(n, 32, device=device)

    # 1. GeoModLocalBlock vs discrete block step-0 identity
    blk_geo = GeoModLocalBlock(32, grid_size=0.05, backend="torch", use_geom_mod=True).to(device)
    blk_ref = GeoModLocalBlock(32, grid_size=0.05, backend="torch", use_geom_mod=False).to(device)
    blk_ref.load_state_dict({k: v for k, v in blk_geo.state_dict().items() if not k.startswith("geom_film.")}, strict=True)
    blk_geo.eval()
    blk_ref.eval()
    with torch.no_grad():
        out_g = blk_geo({"feat": feat.clone(), "coord": coord, "grid_coord": grid, "offset": offset})["feat"]
        out_r = blk_ref({"feat": feat.clone(), "coord": coord, "grid_coord": grid, "offset": offset})["feat"]
    diff_geo0 = float((out_g - out_r).abs().max())
    assert diff_geo0 < 1e-5, f"GeoModLocalBlock not identical at step 0: {diff_geo0}"

    # 2. PointROPERegionAttention step-0 identity + gradient wake-up
    rope_reg = PointROPERegionAttention(32, kv_dim=48, num_heads=4, region_stride=4).to(device)
    with torch.no_grad():
        out_rope0 = rope_reg({"feat": feat.clone(), "coord": coord, "grid_coord": grid, "offset": offset})["feat"]
    diff_rope0 = float((out_rope0 - feat).abs().max())
    assert diff_rope0 == 0.0, f"PointROPERegionAttention not zero at step 0: {diff_rope0}"

    # 3. BoundaryCompetitiveUnpoolHead step-0 identity + singleton strictly zero + GPU boundary loss
    inv = torch.arange(n, device=device) // 2
    inv[-1] = 99  # Force last point to be a singleton parent
    bc_head = BoundaryCompetitiveUnpoolHead(32, 32, grid_size=0.05).to(device)
    res0 = bc_head(feat, coord, offset, inv, feat)
    assert float(res0.abs().max()) == 0.0, "BoundaryCompetitiveUnpoolHead not zero at step 0"

    # Perturb detail weights to verify singleton masking strictly holds even when active
    with torch.no_grad():
        bc_head.detail.weight.fill_(0.1)
    res_active = bc_head(feat, coord, offset, inv, feat)
    assert float(res_active[-1].abs().max()) == 0.0, "Singleton parent leaked non-zero residual!"
    assert float(res_active[:-1].abs().max()) > 0.0, "Multi-child parents produced zero residual!"

    # 4. Pure-GPU hierarchical boundary loss
    labels = torch.randint(0, 5, (n,), device=device)
    f_req = feat.clone().requires_grad_(True)
    frames = torch.cat((torch.zeros(80, dtype=torch.long, device=device), torch.ones(80, dtype=torch.long, device=device)))
    bc_loss, bc_stats = gpu_multiscale_boundary_loss(f_req, labels, inv, frames)
    bc_loss.backward()
    assert torch.isfinite(bc_loss) and f_req.grad is not None and float(f_req.grad.abs().max()) > 0
    return {
        "geomod_step0_diff": diff_geo0,
        "rope_region_step0_diff": diff_rope0,
        "singleton_mask_strict_zero": True,
        "gpu_boundary_loss": round(float(bc_loss.detach()), 5),
        "gpu_boundary_stats": bc_stats,
    }


def test_standalone_geolitept(device: torch.device):
    torch.manual_seed(28024989)
    # Full parameter audit (CPU cheap instantiation without forward)
    full_lite = GeoLitePTNet(decoder_mode="lite_competitive", backend="torch")
    full_sym = GeoLitePTNet(decoder_mode="symmetric", backend="torch")
    full_lite_m = round(full_lite.parameter_count() / 1e6, 3)
    full_sym_m = round(full_sym.parameter_count() / 1e6, 3)

    # Compact-channel live forward + 3-step backward + parameter update on device
    n = 180
    coord = torch.rand(n, 3, device=device) * 4.0
    grid = torch.floor(coord / 0.05).long()
    feat = torch.cat((coord, torch.rand(n, 1, device=device)), dim=-1)
    offset = torch.tensor([90, 180], device=device)
    segment = torch.randint(0, 16, (n,), device=device)
    data = {"coord": coord, "grid_coord": grid, "feat": feat, "offset": offset, "segment": segment}

    out_report = {
        "full_nuscenes_params_M_lite_competitive": full_lite_m,
        "full_nuscenes_params_M_symmetric": full_sym_m,
    }
    for dec_mode in ("lite_competitive", "symmetric"):
        net = GeoLitePTNet(
            stage_channels=(16, 24, 32, 48, 64),
            stage_depths=(1, 1, 1, 2, 1),
            backend="torch",
            decoder_mode=dec_mode,
            window_size=16,
            use_boundary_loss=True,
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        before = {k: v.detach().clone() for k, v in net.named_parameters()}
        net.train()
        losses = []
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            res = net(data)
            assert res["seg_logits"].shape == (n, 16)
            loss = res["loss"]
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            losses.append(round(float(loss.detach()), 4))
        moved = sum(1 for k, v in net.named_parameters() if not torch.equal(v.detach(), before[k]))
        total_p = len(before)
        out_report[dec_mode] = {
            "losses_3steps": losses,
            "moved_param_tensors": f"{moved}/{total_p}",
            "region_summaries_per_frame": net.last_diagnostics["region_summary"]["summaries_per_frame_mean"],
        }
    return out_report


def main():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    report = {}
    for dev in devices:
        report[str(dev)] = {
            "invariants_and_rope": test_geometric_invariants_and_rope(dev),
            "blocks_and_boundary_loss": test_blocks_step0_and_grads(dev),
            "standalone_geolitept": test_standalone_geolitept(dev),
        }
    print(json.dumps(report, indent=2))
    print("ALL PT-GEOM-01/02/03 LOCAL VERIFICATIONS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
