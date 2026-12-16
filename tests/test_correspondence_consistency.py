"""迁移期一致性守卫：B12–B14 纯函数复制品 vs 旧实现（迁移完成后本文件移除）。"""
import importlib.util
from pathlib import Path

import torch

from pointcloud_lab import phase4_sampling as live

PATH = Path(__file__).resolve().parents[1] / "experiments/alignment/projection_correspondence/correspondence_checks.py"
SPEC = importlib.util.spec_from_file_location("correspondence_checks", PATH)
pure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pure)

N, C, A, H, W = 4, 3, 2, 6, 8


def test_adaptive_depth_surface_matches():
    torch.manual_seed(0)
    depth = torch.rand(C, H, W) * 20
    depth[0, 2, 3] = float("inf")          # 无效深度不得变成"最近表面"
    view = torch.arange(C)[None, :, None]
    x = torch.randint(0, W, (N, C, A))
    y = torch.randint(0, H, (N, C, A))
    # 真实调用里 distance 是逐点逐相机深度 (N, C)，不是 (N,)
    distance = torch.rand(N, C) * 100 + 1
    got = pure.adaptive_depth_surface(depth, view, x, y, distance)
    want = live.adaptive_depth_surface(depth, view, x, y, distance)
    assert got.shape == (N, C, A)
    assert torch.allclose(got, want, equal_nan=True)


def test_view_consensus_matches():
    torch.manual_seed(1)
    features = torch.randn(N, C, 8)
    support = torch.tensor([
        [True, True, False],
        [True, True, True],
        [True, False, False],
        [False, False, False],
    ])
    got = pure.view_consensus(features, support)
    want = live.view_consensus(features, support)
    assert got.shape == (N, C)
    assert torch.allclose(got, want)


def test_finite_bilinear_support_matches():
    torch.manual_seed(2)
    grid = torch.rand(N, C, A, 2) * 2 - 1
    pixel_finite = torch.rand(C, H, W) > 0.3
    view = torch.arange(C)[None, :, None]
    got = pure.finite_bilinear_support(grid, pixel_finite, view)
    want = live.finite_bilinear_support(grid, pixel_finite, view)
    assert got.shape == (N, C, A)
    assert torch.equal(got, want)
