"""迁移期一致性守卫：B33 视觉池化复制品 vs 旧实现（旧模块删除后本文件一并移除）。

复制品在 `experiments/decoder/visual_pooling/hook.py`，是实验自己的代码；
旧实现在 `pointcloud_lab/validity.py`，仍被生产路径使用。两者必须同口径。
"""
import importlib.util
from pathlib import Path

import torch
from torch import nn

from pointcloud_lab import validity as live

PATH = Path(__file__).resolve().parents[1] / "experiments/decoder/visual_pooling/hook.py"
SPEC = importlib.util.spec_from_file_location("visual_pooling_hook", PATH)
hook = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hook)


def test_method_tables_match():
    assert hook.VISUAL_MEAN_METHODS == live.VISUAL_MEAN_METHODS
    assert hook.POOL_INTERVENTIONS == live.POOL_INTERVENTIONS


def test_visual_mean_matches():
    torch.manual_seed(0)
    features = torch.randn(7, 3)
    inverse = torch.tensor([0, 0, 1, 1, 2, 2, 2])
    support = torch.tensor([1.0, 1.0, 0.0, 2.0, 1.0, 3.0, 0.5])
    for mode in ("mean", "masked_mean", "support"):
        got = hook.visual_mean(features, inverse, 3, support, mode)
        want = live.visual_mean(features, inverse, 3, support, mode)
        assert torch.allclose(got, want), mode


def test_masked_visual_max_matches():
    torch.manual_seed(1)
    features = torch.randn(6, 2)
    inverse = torch.tensor([0, 0, 1, 1, 2, 2])
    valid = torch.tensor([True, False, True, True, False, False])
    observed = torch.tensor([True, True, False])
    got = hook.masked_visual_max(features, inverse, valid, observed)
    want = live.masked_visual_max(features, inverse, valid, observed)
    assert torch.allclose(got, want)


def test_geometry_weighted_mean_matches():
    torch.manual_seed(2)
    features = torch.randn(5, 2)
    inverse = torch.tensor([0, 0, 1, 1, 1])
    centers = torch.zeros(2, 3)
    coords = torch.tensor([[0.1, 0., 0.], [0.3, 0., 0.], [0.2, 0., 0.], [0.5, 0., 0.], [0.9, 0., 0.]])
    old_mass = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])
    got, got_total = hook.geometry_weighted_mean(features, inverse, centers, coords, old_mass, 1.5)
    want, want_total = live.geometry_weighted_mean(features, inverse, centers, coords, old_mass, 1.5)
    assert torch.allclose(got, want)
    assert torch.allclose(got_total, want_total)


class _Pool(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce = "max"
        self.linear = nn.Linear(4, 4)

    def forward(self, point):  # pragma: no cover - 守卫只比较安装结果
        return point


class _Unpool(nn.Module):
    def __init__(self):
        super().__init__()
        self.traceable = True

    def forward(self, point):  # pragma: no cover
        return point


class _Api:
    SerializedPooling = _Pool
    SerializedUnpooling = _Unpool


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.pools = nn.ModuleList([_Pool() for _ in range(4)])
        self.unpools = nn.ModuleList([_Unpool() for _ in range(4)])


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _Backbone()


def _observe(install, method):
    model = _Model()
    install(model, _Api, method)
    snapshot = [(p.lab_mask_pool, p.lab_visual_reduce) for p in model.backbone.pools]
    unpool_touched = [type(u.forward).__name__ for u in model.backbone.unpools]
    gain = [hasattr(p, "lab_geometry_gain") for p in model.backbone.pools]
    return snapshot, unpool_touched, gain


def test_install_matches_for_every_method():
    for method in hook.POOL_INTERVENTIONS:
        got = _observe(hook.install, method)
        want = _observe(live.install_visual_pool, method)
        assert got == want, method
