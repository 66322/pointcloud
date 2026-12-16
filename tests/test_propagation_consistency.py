"""迁移期一致性守卫：B27/B30/B31/B37 传播复制品 vs 旧实现（迁移完成后本文件移除）。"""
import torch

from experiments.propagation.visible_to_blind import propagation as new
from pointcloud_lab import propagation as live


def _first(mapping):
    return next(iter(mapping))


def test_module_parameter_structure_matches():
    cases = [
        ("BoundaryPropagation", dict(channels=8, mode=_first(new.BOUNDARY_MODES), hidden=8)),
        ("PrototypePropagation", dict(channels=8, classes=16, mode=_first(new.PROTOTYPE_MODES))),
        ("BoundaryKPropagation", dict(channels=8, k=4, mode=_first(new.BOUNDARY_K_MODES),
                                      auxiliary=_first(new.BOUNDARY_K_MODES))),
        ("PrototypeCandidatePropagation", dict(channels=8, classes=16,
                                               mode=_first(new.PROTOTYPE_CANDIDATES), k=4,
                                               minimum=2, reject=False)),
        ("RegionPropagation", dict(channels=8, cell_size=1.5)),
    ]
    for name, kwargs in cases:
        a, b = getattr(new, name)(**kwargs), getattr(live, name)(**kwargs)
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb), name
        for key in sa:
            assert sa[key].shape == sb[key].shape, (name, key)


def test_region_propagation_forward_matches():
    torch.manual_seed(0)
    feat, xyz = torch.randn(12, 8), torch.randn(12, 3)
    visible = torch.rand(12) > 0.5
    a, b = new.RegionPropagation(8, cell_size=1.5), live.RegionPropagation(8, cell_size=1.5)
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        assert torch.allclose(a(feat, xyz, visible), b(feat, xyz, visible), atol=1e-6)


def test_propagate_frames_matches_and_splits_by_offset():
    torch.manual_seed(1)
    feat, xyz = torch.randn(10, 8), torch.randn(10, 3)
    visible = torch.rand(10) > 0.5
    offsets = torch.tensor([4, 10])
    for module_new, module_old in (
        (new.RegionPropagation(8, cell_size=1.5), live.RegionPropagation(8, cell_size=1.5)),
    ):
        module_old.load_state_dict(module_new.state_dict())
        with torch.no_grad():
            out_new, loss_new = new.propagate_frames(module_new, feat, xyz, visible, offsets)
            out_old, loss_old = live.propagate_frames(module_old, feat, xyz, visible, offsets)
        assert torch.allclose(out_new, out_old, atol=1e-6)
        assert loss_new is None and loss_old is None
        assert out_new.shape == feat.shape


def test_propagate_frames_rejects_incomplete_offsets_in_both():
    for mod in (new, live):
        module = mod.RegionPropagation(4, cell_size=1.5)
        try:
            mod.propagate_frames(module, torch.randn(6, 4), torch.randn(6, 3),
                                 torch.ones(6, dtype=torch.bool), torch.tensor([4]))
        except ValueError:
            continue
        raise AssertionError(f"{mod.__name__} 应拒绝未覆盖全部点的 offsets")


def test_superclass_table_matches():
    assert new.NUSCENES_SUPERCLASSES == live.NUSCENES_SUPERCLASSES
    assert new.PROTOTYPE_SOURCE_RULES == live.PROTOTYPE_SOURCE_RULES
