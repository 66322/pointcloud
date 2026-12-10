"""迁移期一致性守卫：B12–B14 主逻辑复制品 vs 旧实现（迁移完成后本文件移除）。

复制品在 `experiments/alignment/correspondence_and_occlusion/assignment.py`，
旧实现在 `pointcloud_lab/phase4_sampling.py`。三层比对：常量表 / 参数结构 / 前向输出。
"""
import torch

from experiments.alignment.correspondence_and_occlusion import assignment as new
from pointcloud_lab import phase4_methods
from pointcloud_lab import phase4_sampling as live

CONSTANTS = ("SEARCH", "OCCLUSION", "REJECTION", "SINGLE_CUE", "LEARNED_VIEWS", "VIEWS")
ALL_METHODS = sorted(set(new.SEARCH) | set(new.OCCLUSION) | set(new.REJECTION) | set(new.VIEWS))


def test_method_tables_match():
    for name in CONSTANTS:
        assert getattr(new, name) == getattr(live, name), name
    assert new.RAW_DEPTH_METHODS == phase4_methods.RAW_DEPTH_METHODS


def test_parameter_structure_matches_for_every_method():
    assert len(ALL_METHODS) >= 20, ALL_METHODS
    for method in ALL_METHODS:
        a = new.CorrespondenceAssignment(method, channels=8, point_inputs=4, classes=16)
        b = live.CorrespondenceAssignment(method, channels=8, point_inputs=4, classes=16)
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb), method
        for key in sa:
            assert sa[key].shape == sb[key].shape, (method, key)


def _synthetic_inputs(n_points=12, cameras=2, height=4, width=4, channels=4, seed=0):
    torch.manual_seed(seed)
    maps = torch.randn(1, cameras, channels, height, width)
    data = {
        "offset": torch.tensor([n_points]),
        "coord": torch.randn(n_points, 3),
        "feat": torch.randn(n_points, 4),
        "image_coord": torch.rand(n_points, cameras, 2) * width,
        "image_mask": torch.ones(n_points, cameras, dtype=torch.bool),
        "segment": torch.randint(0, 16, (n_points,)).long(),
    }
    return data, maps


def test_forward_matches_for_search_and_aggregation_methods():
    # forward 会写回 data["lab_image_valid"]，因此每次调用用独立副本
    for method in ("b12_center", "b12_anchors_iso", "b12_anchors_ring9", "b23_valid_mean"):
        data_new, maps = _synthetic_inputs()
        data_old, _ = _synthetic_inputs()
        a = new.CorrespondenceAssignment(method, channels=4, point_inputs=4, classes=16)
        b = live.CorrespondenceAssignment(method, channels=4, point_inputs=4, classes=16)
        b.load_state_dict(a.state_dict())
        a.eval()
        b.eval()
        with torch.no_grad():
            result_new = a(data_new, maps, 1)
            result_old = b(data_old, maps, 1)
        assert torch.allclose(result_new, result_old, atol=1e-6), method
        assert torch.equal(data_new["lab_image_valid"], data_old["lab_image_valid"]), method


def test_forward_rejects_mismatched_offsets_in_both():
    data, maps = _synthetic_inputs()
    data["offset"] = torch.tensor([5])          # 与 coord 长度不一致
    for module in (new, live):
        model = module.CorrespondenceAssignment("b12_center", channels=4, point_inputs=4, classes=16)
        try:
            model(data, maps, 1)
        except ValueError:
            continue
        raise AssertionError(f"{module.__name__} 应拒绝 offset 与点数不一致")
