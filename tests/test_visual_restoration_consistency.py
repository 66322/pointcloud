"""迁移期一致性守卫：B35 图像修复复制品 vs 旧实现（迁移完成后本文件移除）。"""
import torch

from experiments.robustness.visual_restoration import restoration as new
from pointcloud_lab import visual_restoration as live


def _maps(frames=1, views=2, channels=4, height=4, width=4):
    return torch.randn(frames, views, channels, height, width)


def _data(points=6, views=2, height=4, width=4, seed=0):
    torch.manual_seed(seed)
    return {
        "image_coord": torch.rand(points, views, 2) * width,
        "image_mask": torch.ones(points, views, dtype=torch.bool),
        "coord": torch.rand(points, 3) * 10,
        "offset": torch.tensor([points]),
    }


def test_darken_center_matches():
    torch.manual_seed(0)
    image = torch.randn(2, 6, 3, 8, 8)
    assert torch.allclose(new.darken_center(image), live.darken_center(image), atol=1e-6)


def test_rgb_squared_error_matches():
    torch.manual_seed(1)
    before, after = torch.randn(2, 6, 3, 8, 8), torch.randn(2, 6, 3, 8, 8)
    assert torch.allclose(new.rgb_squared_error(before, after),
                          live.rgb_squared_error(before, after), atol=1e-6)


def test_projected_range_keep_matches():
    maps = _maps()
    for margin in (0.5, 1.0):
        data_new, data_old = _data(seed=2), _data(seed=2)
        keep_new = new.projected_range_keep(data_new, maps, 1, margin_m=margin)
        keep_old = live.projected_range_keep(data_old, maps, 1, margin_m=margin)
        assert torch.equal(keep_new, keep_old), margin


def test_projected_range_keep_handles_empty_valid_mask():
    maps = _maps()
    data = _data(seed=3)
    data["image_mask"] = torch.zeros_like(data["image_mask"])
    for module in (new, live):
        keep = module.projected_range_keep(data, maps, 1)
        assert not keep.any()
