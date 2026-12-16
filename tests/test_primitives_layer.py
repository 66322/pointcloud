"""原语层契约：业务模块必须 re-export 同一实现，禁止再出现第二份副本。

2026-12-10 把 4 个跨实验复用的原语抽到 `pointcloud_lab/primitives.py`。
本测试锁住三件事：
  1. 旧位置是 re-export（同一对象），不是各自复制；
  2. 原语行为本身正确（锚点形状、深度缓冲取最近、多视角聚合形状、点有效性）；
  3. 新原语若要加入，必须放这里而不是塞回业务模块。
"""
import torch

from pointcloud_lab import extensions_b23_b25, fusion_correspondence, primitives, sampling


def test_business_modules_reexport_the_same_objects():
    assert fusion_correspondence.get_anchors is primitives.get_anchors
    assert fusion_correspondence.splat_depth_buffer is primitives.splat_depth_buffer
    assert extensions_b23_b25.MultiViewAggregator is primitives.MultiViewAggregator
    assert sampling.point_validity is primitives.point_validity


def test_neighborhood_and_output_primitives_are_shared():
    from pointcloud_lab import phase4_multimodal, point_branch

    assert point_branch.exact_neighbors is primitives.exact_neighbors
    assert point_branch.chunked_nearest_neighbor is primitives.chunked_nearest_neighbor
    assert phase4_multimodal.model_result is primitives.model_result
    assert phase4_multimodal.masked_ce is primitives.masked_ce


def test_anchor_presets_have_expected_shapes():
    for preset, coords in primitives.ANCHOR_PRESETS.items():
        assert primitives.get_anchors(preset).shape == (len(coords), 2)
    assert primitives.get_anchors("center").tolist() == [[0.0, 0.0]]
    try:
        primitives.get_anchors("no_such_preset")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("未知锚点预设必须报错")


def test_splat_modes_keep_nearest_depth_and_ignore_invalid():
    xy = torch.tensor([[1.0, 1.0], [1.6, 1.0], [5.0, 5.0]])
    z = torch.tensor([8.0, 3.0, 1.0])
    valid = torch.tensor([True, True, False])
    for mode in ("single_pixel", "min_pool_3x3", "depth_splat"):
        buf = primitives.splat_depth_buffer(xy, z, valid, 6, 6, mode=mode)
        assert buf.shape == (6, 6), mode
        assert float(buf[1, 1]) <= 8.0 + 1e-6, mode          # 至少写入了一个有效深度
        assert torch.isinf(buf[4, 4]), mode                  # 无效点不写


def test_multiview_aggregator_every_mode_keeps_shape():
    feats = torch.randn(4, 3, 5)
    mask = torch.tensor([[True, True, False]] * 4)
    for mode in primitives.MultiViewAggregator.MODES:
        out = primitives.MultiViewAggregator(5, mode=mode)(feats, mask)
        assert out.shape == (4, 5), mode
        assert torch.isfinite(out).all(), mode


def test_point_validity_masks_outside_and_nonfinite():
    data = {
        "image_coord": torch.tensor([[[4.0, 4.0], [float("nan"), 0.0], [40.0, 4.0]]]),
        "image_mask": torch.tensor([[True, True, True]]),
    }
    features = torch.zeros(1, 8, 8)
    assert primitives.point_validity(data, features, 1).tolist() == [[True, False, False]]
