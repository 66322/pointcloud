"""迁移期一致性守卫：B6–B7 点云分支复制品 vs 旧实现（迁移完成后本文件移除）。

复制品在 `experiments/point/blind_zone_propagation/propagation.py`（B6 传播）与
`experiments/point/local_geometry_encoding/geometry_encoding.py`（B7 几何编码），
旧实现在 `pointcloud_lab/point_propagation.py`。四层比对：规格表与配对判定、辅助函数数值、
全部模块参数结构、代表性前向输出。
"""
import torch

from types import SimpleNamespace

from experiments.point.blind_zone_propagation import propagation
from experiments.point.local_geometry_encoding import geometry_encoding
from pointcloud_lab import point_branch as live

# 拆分后机制分居两个模块，这里统一成一个命名空间便于与旧实现逐项比对
new = SimpleNamespace(**{**vars(propagation), **vars(geometry_encoding)})

PAIR_CASES = [
    ("ptv3_m1_image", "dinov2_vitl14"),
    ("litept_s", "dinov2_vitl14"),
    ("sonata_ptv3", "dinov2_vitl14"),
    ("concerto_lora", "dinov2_vitl14"),
    ("utonia_ptv3", "dinov2_vitl14"),
    ("ptv3_m1_image", "dinov2_vits14"),
]


def test_specs_and_cross_backbone_pair_match():
    assert new.POINT_BACKBONE_SPECS == live.POINT_BACKBONE_SPECS
    for point_backbone, image_backbone in PAIR_CASES:
        assert (new.check_cross_backbone_pair(point_backbone, image_backbone)
                == live.check_cross_backbone_pair(point_backbone, image_backbone))


def test_helper_functions_match():
    torch.manual_seed(0)
    query, keys = torch.randn(20, 3), torch.randn(30, 3)
    for k in (1, 4, 8):
        dist_new, idx_new = new.exact_neighbors(query, keys, k)
        dist_old, idx_old = live.exact_neighbors(query, keys, k)
        assert torch.equal(idx_new, idx_old), k
        assert torch.allclose(dist_new, dist_old), k

    xyz = torch.randn(50, 3)
    assert torch.allclose(new.surface_descriptors(xyz, k=8), live.surface_descriptors(xyz, k=8))

    d_new, i_new = new.chunked_nearest_neighbor(query, keys, chunk_size=8)
    d_old, i_old = live.chunked_nearest_neighbor(query, keys, chunk_size=8)
    assert torch.allclose(d_new, d_old)
    assert torch.equal(i_new, i_old)


MODULE_CASES = [
    ("ExactGeometryPropagation", dict(channels=16, scales=(1, 2))),
    ("PointVoxelRangeInteraction", dict(channels=16, bins=32, ring_count=8)),
    ("BlindZonePropagator", dict(channels=16, mode="local_knn_prop", hidden=8)),
    ("SparseGeometryEnhancer", dict(channels=16, mode="local_geom_stats")),
    ("PointROPE", dict(dim=16)),
    ("LitePTBlock", dict(channels=16, use_attention=True, window_size=8)),
]


def test_module_parameter_structure_matches():
    for name, kwargs in MODULE_CASES:
        a = getattr(new, name)(**kwargs)
        b = getattr(live, name)(**kwargs)
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb), name
        for key in sa:
            assert sa[key].shape == sb[key].shape, (name, key)


def test_forward_matches_for_representative_modules():
    torch.manual_seed(1)
    points, channels = 32, 16
    feat = torch.randn(points, channels)
    xyz = torch.randn(points, 3)
    visible = torch.rand(points) > 0.4

    pairs = [
        ("ExactGeometryPropagation", dict(channels=channels, scales=(1, 2)), (feat, xyz, visible)),
        ("PointROPE", dict(dim=channels), (feat, xyz)),
        ("LitePTBlock", dict(channels=channels, use_attention=True, window_size=8), (feat, xyz)),
    ]
    for name, kwargs, args in pairs:
        a = getattr(new, name)(**kwargs).eval()
        b = getattr(live, name)(**kwargs).eval()
        b.load_state_dict(a.state_dict())
        with torch.no_grad():
            out_new = a(*args)
            out_old = b(*args)
        assert torch.allclose(out_new, out_old, atol=1e-6), name
