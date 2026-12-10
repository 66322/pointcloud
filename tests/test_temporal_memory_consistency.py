"""迁移期一致性守卫：B21–B22 时序/空间记忆复制品 vs 旧实现（迁移完成后本文件移除）。"""
import torch

from experiments.propagation.temporal_memory import memory as new
from pointcloud_lab import temporal_memory as live

MODES = ("single_frame", "ema_memory", "temporal_attn", "lact_4d_memory")


def _same(a, b):
    if isinstance(a, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if torch.is_tensor(a):
        return torch.allclose(a, b, atol=1e-6)
    return a == b


def test_ego_motion_align_matches():
    torch.manual_seed(0)
    xyz = torch.randn(10, 3)
    transform = torch.eye(4)
    transform[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    transform[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
    assert torch.allclose(new.ego_motion_align(xyz, transform),
                          live.ego_motion_align(xyz, transform), atol=1e-6)


def test_module_parameter_structure_matches():
    for mode in MODES:
        a = new.CausalTemporalMemory(8, mode=mode, hidden=8, decay=0.9)
        b = live.CausalTemporalMemory(8, mode=mode, hidden=8, decay=0.9)
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb), mode
        for key in sa:
            assert sa[key].shape == sb[key].shape, (mode, key)


def test_forward_matches_across_two_frames():
    torch.manual_seed(1)
    feat, xyz = torch.randn(6, 8), torch.randn(6, 3)
    for mode in ("single_frame", "ema_memory", "temporal_attn"):
        a = new.CausalTemporalMemory(8, mode=mode)
        b = live.CausalTemporalMemory(8, mode=mode)
        b.load_state_dict(a.state_dict())
        for frame in range(2):
            pose = None if frame == 0 else torch.eye(4)
            kwargs = dict(T_prev_to_curr=pose, write_quality=torch.ones(6),
                          is_dynamic=torch.zeros(6, dtype=torch.bool))
            with torch.no_grad():
                out_new = a(feat, xyz, "scene_a", **kwargs)
                out_old = b(feat, xyz, "scene_a", **kwargs)
            assert _same(out_new, out_old), (mode, frame)


def test_spatial_cache_matches():
    torch.manual_seed(2)
    xyz, feats, pose = torch.randn(8, 3), torch.randn(8, 4), torch.eye(4)
    outcomes = []
    for cache in (new.CausalSpatialCache(), live.CausalSpatialCache()):
        first_hit, first_values = cache.lookup(xyz, pose, scene="s", timestamp=1.0)
        assert not first_hit.any() and first_values is None   # 首帧不可能命中
        cache.commit(feats)
        hit, values = cache.lookup(xyz, pose, scene="s", timestamp=1.5)
        outcomes.append((hit, values))
    assert torch.equal(outcomes[0][0], outcomes[1][0])
    assert torch.allclose(outcomes[0][1], outcomes[1][1])


def test_spatial_cache_rejects_non_increasing_timestamp_in_both():
    for module in (new, live):
        cache = module.CausalSpatialCache()
        cache.lookup(torch.randn(4, 3), torch.eye(4), scene="s", timestamp=2.0)
        cache.commit(torch.randn(4, 3))
        try:
            cache.lookup(torch.randn(4, 3), torch.eye(4), scene="s", timestamp=2.0)
        except ValueError:
            continue
        raise AssertionError(f"{module.__name__} 应拒绝非递增时间戳")
