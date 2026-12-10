"""迁移期一致性守卫：B23–B25 解码器目标函数复制品 vs 旧实现（迁移完成后本文件移除）。"""
import torch

from experiments.decoder.aggregation_and_objectives import objectives as new
from pointcloud_lab import extensions_b23_b25 as live


def _data(points=32, seed=0):
    torch.manual_seed(seed)
    xyz = torch.rand(points, 3) * 4
    labels = torch.randint(0, 16, (points,))
    labels[::7] = -1                              # 含忽略标签
    offsets = torch.tensor([points // 2, points])
    return {"coord": xyz, "segment": labels, "offset": offsets}


def test_semantic_boundary_matches():
    for cell in (0.5, 1.0):
        assert torch.equal(new.semantic_boundary(_data(), cell_size=cell),
                           live.semantic_boundary(_data(), cell_size=cell)), cell


def test_long_tail_loss_structure_and_forward_match():
    assert tuple(new.LongTailSmallObjectLoss.MODES) == tuple(live.LongTailSmallObjectLoss.MODES)
    torch.manual_seed(1)
    logits = torch.randn(20, 16)
    targets = torch.randint(0, 16, (20,))
    boundary = torch.rand(20) > 0.5
    for mode in new.LongTailSmallObjectLoss.MODES:
        a = new.LongTailSmallObjectLoss(mode=mode)
        b = live.LongTailSmallObjectLoss(mode=mode)
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb), mode
        for key in sa:
            assert sa[key].shape == sb[key].shape, (mode, key)
        # within_class_* 模式内部含随机采样：每次调用前固定种子，否则比的是 RNG 状态
        torch.manual_seed(7)
        value_new = a(logits, targets, boundary)
        torch.manual_seed(7)
        value_old = b(logits, targets, boundary)
        assert torch.allclose(value_new, value_old, atol=1e-6), mode


def test_invalid_isolator_structure_and_forward_match():
    assert tuple(new.InvalidFeatureIsolator.MODES) == tuple(live.InvalidFeatureIsolator.MODES)
    torch.manual_seed(2)
    point_feat, img_feat = torch.randn(12, 8), torch.randn(12, 8)
    valid = torch.rand(12) > 0.4
    for mode in new.InvalidFeatureIsolator.MODES:
        a = new.InvalidFeatureIsolator(8, mode=mode)
        b = live.InvalidFeatureIsolator(8, mode=mode)
        b.load_state_dict(a.state_dict())
        with torch.no_grad():
            out_new = a(point_feat, img_feat, valid)
            out_old = b(point_feat, img_feat, valid)
        if torch.is_tensor(out_new):
            assert torch.allclose(out_new, out_old, atol=1e-6), mode
        else:
            assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(out_new, out_old)), mode
