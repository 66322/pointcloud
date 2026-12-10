"""迁移期一致性守卫：B32–B36 单模态迁移复制品 vs 旧实现（迁移完成后本文件移除）。"""
import torch
from torch import nn

from experiments.training.unimodal_transfer_and_deployment import unimodal as new
from pointcloud_lab import unimodal as live


def test_mode_tables_match():
    assert new.LAYER_MODES == live.LAYER_MODES
    assert new.HEAD_MODES == live.HEAD_MODES
    assert new.DETAIL_MODES == live.DETAIL_MODES


def test_stage_classifier_structure_matches_for_every_head_mode():
    widths, classes = [8, 16, 16, 16, 32], 16
    for method in sorted(new.HEAD_MODES):
        a = new.StageClassifier(widths, classes, method)
        b = live.StageClassifier(widths, classes, method)
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb), method
        for key in sa:
            assert sa[key].shape == sb[key].shape, (method, key)


def test_continuous_detail_matches():
    torch.manual_seed(0)
    coord, features = torch.randn(10, 3), torch.randn(10, 4)  # 原始输入是 XYZ + strength 共 4 维
    offsets = torch.tensor([4, 10])
    for relative in (True, False):
        a = new.ContinuousDetail(8, relative)
        b = live.ContinuousDetail(8, relative)
        b.load_state_dict(a.state_dict())
        with torch.no_grad():
            out_new = a(coord, features, offsets)
            out_old = b(coord, features, offsets)
        assert torch.allclose(out_new, out_old, atol=1e-6), relative


def test_boundary_contrast_matches():
    torch.manual_seed(1)
    feat, coord = torch.randn(12, 8), torch.randn(12, 3)
    target = torch.randint(0, 16, (12,))
    offsets = torch.tensor([6, 12])
    a = new.boundary_contrast(feat, coord, target, offsets)
    b = live.boundary_contrast(feat, coord, target, offsets)
    if torch.is_tensor(a):
        assert torch.allclose(a, b, atol=1e-6)
    else:
        assert a == b


class _Unpool(nn.Module):
    def forward(self, point):  # pragma: no cover
        return point


class _Api:
    SerializedUnpooling = _Unpool


class _Backbone(nn.Module):
    def __init__(self, stages=4):
        super().__init__()
        self.dec = nn.Module()
        for i in range(stages):
            setattr(self.dec, f"stage{i}", _Unpool())


def test_decoder_stages_matches_and_validates_count():
    for stages in (4, 3):
        outcomes = []
        for module in (new, live):
            try:
                found = module.decoder_stages(_Backbone(stages), _Api())
                outcomes.append(("ok", len(found)))
            except ValueError as error:
                outcomes.append(("error", str(error)))
        assert outcomes[0] == outcomes[1], stages
