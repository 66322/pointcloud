"""迁移期一致性守卫：B9/B10 融合损失与旧实现逐值一致（迁移完成后本文件移除）。

机制文件已改名为 experiments/fusion/fusion_regularization/objectives.py。
"""
import torch
from torch import nn

from experiments.fusion.fusion_regularization import objectives as new
from pointcloud_lab import fusion_correspondence as fc_live
from pointcloud_lab import phase4_multimodal as mm_live


def test_path_consistency_loss_matches():
    torch.manual_seed(0)
    fused = torch.randn(16, 16)
    aux = torch.randn(16, 16)
    mask = torch.rand(16) > 0.3
    for klass_new, klass_old in ((new.PathConsistencyLoss, fc_live.PathConsistencyLoss),):
        a, b = klass_new(temp=2.0), klass_old(temp=2.0)
        assert torch.allclose(a(fused, aux, mask), b(fused, aux, mask), atol=1e-6)
    empty = torch.zeros(16, dtype=torch.bool)
    assert torch.allclose(new.PathConsistencyLoss()(fused, aux, empty),
                          fc_live.PathConsistencyLoss()(fused, aux, empty))


def test_mscr_synergy_loss_matches():
    torch.manual_seed(1)
    fused, lidar, image = torch.randn(24, 16), torch.randn(24, 16), torch.randn(24, 16)
    targets = torch.randint(0, 16, (24,))
    observed = torch.rand(24) > 0.5
    a, b = new.MSCRSynergyLoss(), fc_live.MSCRSynergyLoss()
    assert torch.allclose(a(fused, lidar, image, targets, observed),
                          b(fused, lidar, image, targets, observed), atol=1e-6)
    assert torch.allclose(a(fused, lidar, image, targets), b(fused, lidar, image, targets), atol=1e-6)


class _Unpool(nn.Module):
    def forward(self, point):  # pragma: no cover
        return point


class _Api:
    SerializedUnpooling = _Unpool

    @staticmethod
    def assign_image_feat(data, maps, patch, missing=None):
        return maps


class _ImgEnc(nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.output_channels = channels


class _Backbone(nn.Module):
    def __init__(self, unpools=4):
        super().__init__()
        self.img_enc = _ImgEnc()
        self.enc = nn.Module()
        self.dec = nn.Module()
        for i in range(unpools):
            setattr(self.dec, f"stage{i}", _Unpool())


class _Model(nn.Module):
    def __init__(self, unpools=4):
        super().__init__()
        self.backbone = _Backbone(unpools)
        self.seg_head = nn.Module()
        self.seg_head.in_features = 32
        self.criteria = nn.CrossEntropyLoss()

    def add_module(self, name, module):
        super().add_module(name, module)


def test_validate_fusion_layers_matches():
    api = _Api()
    for unpools in (4, 3):
        outcomes = []
        for module in (new, mm_live):
            try:
                stages = module.validate_fusion_layers(_Model(unpools).backbone, api)
                outcomes.append(("ok", len(stages)))
            except ValueError as error:
                outcomes.append(("error", str(error)))
        assert outcomes[0] == outcomes[1], unpools


def test_model_result_and_masked_ce_match():
    model = _Model()
    logits = torch.randn(10, 16)
    data = {"segment": torch.randint(0, 16, (10,))}
    assert torch.allclose(new.model_result(model, logits, data)["loss"],
                          mm_live.model_result(model, logits, data)["loss"], atol=1e-6)
    mask = torch.rand(10) > 0.5
    assert torch.allclose(new.masked_ce(logits, data["segment"], mask),
                          mm_live.masked_ce(logits, data["segment"], mask), atol=1e-6)


def test_install_position_matched_fusion_matches():
    summary = []
    for encoder in (True, False):
        for module in (new, mm_live):
            model, api = _Model(), _Api()
            before = (len(model.backbone.enc._forward_pre_hooks), len(model.backbone.dec._forward_hooks))
            module.install_position_matched_fusion(model, api, encoder=encoder)
            after = (len(model.backbone.enc._forward_pre_hooks), len(model.backbone.dec._forward_hooks))
            summary.append((
                encoder,
                sorted(model.lab_phase4.state_dict()),
                {k: tuple(v.shape) for k, v in model.lab_phase4.state_dict().items()},
                before,
                after,
            ))
    assert summary[0] == summary[1], "encoder=True"
    assert summary[2] == summary[3], "encoder=False"
