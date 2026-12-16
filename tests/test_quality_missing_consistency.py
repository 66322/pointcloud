"""迁移期一致性守卫：B15/B16/B17/B20 证据式鲁棒机制复制品 vs 旧实现（迁移完成后本文件移除）。

缺失模态解码（B19）已独立到 experiments/robustness/missing_modality_decoding/，本文件不再覆盖它。
"""
import torch

from experiments.robustness.evidence_under_quality_conflict import quality_evidence as new
from experiments.robustness.missing_modality_decoding import missing_decoder as missing
from pointcloud_lab import quality_missing as live

MODULE_CASES = [
    ("UPFuseDriftHead", dict(channels=8)),
    ("DynamicEvidentialFusion", dict(num_classes=16, dynamic=True)),
    ("TrueBidirectionalInteraction", dict(channels=8)),
    ("SimMLMMoFeLoss", dict(weight=1.0)),
    ("MMALTSCalibrator", dict(num_cams=6)),
]


def test_module_parameter_structure_matches():
    for name, kwargs in MODULE_CASES:
        a = getattr(new, name)(**kwargs)
        b = getattr(live, name)(**kwargs)
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb), name
        for key in sa:
            assert sa[key].shape == sb[key].shape, (name, key)


def test_static_evidential_variant_matches():
    a = new.DynamicEvidentialFusion(num_classes=16, dynamic=False)
    b = live.DynamicEvidentialFusion(num_classes=16, dynamic=False)
    b.load_state_dict(a.state_dict())
    e_lidar, e_img = torch.rand(5, 16) * 3, torch.rand(5, 16) * 3
    assert torch.allclose(a(e_lidar, e_img)[0], b(e_lidar, e_img)[0], atol=1e-6)


def test_dirichlet_uncertainty_matches():
    torch.manual_seed(0)
    evidence = torch.rand(12, 16) * 5
    ale_new, epi_new = new.dirichlet_uncertainty(evidence)
    ale_old, epi_old = live.dirichlet_uncertainty(evidence)
    assert torch.allclose(ale_new, ale_old, atol=1e-6)
    assert torch.allclose(epi_new, epi_old, atol=1e-6)


def test_drift_loss_and_slkd_loss_match():
    torch.manual_seed(1)
    head = new.UPFuseDriftHead(8)
    clean, corrupt = torch.randn(2, 8, 4, 4), torch.randn(2, 8, 4, 4)
    pred = head(clean)
    assert torch.allclose(new.UPFuseDriftHead.drift_loss(pred, clean, corrupt),
                          live.UPFuseDriftHead.drift_loss(pred, clean, corrupt), atol=1e-6)

    student, teacher = torch.randn(6, 16), torch.randn(6, 16)
    assert torch.allclose(
        missing.UnsharedMissingDecoder.slkd_loss(student, teacher),
        live.UnsharedMissingDecoder.slkd_loss(student, teacher), atol=1e-6)


def test_missing_loss_and_decoder_matches():
    torch.manual_seed(2)
    targets = torch.randint(0, 16, (10,))
    fused, lidar = torch.randn(10, 16), torch.randn(10, 16)
    assert torch.allclose(new.SimMLMMoFeLoss()(fused, lidar, targets),
                          live.SimMLMMoFeLoss()(fused, lidar, targets), atol=1e-6)

    feat = torch.randn(7, 8)
    for flag in (False, True):
        a, b = missing.UnsharedMissingDecoder(8), live.UnsharedMissingDecoder(8)
        b.load_state_dict(a.state_dict())
        assert torch.allclose(a(feat, is_missing_frame=flag), b(feat, is_missing_frame=flag)), flag


def test_dynamic_evidential_and_calibrator_forward_match():
    torch.manual_seed(3)
    e_lidar, e_img, quality = torch.rand(5, 16) * 3, torch.rand(5, 16) * 3, torch.rand(5, 1) * 0.5
    a = new.DynamicEvidentialFusion(16, dynamic=True)
    b = live.DynamicEvidentialFusion(16, dynamic=True)
    b.load_state_dict(a.state_dict())
    assert torch.allclose(a(e_lidar, e_img, quality)[0], b(e_lidar, e_img, quality)[0], atol=1e-6)

    logits = torch.randn(4, 16)
    difficulty, keep = torch.rand(4, 1), (torch.rand(4, 6) > 0.4).float()
    a = new.MMALTSCalibrator(6)
    b = live.MMALTSCalibrator(6)
    b.load_state_dict(a.state_dict())
    assert torch.allclose(a(logits, difficulty, keep), b(logits, difficulty, keep), atol=1e-6)
