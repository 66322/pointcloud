"""迁移期一致性守卫：B1–B5 图像分支复制品 vs 旧实现（迁移完成后本文件移除）。"""
import torch

from experiments.image.upsampling_and_visual_quality import image as new
from pointcloud_lab import image_branch as live

MODULE_CASES = [
    ("ImageFeatureUpsampler", dict(feat_channels=8, mode="bilinear", scale=4, guide_channels=8)),
    ("VisualFeatureDenoiser", dict(channels=8)),
    ("FrequencyDetailEnhancer", dict(channels=8)),
    ("VisualAdapterSuite", dict(in_channels=8, out_channels=8, mode="frozen", rank=4)),
    ("LowRankWeight", dict(out_channels=8, in_channels=8, rank=2)),
    ("PositionalArtifactField", dict(channels=8)),
    ("PyramidalImageFusion", dict(channels=8)),
]


def test_backbone_specs_match():
    assert new.IMAGE_BACKBONE_SPECS == live.IMAGE_BACKBONE_SPECS


def test_module_parameter_structure_matches():
    for name, kwargs in MODULE_CASES:
        a = getattr(new, name)(**kwargs)
        b = getattr(live, name)(**kwargs)
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb), name
        for key in sa:
            assert sa[key].shape == sb[key].shape, (name, key)


def test_spectral_weight_attenuation_matches():
    torch.manual_seed(0)
    weight = torch.randn(8, 8)
    a = new.SpectralWeightAttenuation(weight, seed=1)
    b = live.SpectralWeightAttenuation(weight, seed=1)
    assert torch.allclose(a(weight), b(weight), atol=1e-6)


def test_forward_matches_for_representative_modules():
    torch.manual_seed(1)
    feat = torch.randn(2, 8, 4, 4)
    rgb = torch.rand(2, 3, 16, 16)
    cases = [
        ("VisualFeatureDenoiser", dict(channels=8), (feat,)),
        ("FrequencyDetailEnhancer", dict(channels=8), (feat,)),
        ("ImageFeatureUpsampler", dict(feat_channels=8, mode="bilinear", scale=4, guide_channels=8), (feat, rgb)),
        ("PyramidalImageFusion", dict(channels=8), (feat, rgb)),
    ]
    for name, kwargs, args in cases:
        a = getattr(new, name)(**kwargs).eval()
        b = getattr(live, name)(**kwargs).eval()
        b.load_state_dict(a.state_dict())
        with torch.no_grad():
            out_new = a(*args)
            out_old = b(*args)
        assert torch.allclose(out_new, out_old, atol=1e-6), name


def test_positional_artifact_field_matches():
    """该模块输入是多视角 5 维 (B, V, C, H, W)，不是单视角 4 维。"""
    torch.manual_seed(2)
    maps = torch.randn(2, 6, 8, 4, 4)
    a = new.PositionalArtifactField(8).eval()
    b = live.PositionalArtifactField(8).eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        assert torch.allclose(a(maps), b(maps), atol=1e-6)
