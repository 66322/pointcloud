"""P1 纯点实验：mock 链路检查（本机可跑）+ 真实训练/评测代码契约。"""
import json
import re
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/point/local_structure_residual"          # 真实方案
EXP_MOCK = ROOT / "experiments/training/lidar_only_deployment"      # mock 测试工具
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(EXP))
EXPERIMENT_TAG = "p1"
MOCK_CONFIG = EXP_MOCK / "configs/mock_smoke.json"
ARMS = ("multimodal", "lidar_only", "lidar_only_point_bypass", "lidar_only_subvoxel_bypass")


def _experiment_module(name):
    """按文件路径加载实验模块，用唯一模块名，避免不同实验同名文件在 sys.modules 里互相污染。"""
    import importlib.util

    unique = f"{EXPERIMENT_TAG}_{name}"
    if unique in sys.modules:
        return sys.modules[unique]
    spec = importlib.util.spec_from_file_location(unique, EXP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique] = module
    spec.loader.exec_module(module)
    return module


def run(script, *args):
    base = EXP_MOCK if script.startswith("smoke_") else EXP
    return subprocess.run([sys.executable, str(base / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_deployment_arms_differ_and_bypasses_are_matched(tmp_path):
    receipts = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("smoke_train.py", "--config", str(MOCK_CONFIG), "--backend", "mock",
                     "--steps", "3", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, (arm, result.stderr[-700:])
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipts[arm]["config"]["seed"] == 20261101       # 配置被真实读取
        assert receipts[arm]["changed_parameters"] > 0

    losses = {arm: round(receipt["loss_last"], 6) for arm, receipt in receipts.items()}
    assert len(set(losses.values())) == len(ARMS), losses
    # 两条旁路参数量相同（同一结构，只换几何口径），纯点基线没有旁路参数
    assert receipts["lidar_only"]["detail_parameters"] == 0
    assert receipts["lidar_only_point_bypass"]["detail_parameters"] == \
        receipts["lidar_only_subvoxel_bypass"]["detail_parameters"] > 0


def test_evaluate_entry_reads_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("smoke_train.py", "--config", str(MOCK_CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "lidar_only_subvoxel_bypass", "--out", str(output))
    assert train.returncode == 0, train.stderr[-700:]
    evaluate = run("smoke_evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-700:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "lidar_only_subvoxel_bypass"
    assert len(metrics["per_class_iou_pct"]) == 16


# ---------------------------------------------------------------- 真实代码（P1）
def test_real_protocol_matches_the_original_experiment():
    config = json.loads((EXP / "configs/local_structure_10ep.json").read_text(encoding="utf-8"))
    assert config["epochs"] == 10
    assert config["batch_size"] == 6
    assert config["seed"] == 20261101
    assert config["max_lr"] == 0.002
    assert config["block_lr_ratio"] == 0.1
    assert config["method"] == "ptv3_redesign_lss"
    assert config["control"] == "b9_fresh_lidar"
    assert config["methods"] == ["b9_fresh_lidar", "ptv3_redesign_pointwise",
                                 "ptv3_redesign_lss"]
    assert config["condition"] == "clean"
    assert config["validation_frames"] == 6019
    # 初始化必须逐组别写明（b9_fresh_lidar 是从头训练）
    # 三组都是随机初始化（9c08646：PURE_DETAIL_METHODS ⊂ FRESH_POINT_METHODS）
    for group in ("b9_fresh_lidar", "ptv3_redesign_pointwise", "ptv3_redesign_lss"):
        assert "随机初始化" in config["initialization"][group], group


def test_real_entries_build_real_dataset_and_model():
    train = (EXP / "train.py").read_text(encoding="utf-8")
    evaluate = (EXP / "evaluate.py").read_text(encoding="utf-8")
    for name, source in (("train.py", train), ("evaluate.py", evaluate)):
        assert "batches = None" not in source, name
        assert "build_dataset" in source, name
        assert "build_model" in source, name
        assert "synthetic_batch" not in source, name
    for needle in ("configure_point_only", "build_training_optimizer",
                   "build_training_scheduler", "restore_training_checkpoint",
                   "load_full_state", "FRESH_POINT_METHODS"):
        assert needle in train, needle
    assert "frame_probabilities" in evaluate and "origin_segment" in evaluate


def test_local_structure_residual_is_zero_initialized():
    """零初始化：训练开始时残差恒为 0，模型与基线计算完全一致。"""
    real_model = _experiment_module('real_model')

    torch.manual_seed(0)
    for centered in (False, True):
        module = real_model.LocalStructureResidual(8, centered=centered).eval()
        features = torch.randn(12, 8)
        xyz = torch.randn(12, 3)
        offsets = torch.tensor([6, 12])
        with torch.no_grad():
            residual = module(features, xyz, offsets)
        assert residual.shape == features.shape
        assert torch.equal(residual, torch.zeros_like(residual))


def test_centered_and_pointwise_geometry_have_matched_parameter_counts():
    real_model = _experiment_module('real_model')

    centered = real_model.LocalStructureResidual(16, centered=True)
    pointwise = real_model.LocalStructureResidual(16, centered=False)
    assert sum(p.numel() for p in centered.parameters()) ==         sum(p.numel() for p in pointwise.parameters())


def test_install_removes_image_branch_and_covers_four_stages():
    """纯点安装：img_enc 变 Identity、4 级注入换 point_only_unpool、（仅 LSS 组别）加残差模块。"""
    import _runtime as rt
    real_model = _experiment_module('real_model')

    for method in real_model.METHODS:
        net, api = rt.build_mock({"mock_channels": 16})
        real_model.install(net, api, method)
        assert isinstance(net.backbone.img_enc, torch.nn.Identity), method
        stages = [m for m in net.backbone.dec.modules()
                  if isinstance(m, api.SerializedUnpooling)]
        assert len(stages) == 4, method
        assert all(isinstance(m.proj_image_feat, torch.nn.Identity) for m in stages), method
        assert all(m.forward.__name__ == "point_only_unpool" for m in stages), method
        assert ("local_structure" in net.lab_phase4) == (method != "b9_fresh_lidar")
