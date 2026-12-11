"""F0 实验：mock 链路检查（本地可跑）+ 真实训练/评测代码契约检查。

四种状态要分开看：
1. 机制代码已迁移（real_model.py，逐字来自分支 validity.py）
2. mock 链路已验证（smoke_train.py / smoke_evaluate.py，合成批，只证明接线）
3. 真实训练/评测代码已实现（train.py / evaluate.py + pipeline/setup/checkpoint）
4. 服务器实际运行已验证 —— **未验证**（本机无 nuScenes/H800）
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/invalid_visual_feature_isolation"
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(EXP))
EXPERIMENT_TAG = "f0"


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


def _run(script, *args):
    import subprocess
    return subprocess.run([sys.executable, str(EXP / script), *args], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=900)


def test_mock_chain_runs_for_both_treatments(tmp_path):
    """本地链路检查：合成批能跑通并产出权重/回执。

    注意：mock 的投影层是普通 Linear（无 BatchNorm）。真实 DITR 的 ``proj_image_feat`` 含 BN，
    两种治疗的差别体现在"无效点是否进入投影层的 BN 统计与梯度"。因此在 mock 上两臂 loss
    **本来就相同**（数学等价）—— 这里不把 loss 差异当证据。
    """
    for treatment in ("valid_both", "valid_isolated"):
        output = tmp_path / treatment
        result = _run("smoke_train.py", "--config", str(EXP / "configs/mock_smoke.json"),
                      "--backend", "mock", "--steps", "1", "--treatment", treatment,
                      "--out", str(output))
        assert result.returncode == 0, result.stderr[-800:]
        receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipt["treatment"] == treatment
        assert (output / "checkpoint.pth").is_file()


def test_treatment_installs_different_decoder_injection():
    """两种治疗必须装不同的解码注入函数，且覆盖 4 级池化 + 4 级反池化。"""
    backends = _experiment_module('backends')
    real_model = _experiment_module('real_model')

    names = {}
    for treatment in ("valid_both", "valid_isolated"):
        net, api = backends.build_mock({"mock_channels": 16})
        real_model.install(net, api, treatment)
        pools = [m for m in net.modules() if isinstance(m, backends.SerializedPooling)]
        unpools = [m for m in net.modules() if isinstance(m, backends.SerializedUnpooling)]
        assert all(hasattr(m, "lab_original_forward") for m in pools), treatment
        assert len(pools) == len(unpools) == 4, treatment
        names[treatment] = {m.forward.__name__ for m in unpools}
    assert names["valid_both"] == {"validity_unpool_forward"}
    assert names["valid_isolated"] == {"isolated_unpool_forward"}


def test_real_protocol_matches_the_original_experiment():
    """真实协议逐项对照 12 月 REDESIGN-F0-ISOLATED 与 phase5_view_training.json。"""
    config = json.loads((EXP / "configs/f0_6ep.json").read_text(encoding="utf-8"))
    assert config["epochs"] == 6
    assert config["batch_size"] == 6
    assert config["seed"] == 20261101
    assert config["max_lr"] == 0.0002          # 历史服务器日志的学习率，不是 0.002
    assert config["block_lr_ratio"] == 0.1
    assert config["training_condition"] == "random_one"
    assert config["single_augmentation"] is True
    assert config["tests"] == ["clean", "only_front", "none"]
    assert config["validation_frames"] == 6019
    assert config["treatments"] == ["valid_both", "valid_isolated"]
    assert config["base_config"].endswith("phase5_view_training.json")


def test_real_entries_are_actual_training_and_evaluation_code():
    """真实入口不得留 DataLoader=None、不得主动退出、不得在评测里回落到合成数据。"""
    train = (EXP / "train.py").read_text(encoding="utf-8")
    evaluate = (EXP / "evaluate.py").read_text(encoding="utf-8")

    for name, source in (("train.py", train), ("evaluate.py", evaluate)):
        assert "batches = None" not in source, name
        assert "需在服务器侧接入" not in source, name
        assert "build_dataset" in source, f"{name} 必须构造真实数据集"
        assert "build_model" in source, f"{name} 必须构造真实模型"
        assert "synthetic_batch" not in source, f"{name} 不得回落到合成数据"

    for needle in ("build_training_optimizer", "build_training_scheduler", "GradScaler",
                   "restore_training_checkpoint", "save_training_checkpoint",
                   "NamedCameraReader", "PairedDataset", "point_collate_fn",
                   "load_full_state", "freeze_dino"):
        assert needle in train, f"train.py 缺少 {needle}"
    for needle in ("cfg.data.test", "NamedCameraReader", "confusion", "CLASSES = 16",
                   "validation_frames"):
        assert needle in evaluate, f"evaluate.py 缺少 {needle}"


def test_checkpoint_roundtrip_keeps_optimizer_and_progress(tmp_path):
    """断点续训：模型/优化器/调度器/进度/RNG 都要能存回来（本机可验证的机制部分）。"""
    f0_checkpoint = _experiment_module('checkpoint')
    import torch

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 3)

        def forward(self, x):
            return self.linear(x)

    torch.manual_seed(0)
    model, optimizer = Tiny(), None
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.1, total_steps=4)
    protocol = {"epochs": 2, "batch_size": 2, "seed": 20261101}
    loss = model(torch.randn(2, 4)).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()

    path = tmp_path / "model" / "model_resume.pth"
    f0_checkpoint.save_training_checkpoint(path, model, optimizer, scheduler, None,
                                           treatment="valid_isolated", protocol=protocol,
                                           epoch=1, next_batch=7, attempts=9, updates=8)
    restored = Tiny()
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.1)
    restored_scheduler = torch.optim.lr_scheduler.OneCycleLR(restored_optimizer, max_lr=0.1, total_steps=4)
    epoch, batch, attempts, updates, best = f0_checkpoint.restore_training_checkpoint(
        path, restored, restored_optimizer, restored_scheduler, None,
        treatment="valid_isolated", protocol=protocol)
    assert (epoch, batch, attempts, updates) == (1, 7, 9, 8)
    assert best is None
    assert torch.equal(restored.linear.weight, model.linear.weight)
    assert restored_scheduler.last_epoch == scheduler.last_epoch

    with pytest.raises(ValueError):
        f0_checkpoint.restore_training_checkpoint(
            path, restored, restored_optimizer, restored_scheduler, None,
            treatment="valid_both", protocol=protocol)
