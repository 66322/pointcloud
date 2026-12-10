"""F0 独立实验的验收：入口真的调用自己的模型、配置真的被读取、机制真的改变计算。

对应用户审查第 9 条要求，只测这三点，不堆 mock 与身份检查。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/invalid_visual_feature_isolation"


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=600)


def test_experiment_does_not_import_pointcloud_lab():
    """实验代码只能依赖 torch 与固定上游；一旦 import pointcloud_lab 就说明没独立。"""
    offenders = []
    for path in EXP.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", text, re.M):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"实验目录仍在 import pointcloud_lab: {offenders}"
    assert "pointcloud_lab.train" not in (EXP / "run.sh").read_text(encoding="utf-8")


def test_config_is_read_by_the_entry(tmp_path):
    """改本目录配置的 batch_size，入口的批次形状必须随之变化。"""
    config = json.loads((EXP / "configs/f0_6ep.json").read_text(encoding="utf-8"))
    config["batch_size"] = 3
    config_path = tmp_path / "cfg.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "out"

    result = run("train.py", "--config", str(config_path), "--backend", "mock",
                 "--steps", "1", "--out", str(output))
    assert result.returncode == 0, result.stderr[-800:]

    receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["config"]["batch_size"] == 3
    assert receipt["first_batch_shapes"]["coord"][0] == 3 * 4      # batch_size × 每批点数


def test_mechanism_changes_the_experiment_computation(tmp_path):
    """固定种子只换处理：plain 与 valid_isolated 的 loss 必须不同。"""
    losses = {}
    for treatment in ("plain", "valid_isolated"):
        output = tmp_path / treatment
        result = run("train.py", "--config", str(EXP / "configs/f0_6ep.json"),
                     "--backend", "mock", "--steps", "1", "--treatment", treatment,
                     "--out", str(output))
        assert result.returncode == 0, result.stderr[-800:]
        receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipt["treatment"] == treatment
        losses[treatment] = receipt["loss_first"]

    assert losses["plain"] != losses["valid_isolated"], losses


def test_evaluate_entry_reads_the_same_checkpoint(tmp_path):
    """评测入口能吃训练入口产出的 checkpoint，并给出 16 类指标。"""
    output = tmp_path / "out"
    train = run("train.py", "--config", str(EXP / "configs/f0_6ep.json"), "--backend", "mock",
                "--steps", "1", "--out", str(output))
    assert train.returncode == 0, train.stderr[-800:]

    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-800:]

    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["treatment"] == json.loads(
        (output / "receipt.json").read_text(encoding="utf-8"))["treatment"]
    assert 0.0 <= metrics["miou_pct"] <= 100.0
    assert len(metrics["per_class_iou_pct"]) == 16
