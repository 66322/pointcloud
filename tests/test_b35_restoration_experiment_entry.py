"""B35 图像修复与退化补偿 独立实验验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/robustness/visual_restoration"
CONFIG = EXP / "configs/b35_restoration_2ep.json"
ARMS = ("control", "b35_rgb_restore", "b35_feature_restore", "b35_depth_filter")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_four_arms_differ_and_degradation_is_train_only(tmp_path):
    receipts = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "2", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, (arm, result.stderr[-700:])
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipts[arm]["config"]["seed"] == 20261101      # 配置被真实读取
        assert receipts[arm]["changed_parameters"] > 0

    losses = {arm: round(receipt["loss_first"], 6) for arm, receipt in receipts.items()}
    assert len(set(losses.values())) == len(ARMS), losses
    # 修复臂有额外损失（像素域 L1 / 特征域 SmoothL1），control 与 depth_filter 没有
    assert receipts["b35_rgb_restore"]["extra_losses"]
    assert receipts["b35_feature_restore"]["extra_losses"]
    assert not receipts["control"]["extra_losses"]
    assert not receipts["b35_depth_filter"]["extra_losses"]


def test_evaluate_entry_reads_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "b35_rgb_restore", "--out", str(output))
    assert train.returncode == 0, train.stderr[-700:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-700:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "b35_rgb_restore"
    assert len(metrics["per_class_iou_pct"]) == 16
