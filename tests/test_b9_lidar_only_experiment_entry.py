"""B9 纯点部署路径 独立实验验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/training/unimodal_transfer_and_deployment"
CONFIG = EXP / "configs/b9_lidar_only_2ep.json"
ARMS = ("multimodal", "lidar_only", "lidar_only_point_bypass", "lidar_only_subvoxel_bypass")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_deployment_arms_differ_and_bypasses_are_matched(tmp_path):
    receipts = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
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
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "lidar_only_subvoxel_bypass", "--out", str(output))
    assert train.returncode == 0, train.stderr[-700:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-700:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "lidar_only_subvoxel_bypass"
    assert len(metrics["per_class_iou_pct"]) == 16
