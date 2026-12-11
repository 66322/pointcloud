"""P1 mock 工具验收（历史 mock 入口；真实方案在 experiments/point/local_structure_residual/）。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/training/lidar_only_deployment/mock_local_structure"
CONFIG = EXP / "configs/p1_10ep.json"   # mock 配置（真实配置在 experiments/point/...）
ARMS = ("ptv3_redesign_pointwise", "ptv3_redesign_lss")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders
    assert '"image": false' in CONFIG.read_text(encoding="utf-8")


def test_equal_parameter_control_and_geometry_effect(tmp_path):
    receipts = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "2", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, result.stderr[-800:]
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))

    # 等参数量：两臂的局部结构模块参数必须相同（这是 12 月设计的对照前提）
    counts = {arm: receipt["local_structure_parameters"] for arm, receipt in receipts.items()}
    assert len(set(counts.values())) == 1, counts
    assert counts[ARMS[0]] > 0

    # 配置被真实读取
    for receipt in receipts.values():
        assert receipt["config"]["epochs"] == 10

    # 零初始化残差：首步相同；训练一步后权重不同 -> 第二步 loss 分化
    assert receipts[ARMS[0]]["loss_first"] == receipts[ARMS[1]]["loss_first"]
    assert receipts[ARMS[0]]["loss_last"] != receipts[ARMS[1]]["loss_last"], receipts


def test_evaluate_entry_reads_the_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "ptv3_redesign_lss", "--out", str(output))
    assert train.returncode == 0, train.stderr[-800:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-800:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "ptv3_redesign_lss"
    assert len(metrics["per_class_iou_pct"]) == 16
