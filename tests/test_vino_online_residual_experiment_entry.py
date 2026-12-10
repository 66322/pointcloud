"""VINO 在线视觉残差 独立实验验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/fusion/vino_online_residual"
CONFIG = EXP / "configs/vino_online_2ep.json"
ARMS = ("native_only", "vino_online_residual")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_residual_path_exists_only_in_treatment_and_starts_from_zero(tmp_path):
    receipts = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "3", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, (arm, result.stderr[-700:])
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipts[arm]["config"]["seed"] == 20261101       # 配置被真实读取

    # 对照臂没有残差通路（参数 0）；处理臂有且真的被训练（梯度进了零初始化投影）
    assert receipts["native_only"]["projection_parameters"] == 0
    assert receipts["vino_online_residual"]["projection_parameters"] > 0
    # 零初始化投影：首步两臂完全相同（起点等价是该方法的前提）
    assert round(receipts["native_only"]["loss_first"], 9) == \
        round(receipts["vino_online_residual"]["loss_first"], 9)
    # 训练几步后分化，说明残差通路确实参与计算与更新
    assert round(receipts["native_only"]["loss_last"], 9) != \
        round(receipts["vino_online_residual"]["loss_last"], 9)


def test_evaluate_entry_reads_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "vino_online_residual", "--out", str(output))
    assert train.returncode == 0, train.stderr[-700:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-700:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "vino_online_residual"
    assert len(metrics["per_class_iou_pct"]) == 16
