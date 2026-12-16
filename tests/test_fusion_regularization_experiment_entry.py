"""B9 融合正则 独立实验验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/fusion/fusion_regularization"
CONFIG = EXP / "configs/b9_fusion_regularization_2ep.json"
ARMS = ("ce_only", "path_consistency")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_two_objectives_differ_and_consistency_term_only_in_that_arm(tmp_path):
    receipts = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "2", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, (arm, result.stderr[-700:])
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipts[arm]["config"]["seed"] == 20261101        # 配置被真实读取
        assert receipts[arm]["changed_parameters"] > 0

    assert receipts["path_consistency"]["extra_losses"], receipts["path_consistency"]
    assert "lab_path_consistency_loss" in receipts["path_consistency"]["extra_losses"][-1]
    assert not receipts["ce_only"]["extra_losses"]
    assert round(receipts["ce_only"]["loss_first"], 6) != \
        round(receipts["path_consistency"]["loss_first"], 6)


def test_evaluate_entry_reads_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "path_consistency", "--out", str(output))
    assert train.returncode == 0, train.stderr[-700:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-700:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "path_consistency"
    assert len(metrics["per_class_iou_pct"]) == 16
