"""B19 缺失模态解码 独立实验验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/robustness/quality_conflict_and_missing"
CONFIG = EXP / "configs/b19_missing_decoder_2ep.json"
ARMS = ("shared", "unshared", "unshared_slkd")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_three_decoding_arms_differ(tmp_path):
    receipts = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "4", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, (arm, result.stderr[-700:])
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipts[arm]["config"]["seed"] == 20261101      # 配置被真实读取
        assert receipts[arm]["changed_parameters"] > 0

    losses = {arm: round(receipt["loss_last"], 6) for arm, receipt in receipts.items()}
    assert len(set(losses.values())) == len(ARMS), losses
    # 蒸馏只在缺失批生效：unshared_slkd 有该项、另两臂没有
    assert receipts["unshared_slkd"]["extra_losses"]
    assert "lab_slkd_loss" in receipts["unshared_slkd"]["extra_losses"][-1]
    assert not receipts["shared"]["extra_losses"]
    assert not receipts["unshared"]["extra_losses"]


def test_evaluate_entry_reads_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "unshared", "--out", str(output))
    assert train.returncode == 0, train.stderr[-700:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-700:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "unshared"
    assert len(metrics["per_class_iou_pct"]) == 16
