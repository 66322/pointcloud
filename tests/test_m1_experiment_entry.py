"""M1 独立实验的验收：入口调用自己的模型、配置被读取、一致性项只在该臂生效。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/appearance_consistency_under_blur"
CONFIG = EXP / "configs/m1_6ep.json"


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_three_arms_and_consistency_loss(tmp_path):
    receipts = {}
    for arm in ("redesign_blur_clean", "redesign_blur_exposed", "redesign_blur_consistency"):
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "2", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, result.stderr[-800:]
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))

    for arm, receipt in receipts.items():
        assert receipt["arm"] == arm
        assert receipt["config"]["epochs"] == 6           # 配置被真实读取
        assert receipt["changed_parameters"] > 0          # 真的在训练
        has_extra = bool(receipt["extra_losses"])
        assert has_extra == (arm == "redesign_blur_consistency"), (arm, receipt["extra_losses"])

    consistency = receipts["redesign_blur_consistency"]["extra_losses"][-1]
    assert consistency["lab_appearance_loss"] > 0
    assert consistency["lab_appearance_patches"] > 0


def test_evaluate_reads_the_consistency_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "redesign_blur_consistency", "--out", str(output))
    assert train.returncode == 0, train.stderr[-800:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-800:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "redesign_blur_consistency"
    assert 0.0 <= metrics["miou_pct"] <= 100.0
