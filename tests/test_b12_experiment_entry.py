"""B12 对应搜索独立实验验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/alignment/correspondence_and_occlusion"
CONFIG = EXP / "configs/b12_search_2ep.json"
ARMS = ("b12_center", "b12_anchors_iso", "b12_coarse_to_fine")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_arms_differ_and_config_is_read(tmp_path):
    receipts = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "1", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, result.stderr[-800:]
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipts[arm]["config"]["seed"] == 20261101
        assert receipts[arm]["changed_parameters"] > 0

    losses = {arm: round(receipt["loss_first"], 6) for arm, receipt in receipts.items()}
    assert len(set(losses.values())) == len(ARMS), losses
    # 单点坐标不需要可学习参数；锚点类需要
    assert receipts["b12_center"]["assignment_parameters"] == 0
    assert receipts["b12_anchors_iso"]["assignment_parameters"] > 0


def test_evaluate_entry_reads_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "b12_anchors_iso", "--out", str(output))
    assert train.returncode == 0, train.stderr[-800:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-800:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "b12_anchors_iso"
    assert len(metrics["per_class_iou_pct"]) == 16
