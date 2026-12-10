"""12 月语义槽解码 独立实验验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/decoder/semantic_slots"
CONFIG = EXP / "configs/semantic_slots_2ep.json"
ARMS = ("pointwise", "grid")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_grouping_changes_computation_with_equal_parameters(tmp_path):
    receipts = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "2", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, (arm, result.stderr[-700:])
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipts[arm]["config"]["slots"] == 4            # 配置被真实读取
        assert receipts[arm]["changed_parameters"] > 0

    # 等参数容量：两种分组的槽位头结构完全相同
    assert receipts["pointwise"]["slot_parameters"] == receipts["grid"]["slot_parameters"] > 0
    assert round(receipts["pointwise"]["loss_first"], 6) != round(receipts["grid"]["loss_first"], 6)
    # 两个臂都带槽位正则项
    assert receipts["pointwise"]["extra_losses"] and receipts["grid"]["extra_losses"]


def test_ancestor_grouping_requires_serialized_codes():
    """ancestor 分组需要 PTv3 序列化码：mock 上必须报错，不允许静默退化。"""
    result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                 "--steps", "1", "--arm", "ancestor", "--out", str(ROOT / "runs/_slots_reject"))
    assert result.returncode != 0
    assert "序列化码" in result.stderr or "ancestor" in result.stderr


def test_evaluate_entry_reads_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "grid", "--out", str(output))
    assert train.returncode == 0, train.stderr[-700:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-700:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "grid"
    assert len(metrics["per_class_iou_pct"]) == 16
