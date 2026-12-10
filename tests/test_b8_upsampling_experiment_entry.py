"""B8 图像特征上采样 独立实验验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/image/upsampling_and_visual_quality"
CONFIG = EXP / "configs/b8_upsampling_2ep.json"
ARMS = ("nearest", "bilinear", "anyup_linear", "uplift_fast", "jafar_rope",
        "rgb_guided_refine", "hard_region_hires")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_every_upsampler_is_a_distinct_computation(tmp_path):
    receipts = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "2", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, (arm, result.stderr[-700:])
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipts[arm]["config"]["scale"] == 4          # 配置被真实读取
        assert receipts[arm]["changed_parameters"] > 0

    losses = {arm: round(receipt["loss_last"], 6) for arm, receipt in receipts.items()}
    assert len(set(losses.values())) == len(ARMS), losses
    # 无参数基线与学习式上采样的参数量必须不同
    assert receipts["bilinear"]["upsampler_parameters"] == 0
    assert receipts["nearest"]["upsampler_parameters"] == 0
    assert receipts["anyup_linear"]["upsampler_parameters"] > 0


def test_evaluate_entry_reads_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "uplift_fast", "--out", str(output))
    assert train.returncode == 0, train.stderr[-700:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-700:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "uplift_fast"
    assert len(metrics["per_class_iou_pct"]) == 16
