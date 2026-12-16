"""区域视觉融合 独立实验验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/fusion/regional_visual_fusion"
CONFIG = EXP / "configs/regional_fusion_2ep.json"
ARMS = ("point", "semantic", "mean", "affinity")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_four_region_modes_differ_with_equal_parameters(tmp_path):
    receipts = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "2", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, (arm, result.stderr[-700:])
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipts[arm]["config"]["seed"] == 20261101       # 配置被真实读取
        assert receipts[arm]["changed_parameters"] > 0

    assert len({r["fusion_parameters"] for r in receipts.values()}) == 1   # 等容量
    losses = {arm: round(r["loss_first"], 6) for arm, r in receipts.items()}
    assert len(set(losses.values())) == len(ARMS), losses


def test_sibling_mean_excludes_self_and_flags_singletons():
    """区域平均必须排除自己，且同格只有自己时标记为无效。"""
    code = (
        "import sys, torch\n"
        f"sys.path.insert(0, {str(EXP)!r})\n"
        "from model import sibling_mean\n"
        "feature = torch.tensor([[1., 0.], [3., 0.], [10., 0.]])\n"
        "xyz = torch.tensor([[0.1, 0., 0.], [0.2, 0., 0.], [50., 0., 0.]])\n"
        "frames = torch.zeros(3, dtype=torch.long)\n"
        "visible = torch.tensor([True, True, True])\n"
        "pooled, valid = sibling_mean(feature, xyz, frames, visible, 0.4)\n"
        "print('PAIR', float(pooled[0, 0]), float(pooled[1, 0]), bool(valid[0]), bool(valid[1]))\n"
        "print('SINGLE', float(pooled[2, 0]), bool(valid[2]))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-600:]
    pair = next(l for l in result.stdout.splitlines() if l.startswith("PAIR")).split()
    single = next(l for l in result.stdout.splitlines() if l.startswith("SINGLE")).split()
    # 两个同格点互为对方的"其他点"：点0 看到 3，点1 看到 1
    assert float(pair[1]) == 3.0 and float(pair[2]) == 1.0, pair
    assert pair[3] == "True" and pair[4] == "True", pair
    # 孤点没有邻居：值被置零且标记无效
    assert float(single[1]) == 0.0 and single[2] == "False", single


def test_evaluate_entry_reads_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "affinity", "--out", str(output))
    assert train.returncode == 0, train.stderr[-700:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-700:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "affinity"
    assert len(metrics["per_class_iou_pct"]) == 16
