"""B24 长尾/小目标损失 独立实验验收：八臂只换目标函数，其余完全相同。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/decoder/aggregation_and_objectives"
CONFIG = EXP / "configs/b24_objectives_2ep.json"
ARMS = ("ce", "focal", "small_object_boost", "boundary_weighted", "class_reweighted",
        "hard_ce", "within_class_uniform", "within_class_hard")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_each_objective_is_a_distinct_computation(tmp_path):
    losses = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "1", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, (arm, result.stderr[-700:])
        receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipt["config"]["seed"] == 20261101        # 配置被真实读取
        assert receipt["changed_parameters"] > 0
        losses[arm] = round(receipt["loss_first"], 6)

    assert len(set(losses.values())) == len(ARMS), losses
    # 边界加权必须真的用到边界掩码（与 ce 不同），否则说明掩码为空
    assert losses["boundary_weighted"] != losses["ce"], losses


def test_config_produces_semantic_boundary_points():
    """mock 配置必须能产生语义边界点，否则 boundary_weighted 退化成 ce。"""
    code = (
        "import sys, torch\n"
        f"sys.path.insert(0, {str(ROOT / 'experiments')!r})\n"
        f"sys.path.insert(0, {str(EXP)!r})\n"
        "import _runtime as rt\n"
        "from objectives import semantic_boundary\n"
        f"config = rt.read_json({str(CONFIG)!r})\n"
        "data = rt.synthetic_batch(config, torch.Generator().manual_seed(20261101))\n"
        "print('BOUNDARY', int(semantic_boundary(data).sum()), '/', len(data['segment']))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-600:]
    line = next(l for l in result.stdout.splitlines() if l.startswith("BOUNDARY"))
    count = int(line.split()[1])
    assert 0 < count < 96, line          # 边界点存在但不是全部


def test_evaluate_entry_reads_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "focal", "--out", str(output))
    assert train.returncode == 0, train.stderr[-700:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-700:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "focal"
    assert len(metrics["per_class_iou_pct"]) == 16
