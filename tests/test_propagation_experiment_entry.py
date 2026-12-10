"""B27/B30/B31 与 B21 两个传播目录升级为独立实验后的验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CASES = {
    "visible_to_blind": dict(
        dir=ROOT / "experiments/propagation/visible_to_blind",
        config="configs/b27_propagation_2ep.json",
        arms=("b27_grid_region", "b30_sem_soft", "b31_online"),
    ),
    "temporal_memory": dict(
        dir=ROOT / "experiments/propagation/temporal_memory",
        config="configs/b21_memory_2ep.json",
        arms=("single_frame", "ema_memory", "temporal_attn"),
    ),
}


def run(exp_dir, script, *args):
    return subprocess.run([sys.executable, str(exp_dir / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_directories_do_not_import_pointcloud_lab():
    offenders = []
    for case in CASES.values():
        for path in case["dir"].rglob("*.py"):
            if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", path.read_text(encoding="utf-8"), re.M):
                offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, offenders


def test_arms_change_computation(tmp_path):
    for name, case in CASES.items():
        losses = {}
        for arm in case["arms"]:
            output = tmp_path / f"{name}_{arm}"
            result = run(case["dir"], "train.py", "--config", str(case["dir"] / case["config"]),
                         "--backend", "mock", "--steps", "4", "--arm", arm, "--out", str(output))
            assert result.returncode == 0, (name, arm, result.stderr[-600:])
            receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
            assert receipt["config"]["seed"] == 20261101     # 配置被真实读取
            assert receipt["changed_parameters"] > 0
            losses[arm] = round(receipt["loss_last"], 6)
        # 机制差异在若干步后才显现（零初始化 / 记忆需要历史）
        assert len(set(losses.values())) > 1, (name, losses)


def test_evaluate_entry_reads_checkpoint(tmp_path):
    for name, case in CASES.items():
        arm = case["arms"][-1]
        output = tmp_path / f"{name}_src"
        train = run(case["dir"], "train.py", "--config", str(case["dir"] / case["config"]),
                    "--backend", "mock", "--steps", "1", "--arm", arm, "--out", str(output))
        assert train.returncode == 0, train.stderr[-600:]
        evaluate = run(case["dir"], "evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                       "--backend", "mock", "--out", str(output / "eval"))
        assert evaluate.returncode == 0, evaluate.stderr[-600:]
        metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["arm"] == arm
        assert len(metrics["per_class_iou_pct"]) == 16
