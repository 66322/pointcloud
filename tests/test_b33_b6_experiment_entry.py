"""B33 / B6 两个目录从"迁移副本"升级为独立实验后的验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CASES = {
    "b33_visual_pooling": {
        "dir": ROOT / "experiments/decoder/visual_pooling",
        "config": "configs/b33_pooling_2ep.json",
        "arms": ("valid_both", "b33_masked_mean", "b33_support_mean"),
    },
    "b6_blind_zone_propagation": {
        "dir": ROOT / "experiments/point/geometry_and_propagation",
        "config": "configs/b6_propagation_2ep.json",
        "arms": ("none", "geom_consistent_prop"),
    },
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


def test_entries_read_config_and_mechanism_changes_computation(tmp_path):
    for name, case in CASES.items():
        receipts = {}
        for arm in case["arms"]:
            output = tmp_path / f"{name}_{arm}"
            result = run(case["dir"], "train.py", "--config", str(case["dir"] / case["config"]),
                         "--backend", "mock", "--steps", "3", "--arm", arm, "--out", str(output))
            assert result.returncode == 0, (name, arm, result.stderr[-600:])
            receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
            assert receipts[arm]["config"]["seed"] == 20261101     # 配置被真实读取
            assert receipts[arm]["changed_parameters"] > 0

        # 零初始化残差：首步必然相同，训练若干步后差异才显现（B6 实测约 1e-4 量级）
        final_losses = {arm: round(receipt["loss_last"], 6) for arm, receipt in receipts.items()}
        assert len(set(final_losses.values())) > 1, (name, final_losses)


def test_evaluate_entry_reads_checkpoint(tmp_path):
    for name, case in CASES.items():
        arm = case["arms"][-1]
        output = tmp_path / f"{name}_eval_src"
        train = run(case["dir"], "train.py", "--config", str(case["dir"] / case["config"]),
                    "--backend", "mock", "--steps", "1", "--arm", arm, "--out", str(output))
        assert train.returncode == 0, train.stderr[-600:]
        evaluate = run(case["dir"], "evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                       "--backend", "mock", "--out", str(output / "eval"))
        assert evaluate.returncode == 0, evaluate.stderr[-600:]
        metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["arm"] == arm
        assert len(metrics["per_class_iou_pct"]) == 16
