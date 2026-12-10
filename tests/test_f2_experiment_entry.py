"""F2 独立实验验收：两臂的梯度隔离在计算图上精确成立。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/residual_head_gradient_isolation"
CONFIG = EXP / "configs/f2_10ep.json"
JOINT = "autonomy_redesign_residual_joint"
ISOLATED = "autonomy_redesign_residual_isolated"


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_isolated_arm_blocks_gradient_into_geometry_branch(tmp_path):
    receipts = {}
    for arm in (JOINT, ISOLATED):
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "1", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, result.stderr[-800:]
        receipts[arm] = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipts[arm]["config"]["epochs"] == 10      # 配置被真实读取

    # 精确判据：融合路径对几何分支的梯度，isolated 必为零、joint 必为正
    assert receipts[ISOLATED]["fused_path_backbone_grad"] == 0.0, receipts[ISOLATED]
    assert receipts[JOINT]["fused_path_backbone_grad"] > 0.0, receipts[JOINT]
    # 两臂的可视点集合与逐点目标相同，差异只能来自是否 detach
    assert receipts[JOINT]["visible_points"] == receipts[ISOLATED]["visible_points"]


def test_evaluate_entry_reads_the_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", ISOLATED, "--out", str(output))
    assert train.returncode == 0, train.stderr[-800:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-800:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == ISOLATED
    assert len(metrics["per_class_iou_pct"]) == 16
