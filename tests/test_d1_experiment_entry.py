"""D1 独立实验验收：入口调自己的模型、配置被读取、两种投票真的不同。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/visual_vote_aggregation"
CONFIG = EXP / "configs/d1_10ep.json"
ARMS = ("redesign_point_votes", "redesign_patch_votes")


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_two_arms_differ_and_config_is_read(tmp_path):
    losses = {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "1", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, result.stderr[-800:]
        receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipt["arm"] == arm
        assert receipt["config"]["epochs"] == 10          # 12 月协议：10 轮
        assert receipt["changed_parameters"] > 0
        losses[arm] = receipt["loss_first"]
    assert losses["redesign_point_votes"] != losses["redesign_patch_votes"], losses


def test_patch_votes_reject_mixed_batches():
    """去重投票要求帧隔离：带 unmix3d_offset 的批次必须失败而不是静默退化。"""
    code = (
        "import sys, torch\n"
        f"sys.path.insert(0, {str(ROOT / 'experiments')!r}); sys.path.insert(0, {str(EXP)!r})\n"
        "import _runtime as rt, model as d1\n"
        "config = rt.read_json(" + repr(str(CONFIG)) + ")\n"
        "network, api = rt.build_mock(config)\n"
        "d1.install(network, api, 'redesign_patch_votes', point_validity=rt.point_validity)\n"
        "gen = torch.Generator().manual_seed(0)\n"
        "data = rt.synthetic_batch(config, gen)\n"
        "data['unmix3d_offset'] = data['offset']\n"
        "try:\n"
        "    model_out = network(data)\n"
        "except ValueError:\n"
        "    print('REJECTED')\n"
        "else:\n"
        "    print('ACCEPTED')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            capture_output=True, text=True, timeout=600)
    assert "REJECTED" in result.stdout, (result.stdout, result.stderr[-500:])
