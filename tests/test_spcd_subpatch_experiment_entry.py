"""SPCD 子块解码 独立实验验收。"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/decoder/subpatch_decoding"
CONFIG = EXP / "configs/spcd_subpatch_2ep.json"
ARMS = ("i1_spcd_patch", "i1_spcd_geom", "i1_spcd_subpatch")

PROBE = '''
import sys, torch
sys.path.insert(0, {experiments!r}); sys.path.insert(0, {exp!r})
import _runtime as rt, model as spcd
config = rt.read_json({config!r})
data = rt.synthetic_batch(config, torch.Generator().manual_seed(20261101))
data["lab_depth"] = data["coord"].norm(dim=1, keepdim=True).expand(-1, config["cameras"]).contiguous()
maps = data["image_pixels"]
seen = {{}}
for arm in ("i1_spcd_patch", "i1_spcd_geom", "i1_spcd_subpatch"):
    torch.manual_seed(20261101)
    adapter = spcd.SubpatchResidual(16, 16, subpatch=arm == "i1_spcd_subpatch",
                                    use_geometry=arm != "i1_spcd_patch")
    captured = {{}}
    handle = adapter.coefficients.register_forward_hook(
        lambda module, inputs, output, store=captured: store.setdefault("x", inputs[0].detach().clone()))
    adapter.encode(data, maps, 1, rt.point_validity)
    handle.remove()
    seen[arm] = captured["x"]
print("COORDS", float(seen["i1_spcd_subpatch"][:, 16:18].abs().sum()),
      "| GEOM", float(seen["i1_spcd_subpatch"][:, 18:].abs().sum()),
      "| PATCH_ALL_ZERO", float(seen["i1_spcd_patch"].abs().sum()),
      "| GEOM_ALL_ZERO", float(seen["i1_spcd_geom"][:, 18:].abs().sum()))
'''


def run(script, *args):
    return subprocess.run([sys.executable, str(EXP / script), *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)


def test_experiment_does_not_import_pointcloud_lab():
    offenders = [str(p.relative_to(ROOT)) for p in EXP.rglob("*.py")
                 if re.search(r"^\s*(?:import|from)\s+pointcloud_lab", p.read_text(encoding="utf-8"), re.M)]
    assert not offenders, offenders


def test_three_arms_differ_with_equal_parameters(tmp_path):
    losses, parameters = {}, {}
    for arm in ARMS:
        output = tmp_path / arm
        result = run("train.py", "--config", str(CONFIG), "--backend", "mock",
                     "--steps", "6", "--arm", arm, "--out", str(output))
        assert result.returncode == 0, (arm, result.stderr[-700:])
        receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
        assert receipt["config"]["rank"] == 32                 # 配置被真实读取
        assert receipt["changed_parameters"] > 0
        losses[arm] = round(receipt["loss_last"], 8)
        parameters[arm] = receipt["subpatch_parameters"]

    assert len(set(parameters.values())) == 1, parameters      # 等参数容量
    assert len(set(losses.values())) == len(ARMS), losses      # 补什么不同 -> 计算不同


def test_arms_feed_different_information_into_the_residual_head():
    """末层零初始化使初始输出恒为 0，所以直接验"喂进去的信息"不同。"""
    code = PROBE.format(experiments=str(ROOT / "experiments"), exp=str(EXP), config=str(CONFIG))
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-700:]
    line = next(l for l in result.stdout.splitlines() if l.startswith("COORDS"))
    coords = float(line.split()[1])
    geom = float(line.split()[4])
    assert coords > 0, line          # subpatch 臂真的喂了小数坐标
    assert geom > 0, line            # geom/subpatch 臂真的喂了投影深度几何


def test_evaluate_entry_reads_checkpoint(tmp_path):
    output = tmp_path / "out"
    train = run("train.py", "--config", str(CONFIG), "--backend", "mock", "--steps", "1",
                "--arm", "i1_spcd_subpatch", "--out", str(output))
    assert train.returncode == 0, train.stderr[-700:]
    evaluate = run("evaluate.py", "--checkpoint", str(output / "checkpoint.pth"),
                   "--backend", "mock", "--out", str(output / "eval"))
    assert evaluate.returncode == 0, evaluate.stderr[-700:]
    metrics = json.loads((output / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["arm"] == "i1_spcd_subpatch"
    assert len(metrics["per_class_iou_pct"]) == 16
