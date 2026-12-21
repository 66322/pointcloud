"""F0′（无效视觉特征隔离）—— 纯 CPU 自检：四组语义、空集合置零、单行 BN、赋值诊断、净改对。

本机没有 GPU / 上游 DITR / 数据，所以这里用**最小 DITR 替身**（4 级池化/反池化 +
``proj_image_feat`` 带 BatchNorm + 分割头）验证语义，不验证真实精度：

1. 协议常量与 base 一致（50 轮 / 每卡 6 / 双卡 / 全局 12 / seed 24549500 / 6019 帧 /
   0.002 与 0.0002 / OneCycle 0.04-10-100-cos / wd 0.005 / Mix3D 0.8 / 关闭同步 BN /
   空初始权重 + DINOv2-L 冻结 / 三条件 / 10 组 TTA / 4 组 / 逐层统计列）。
2. 四个组别的装配：2×2 取值一致、层级数不符报错、``reduce != max`` 报错、重复装配报错。
3. ``original`` 组与未改动的上游前向**数值一致**（对照组真的走原路径）。
4. 三种池化/注入语义：掩码最大池化空集合置零、只取有效子点、隔离组无效残差为 0、
   全行组投影行数等于行数、无效行仍进 BN（runing stats 被污染 vs 不被污染）。
5. 单行送 BatchNorm：用 running stats 前向且不更新（训练态不抛异常）。
6. ``install_forward`` 从 ``image_mask``/``image_coord`` 写有效性，缺字段/形状不符直接报错。
7. 逐层统计：字段齐全、投影行数与有效占比自洽、``epochs.csv`` 新列名唯一且可产生。
8. ``--audit-assignment``：两次前向的层级对应（按张量对象匹配）、有效特征不同数在
   "全有效"时为 0 / 在"含无效点"时 >0、注入口径一致性为 0、结论规则（不分歧不出结论）。
9. 评测：三条件 TTA 管道、分层掩码、净改对计数、同协议对比表读取。

运行（无需 GPU / 数据 / 上游源码）：

    python experiments/fusion/invalid_visual_isolation/smoke.py
    python experiments/fusion/invalid_visual_isolation/train.py --self-check
"""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ditr_base"
for _entry in (str(BASE), str(HERE)):
    if _entry in sys.path:
        sys.path.remove(_entry)
    sys.path.insert(0, _entry)      # 本目录必须在最前：_ditr_base 也有 evaluate.py 等同名模块

import numpy as np
import torch
from torch import nn

import audit
import evaluate
import model as experiment_model
import record

DEFAULT_CONFIG = HERE / "configs/f0_50ep.json"
CLASSES = 8
STAGES = 4


# ---------------------------------------------------------------- 最小 DITR 替身
class Point(dict):
    """模拟上游 ``Point``：``point.feat`` 与 ``point["feat"]`` 等价。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


class PointLinear(nn.Module):
    """作用在 Point 上的线性层（上游 ``proj`` / ``proj_skip`` 的语义）。"""

    def __init__(self, channels):
        super().__init__()
        self.linear = nn.Linear(channels, channels)

    def forward(self, point):
        result = Point(point)
        result["feat"] = self.linear(point["feat"])
        return result


def _pool_max(values, inverse, size):
    pooled = values.new_full((size, values.shape[1]), -torch.inf)
    pooled.scatter_reduce_(0, inverse[:, None].expand_as(values), values, reduce="amax")
    return pooled


class SerializedPooling(nn.Module):
    """最小上游替身：每 2 个点并一簇；``feat`` 与 ``image_feat`` 一起 max 池化（基线行为）。"""

    def __init__(self, channels):
        super().__init__()
        self.reduce = "max"
        self.linear = nn.Linear(channels, channels)

    def forward(self, point):
        coord = point["coord"]
        inverse = torch.arange(len(coord), device=coord.device) // 2
        size = int(inverse.max().item()) + 1 if len(inverse) else 0
        feat = self.linear(point["feat"])
        result = Point(coord=coord.new_zeros((size, 3)), feat=_pool_max(feat, inverse, size),
                       pooling_parent=point, pooling_inverse=inverse)
        if "image_feat" in point:
            result["image_feat"] = _pool_max(point["image_feat"], inverse, size)
        if "lab_image_valid" in point:
            observed = torch.zeros(size, dtype=torch.int32, device=coord.device)
            observed.scatter_reduce_(0, inverse, point["lab_image_valid"].int(),
                                     reduce="amax", include_self=True)
            result["lab_image_valid"] = observed.bool()
        return result


class SerializedUnpooling(nn.Module):
    """最小上游替身：``proj`` + ``proj_skip`` + 全点图像注入（不区分有效性，基线行为）。"""

    def __init__(self, channels):
        super().__init__()
        self.proj = PointLinear(channels)
        self.proj_skip = PointLinear(channels)
        self.proj_image_feat = nn.Sequential(nn.Linear(channels, channels),
                                             nn.BatchNorm1d(channels))
        self.traceable = False

    def forward(self, point):
        parent = point.pop("pooling_parent")
        inverse = point.pop("pooling_inverse")
        point, parent = self.proj(point), self.proj_skip(parent)
        image = self.proj_image_feat(parent["image_feat"])
        parent["feat"] = parent["feat"] + point["feat"][inverse] + image
        return parent


class MockDITR(nn.Module):
    """4 级编码/解码 + 逐点图像注入的最小 DITR 替身（不是真实精度）。"""

    def __init__(self, channels=CLASSES, stages=STAGES):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.img_enc = nn.Identity()
        self.backbone.enc = nn.ModuleList([SerializedPooling(channels) for _ in range(stages)])
        self.backbone.dec = nn.ModuleList([SerializedUnpooling(channels) for _ in range(stages)])
        self.seg_head = nn.Linear(channels, record.CLASSES)

    def forward(self, data):
        point = Point(coord=data["coord"], feat=data["feat"])
        point["image_feat"] = data["image_feat"]
        point["lab_image_valid"] = data["lab_image_valid"]
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        return {"seg_logits": self.seg_head(point["feat"])}


MOCK_API = SimpleNamespace(SerializedPooling=SerializedPooling,
                           SerializedUnpooling=SerializedUnpooling)


def make_data(points=64, channels=CLASSES, cameras=6, *, valid_ratio=0.6, seed=0,
              invalid_value=50.0):
    """合成一批数据：``image_mask`` 决定有效性，无效点给很大的占位向量（让赋值差异可见）。"""
    generator = torch.Generator().manual_seed(seed)
    valid = torch.rand(points, generator=generator) < valid_ratio
    image_feat = torch.randn(points, channels, generator=generator)
    image_feat[~valid] = invalid_value
    return {"coord": torch.randn(points, 3, generator=generator),
            "feat": torch.randn(points, channels, generator=generator),
            "image_feat": image_feat,
            "image_coord": torch.rand(points, cameras, 2, generator=generator) * 4,
            "image_mask": valid[:, None].expand(points, cameras).clone(),
            "segment": torch.randint(0, record.CLASSES, (points,), generator=generator),
            "valid": valid}


def build_model(*, stages=STAGES, channels=CLASSES, seed=0):
    torch.manual_seed(seed)
    return MockDITR(channels=channels, stages=stages)


def run_model(model, data):
    """走模型 forward（已装 ``install_forward`` 时有效性由数据自动算出）。"""
    batch = {key: value for key, value in data.items() if key != "valid"}
    if getattr(model, "lab_validity_installed", False):
        return model(batch)["seg_logits"]
    batch["lab_image_valid"] = data["valid"]
    return model(batch)["seg_logits"]


def installed(model, treatment, *, stats=None, data=None):
    experiment_model.install(model, MOCK_API, treatment, stats)
    return model


# ---------------------------------------------------------------- 自检
def run_checks(config_path):
    config_path = Path(config_path)
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    passed = []

    def ok(name):
        passed.append(name)

    # 1) 协议常量与 base 一致（逐项写死，改协议必须同时改这里）
    body = protocol["protocol"]
    assert protocol["treatments"] and len(protocol["treatments"]) == 4, "四组组别缺失"
    v3 = protocol.get("v3") or {}
    if v3.get("enabled"):
        assert body["epochs"] == 50 and protocol["validation_frames"] == 6019
        assert body["gpus"] in (1, 2) and body["batch_size"] * body["gpus"] == 12
        assert body["global_batch_size"] == 12 and body["seed"] in (24549500, 24549501)
        assert protocol["eval"]["tta"] == 1 and protocol["eval"]["tta_default"] == 1
        assert protocol["eval"].get("tta_values") == [1, 10]
        assert protocol["eval"].get("tta10_roles") == ["last"]
        assert v3["family"] == "invalid_visual_isolation"
    else:
        assert body["epochs"] == 50 and body["batch_size"] == 12 and body["gpus"] == 1
        assert body["global_batch_size"] == 12 == body["batch_size"] * body["gpus"]
        assert body["seed"] == 24549500 and protocol["validation_frames"] == 6019
    assert body["optimizer"] == "AdamW" and body["weight_decay"] == 0.005
    assert body["max_lr"] == 0.002 and body["block_lr"] == 0.0002
    assert body["param_group_keyword"] == "^(?!.*img_enc).*block" and body["mix_prob"] == 0.8
    assert body["sync_bn"] is False and body["initial_weight"] == "empty"
    assert body["dino"]["name"] == "vit_large_patch14_dinov2" and body["dino"]["frozen"] is True
    scheduler = body["scheduler"]
    assert (scheduler["type"], scheduler["pct_start"], scheduler["div_factor"],
            scheduler["final_div_factor"], scheduler["anneal_strategy"]) == (
                "OneCycleLR", 0.04, 10, 100, "cos")
    if not v3.get("enabled"):
        assert protocol["eval"]["conditions"] == ["clean", "only_front", "none"]
        assert protocol["eval"]["tta"] == 10 and len(protocol["eval"]["tta_scales"]) == 5
        assert protocol["eval"]["tta_default"] == 1
        assert protocol["eval"]["net_correction"]["pairs"] == ["clean:none", "only_front:none"]
        assert protocol["audit"]["frames"] == 150
    assert tuple(protocol["treatments"]) == experiment_model.TREATMENTS
    assert tuple(record.CLASS_NAMES) == record.CLASS_NAMES and len(record.CLASS_NAMES) == 16
    if not v3.get("enabled"):
        assert protocol["base_protocol"]["id"] == "ditr_d0_nuscenes_50ep"
    ok("protocol-constants-and-four-treatments")

    # 2) 2×2 取值：config 与 model 两条轴一致
    for treatment in experiment_model.TREATMENTS:
        definition = protocol["treatments"][treatment]
        assert definition["pooling"] == ("masked_max" if experiment_model.MASKED_POOLING[treatment]
                                         else "original"), treatment
        assert definition["injection"] == experiment_model.INJECTION[treatment], treatment
    assert (experiment_model.MASKED_POOLING["original"] is False
            and experiment_model.MASKED_POOLING["masked_max"] is True
            and experiment_model.INJECTION["valid_rows"] == "valid_rows"
            and experiment_model.INJECTION["masked_max"] == "all_rows_masked")
    ok("treatment-axes-2x2")

    # 3) 装配校验：未知组别 / 层级数不符 / reduce 非 max / 重复装配都要报错
    data = make_data()
    for bad in ("bogus", "", "valid_isolated"):
        try:
            experiment_model.install(build_model(), MOCK_API, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"未知组别未报错：{bad!r}")
    try:
        experiment_model.install(build_model(stages=3), MOCK_API, "valid_rows")
    except ValueError as error:
        assert "4" in str(error)
    else:
        raise AssertionError("层级数不足未报错")
    broken = build_model()
    broken.backbone.enc[0].reduce = "mean"
    try:
        experiment_model.install(broken, MOCK_API, "masked_max")
    except ValueError as error:
        assert "max" in str(error)
    else:
        raise AssertionError("掩码最大池化遇到非 max 归约未报错")
    (build_model().backbone.enc[0].reduce == "max")
    single = installed(build_model(), "valid_rows")
    try:
        experiment_model.install(single, MOCK_API, "valid_rows")
    except RuntimeError:
        pass
    else:
        raise AssertionError("重复装配未报错")
    ok("install-validation")

    # 4) original 组与未改动前向数值一致（对照组真的走原路径，只多记录）
    base_model = build_model(seed=1)
    pristine, patched = copy.deepcopy(base_model), copy.deepcopy(base_model)
    pristine.eval()
    patched = installed(patched, "original")
    patched.eval()
    with torch.no_grad():
        reference = run_model(pristine, data)
        current = run_model(patched, data)
    assert torch.allclose(reference, current, rtol=0, atol=1e-6), \
        f"original 组与上游前向不一致：{(reference - current).abs().max()}"
    for treatment in ("masked_max", "valid_rows", "masked_max_valid_rows"):
        variant = installed(copy.deepcopy(base_model), treatment)
        variant.eval()
        with torch.no_grad():
            logits = run_model(variant, data)
        assert not torch.allclose(reference, logits, rtol=0, atol=1e-6), \
            f"{treatment} 与 original 输出完全相同（机制没生效？）"
    ok("original-is-numeric-identity")

    # 5) 掩码最大池化：只在有效子点上取 max，空集合置零
    points = 8
    inverse = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    valid = torch.tensor([True, False, True, True, False, False, True, False])
    features = torch.arange(points, dtype=torch.float32)[:, None].expand(points, 3).clone()
    observed = experiment_model.cluster_observed(inverse, valid, 4)
    assert observed.tolist() == [True, True, False, True]
    pooled = experiment_model.masked_visual_max(features, inverse, valid, observed)
    assert torch.equal(pooled[0], torch.tensor([0., 0., 0.])), pooled[0]
    assert torch.equal(pooled[1], torch.tensor([3., 3., 3.])), pooled[1]   # 有效子点 2、3 → 3
    assert torch.equal(pooled[2], torch.zeros(3)), "空集合必须置零"
    assert torch.equal(pooled[3], torch.tensor([6., 6., 6.])), pooled[3]
    # 原赋值（含无效点）在同一份特征上会取到无效点的值：这正是要修的行为
    naive = _pool_max(features, inverse, 4)
    assert not torch.equal(naive[0], pooled[0])
    ok("masked-max-and-empty-zero")

    # 6) 逐层统计：投影行数 / 有效占比 / 无效残差 / 投影输入均值方差 / 池化污染簇
    expectations = {
        "original": {"proj_rows_equal_rows": True, "invalid_residual_positive": True,
                     "invalid_proj_norm_present": True},
        "masked_max": {"proj_rows_equal_rows": True, "invalid_residual_positive": False,
                       "invalid_proj_norm_present": True},
        "valid_rows": {"proj_rows_equal_rows": False, "invalid_residual_positive": False,
                       "invalid_proj_norm_present": False},
        "masked_max_valid_rows": {"proj_rows_equal_rows": False,
                                  "invalid_residual_positive": False,
                                  "invalid_proj_norm_present": False},
    }
    for treatment, expected in expectations.items():
        stats = experiment_model.LevelStats(enabled=True)
        variant = installed(build_model(seed=3), treatment, stats=stats)
        variant.eval()
        with torch.no_grad():
            run_model(variant, data)
        snapshot = stats.snapshot()
        assert 0.0 <= snapshot["vis_valid_ratio"] <= 1.0
        assert abs(snapshot["vis_valid_ratio"] - float(data["valid"].float().mean())) < 1e-6
        for level in range(STAGES):
            rows = snapshot[f"dec{level}_rows"]
            proj_rows = snapshot[f"dec{level}_proj_rows"]
            ratio = snapshot[f"dec{level}_valid_ratio"]
            assert proj_rows <= rows
            if expected["proj_rows_equal_rows"]:
                assert proj_rows == rows, (treatment, level, proj_rows, rows)
            else:
                assert proj_rows == round(ratio * rows), (treatment, level, proj_rows, ratio, rows)
            assert f"enc{level}_contaminated_ratio" in snapshot
            assert 0.0 <= snapshot[f"enc{level}_contaminated_ratio"] <= 1.0
            assert 0.0 <= snapshot[f"enc{level}_empty_ratio"] <= 1.0
            assert float(snapshot[f"enc{level}_empty_ratio"]) >= 0.0
        present = [f"dec{level}_invalid_proj_norm" in snapshot for level in range(STAGES)]
        if expected["invalid_proj_norm_present"]:
            assert any(present), (treatment, present)
        else:
            assert not any(present), (treatment, present)
            assert any(snapshot[f"dec{level}_proj_rows"] < snapshot[f"dec{level}_rows"]
                       for level in range(STAGES)), (treatment, "隔离组应有层不投影无效行")
        norms = [snapshot.get(f"dec{level}_invalid_res_norm", 0.0) for level in range(STAGES)]
        if expected["invalid_residual_positive"]:
            assert max(norms) > 0.0, (treatment, norms)
        else:
            assert max(norms) == 0.0, (treatment, norms)
        assert snapshot["dec3_proj_in_var"] >= 0.0
    ok("level-stats-per-treatment")

    # 7) 单行送 BatchNorm：训练态用 running stats 且不更新；全行组仍会被污染
    one_valid = make_data(points=32, valid_ratio=0.0, seed=5)
    one_valid["image_mask"][:1, :] = True
    one_valid["valid"] = one_valid["image_mask"].any(-1)
    assert int(one_valid["valid"].sum()) == 1

    def batch_norms(module):
        return [layer for layer in module.modules()
                if isinstance(layer, (nn.BatchNorm1d, nn.SyncBatchNorm))]

    isolated = installed(build_model(seed=7), "valid_rows")
    isolated.train()
    before = [{key: value.detach().clone() for key, value in layer.state_dict().items()
               if key.startswith("running_") or key == "num_batches_tracked"}
              for layer in batch_norms(isolated)]
    run_model(isolated, one_valid)
    after = [{key: value.detach().clone() for key, value in layer.state_dict().items()
              if key.startswith("running_") or key == "num_batches_tracked"}
             for layer in batch_norms(isolated)]
    assert all(torch.equal(one[key], two[key]) for one, two in zip(before, after)
               for key in one), "单行投影应使用 running stats 且不更新统计量"

    contaminated = installed(build_model(seed=7), "masked_max")
    contaminated.train()
    layer = contaminated.backbone.dec[-1].proj_image_feat[1]
    tracked_before = int(layer.num_batches_tracked.item())
    run_model(contaminated, one_valid)
    assert int(layer.num_batches_tracked.item()) == tracked_before + 1, \
        "全行组即使只有 1 个有效点也应把全部行送进 BN"
    ok("single-row-batch-norm")

    # 8) 只有有效行进入 BN（running stats 只反映有效行）；全行组被无效行污染
    zeros_valid = make_data(points=48, valid_ratio=0.5, seed=11, invalid_value=1000.0)
    zeros_valid["image_feat"][zeros_valid["valid"]] = 0.0
    stats = experiment_model.LevelStats(enabled=True)
    only_valid = installed(build_model(seed=13), "valid_rows", stats=stats)
    only_valid.train()
    run_model(only_valid, zeros_valid)
    target = only_valid.backbone.dec[-1].proj_image_feat
    bias = target[0].bias.detach()
    expected_mean = 0.1 * bias  # momentum 0.1、running_mean 初值 0、输入恒为 0 → 批均值=偏置
    assert torch.allclose(target[1].running_mean, expected_mean, atol=1e-5), \
        (target[1].running_mean, expected_mean)

    poisoned = installed(build_model(seed=13), "masked_max")
    poisoned.train()
    run_model(poisoned, zeros_valid)
    poisoned_bn = poisoned.backbone.dec[-1].proj_image_feat[1]
    assert not torch.allclose(poisoned_bn.running_mean, expected_mean, atol=1e-5), \
        "全行组应把无效行也算进 BN 统计"
    ok("only-valid-rows-enter-bn")

    # 9) install_forward：从 image_mask/image_coord 写有效性；缺字段/形状不符直接报错
    plain = MockDITR()
    experiment_model.install_forward(plain)
    assert plain.lab_validity_installed is True
    for broken_data in ({"image_coord": torch.zeros(1, 6, 2)},
                        {"image_mask": torch.zeros(1, 6)},
                        {"image_mask": torch.zeros(2, 6), "image_coord": torch.zeros(3, 6, 2)}):
        try:
            plain(dict(broken_data))
        except ValueError:
            pass
        else:
            raise AssertionError(f"缺字段/形状不符未报错：{list(broken_data)}")
    validity = experiment_model.point_validity(
        {"image_mask": torch.tensor([[True, False], [False, False]]),
         "image_coord": torch.tensor([[[0.0, 1.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]])})
    assert validity.tolist() == [True, False]
    infinite = experiment_model.point_validity(
        {"image_mask": torch.tensor([[True], [True]]),
         "image_coord": torch.tensor([[[0.0, 1.0]], [[float("inf"), 1.0]]])})
    assert infinite.tolist() == [True, False], "非有限投影坐标必须判为无效"
    ok("install-forward-validity")

    # 10) 逐层统计列名与 epochs.csv 表头
    columns = record.epoch_columns(groups=2, peak_ranks=2) \
        + experiment_model.level_stat_columns()
    assert len(columns) == len(set(columns)), "epochs.csv 列名重复"
    produced = set(experiment_model.level_stat_columns())
    expected = {"vis_valid_ratio"}
    for level in range(STAGES):
        expected |= {f"enc{level}_{field}" for field in experiment_model.ENCODER_FIELDS}
        expected |= {f"dec{level}_{field}" for field in experiment_model.DECODER_FIELDS}
    assert produced == expected
    assert set(produced) <= set(columns)
    accumulator = {}
    experiment_model.merge_snapshot(accumulator, {"vis_valid_ratio": 0.5, "dec0_rows": 10.0})
    experiment_model.merge_snapshot(accumulator, {"vis_valid_ratio": 0.7, "dec0_rows": 20.0})
    averaged = experiment_model.merged_mean(accumulator)
    assert abs(averaged["vis_valid_ratio"] - 0.6) < 1e-9 and averaged["dec0_rows"] == 15.0
    ok("level-stat-columns-and-merge")

    # 11) 赋值诊断：两次前向、层级对应（按张量对象匹配，不猜）、分段差异计数
    probe_model = build_model(seed=17)
    probe_model.eval()
    experiment_model.install_forward(probe_model)
    probe = audit.AssignmentProbe(probe_model, MOCK_API)

    def two_passes(batch):
        probe.reset()
        probe.set_assignment("original")
        with torch.inference_mode():
            probe_model(dict(batch))
        original = SimpleNamespace(pooling=list(probe.pooling),
                                   injection=list(probe.injection))
        probe.reset()
        probe.set_assignment("masked")
        with torch.inference_mode():
            probe_model(dict(batch))
        masked = SimpleNamespace(pooling=list(probe.pooling), injection=list(probe.injection))
        rows = audit.compare_fragment(original.pooling, masked.pooling,
                                      original.injection, masked.injection, probe.unpools)
        return rows

    clean = make_data(seed=19, valid_ratio=1.0)
    clean.pop("valid")
    pooling_rows, injection_rows = two_passes(clean)
    assert len(pooling_rows) == STAGES and len(injection_rows) == STAGES
    sources = {row["level"]: row["source"] for row in injection_rows}
    # 4 级池化/反池化下：第一次反池化用 pool2 的输出、最后一级用最细层原赋值
    assert sources == {0: 2, 1: 1, 2: 0, 3: "raw"}, sources
    assert all(row["pooled_diff_rows"] == 0 for row in pooling_rows)
    assert all(row["valid_feature_diff"] == 0 for row in injection_rows)
    assert all(row["injection_inconsistent"] == 0 for row in injection_rows)
    assert all(row["empty"] == 0 for row in pooling_rows)
    verdict = audit.assignment_verdict(total_valid=1000, total_valid_diff=0)
    assert verdict["assignment_changes_valid_features"] is False
    assert "缺少依据" in verdict["statement"]

    dirty = make_data(seed=23, valid_ratio=0.6, invalid_value=50.0)
    dirty.pop("valid")
    pooling_rows, injection_rows = two_passes(dirty)
    assert sum(row["contaminated"] for row in pooling_rows) > 0, "应有部分子点无效的污染簇"
    assert sum(row["pooled_diff_rows"] for row in pooling_rows) > 0, "池化后应有差异"
    assert sum(row["valid_feature_diff"] for row in injection_rows) > 0, \
        "含无效点时修正赋值应改变部分有效点的有效特征"
    assert sum(row["injection_inconsistent"] for row in injection_rows) == 0
    assert injection_rows[-1]["valid_feature_diff"] == 0, "最细层用原赋值，不应有赋值差异"
    verdict = audit.assignment_verdict(total_valid=100, total_valid_diff=7)
    assert verdict["assignment_changes_valid_features"] is True
    assert "7 / 100" in verdict["statement"]
    assert audit.assignment_verdict(100, 3, total_inconsistent=2).get("warning")

    # 图像编码器缓存：同一片段两次前向只算一次特征（"只比赋值可共用已算图像特征"）
    class CountingEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0
            self.answer = [torch.zeros(1, 2)]

        def forward(self, data):
            self.calls += 1
            return self.answer

    counting = CountingEncoder()
    cache = audit.EncoderCache(counting)
    first = counting({"fake": 1})
    second = counting({"fake": 1})
    assert first is second and counting.calls == 1
    assert cache.computed == 1 and cache.reused == 1
    cache.reset()
    counting({"fake": 1})
    assert counting.calls == 2
    cache.close()
    assert counting({"fake": 1}) is not None and counting.calls == 3
    assert not audit._rows_differ(torch.zeros(4, 3), torch.zeros(4, 3)).any()
    assert audit._rows_differ(torch.zeros(4, 3), torch.ones(4, 3)).all()
    accumulator = {}
    audit.aggregate(accumulator, [{"level": 0, "rows": 10, "pooled_mean_abs": 0.5,
                                   "source": "raw"},
                                  {"level": 0, "rows": 30, "pooled_mean_abs": 1.5,
                                   "source": "raw"}])
    table = audit.summarize(accumulator)
    assert table["0"]["rows"] == 20 and abs(table["0"]["pooled_mean_abs"] - 1.0) < 1e-9
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "levels.csv"
        audit._write_table(target, {"0": {"fine_rows": 8, "contaminated": 2},
                                    "1": {"fine_rows": 16, "contaminated": 3}},
                           {"0": {"rows": 8, "valid_feature_diff": 1, "source": "raw"},
                            "1": {"rows": 16, "valid_feature_diff": 2, "source": 0}})
        lines = target.read_text(encoding="utf-8").strip().splitlines()
        assert lines[0].startswith("level,source,pooling_fine_rows")
        first, second = lines[1].split(","), lines[2].split(",")
        assert first[:3] == ["0", "raw", "8"] and first[7] == "2", first
        assert second[:2] == ["1", "0"], second
        offset = 2 + 10  # level + source + 10 个池化字段
        assert first[offset] == "8" and first[offset + 3] == "1", first   # injection_rows /
        assert second[offset] == "16" and second[offset + 3] == "2", second
    probe.close()
    ok("audit-assignment-replay")

    # 12) 评测：TTA 管道、分层掩码、净改对计数、同协议对比表
    assert evaluate.tta_pipelines(protocol, 1) == [[]]
    pipelines = evaluate.tta_pipelines(protocol, 10)
    assert len(pipelines) == 10
    assert pipelines[0] == [{"type": "RandomScale", "scale": [0.9, 0.9]}]
    assert pipelines[2] == [{"type": "RandomScale", "scale": [1., 1.]}]
    assert all(spec[-1]["type"] == "RandomFlip" for spec in pipelines[5:])
    assert evaluate.parse_pairs("clean:none,only_front:none") == [("clean", "none"),
                                                                 ("only_front", "none")]
    for bad in ("clean", "clean:", "clean:clean", "clean:none,bogus:none"):
        try:
            evaluate.parse_pairs(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"非法 pair 未报错：{bad!r}")

    coords = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [30.0, 0.0, 0.0],
                       [50.0, 0.0, 0.0]], dtype=np.float64)
    labels = np.array([0, 1, 2, 3], dtype=np.int64)
    frustum = np.array([True, True, False, False])
    masks = evaluate.strata_masks(coords, frustum, labels)
    assert set(masks) == {"all", "dist_0_20", "dist_20_40", "dist_40_plus", "boundary",
                          "interior", "frustum_in", "frustum_out"}
    assert np.array_equal(masks["frustum_in"] | masks["frustum_out"], masks["all"])
    assert np.array_equal(masks["dist_0_20"] | masks["dist_20_40"] | masks["dist_40_plus"],
                          masks["all"])
    assert np.array_equal(masks["boundary"] | masks["interior"], masks["all"])
    assert masks["dist_20_40"].tolist() == [False, False, True, False]

    fused = np.array([3, 3, 1, 0], dtype=np.int64)
    reference = np.array([2, 3, 1, 0], dtype=np.int64)
    labels = np.array([3, 3, 1, 1], dtype=np.int64)   # 3=car，1=bicycle
    counts = evaluate.correction_counts(fused, reference, labels, np.array([True]*4))
    assert counts["wrong_to_right"] == 1 and counts["right_to_wrong"] == 0
    assert counts["net"] == 1 and counts["frustum_in"]["wrong_to_right"] == 1
    assert counts["per_class"]["car"]["net"] == 1
    assert counts["per_class"]["barrier"]["net"] == 0
    worse = evaluate.correction_counts(np.array([0, 1]), np.array([1, 1]), np.array([1, 1]),
                                       np.array([False, False]))
    assert worse["right_to_wrong"] == 1 and worse["net"] == -1
    assert worse["frustum_out"]["right_to_wrong"] == 1
    total = evaluate.empty_counts()
    evaluate.merge_counts(total, counts)
    evaluate.merge_counts(total, counts)
    assert total["wrong_to_right"] == 2 and total["net"] == 2
    assert total["per_class"]["car"]["net"] == 2

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for treatment in experiment_model.TREATMENTS:
            for condition in protocol["eval"]["conditions"]:
                summary = {"overall": {"miou_pct": 70.0, "macc_pct": 80.0, "oa_pct": 90.0},
                           "strata": {"frustum_in": {"miou_pct": 60.0},
                                      "frustum_out": {"miou_pct": 65.0}},
                           "test_aug_count": 1, "best_epoch": 40,
                           "level_stats": {"vis_valid_ratio": 0.6}}
                target = root / treatment / condition
                target.mkdir(parents=True, exist_ok=True)
                (target / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        pairs_dir = root / experiment_model.TREATMENTS[0] / "pairs"
        pairs_dir.mkdir(parents=True, exist_ok=True)
        (pairs_dir / "summary.json").write_text(json.dumps(
            {"pairs": {"clean:none": {"wrong_to_right": 10, "right_to_wrong": 3, "net": 7}}}),
            encoding="utf-8")
        table = evaluate.build_comparison(root, experiment_model.TREATMENTS,
                                          protocol["eval"]["conditions"], protocol)
        table["conditions"] = protocol["eval"]["conditions"]
        text = evaluate.write_comparison(table, root / "comparison.json")
        assert "masked_max_valid_rows" in text and "净 7" in text
        assert (root / "comparison.md").is_file()
        assert not table["missing"]
    ok("evaluate-pipelines-strata-net-correction-compare")

    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    passed = run_checks(Path(args.config).resolve())
    print("smoke 通过：")
    for name in passed:
        print(f"  - {name}")
    print(f"共 {len(passed)} 项（纯 CPU，无 GPU / 数据 / 上游源码）")


if __name__ == "__main__":
    main()
