"""逐尺度分工（scale_division）—— 纯 CPU 自检：四组注入语义、父格分组、跨块条件、同容量对照。

本机没有 GPU / 上游 DITR / 数据，所以这里用**最小 DITR 替身**（4 级池化/反池化 +
``proj_image_feat`` 带 BatchNorm + 分割头）验证语义，不验证真实精度：

1. 协议常量与 base 一致（50 轮 / 每卡 12 / 单卡 / 全局 12 / seed 24549500 / 6019 帧 /
   0.002 与 0.0002 / OneCycle 0.04-10-100-cos / wd 0.005 / Mix3D 0.8 / 关闭同步 BN /
   空初始权重 + DINOv2-L 冻结 / 三条件 / 10 组 TTA / 四组 / 逐层统计列 / 图像块常量）。
2. 四组装配：计划与协议 JSON 一致、层级数不符/``reduce != max``/重复装配都报错。
3. 池化语义：掩码最大池化只在有效子点上取 max、空集合置零、污染簇/空洞簇统计自洽。
4. **四组注入语义**：用记录模块（替换 ``proj_image_feat``）逐层核对"哪些层真的投影了行"，
   并核对 ``coarsest_only`` 后三层、``detail``/``point`` 的 5 cm 层；
   单行送 BatchNorm 用 running stats 前向且不更新。
5. **父格按原帧 + 相机分组**：构造一个跨帧、跨相机的 40 cm 父格，核对注入行上的
   "本点向量 − 父格均值"确实是按 (父格, 原帧, 相机) 分组算出来的。
6. **跨块条件**：同一组内只有一个视觉块时不注入；跨 ≥2 块才注入。
7. **同容量对照只差差异项**：``same_capacity_point`` 与 ``coarse_semantic_fine_detail``
   注入同一批行，且两者输入之差恰好等于父格均值；参数量逐位相同。
8. **零初始化等价**：把四个 ``proj_image_feat`` 的线性层权重清零后，四组的解码输出与
   "纯点反池化"的上游前向逐位相同（未注入层不产生任何旁路）。
9. 逐层统计列名、字段自洽、``epochs.csv`` 表头唯一；``install`` 的参数/行数口径。
10. 评测：三条件 TTA 管道、分层掩码（含薄结构类）、同协议对比表读取。

运行（无需 GPU / 数据 / 上游源码）：

    python experiments/fusion/scale_division/smoke.py
    python experiments/fusion/scale_division/train.py --self-check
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

import evaluate
import model as experiment_model
import record

DEFAULT_CONFIG = HERE / "configs/scale_division_50ep.json"
CHANNELS = 8                       # 替身的点/图通道（真实骨干是点 64..256、图 1024）
STAGES = experiment_model.STAGES
VIEWS = experiment_model.VIEWS
PATCH = 14                         # 视觉块 = 14 像素（§2.2）
IMAGE_HW = (28, 56)               # 2×4 个视觉块
GRID = (IMAGE_HW[0] // PATCH, IMAGE_HW[1] // PATCH)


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
    """4 级编码/解码 + 逐点图像注入的最小 DITR 替身（不是真实精度）。

    ``enc`` 四次池化（5→10→20→40→80 cm 的等距替身）、``dec`` 四次反池化（40/20/10/5 cm），
    与真实骨干的层级顺序一致：``dec[0]`` 的父级是 40 cm 层，``dec[3]`` 的父级是最细层。
    """

    def __init__(self, channels=CHANNELS, stages=STAGES, patch_size=PATCH):
        super().__init__()
        self.backbone = nn.Module()
        encoder = SimpleNamespace() if patch_size is None else SimpleNamespace(patch_size=patch_size)
        self.backbone.img_enc = encoder
        self.backbone.enc = nn.ModuleList([SerializedPooling(channels) for _ in range(stages)])
        self.backbone.dec = nn.ModuleList([SerializedUnpooling(channels) for _ in range(stages)])
        self.seg_head = nn.Linear(channels, record.CLASSES)

    def forward(self, data):
        point = Point(coord=data["coord"], feat=data["feat"])
        point["image_feat"] = data["image_feat"]
        for key in ("lab_image_valid", "lab_own_camera", "lab_frame_group", "lab_block"):
            if key in data:
                point[key] = data[key]
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        return {"seg_logits": self.seg_head(point["feat"])}


MOCK_API = SimpleNamespace(SerializedPooling=SerializedPooling,
                           SerializedUnpooling=SerializedUnpooling)


class Recorder(nn.Module):
    """记录送进投影的行，返回全零（替代 ``proj_image_feat`` 的探针，不参与参数统计）。"""

    def __init__(self, channels):
        super().__init__()
        self.channels = int(channels)
        self.inputs = []

    def forward(self, rows):
        self.inputs.append(rows.detach().clone())
        return rows.new_zeros((rows.shape[0], self.channels))


# ---------------------------------------------------------------- 合成数据
def base_data(points=32, channels=CHANNELS, *, seed=0, valid_ratio=1.0):
    """通用合成批次：随机投影坐标/掩码，单帧（``offset = [N]``）。"""
    generator = torch.Generator().manual_seed(seed)
    image_mask = torch.rand(points, VIEWS, generator=generator) < valid_ratio
    image_coord = torch.stack((torch.rand(points, VIEWS, generator=generator) * (IMAGE_HW[1] - 1),
                               torch.rand(points, VIEWS, generator=generator) * (IMAGE_HW[0] - 1)),
                              dim=-1)
    return {
        "coord": torch.randn(points, 3, generator=generator),
        "feat": torch.randn(points, channels, generator=generator),
        "image_feat": torch.randn(points, channels, generator=generator),
        "image": torch.zeros(1, VIEWS, 3, *IMAGE_HW),
        "image_coord": image_coord,
        "image_mask": image_mask,
        "offset": torch.tensor([points]),
        "segment": torch.randint(0, record.CLASSES, (points,), generator=generator),
    }


def cross_block_data(points=32, channels=CHANNELS, seed=3):
    """专门构造：40 cm 父格 = 每组 8 个连续点（4 次两两合并），跨帧、跨相机、跨块。

    点号 → (原帧, 相机, 视觉块)，``offset = [4, 16, 32]`` → 帧 0 = 0–3、帧 1 = 4–15、帧 2 = 16–31::

        cell0(0–7):   0–3 帧0 相机0 块{(0,0),(0,0),(0,1),(0,1)} → 跨块，注入
                      4–7 帧1 相机0 块{(1,0)}                    → 同块，不注入
        cell1(8–15):  8–11 帧1 相机4 块{(0,0),(0,0),(0,1),(0,1)} → 跨块，注入
                      12–15 帧1 相机2 块{(0,0)}                  → 同块，不注入
        cell2(16–23): 帧2 相机0 块{(0,0)}                        → 同块，不注入
        cell3(24–31): 帧2 相机0 块{(0,0)}                        → 同块，不注入

    因此注入行 = {0,1,2,3}（组 A）∪ {8,9,10,11}（组 B），组均值分别只取组内 4 点。
    """
    generator = torch.Generator().manual_seed(seed)
    camera = [0] * 8 + [4] * 4 + [2] * 4 + [0] * 16
    blocks = [(0, 0), (0, 0), (0, 1), (0, 1),
              (1, 0), (1, 0), (1, 0), (1, 0),
              (0, 0), (0, 0), (0, 1), (0, 1),
              (0, 0), (0, 0), (0, 0), (0, 0)] + [(0, 0)] * 16
    if len(camera) != points or len(blocks) != points:
        raise ValueError("cross_block_data 只支持 points=32")
    image_coord = torch.zeros(points, VIEWS, 2)
    image_mask = torch.zeros(points, VIEWS, dtype=torch.bool)
    for index in range(points):
        row, col = blocks[index]
        image_mask[index, camera[index]] = True
        image_coord[index, camera[index]] = torch.tensor([col * PATCH + PATCH / 2,
                                                          row * PATCH + PATCH / 2])
    return {
        "coord": torch.randn(points, 3, generator=generator),
        "feat": torch.randn(points, channels, generator=generator),
        "image_feat": torch.randn(points, channels, generator=generator),
        "image": torch.zeros(1, VIEWS, 3, *IMAGE_HW),
        "image_coord": image_coord,
        "image_mask": image_mask,
        "offset": torch.tensor([4, 16, 32]),
        "segment": torch.randint(0, record.CLASSES, (points,), generator=generator),
    }


def single_valid_data(points=32, channels=CHANNELS, seed=5):
    """只有一个点自身有效（其余全无效）：用于单行投影 + BN running stats 检查。"""
    data = base_data(points, channels, seed=seed, valid_ratio=0.0)
    data["image_mask"][0, 0] = True
    data["image_coord"][0, 0] = torch.tensor([PATCH / 2, PATCH / 2])
    return data


def build_model(*, stages=STAGES, channels=CHANNELS, seed=0, patch_size=PATCH):
    torch.manual_seed(seed)
    return MockDITR(channels=channels, stages=stages, patch_size=patch_size)


def installed(model, treatment, *, stats=None, patch_size=PATCH):
    experiment_model.install(model, MOCK_API, treatment, stats, patch_size=patch_size)
    return model


def run_model(model, data):
    return model(dict(data))["seg_logits"]


def recorders(model, channels=CHANNELS):
    """把四个反池化的 ``proj_image_feat`` 换成记录模块（必须在 install 之后）。"""
    probes = []
    for layer in model.backbone.dec:
        probe = Recorder(channels)
        layer.proj_image_feat = probe
        probes.append(probe)
    return probes


def batch_norms(module):
    return [layer for layer in module.modules()
            if isinstance(layer, (nn.BatchNorm1d, nn.SyncBatchNorm))]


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
        assert v3["family"] == "scale_division"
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
    assert protocol["image"]["patch_size"] == PATCH and protocol["image"]["views"] == VIEWS
    assert protocol["image"]["resolution"] == [378, 672]
    assert protocol["image"]["feature_grid"] == [protocol["image"]["resolution"][0] // PATCH,
                                                 protocol["image"]["resolution"][1] // PATCH]
    assert (GRID[0] * PATCH, GRID[1] * PATCH) == IMAGE_HW       # 替身用同一种 patch 规则
    assert tuple(protocol["treatments"]) == tuple(experiment_model.TREATMENTS)
    if not v3.get("enabled"):
        assert protocol["base_protocol"]["id"] == "ditr_d0_nuscenes_50ep"
    assert len(record.CLASS_NAMES) == 16 and record.CLASSES == 16
    ok("protocol-constants-and-four-treatments")

    # 2) 组别计划：config 的注入层/最细层信号与 model.TREATMENT_PLANS 一致
    for treatment, plan in experiment_model.TREATMENT_PLANS.items():
        definition = protocol["treatments"][treatment]
        levels = [experiment_model.LEVELS_CM[index] for index, mode in enumerate(plan)
                  if mode != experiment_model.MODE_NONE]
        assert definition["injected_levels_cm"] == levels, (treatment, levels)
        assert protocol["treatment_axes"]["injected_levels_cm"][treatment] == levels
    assert experiment_model.TREATMENT_PLANS["four_layer"] == (
        experiment_model.MODE_UPSTREAM,) * 4
    assert experiment_model.TREATMENT_PLANS["coarsest_only"][1:] == (
        experiment_model.MODE_NONE,) * 3
    assert experiment_model.TREATMENT_PLANS["coarse_semantic_fine_detail"][3] == \
        experiment_model.MODE_DETAIL
    assert experiment_model.TREATMENT_PLANS["same_capacity_point"][3] == \
        experiment_model.MODE_POINT
    ok("treatment-plans-match-config")

    # 3) 装配校验：未知组别 / 层级数不符 / reduce 非 max / 重复装配都要报错
    for bad in ("bogus", "", "valid_rows"):
        try:
            experiment_model.install(build_model(), MOCK_API, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"未知组别未报错：{bad!r}")
    try:
        experiment_model.install(build_model(stages=3), MOCK_API, "four_layer")
    except ValueError as error:
        assert "4" in str(error)
    else:
        raise AssertionError("层级数不足未报错")
    broken = build_model()
    broken.backbone.enc[0].reduce = "mean"
    try:
        experiment_model.install(broken, MOCK_API, "four_layer")
    except ValueError as error:
        assert "max" in str(error)
    else:
        raise AssertionError("掩码最大池化遇到非 max 归约未报错")
    single = installed(build_model(), "four_layer")
    try:
        experiment_model.install(single, MOCK_API, "four_layer")
    except RuntimeError:
        pass
    else:
        raise AssertionError("重复装配未报错")
    ok("install-validation")

    # 4) 池化语义：只在有效子点上取 max、空集合置零
    points = 8
    inverse = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    valid = torch.tensor([True, False, True, True, False, False, True, False])
    features = torch.arange(points, dtype=torch.float32)[:, None].expand(points, 3).clone()
    observed = experiment_model.cluster_observed(inverse, valid, 4)
    assert observed.tolist() == [True, True, False, True]
    pooled = experiment_model.masked_visual_max(features, inverse, valid, observed)
    assert torch.equal(pooled[0], torch.zeros(3)), "无效子点不得进入父格图像特征"
    assert torch.equal(pooled[1], torch.full((3,), 3.0)), pooled[1]
    assert torch.equal(pooled[2], torch.zeros(3)), "空集合必须置零"
    assert torch.equal(pooled[3], torch.full((3,), 6.0)), pooled[3]
    naive = _pool_max(features, inverse, 4)
    assert not torch.equal(naive[0], pooled[0]), "原归约会把无效子点的占位值带上来"
    ok("masked-max-and-empty-zero")

    # 5) 单行投影 + BN running stats：训练态用 running stats 前向且不更新
    one_valid = single_valid_data()
    single = installed(build_model(seed=7), "four_layer")
    single.train()
    before = [{key: value.detach().clone() for key, value in layer.state_dict().items()
               if key.startswith("running_") or key == "num_batches_tracked"}
              for layer in batch_norms(single)]
    assert torch.isfinite(run_model(single, one_valid)).all()
    after = [{key: value.detach().clone() for key, value in layer.state_dict().items()
              if key.startswith("running_") or key == "num_batches_tracked"}
             for layer in batch_norms(single)]
    assert all(torch.equal(one[key], two[key]) for one, two in zip(before, after)
               for key in one), "单行投影应使用 running stats 且不更新统计量"
    ok("single-row-batch-norm")

    # 6) 四组注入语义：逐层核对"哪些层真的投影了行"
    generic = base_data(points=32, seed=11)
    expected_levels = {
        "four_layer": (True, True, True, True),
        "coarsest_only": (True, False, False, False),
        "coarse_semantic_fine_detail": (True, False, False, True),
        "same_capacity_point": (True, False, False, True),
    }
    for treatment, expected in expected_levels.items():
        batch = cross_block_data() if expected[3] else generic
        model = installed(build_model(seed=13), treatment)
        probes = recorders(model)
        model.eval()
        with torch.no_grad():
            run_model(model, batch)
        called = tuple(bool(probe.inputs) for probe in probes)
        assert called == expected, (treatment, called, expected)
        for level, probe in enumerate(probes):
            rows = sum(len(item) for item in probe.inputs)
            if expected[level]:
                assert rows > 0, (treatment, level, "该层应有投影行")
            else:
                assert rows == 0, (treatment, level, "该层不应投影任何行")
    ok("injection-semantics-per-treatment")

    # 7) 父格按原帧 + 相机分组 & 跨块条件 & 同容量对照只差差异项
    data = cross_block_data()
    values = data["image_feat"]
    expected_rows = torch.tensor([0, 1, 2, 3, 8, 9, 10, 11])
    mean_a = values[0:4].mean(0)
    mean_b = values[8:12].mean(0)
    detail_inputs, point_inputs = {}, {}
    for treatment in ("coarse_semantic_fine_detail", "same_capacity_point"):
        model = installed(build_model(seed=17), treatment)
        probes = recorders(model)
        model.eval()
        with torch.no_grad():
            run_model(model, data)
        assert len(probes[3].inputs) == 1, (treatment, len(probes[3].inputs))
        got = probes[3].inputs[0]
        (detail_inputs if treatment == "coarse_semantic_fine_detail"
         else point_inputs)[treatment] = got
    detail = detail_inputs["coarse_semantic_fine_detail"]
    point = point_inputs["same_capacity_point"]
    assert detail.shape == point.shape == (len(expected_rows), CHANNELS), (detail.shape, point.shape)
    assert torch.allclose(point, values[expected_rows], atol=1e-6), "同容量组应注入本点向量"
    expected_detail = torch.cat((values[0:4] - mean_a, values[8:12] - mean_b), dim=0)
    assert torch.allclose(detail, expected_detail, atol=1e-6), (
        "差异项必须是『本点向量 − 同 (父格, 原帧, 相机) 组的均值』", (detail - expected_detail).abs().max())
    assert not torch.allclose(detail, point, atol=1e-6), "两组信号不应相同"
    # 差异项与同容量输入的差恰好是父格均值；且跨帧/跨相机不会被并进同一个均值
    assert torch.allclose(point - detail, torch.cat((mean_a.expand(4, CHANNELS),
                                                     mean_b.expand(4, CHANNELS)), dim=0),
                          atol=1e-6)
    assert not torch.allclose(mean_a, mean_b, atol=1e-6), "跨帧组不能被并进同一个均值"
    ok("parent-cell-frame-camera-cross-block")

    # 8) 同一视觉块内（不跨块）时不注入：把跨块的两个组改成单块
    same_block = cross_block_data()
    for index in (2, 3, 10, 11):
        same_block["image_coord"][index, 0] = torch.tensor([PATCH / 2, PATCH / 2])
        same_block["image_coord"][index, 4] = torch.tensor([PATCH / 2, PATCH / 2])
    for treatment in ("coarse_semantic_fine_detail", "same_capacity_point"):
        model = installed(build_model(seed=19), treatment)
        probes = recorders(model)
        model.eval()
        with torch.no_grad():
            run_model(model, same_block)
        assert sum(len(item) for item in probes[3].inputs) == 0, \
            f"{treatment}：同块子点时差异项应为零、不投影"
    ok("cross-block-gate-off-when-single-block")

    # 9) 零初始化等价：投影权重清零后四组输出与纯点反池化逐位相同
    base = build_model(seed=23)
    pristine = copy.deepcopy(base)
    variants = [installed(copy.deepcopy(base), treatment)
                for treatment in experiment_model.TREATMENTS]

    def zero_projection(model):
        for layer in model.backbone.dec:
            for item in layer.proj_image_feat.modules():
                if isinstance(item, nn.Linear):
                    nn.init.zeros_(item.weight)
                    nn.init.zeros_(item.bias)

    zero_projection(pristine)
    for variant in variants:
        zero_projection(variant)
    reference = None
    for name, model in [("pristine", pristine)] + list(zip(experiment_model.TREATMENTS, variants)):
        model.eval()
        with torch.no_grad():
            logits = run_model(model, generic)
        if reference is None:
            reference = logits
        else:
            assert torch.allclose(logits, reference, atol=1e-7), f"零初始化后 {name} 与纯点路径不一致"
    ok("zero-projection-equals-point-path")

    # 10) 参数与行数口径：总参数量逐位相同、active 按层数、投影行数符合设计
    totals, actives = {}, {}
    for treatment in experiment_model.TREATMENTS:
        model = installed(build_model(seed=29), treatment)
        info = model.lab_scale_division
        assert info["treatment"] == treatment
        assert info["levels_cm"] == list(experiment_model.LEVELS_CM)
        assert info["finest_mode"] == experiment_model.TREATMENT_PLANS[treatment][-1]
        assert len(info["projection_rows_by_level"]) == STAGES
        totals[treatment] = info["projection_parameters_total"]
        actives[treatment] = info["projection_parameters_active"]
    assert len(set(totals.values())) == 1, f"四组总参数量必须相同：{totals}"
    per_level = totals["four_layer"] // STAGES
    assert totals["four_layer"] == per_level * STAGES
    assert actives["four_layer"] == per_level * STAGES
    assert actives["coarsest_only"] == per_level
    assert actives["coarse_semantic_fine_detail"] == per_level * 2
    assert actives["same_capacity_point"] == per_level * 2
    ok("parameter-accounting")

    # 11) 逐层统计：字段齐全、行数/有效占比自洽、投影行数按组不同
    expectations = {
        "four_layer": (True, True, False),
        "coarsest_only": (False, False, False),
        "coarse_semantic_fine_detail": (False, True, True),
        "same_capacity_point": (False, True, False),
    }
    for treatment, (detail_norm, gate_ratio, difference) in expectations.items():
        stats = experiment_model.LevelStats(enabled=True)
        model = installed(build_model(seed=31), treatment, stats=stats)
        model.eval()
        with torch.no_grad():
            run_model(model, data)
        snapshot = stats.snapshot()
        assert abs(snapshot["vis_valid_ratio"] - 1.0) < 1e-6
        for level in range(STAGES):
            assert f"enc{level}_contaminated_ratio" in snapshot
            assert 0.0 <= snapshot[f"enc{level}_empty_ratio"] <= 1.0
            assert snapshot[f"dec{level}_proj_rows"] <= snapshot[f"dec{level}_rows"]
        if treatment in ("coarse_semantic_fine_detail", "same_capacity_point"):
            assert snapshot["dec0_proj_rows"] == 4, snapshot["dec0_proj_rows"]
            assert snapshot["dec3_proj_rows"] == 8, snapshot["dec3_proj_rows"]
            assert abs(snapshot["dec3_gate_ratio"] - 8 / 32) < 1e-6
        elif treatment == "coarsest_only":
            assert snapshot["dec0_proj_rows"] == 4
            assert all(snapshot[f"dec{level}_proj_rows"] == 0 for level in (1, 2, 3))
        else:
            assert [snapshot[f"dec{level}_proj_rows"] for level in range(STAGES)] == [4, 8, 16, 32]
            assert snapshot["dec0_res_norm"] > 0
        present = [f"dec{level}_diff_norm" in snapshot for level in range(STAGES)]
        assert any(present) is difference, (treatment, present)
        if treatment in ("coarse_semantic_fine_detail", "same_capacity_point"):
            assert "dec3_gate_ratio" in snapshot
    ok("level-stats-per-treatment")

    # 12) 逐层统计列名 / 合并工具
    columns = record.epoch_columns(groups=2, peak_ranks=2) + experiment_model.level_stat_columns()
    assert len(columns) == len(set(columns)), "epochs.csv 列名重复"
    produced = set(experiment_model.level_stat_columns())
    expected = {"vis_valid_ratio"}
    for level in range(STAGES):
        expected |= {f"enc{level}_{field}" for field in experiment_model.POOL_FIELDS}
        expected |= {f"dec{level}_{field}" for field in experiment_model.DECODER_FIELDS}
    assert produced == expected
    assert set(protocol["level_stats"]["encoder"]) == set(experiment_model.POOL_FIELDS)
    assert set(protocol["level_stats"]["decoder"]) == set(experiment_model.DECODER_FIELDS)
    assert protocol["level_stats"]["batch"] == list(experiment_model.BATCH_FIELDS)
    accumulator = {}
    experiment_model.merge_snapshot(accumulator, {"vis_valid_ratio": 0.5, "dec0_rows": 10.0})
    experiment_model.merge_snapshot(accumulator, {"vis_valid_ratio": 0.7, "dec0_rows": 20.0})
    averaged = experiment_model.merged_mean(accumulator)
    assert abs(averaged["vis_valid_ratio"] - 0.6) < 1e-9 and averaged["dec0_rows"] == 15.0
    ok("level-stat-columns-and-merge")

    # 13) install_forward：有效性（有限/图内/相机）、自身相机、视觉块、原帧分组
    valid = experiment_model.view_validity(
        torch.tensor([[True, False], [True, False], [True, False], [True, False]]),
        torch.tensor([[[0.0, 0.0], [0.0, 0.0]],
                      [[float("inf"), 0.0], [0.0, 0.0]],
                      [[100.0, 0.0], [0.0, 0.0]],
                      [[-1.0, 0.0], [0.0, 0.0]]]), PATCH, GRID[0], GRID[1])
    assert valid.tolist() == [[True, False], [False, False], [False, False], [False, False]]
    views = torch.zeros(3, VIEWS, dtype=torch.bool)
    views[0, [1, 4]] = True
    views[1, 0] = True
    assert experiment_model.own_validity(views).tolist() == [True, True, False]
    assert experiment_model.own_camera(views).tolist() == [4, 0, -1], "应取最后有效相机"
    camera = experiment_model.own_camera(views)
    coord = torch.full((3, VIEWS, 2), -1.0)
    coord[0, 4] = torch.tensor([PATCH * 3 + 3, PATCH * 1 + 3])
    coord[1, 0] = torch.tensor([PATCH * 1 + 3, PATCH * 0 + 3])
    blocks = experiment_model.image_blocks(coord, camera, PATCH, GRID[1])
    assert blocks.tolist() == [1 * GRID[1] + 3, 0 * GRID[1] + 1, -1], blocks.tolist()
    assert experiment_model.frame_groups({"unmix3d_offset": [4, 8], "offset": [8]},
                                         8).tolist() == [0] * 4 + [1] * 4
    assert experiment_model.frame_groups({"offset": [4, 8]}, 8).tolist() == [0] * 4 + [1] * 4
    try:
        experiment_model.frame_groups({"offset": [4, 7]}, 8)
    except ValueError as error:
        assert "不一致" in str(error)
    else:
        raise AssertionError("offset 与点数不一致未报错")
    assert experiment_model.resolve_patch_size(SimpleNamespace(patch_size=14), 14) == 14
    assert experiment_model.resolve_patch_size(SimpleNamespace(patch_size=(14, 14))) == 14
    assert experiment_model.resolve_patch_size(SimpleNamespace(), 16) == 16
    for bad_encoder, bad_explicit in ((SimpleNamespace(patch_size=14), 16),
                                      (SimpleNamespace(patch_size=(14, 16)), None)):
        try:
            experiment_model.resolve_patch_size(bad_encoder, bad_explicit)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"视觉块大小冲突未报错：{bad_encoder}/{bad_explicit}")
    try:
        experiment_model.resolve_patch_size(SimpleNamespace(), None)
    except RuntimeError as error:
        assert "patch_size" in str(error)
    else:
        raise AssertionError("无法确定视觉块大小时未报错")
    blind = build_model(patch_size=None)
    experiment_model.install_forward(blind)
    try:
        blind(dict(generic))
    except RuntimeError as error:
        assert "patch_size" in str(error)
    else:
        raise AssertionError("编码器不自报且未传 patch_size 时未报错")
    ok("install-forward-validity-and-grouping")

    # 14) _coarsest_cells：真实父子链核对与越界报错
    fake = SimpleNamespace(lab_state={
        "inverses": {0: torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
                     1: torch.tensor([0, 0, 1, 1]),
                     2: torch.tensor([0, 1])},
        "sizes": {0: 4, 1: 2, 2: 2}})
    cells, size = experiment_model._coarsest_cells(fake, 8)
    assert size == 2 and cells.tolist() == [0, 0, 0, 0, 1, 1, 1, 1], cells.tolist()
    broken = SimpleNamespace(lab_state={
        "inverses": {0: torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
                     1: torch.tensor([0, 0, 1, 1]),
                     2: torch.tensor([0, 5])},
        "sizes": {0: 4, 1: 2, 2: 2}})
    try:
        experiment_model._coarsest_cells(broken, 8)
    except RuntimeError as error:
        assert "越界" in str(error)
    else:
        raise AssertionError("40 cm 父格越界未报错")
    try:
        experiment_model._coarsest_cells(SimpleNamespace(lab_state={"inverses": {}, "sizes": {}}), 8)
    except RuntimeError:
        pass
    else:
        raise AssertionError("缺少池化逆索引时未报错")
    ok("coarsest-cell-chain")

    # 15) 评测：三条件 TTA 管道、薄结构分层、对比表
    assert evaluate.tta_pipelines(protocol, 1) == [[]]
    pipelines = evaluate.tta_pipelines(protocol, 10)
    assert len(pipelines) == 10
    assert pipelines[0] == [{"type": "RandomScale", "scale": [0.9, 0.9]}]
    assert pipelines[2] == [{"type": "RandomScale", "scale": [1.0, 1.0]}]
    assert all(spec[-1]["type"] == "RandomFlip" for spec in pipelines[5:])
    thin = evaluate.thin_indices(protocol)
    assert thin == tuple(record.CLASS_NAMES.index(name)
                         for name in protocol["eval"]["thin_classes"]), thin
    assert len(thin) == 5 and 7 in thin and 0 in thin       # traffic_cone / barrier
    coords = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [30.0, 0.0, 0.0],
                       [50.0, 0.0, 0.0]], dtype=np.float64)
    labels = np.array([0, 1, 2, 7], dtype=np.int64)   # barrier / bicycle / bus / traffic_cone
    frustum = np.array([True, True, False, False])
    masks = evaluate.strata_masks(coords, frustum, labels, thin_indices=thin)
    assert set(masks) == {"all", "dist_0_20", "dist_20_40", "dist_40_plus", "boundary",
                          "interior", "thin_object", "non_thin", "frustum_in", "frustum_out"}
    assert masks["thin_object"].tolist() == [True, True, False, True], masks["thin_object"]
    assert np.array_equal(masks["thin_object"] | masks["non_thin"], masks["all"])
    assert np.array_equal(masks["frustum_in"] | masks["frustum_out"], masks["all"])
    assert np.array_equal(masks["dist_0_20"] | masks["dist_20_40"] | masks["dist_40_plus"],
                          masks["all"])
    assert masks["dist_20_40"].tolist() == [False, False, True, False]

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for treatment in experiment_model.TREATMENTS:
            for condition in protocol["eval"]["conditions"]:
                summary = {
                    "overall": {"miou_pct": 70.0, "macc_pct": 80.0, "oa_pct": 90.0},
                    "strata": {name: {"miou_pct": 60.0} for name in
                               ("thin_object", "dist_40_plus", "frustum_in", "frustum_out")},
                    "test_aug_count": 1, "best_epoch": 40,
                    "timing": {"median_ms": 100.0}, "peak_gpu_bytes": 1234,
                    "level_stats": {f"dec{index}_proj_rows": 1.0 * (index + 1)
                                    for index in range(STAGES)},
                }
                target = root / treatment / condition
                target.mkdir(parents=True, exist_ok=True)
                (target / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        table = evaluate.build_comparison(root, experiment_model.TREATMENTS,
                                          protocol["eval"]["conditions"], protocol)
        text = evaluate.write_comparison(table, root / "comparison.json")
        assert not table["missing"]
        assert "coarse_semantic_fine_detail" in text and "薄结构" in text
        assert (root / "comparison.md").is_file()
        assert table["treatments"]["four_layer"]["conditions"]["clean"]["miou_pct"] == 70.0
    ok("evaluate-strata-and-comparison")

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
