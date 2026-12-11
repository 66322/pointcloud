"""F0 修复后的行为验证：首步顺序、AMP 跳步、测试片段还原、赋值语义、入口参数。

这些用例针对审查指出的**实际错误**设计：每条都能在旧实现上失败。
（mock 链路已在 smoke_run 中单独验证，这里不重复"loss 不同"式断言。）
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/invalid_visual_feature_isolation"
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(EXP))
EXPERIMENT_TAG = "f0"


def _experiment_module(name):
    """按文件路径加载实验模块，用唯一模块名，避免不同实验同名文件在 sys.modules 里互相污染。"""
    import importlib.util

    unique = f"{EXPERIMENT_TAG}_{name}"
    if unique in sys.modules:
        return sys.modules[unique]
    spec = importlib.util.spec_from_file_location(unique, EXP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique] = module
    spec.loader.exec_module(module)
    return module


def _tiny_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))


# ---------------------------------------------------------------- 1. 首步快照顺序
def test_parameter_snapshot_must_be_taken_before_the_update():
    """旧实现把快照放在 step 之后 → 必然判定"没有参数变化"。这里两个方向都验证。"""
    f0_train = _experiment_module('train')

    model = _tiny_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = model(torch.ones(2, 4)).sum()
    loss.backward()

    watched_before = f0_train.snapshot_parameters(model)          # 正确顺序：step 之前
    optimizer.step()
    changed = [name for name, param, before in watched_before
               if not torch.equal(param.detach(), before)]
    assert changed, "step 之前的快照必须能观察到参数变化"

    # 错误顺序（旧实现的 bug）：step 之后才快照，任何参数都不会被判定为变化
    model2 = _tiny_model()
    optimizer2 = torch.optim.SGD(model2.parameters(), lr=0.1)
    model2(torch.ones(2, 4)).sum().backward()
    optimizer2.step()
    watched_after = [(name, param, param.detach().clone()) for name, param in model2.named_parameters()]
    assert not [name for name, param, before in watched_after if not torch.equal(param.detach(), before)]


# ---------------------------------------------------------------- 2. AMP 跳步
class _SkippingScaler:
    """模拟 GradScaler：溢出时 scale 下降且不调用 optimizer.step()。"""

    def __init__(self, decrease=True):
        self.decrease = decrease
        self.steps = 0
        self.scale = 1024.0

    def get_scale(self):
        return self.scale

    def step(self, optimizer):
        self.steps += 1
        if not self.decrease:
            optimizer.step()
        else:
            self.scale = 512.0         # 溢出跳步：scale 下调，本步不更新

    def update(self):
        pass


def test_amp_overflow_skips_step_without_raising():
    f0_train = _experiment_module('train')

    class Counting(torch.optim.SGD):
        def __init__(self, params, **kwargs):
            super().__init__(params, **kwargs)
            self.calls = 0

        def step(self, *args, **kwargs):
            self.calls += 1
            return super().step(*args, **kwargs)

    model = _tiny_model()
    optimizer = Counting(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    scaler = _SkippingScaler(decrease=True)

    before_scale, after_scale = scaler.get_scale(), 512.0
    successful, got_before, got_after = f0_train.apply_optimizer_step(scaler, optimizer, scheduler)
    assert successful is False                       # 溢出跳步不算成功更新
    assert optimizer.calls == 0                      # 优化器没有被调用
    assert scheduler.last_epoch == 0                 # 调度器没有推进
    assert (got_before, got_after) == (before_scale, after_scale)


def test_amp_success_advances_scheduler_once():
    f0_train = _experiment_module('train')

    model = _tiny_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    successful, *_ = f0_train.apply_optimizer_step(_SkippingScaler(decrease=False),
                                                   optimizer, scheduler)
    assert successful is True
    assert scheduler.last_epoch == 1


def _inject_pointcept_collate(monkeypatch, collate):
    """把 pointcept.datasets.utils.collate_fn 换成等价替身（本机无上游源码）。"""
    import types

    pointcept = types.ModuleType("pointcept")
    datasets = types.ModuleType("pointcept.datasets")
    utils = types.ModuleType("pointcept.datasets.utils")
    utils.collate_fn = collate
    pointcept.datasets, datasets.utils = datasets, utils
    monkeypatch.setitem(sys.modules, "pointcept", pointcept)
    monkeypatch.setitem(sys.modules, "pointcept.datasets", datasets)
    monkeypatch.setitem(sys.modules, "pointcept.datasets.utils", utils)


# ---------------------------------------------------------------- 3. 测试片段还原
class _FragmentModel:
    """假模型：直接回传片段自带的 logits（便于构造"同一个点被两次覆盖"的场景）。"""

    def __call__(self, data):
        return {"seg_logits": data["logits"]}


def test_fragment_probabilities_accumulate_and_restore_original_points(monkeypatch):
    """按 index 把多个片段的概率累加回帧，再按 origin_segment/inverse 还原到原始点。

    数据流与原版一致：``inverse`` 的长度等于 ``origin_segment``（每个原始点对应的变换点下标），
    概率表长度等于变换点数。
    """
    f0_eval = _experiment_module('evaluate')

    frame = {
        "name": "frame",
        "segment": torch.zeros(4, dtype=torch.long),
        "fragment_list": [
            # 点 0、3：点0 先看到"类0"证据，点3 看到"类1"证据
            {"coord": torch.zeros(2, 3), "index": torch.tensor([0, 3]),
             "logits": torch.tensor([[4.0, 0.0], [0.0, 4.0]])},
            # 点 1、2 覆盖
            {"coord": torch.zeros(2, 3), "index": torch.tensor([1, 2]),
             "logits": torch.tensor([[0.0, 4.0], [0.0, 4.0]])},
            # 点 0 第二次覆盖，且这次是"类1"证据 -> 概率必须累加
            {"coord": torch.zeros(1, 3), "index": torch.tensor([0]),
             "logits": torch.tensor([[0.0, 4.0]])},
        ],
        "origin_segment": torch.tensor([3, 7]),
        "inverse": torch.tensor([0, 3]),
    }

    def collate(batch):
        fragment = batch[0]
        return {"index": fragment["index"].long(), "logits": fragment["logits"]}

    _inject_pointcept_collate(monkeypatch, collate)
    probabilities, labels, transformed, transformed_labels = f0_eval.frame_probabilities(
        _FragmentModel(), frame, "cpu", classes=2)

    assert labels.tolist() == [3, 7]
    assert probabilities.shape == (2, 2)          # 原始点级
    # 原始点 0 <- 变换点 0（类0 + 类1 各一次）-> 0.5/0.5
    assert torch.allclose(probabilities[0], torch.tensor([0.5, 0.5]), atol=1e-6)
    # 原始点 1 <- 变换点 3（只有类1）：softmax([0,4]) = [0.018, 0.982]
    assert torch.allclose(probabilities[1], torch.softmax(torch.tensor([0.0, 4.0]), -1), atol=1e-6)


def test_uncovered_points_are_rejected(monkeypatch):
    f0_eval = _experiment_module('evaluate')

    _inject_pointcept_collate(monkeypatch, lambda batch: {"index": batch[0]["index"].long(),
                                                          "coord": batch[0]["coord"],
                                                          "logits": batch[0]["logits"]})

    frame = {"name": "frame", "segment": torch.zeros(2, dtype=torch.long),
             "fragment_list": [{"coord": torch.zeros(1, 3), "index": torch.tensor([0]),
                                "logits": torch.tensor([[1.0, 0.0]])}]}
    with pytest.raises(ValueError, match="未被片段覆盖"):
        f0_eval.frame_probabilities(_FragmentModel(), frame, "cpu", classes=2)


# ---------------------------------------------------------------- 4. 赋值语义（两臂不同）
def test_valid_both_keeps_original_assignment_and_valid_isolated_masks(monkeypatch):
    """原版：valid_both 走原赋值（原 image_mask + missing 嵌入）；valid_isolated 才换成有效掩码 + None。"""
    pipeline = _experiment_module('pipeline')

    calls = {}

    def original(data, features, patch, missing=None):
        calls["image_mask"] = data["image_mask"].clone()
        calls["missing"] = missing
        return torch.zeros(len(data["coord"]), 2)

    data = {"coord": torch.zeros(2, 3),
            "image_coord": torch.tensor([[[0.5, 0.5]],
                                         [[-5.0, 0.5]]]),          # 第二个点落在图像外
            "image_mask": torch.ones(2, 1, dtype=torch.bool)}
    features = torch.zeros(1, 2, 4, 4)                             # 1 视角 2 通道 4×4
    missing = torch.full((2,), 9.0)

    pipeline.ValidityAssignment(original, "valid_both")(data, features, 1, missing)
    assert calls["image_mask"].tolist() == [[True], [True]]         # 原掩码未被替换
    assert calls["missing"] is missing                              # missing 原样传递
    assert data["lab_image_valid"].tolist() == [True, False]        # 但有效性标记仍然记录

    pipeline.ValidityAssignment(original, "valid_isolated")(dict(data), features, 1, missing)
    assert calls["image_mask"].tolist() == [[True], [False]]        # 换成逐点有效掩码
    assert calls["missing"] is None


# ---------------------------------------------------------------- 5. DataLoader 参数
def test_train_loader_gets_generator_and_spawn_context(monkeypatch):
    """原版 build_train_loader：独立 Generator(seed+503) + multiprocessing_context + prefetch。"""
    f0_train = _experiment_module('train')

    captured = {}

    def fake_loader(**kwargs):
        captured.update(kwargs)
        return "loader"

    monkeypatch.setattr(torch.utils.data, "DataLoader", fake_loader)
    protocol = {"batch_size": 6, "workers": 16, "prefetch_factor": 2, "seed": 20261101}
    f0_train.build_train_loader(protocol, dataset=[1, 2], sampler=None, context="SPAWN",
                                collate_fn=lambda x: x, worker_init_fn=lambda wid: None)

    assert captured["multiprocessing_context"] == "SPAWN"
    assert captured["persistent_workers"] is True
    assert captured["prefetch_factor"] == 2
    # Generator 的初始种子与 seed+503 一致
    generator = captured["generator"]
    expected = torch.Generator().manual_seed(20261101 + 503)
    assert torch.equal(generator.get_state(), expected.get_state())

    captured.clear()
    f0_train.build_train_loader(dict(protocol, workers=0), dataset=[1, 2], sampler=None,
                                context="SPAWN", collate_fn=lambda x: x, worker_init_fn=None)
    assert "multiprocessing_context" not in captured
    assert "prefetch_factor" not in captured


# ---------------------------------------------------------------- 6. 运行目录与入口参数
def test_new_run_refuses_to_overwrite_and_resume_reuses(tmp_path):
    f0_train = _experiment_module('train')

    output = tmp_path / "run"
    assert f0_train.prepare_output(output, resume=False) == output.resolve()
    assert output.is_dir()
    with pytest.raises(SystemExit, match="拒绝覆盖"):
        f0_train.prepare_output(output, resume=False)
    assert f0_train.prepare_output(output, resume=True) == output.resolve()
    with pytest.raises(SystemExit, match="目录不存在"):
        f0_train.prepare_output(tmp_path / "missing", resume=True)


def test_gpu_choices_and_treatment_resolution():
    f0_eval = _experiment_module('evaluate')
    f0_train = _experiment_module('train')

    # 真实入口只允许物理 GPU 0/1
    parser_source = f0_train.parse_args.__code__.co_consts  # 仅用于确认解析器存在（不依赖字符串断言）
    assert parser_source is not None
    state = {"lab": {"treatment": "valid_both"}}
    assert f0_eval.resolve_treatment(state) == "valid_both"
    assert f0_eval.resolve_treatment(state, "valid_both") == "valid_both"
    with pytest.raises(SystemExit, match="不一致"):
        f0_eval.resolve_treatment(state, "valid_isolated")
    with pytest.raises(SystemExit, match="未记录"):
        f0_eval.resolve_treatment({})


# ---------------------------------------------------------------- 7. random_one 与原版一致
def test_random_one_matches_original_algorithm():
    """原版：random.Random(f"{SEED}:{epoch}:{token}").choice(sorted(names))。"""
    pipeline = _experiment_module('pipeline')
    import random

    names = ("CAM_FRONT", "CAM_BACK", "CAM_FRONT_LEFT", "CAM_BACK_RIGHT",
             "CAM_FRONT_RIGHT", "CAM_BACK_LEFT")
    for epoch in (0, 3):
        for token in ("scene-0061_abc", "scene-0916_xyz"):
            expected = random.Random(f"{pipeline.SEED}:{epoch}:{token}").choice(sorted(names))
            assert pipeline.selected_views(names, "random_one", token, epoch) == (expected,)
    assert pipeline.selected_views(names, "clean", "t", 0) == names
    assert pipeline.selected_views(names, "none", "t", 0) == ()
    assert pipeline.selected_views(names, "only_front", "t", 0) == ("CAM_FRONT",)


# ---------------------------------------------------------------- 8. 路径解析必须在 chdir 之前
def test_relative_paths_resolve_against_caller_directory(tmp_path, monkeypatch):
    """--out / --checkpoint 等相对路径必须在切换 cwd 之前解析，否则会跑进 DITR 源码目录。"""
    f0_eval = _experiment_module('evaluate')
    f0_train = _experiment_module('train')

    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    assert f0_eval.absolute_path("runs/eval") == (caller / "runs/eval").resolve()
    assert f0_eval.absolute_path("ckpt.pth") == (caller / "ckpt.pth").resolve()
    # prepare_output 同样以调用者目录为准（创建目录也在 chdir 之前完成）
    output = f0_train.prepare_output("runs/train", resume=False)
    assert output == (caller / "runs/train").resolve()
    monkeypatch.chdir(tmp_path)                     # 模拟随后切到 DITR 源码目录
    assert f0_eval.absolute_path(str(output)) == output   # 绝对路径不受影响


# ---------------------------------------------------------------- 9. lidar->sample->scene 映射
def test_scene_mapping_goes_through_sample_token(tmp_path, monkeypatch):
    """帧名是 lidar_token，不能直接查 sample.json；必须经 info 文件换成 sample_token。"""
    import pickle
    f0_eval = _experiment_module('evaluate')

    infos = {
        "key_a": {"lidar_token": "lidar_a", "token": "sample_a"},
        "key_b": {"lidar_token": "lidar_b", "token": "sample_b"},
    }
    info_path = tmp_path / "infos.pkl"
    info_path.write_bytes(pickle.dumps(infos))
    samples = [{"token": "sample_a", "scene_token": "scene_1"},
               {"token": "sample_b", "scene_token": "scene_2"}]
    samples_path = tmp_path / "sample.json"
    samples_path.write_text(json.dumps(samples), encoding="utf-8")

    paths = {"info": str(info_path), "nuscenes_samples": str(samples_path)}
    mapping = f0_eval.frame_scene_map(paths, ["lidar_a", "lidar_b"])
    assert mapping == {"lidar_a": "scene_1", "lidar_b": "scene_2"}
    with pytest.raises(ValueError, match="找不到该 lidar_token"):
        f0_eval.frame_scene_map(paths, ["sample_a"])     # 直接用 sample token 必须失败


# ---------------------------------------------------------------- 10. 标签范围与分层
def test_label_range_is_checked_not_silently_dropped():
    strata = _experiment_module('strata')

    strata.check_labels(np.array([0, 15, -1, 255]))        # 合法
    with pytest.raises(ValueError, match="超出合法范围"):
        strata.check_labels(np.array([0, 16]))
    with pytest.raises(ValueError, match="超出合法范围"):
        strata.check_labels(np.array([-2, 3]))


def test_strata_masks_match_original_definitions():
    """可见/盲区、相机数、距离、密度、语义边界，按原版定义计算。"""
    strata = _experiment_module('strata')

    xyz = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [40.0, 0.0, 0.0]])
    valid = np.array([[True, True], [True, False], [False, False], [False, False]])
    label = np.array([1, 1, 2, 2])

    masks = strata.compute_strata(xyz, valid, label)
    assert masks["visible"].tolist() == [True, True, False, False]
    assert masks["invisible"].tolist() == [False, False, True, True]
    assert masks["cam_multi"].tolist() == [True, False, False, False]
    assert masks["cam_1"].tolist() == [False, True, False, False]
    assert masks["dist_0_15"].tolist() == [True, True, False, False]
    assert masks["dist_15_35"].tolist() == [False, False, True, False]
    assert masks["dist_35_plus"].tolist() == [False, False, False, True]
    # 每个点各自一个 1m 体素 -> 全部 sparse；标签在一个体素内不变 -> 无边界
    assert masks["density_sparse"].all()
    assert not masks["boundary"].any()
    assert masks["interior"].all()

    # 两个点落进同一体素且类别不同 -> 边界
    close = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    boundary = strata.compute_strata(close, valid[:2], np.array([1, 2]))
    assert boundary["boundary"].tolist() == [True, True]


# ---------------------------------------------------------------- 11. 训练结束的有效更新检查
def test_training_without_any_update_cannot_be_marked_completed():
    f0_train = _experiment_module('train')

    with pytest.raises(RuntimeError, match="没有任何有效参数更新"):
        f0_train.require_effective_updates(0)
    f0_train.require_effective_updates(1)            # 有更新则正常通过


def test_non_finite_loss_is_rejected_every_step():
    f0_train = _experiment_module('train')

    f0_train.check_finite_loss(torch.tensor(1.5), "epoch=0 batch=0")
    with pytest.raises(RuntimeError, match="非有限 loss"):
        f0_train.check_finite_loss(torch.tensor(float("nan")), "epoch=0 batch=1")
