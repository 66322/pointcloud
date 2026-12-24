"""纯 CPU 自检（六路 FSC 包链）：协议常量、参数量、多视角折叠、逐视角掩码、raw6/0-Cam、
多视角 token 采样、质量 g=1、PCA 绑定、配对初始化与确定性。

只证明代码接线与口径，不产生任何科研结论；不需要 nuScenes、DITR 源码、DINO 权重或 GPU。

    python experiments/fusion/frozen_student_correction/smoke.py
"""
import json
import math
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import evaluate
import frozen
import heads
import pca
import pipeline
import quality
import train

CAMERAS = list(pipeline.CAMERA_ORDER)


def _expect_raises(function, expected, label):
    try:
        function()
    except expected:
        return True
    raise AssertionError(f"{label}：应当抛出 {expected.__name__}")


def check_protocol():
    """§6.3 常量 + 六路包链：不改 P/V 参数量、损失、数据划分、T0 权重、选模规则。"""
    constants = train.PROTOCOL
    assert (constants["epochs"], constants["batch_size"], constants["gpus"]) == (50, 12, 1)
    assert constants["seed"] == 28024989
    assert constants["max_lr"] == 0.001 and constants["min_lr"] == 1e-05
    assert constants["weight_decay"] == 0.005 and constants["warmup_ratio"] == 0.05
    assert constants["mix_prob"] == 0.0
    configs = HERE / "configs"
    current = json.loads((configs / "correction_50ep.json").read_text(encoding="utf-8"))
    observed = train.check_protocol(current)
    assert observed["epochs"] == 50 and observed["batch_size"] == 12
    assert observed["seed"] == 28024989 and math.isclose(observed["mix_prob"], 0.0)
    assert current["mixture"]["mix3d"] is False
    assert current["mixture"]["geometric_augmentation"] is True
    assert math.isclose(current["loss_weight"], 1.0)
    assert current["scheduler"]["warmup_ratio"] == 0.05
    assert current["cameras"] == CAMERAS
    assert current["image"]["layers"] == [12, 18, 24]
    assert current["image"]["sampling"] == "bilinear"
    assert current["pca"]["layers"] == [12, 18, 24] and current["pca"]["sampling"] == "bilinear"
    assert current["pca"]["feature_dims"] == 3072 and current["pca"]["fit_split"] == "train"
    assert current["pca"]["frames"] == 1024 and current["pca"]["whiten"] is False
    assert current["neighbor_radius_m"] == 1.0 and current["max_neighbors"] == 8
    assert current["head_architecture"]["trainable_parameters"] == 9296
    assert current["head_architecture"]["input_dims"] == 128
    assert current["quality"]["enabled"] is True and current["quality"]["mode"] == "local_image_zscore"
    assert current["quality"]["stats"] == list(quality.STATS)
    assert current["training"]["camera_subsets"]["enabled"] is True
    assert (current["training"]["camera_subsets"]["k_min"], current["training"]["camera_subsets"]["k_max"]) == (1, 6)
    assert current["students"]["t3"]["weight"] is None
    # g=1 消融配置：除质量恒为 1 外与主配置逐项相同
    g1 = json.loads((configs / "correction_50ep_g1.json").read_text(encoding="utf-8"))
    assert train.check_protocol(g1)["epochs"] == 50
    assert g1["quality"]["enabled"] is False and g1["quality"]["mode"] == "g1"
    for key in ("cameras", "image", "pca", "projection", "training", "head_architecture", "conditions"):
        assert g1[key] == current[key], key
    assert g1["loss_weight"] == current["loss_weight"] == 1.0
    # 旧 6 轮配置必须被拒绝；任何改回旧口径/改参数量/改损失/改子集范围都必须被拒绝
    legacy = json.loads((configs / "correction_6ep.json").read_text(encoding="utf-8"))
    assert legacy["status"] == "withdrawn" and "已撤回" in legacy["withdrawn"]["note"]
    _expect_raises(lambda: train.check_protocol(legacy), SystemExit, "旧 6 轮协议")
    for label, mutate in (
            ("被改回 6 轮", lambda c: c.update(epochs=6)),
            ("Mix3D 被打开", lambda c: c["mixture"].update(mix3d=True, mix_prob=0.8)),
            ("P/V 参数量被改", lambda c: c["head_architecture"].update(trainable_parameters=9300)),
            ("P/V 输入维度被改", lambda c: c["head_architecture"].update(input_dims=129)),
            ("损失权重被改", lambda c: c.update(loss_weight=0.5)),
            ("PCA 改在验证集拟合", lambda c: c["pca"].update(fit_split="val")),
            ("PCA 采样方式与 image 不一致", lambda c: c["pca"].update(sampling="floor")),
            ("相机子集含 0 路", lambda c: c["training"]["camera_subsets"].update(k_min=0)),
            ("相机子集超过 6 路", lambda c: c["training"]["camera_subsets"].update(k_max=7)),
            ("质量开关与 g1 模式冲突", lambda c: c["quality"].update(enabled=True, mode="g1")),
            ("质量统计掺入同体素", lambda c: c["quality"].update(stats=["brightness", "saturation", "sharpness", "voxel"])),
    ):
        tampered = json.loads(json.dumps(current))
        mutate(tampered)
        _expect_raises(lambda tampered=tampered: train.check_protocol(tampered), SystemExit, label)
    return observed


def check_scheduler():
    """调度端点：前 5% 线性预热到 0.001，之后单调余弦到 0.00001。"""
    total = 1000
    peak, final = train.PROTOCOL["max_lr"], train.PROTOCOL["min_lr"]
    ratio = train.PROTOCOL["warmup_ratio"]
    warmup = max(1, int(round(total * ratio)))
    assert warmup == 50, warmup
    steps = [train.learning_rate(step, total, peak, ratio, final) for step in range(total)]
    assert math.isclose(steps[0], peak / warmup, rel_tol=1e-9)
    assert math.isclose(steps[warmup - 1], peak, rel_tol=1e-9), steps[warmup - 1]
    assert math.isclose(steps[-1], final, abs_tol=1e-6), steps[-1]
    assert all(steps[step] >= steps[step + 1] - 1e-12 for step in range(warmup - 1, total - 1))
    assert all(steps[step] <= steps[step + 1] + 1e-12 for step in range(warmup - 1))
    real_total = 50 * 2344
    real_warmup = max(1, int(round(real_total * ratio)))
    assert math.isclose(train.learning_rate(real_warmup - 1, real_total), peak, rel_tol=1e-9)
    assert math.isclose(train.learning_rate(real_total - 1, real_total), final, abs_tol=1e-6)
    return {"warmup_steps": warmup, "first": steps[0], "peak": steps[warmup - 1],
            "last": steps[-1], "real_warmup_steps": real_warmup}


def check_parameters():
    head = heads.build_head()
    count = heads.head_parameters(head)
    assert count == heads.PARAMETERS == train.PROTOCOL["parameters"] == 9296, count
    assert head.first.in_features == 128 and head.last.out_features == 16
    assert torch.count_nonzero(head.last.weight) == 0 and torch.count_nonzero(head.last.bias) == 0
    return count


def check_paired_initialization():
    """配对初始化：同 seed 构造的指纹相同，换 seed 不同；P/V 相机子集也同源。"""
    seed = train.PROTOCOL["seed"]

    def build(seed_value):
        state = torch.get_rng_state()
        torch.manual_seed(seed_value)
        head = heads.build_head()
        torch.set_rng_state(state)
        return heads.state_fingerprint(head)

    first, second = build(seed), build(seed)
    assert first == second == first.lower() and len(first) == 64, first
    assert build(seed + 1) != first, "换 seed 后初始指纹不应相同"
    p_subsets = [pipeline.sample_camera_subset(seed, 3, index, CAMERAS) for index in range(64)]
    v_subsets = [pipeline.sample_camera_subset(seed, 3, index, CAMERAS) for index in range(64)]
    assert p_subsets == v_subsets, "P/V 同一随机流必须抽到同一相机子集"
    assert all(1 <= len(item) <= 6 for item in p_subsets)
    assert {len(item) for item in p_subsets} == set(range(1, 7)), "1–6 路都应能被抽到"
    return {"fingerprint": first[:16] + "…", "paired_same": True}


def check_zero_output():
    torch.manual_seed(train.PROTOCOL["seed"])
    head = heads.build_head()
    z = torch.randn(37, 16)
    h = torch.randn(37, 64)
    aux = torch.randn(37, 64)
    mask = torch.rand(37) < 0.4
    scores, delta, index = heads.corrected_scores(z, head, h, aux, mask)
    assert torch.equal(scores, z), "零初始化头部必须使最终分数恰等于 z"
    assert delta is not None and int(torch.count_nonzero(delta)) == 0
    baseline = heads.baseline_scores(torch.softmax(z, -1))
    assert torch.equal(scores.argmax(-1), baseline.argmax(-1))
    empty, delta_empty, index_empty = heads.corrected_scores(z, head, h, aux,
                                                              torch.zeros(37, dtype=torch.bool))
    assert delta_empty is None and index_empty.numel() == 0
    assert empty is z, "空掩码必须直接返回 z 本身"
    with torch.no_grad():
        head.last.weight.normal_(0, 0.05)
        head.last.bias.normal_(0, 0.05)
    perturbed, raw_delta, index = heads.corrected_scores(z, head, h, aux, mask)
    changed = (perturbed != z).any(-1)
    assert not bool(changed[~mask].any()), "掩码外的点不允许被修正"
    assert bool(changed[mask].any()), "掩码内点应有变化"
    assert torch.equal(index, mask.nonzero(as_tuple=True)[0])
    # 质量系数在 head 输出 delta 之后调制：scores == z + g * raw_delta
    g = torch.linspace(0.1, 1.0, 37)
    weighted, weighted_delta, _ = heads.corrected_scores(z, head, h, aux, mask, quality=g)
    expected = z.clone()
    expected.index_add_(0, index, (raw_delta * g[index].unsqueeze(-1)).to(z.dtype))
    assert torch.equal(weighted, expected), "质量调制必须发生在 head 输出 delta 之后"
    assert torch.equal(weighted_delta, raw_delta), "quality 不改 head 自身的 delta 输出"
    # g=1 与不传质量逐位相同
    ones, _, _ = heads.corrected_scores(z, head, h, aux, mask, quality=torch.ones(37))
    assert torch.equal(ones, perturbed), "g=1 必须与不调制逐位相同"
    return {"zero_equivalence": True, "unmasked_unchanged": True, "masked_rows": int(mask.sum()),
            "quality_after_delta": True, "g1_bitwise": True}


def check_probability_baseline():
    probability = torch.rand(23, 16)
    probability = probability / probability.sum(-1, keepdim=True)
    base = heads.baseline_scores(probability)
    assert torch.equal(base.argmax(-1), probability.argmax(-1)), "log 基准必须保留原预测"
    assert torch.allclose(base.exp(), probability, atol=1e-6)
    head = heads.build_head()
    zero = torch.zeros(23, 64)
    scores, delta, _ = heads.corrected_scores(base, head, zero, zero,
                                              torch.ones(23, dtype=torch.bool))
    assert torch.equal(scores, base), "关闭修正必须恢复同一基准"
    return {"argmax_preserved": True, "zero_restores_baseline": True}


def check_aggregation():
    sampled_probability = torch.rand(11, 16)
    sampled_feature = torch.randn(11, 64)
    inverse = torch.as_tensor([0, 0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10])
    merged = heads.merge_origin(sampled_probability, sampled_feature, inverse)
    assert set(merged) == {"probability", "feature"}, "merge_origin 只逆映射 probability 与 h"
    assert merged["probability"].shape == (len(inverse), 16)
    assert torch.equal(merged["probability"], sampled_probability[inverse])
    assert torch.equal(merged["feature"], sampled_feature[inverse])
    return {"origin_points": int(len(inverse)), "sampled_points": int(sampled_probability.shape[0]),
            "only_probability_feature": True}


def check_projection_mask():
    """逐视角深度一致掩码；views=[0] 单路回归；其它视角互不影响。"""
    height = width = 6
    uv_front = np.asarray([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0], [2.0, 2.0],
                           [10.0, 2.0], [5.0, 5.0]], dtype=np.float32)
    depth = np.asarray([[5.0], [6.0], [5.2], [-1.0], [2.0], [3.0]], dtype=np.float32)
    expected = np.asarray([True, False, True, False, False, True])
    transform = pipeline.LabFrontMask(pixel_window=3, depth_tol_base_m=0.30,
                                      depth_tol_slope=0.01, views=[0], target_hw=(height, width))
    uv = np.zeros((len(uv_front), 6, 2), np.float32)
    uv[:, 0] = uv_front
    uv[:, 1:] = np.asarray([2.2, 2.2], np.float32)
    depth_all = np.repeat(depth, 6, axis=1)
    visible = np.ones((len(uv_front), 6), bool)
    data = {"coord": np.zeros((len(uv_front), 3), np.float32), "image": np.zeros((6, height, width, 3), np.uint8),
            "image_coord": uv, "image_mask": visible, "lab_depth": depth_all,
            "lab_quality": np.zeros((len(uv_front), 6, 3), np.float32),
            "active_cameras": np.arange(6)}
    result = transform(data)
    keep = result["lab_project_mask"]
    assert keep.shape == (len(uv_front), 6)
    assert np.array_equal(keep[:, 0], expected), f"views=[0] 单路掩码不符：{keep[:, 0]}"
    assert not bool(keep[:, 1:].any()), "views=[0] 之外的视角掩码必须全 False"
    assert np.allclose(result["lab_uv"], uv)
    # 逐视角独立：六个视角各自构造不同深度遮挡，任一列只由自己的 depth 决定
    depth_multi = np.stack([
        depth[:, 0],
        np.zeros(len(depth)),                # 非正深度 → 全部失效
        np.zeros(len(depth)),                # 非正深度 → 全部失效
        depth[:, 0],
        depth[:, 0],
        depth[:, 0],
    ], axis=1)
    multi = dict(data, image_coord=uv, lab_depth=depth_multi, image_mask=visible)
    all_views = pipeline.LabFrontMask(pixel_window=3, depth_tol_base_m=0.30,
                                      depth_tol_slope=0.01, views=None, target_hw=(height, width))(multi)
    multi_keep = all_views["lab_project_mask"]
    for view in range(6):
        expected_view = pipeline.depth_consistent_mask(uv[:, view], visible[:, view],
                                                       depth_multi[:, view], height, width)
        assert np.array_equal(multi_keep[:, view], expected_view), f"视角 {view} 掩码串了其它视角"
    assert np.array_equal(multi_keep[:, 0], expected)
    assert not bool(multi_keep[:, 1].any()) and not bool(multi_keep[:, 2].any())
    # 图像水平翻转同步后的镜像 uv：深度参考结构不变，掩码完全相同
    mirrored = dict(data, image_coord=(width - 1 - uv), image_mask=visible, lab_depth=depth_all)
    mirrored_keep = pipeline.LabFrontMask(views=[0], target_hw=(height, width))(mirrored)["lab_project_mask"]
    assert np.array_equal(mirrored_keep[:, 0], expected)
    hidden = dict(data, image_mask=np.zeros_like(visible))
    assert not bool(pipeline.LabFrontMask(views=[0], target_hw=(height, width))(hidden)["lab_project_mask"].any())
    _expect_raises(lambda: pipeline.LabFrontMask(view=0)({"coord": data["coord"], "lab_depth": depth}),
                   ValueError, "缺 image_coord")
    _expect_raises(lambda: pipeline.LabFrontMask(views=[9], target_hw=(height, width))(data),
                   ValueError, "视角越界")
    return {"views0_mask": expected.tolist(), "per_view_independent": True, "flip_invariant": True}


class _FakeDataset:
    """最小 nuScenes reader 桩：图像分支一旦被调用即报错（验证物理 0-Cam）。"""

    with_images = True

    def __init__(self):
        cams = {}
        for index, name in enumerate(reversed(CAMERAS)):      # 故意非 RING 插入顺序
            cams[name] = {"data_path": name + ".png",
                          "sensor2lidar_rotation": np.eye(3),
                          "sensor2lidar_translation": np.array([0.0, 0.0, float(index)]),
                          "camera_intrinsics": np.array([[50., 0., 50.], [0., 50., 50.], [0., 0., 1.]])}
        self.data_list = [{"lidar_token": "tok0", "token": "samp0", "cams": cams}]

    def get_data(self, index):
        if self.with_images:
            raise AssertionError("reader 不应调用上游读图路径（with_images 必须被临时关闭）")
        points = np.array([[0., 0., 20.], [1., 0., 20.], [0., 1., 10.], [0.5, 0., 10.]], np.float32)
        return {"coord": points, "strength": np.ones((4, 1), np.float32),
                "segment": np.array([1, 2, 15, -1], np.int64), "name": "tok0"}

    def __len__(self):
        return 1


def _fake_loader(path):
    return np.full((100, 100, 3), 120, np.uint8)


def check_six_view_reader():
    """六路 reader：规范列序 raw6、keep_names 条件、单相机只读一张、0-Cam 不读图、逐视角掩码单调。"""
    reader = pipeline.FrontFrameReader(_FakeDataset(), "root", cameras=CAMERAS, condition="clean",
                                       target_hw=(100, 100), native_hw=(100, 100),
                                       image_loader=_fake_loader)
    frame = reader(0)
    assert frame["raw6_uv"].shape == (4, 6, 2) and frame["raw6_depth"].shape == (4, 6)
    assert frame["raw6_mask"].shape == (4, 6)
    assert frame["raw6_mask"].all(), f"正对相机的点应六路可见：{frame['raw6_mask']}"
    assert frame["image"].shape == (6, 100, 100, 3)
    assert reader.image_reads == 6, reader.image_reads
    assert frame["lab_quality"].shape == (4, 6, 3)
    assert float(frame["lab_quality"][:, :, 0].min()) > 0, "亮度局部统计应覆盖所有合法视角"
    # raw6 与条件无关；单相机只读 1 张图且只有该列有效
    reader.image_reads = 0
    reader.set_condition("only_back")
    single = reader(0)
    assert reader.image_reads == 1, "单相机条件只应读该相机一张图"
    assert single["image_mask"].sum(0).tolist() == [0, 0, 0, 4, 0, 0]
    assert np.array_equal(single["raw6_mask"], frame["raw6_mask"])
    # 0-Cam 物理不读图、不返回 image
    reader.image_reads = 0
    reader.set_condition("zero_cam")
    zero = reader(0)
    assert reader.image_reads == 0 and "image" not in zero
    assert not bool(zero["image_mask"].any()) and np.array_equal(zero["raw6_mask"], frame["raw6_mask"])
    # 相机子集单调：逐路关掉相机，任一视角掩码并集只减不增
    previous = None
    for drop in range(6):
        keep = CAMERAS[:6 - drop]
        reader.set_condition("clean", keep_names=keep)
        visible = reader(0)["image_mask"]
        mask_any = visible.any(-1)
        if previous is not None:
            assert not bool((mask_any & ~previous).any()), "关相机后 mask_any 不得从 False 变 True"
        previous = mask_any
    return {"raw6": [4, 6, 2], "clean_reads": 6, "single_reads": 1, "zero_reads": 0}


def check_image_batch():
    """训练批 [B*V,3,H,W] / [B,V,3,H,W] → [B,V,3,H,W]；六路 views=6。"""
    image = torch.zeros(12 * 6, 3, 8, 8)
    reshaped = frozen.image_batch(image, views=6)
    assert tuple(reshaped.shape) == (12, 6, 3, 8, 8), reshaped.shape
    five = torch.zeros(2, 6, 3, 8, 8)
    assert tuple(frozen.image_batch(five, views=6).shape) == (2, 6, 3, 8, 8)
    single = frozen.image_batch(torch.zeros(1, 3, 8, 8), views=1)
    assert tuple(single.shape) == (1, 1, 3, 8, 8)
    _expect_raises(lambda: frozen.image_batch(torch.zeros(10, 3, 8, 8), views=6),
                   ValueError, "图像批不是视角数整数倍")
    _expect_raises(lambda: frozen.image_batch(torch.zeros(12 * 6, 3, 8, 8, dtype=torch.uint8), views=6),
                   ValueError, "未归一化的整数图像")
    _expect_raises(lambda: frozen.image_batch(torch.zeros(3, 2, 3, 8, 8), views=6), ValueError,
                   "视角维与协议不一致")
    return {"batch_rows": 12 * 6, "shape": list(reshaped.shape)}


def check_token_sampling():
    """token_at：floor / bilinear 在 token 中心一致；bilinear 在块边界连续；多视角不串。"""
    torch.manual_seed(7)
    front = torch.arange(6 * 2 * 3, dtype=torch.float32).reshape(1, 1, 6, 2, 3)
    uv_center = torch.tensor([[[20.5, 20.5]], [[34.5, 20.5]]])   # 两个点分别落在 (row1,col1)/(row1,col2) 的 token 中心
    floor = frozen.token_at(front, uv_center, torch.tensor([2]), patch=14, token_hw=(2, 3),
                            sampling="floor")
    bilinear = frozen.token_at(front, uv_center, torch.tensor([2]), patch=14, token_hw=(2, 3),
                               sampling="bilinear")
    expected = torch.stack([front[0, 0, :, 1, 1], front[0, 0, :, 1, 2]], dim=0).unsqueeze(1)
    assert torch.allclose(floor, expected, atol=1e-6) and torch.allclose(bilinear, expected, atol=1e-6)
    # 连续双线性：uv 从 token0 中心移到 token1 中心，中点等于两 token 均值
    boundary = torch.tensor([[[20.5, 13.5]]])                   # (row0,col1) 与 (row1,col1) 中心的中点
    mid = frozen.token_at(front, boundary, torch.tensor([1]), patch=14, token_hw=(2, 3),
                          sampling="bilinear")
    avg = 0.5 * (front[0, 0, :, 0, 1] + front[0, 0, :, 1, 1])
    assert torch.allclose(mid[0, 0], avg, atol=1e-5), (mid[0, 0], avg)
    # 多视角不串：每视角常数不同，点只在 view k 合法时取到的 token 必须来自 view k
    multi = torch.arange(6, dtype=torch.float32).reshape(1, 6, 1, 1, 1).expand(1, 6, 4, 2, 3).clone()
    uv = torch.zeros(3, 6, 2)
    offsets = torch.tensor([3])
    for view in range(6):
        tokens = frozen.token_at(multi, uv, offsets, patch=14, token_hw=(2, 3),
                                 sampling="bilinear", view=view)
        assert torch.equal(tokens, torch.full((3, 4), float(view))), f"视角 {view} 串了其它视角"
    all_views = frozen.token_at(multi, uv, offsets, patch=14, token_hw=(2, 3), sampling="bilinear")
    assert tuple(all_views.shape) == (3, 6, 4)
    for view in range(6):
        assert torch.equal(all_views[:, view], torch.full((3, 4), float(view)))
    return {"floor_bilinear_center_equal": True, "bilinear_midpoint": True, "no_view_cross_talk": True}


def check_multiview_folding():
    """T4/T5：只在 view 3 合法时 aux_v 与单视角路径一致；均值只对合法视角。"""
    torch.manual_seed(11)
    views, dims, token_dims = 6, 4, 8
    front = torch.arange(views, dtype=torch.float32).reshape(1, views, 1, 1, 1).expand(1, views, token_dims, 2, 3).clone()
    state = {"mean": np.zeros(token_dims, np.float32),
             "components": np.eye(dims, token_dims, dtype=np.float32), "dims": dims, "whiten": False}
    uv = torch.zeros(5, views, 2)
    mask = torch.zeros(5, views, dtype=torch.bool)
    mask[1:4, 3] = True
    offsets = torch.tensor([5])
    context = heads.aux_v(state, front, uv, mask, offsets, patch=14, token_hw=(2, 3), dims=dims,
                          sampling="floor")
    only3 = heads.aux_v(state, front[:, 3:4], uv[:, 3:4], mask[:, 3:4], offsets, patch=14,
                        token_hw=(2, 3), dims=dims, sampling="floor")
    assert torch.allclose(context, only3, atol=1e-6), "多视角折叠等价失败"
    assert torch.allclose(context[1:4], torch.full((3, dims), 3.0))
    assert torch.equal(context[[0, 4]], torch.zeros(2, dims)), "无合法视角的点 context 必须为 0"
    # 多视角合法均值：view1 与 view3 同时合法 → 均值 2，不是其它视角
    mask2 = torch.zeros(5, views, dtype=torch.bool)
    mask2[0, 1] = True
    mask2[0, 3] = True
    merged = heads.aux_v(state, front, uv, mask2, offsets, patch=14, token_hw=(2, 3), dims=dims,
                         sampling="floor")
    assert torch.allclose(merged[0], torch.full((dims,), 2.0)), merged[0]
    assert torch.equal(merged[1:], torch.zeros(4, dims))
    # 不加入 valid_count：P/V 输入 128、单头 9296 不变
    assert heads.build_head().first.in_features == 128
    return {"fold_equiv": True, "valid_view_mean": True, "no_valid_count": True}


def check_quality():
    """质量：局部图像统计、训练集归一化、g=1 恒等、g 在 delta 之后。"""
    image = np.zeros((32, 32, 3), np.uint8)
    image[:] = 100
    image[10:20, 10:20] = 250
    uv = np.array([[15.0, 15.0], [2.0, 2.0]], np.float32)
    stats = quality.local_stats(image, uv, window=5)
    assert stats.shape == (2, 3) and stats[0, 1] > stats[1, 1], stats
    # 同体素/其它点不影响：只改其它点的 uv，第一点统计不变
    changed = np.array([[15.0, 15.0], [30.0, 30.0]], np.float32)
    stats_changed = quality.local_stats(image, changed, window=5)
    assert np.allclose(stats[0], stats_changed[0]), "质量统计只允许用该点自己的局部窗"
    # 训练集流式拟合与批量 fit 一致；归一化文件必须标 train
    rng = np.random.default_rng(3)
    sample = rng.normal(size=(200, 3)).astype(np.float32)
    batch = quality.fit(sample)
    stream = quality.fit_moments(sample.astype(np.float64).sum(0),
                                 (sample.astype(np.float64) ** 2).sum(0), len(sample))
    assert np.allclose(batch["mean"], stream["mean"]) and np.allclose(batch["std"], stream["std"])
    norm = {"mean": batch["mean"], "std": batch["std"]}
    mask = np.array([[True, False], [True, True]])
    g = quality.coefficients(stats[:, None, :].repeat(2, axis=1), mask, norm, enabled=True)
    assert g.shape == (2,) and bool(((g > 0) & (g <= 1)).all())
    g_off = quality.coefficients(stats[:, None, :].repeat(2, axis=1), mask, None, enabled=False)
    assert torch.equal(g_off, torch.ones(2)), "g=1 消融必须返回全 1 且不需要 norm"
    _expect_raises(lambda: quality.coefficients(stats[:, None, :].repeat(2, axis=1), mask, None, enabled=True),
                   ValueError, "启用质量但缺训练集归一化")
    return {"stats": stats.tolist(), "g1_ones": True, "norm_from_train_only": True}


def check_augmentation_contract():
    steps = [{"type": "ImageResize"}, {"type": "RandomRotate", "angle": [-1, 1], "p": 0.5},
             {"type": "RandomScale", "scale": [0.9, 1.1]}, {"type": "RandomFlip", "p": 0.5},
             {"type": "RandomJitter", "sigma": 0.005, "clip": 0.02},
             {"type": "GridSample"}, {"type": "Collect"}]
    record = pipeline.augmentation_record(steps)
    for name in pipeline.AUGMENTATION_STEPS:
        assert name in record, name
    assert pipeline.AUGMENTATION_STEPS == ("RandomRotate", "RandomScale", "RandomFlip", "RandomJitter")
    _expect_raises(lambda: pipeline.FrontCollator(lambda batch, mix_prob: {}, 0, mix_probability=0.8),
                   ValueError, "Mix3D 未关闭")
    collator = pipeline.FrontCollator(lambda batch, mix_prob: {"mix_prob": mix_prob}, 0)
    assert collator.mix_probability == 0.0 and "lab_quality" in collator.keys
    return {"augmentation_steps": list(pipeline.AUGMENTATION_STEPS), "mix_prob": 0.0}


def check_front_configuration():
    """用桩替换 pointcept：核对六路/单路图像 split 与 0-Cam 纯点 split 的 transform 配置。"""
    stub_names = ("pointcept", "pointcept.datasets", "pointcept.datasets.transform")
    transform = types.ModuleType("pointcept.datasets.transform")

    class Registry:
        module_dict = {}

        def register_module(self, name=None, module=None):
            self.module_dict[name] = module

    transform.TRANSFORMS = Registry()
    datasets = types.ModuleType("pointcept.datasets")
    datasets.transform = transform
    pointcept = types.ModuleType("pointcept")
    pointcept.datasets = datasets
    saved = {name: sys.modules.get(name) for name in stub_names}
    sys.modules.update({stub_names[0]: pointcept, stub_names[1]: datasets,
                        stub_names[2]: transform})
    try:
        projection = {"pixel_window": 3, "depth_tol_base_m": 0.30, "depth_tol_slope": 0.01,
                      "views": [0, 1, 2, 3, 4, 5]}
        images = [{"type": "ImageResize", "size": [378, 672]},
                  {"type": "ImageColorJitter", "brightness": 0.4},
                  {"type": "ImageRandomHorizontalFlip", "p": 0.5},
                  {"type": "ImageNormalize"}]
        points = [{"type": "RandomRotate", "angle": [-1, 1], "axis": "z",
                   "center": [0, 0, 0], "p": 0.5},
                  {"type": "RandomScale", "scale": [0.9, 1.1]},
                  {"type": "RandomFlip", "p": 0.5},
                  {"type": "RandomJitter", "sigma": 0.005, "clip": 0.02}]

        def train_split():
            return {"transform": [dict(step) for step in images + points] + [
                {"type": "GridSample", "grid_size": 0.05, "keys": ("coord", "strength", "segment")},
                {"type": "Collect", "keys": ("coord", "grid_coord", "segment"),
                 "feat_keys": ("coord", "strength")}]}

        split = train_split()
        pipeline.configure_front_data(split, projection, expect_augmentation=True)
        names = [step["type"] for step in split["transform"]]
        assert len(names) == len(images) + len(points) + 3, names
        assert names[4] == "LabFrontMask", names
        mask_step = split["transform"][4]
        assert mask_step["views"] == [0, 1, 2, 3, 4, 5] and "target_hw" in mask_step
        for name in pipeline.AUGMENTATION_STEPS:
            assert name in names, (name, names)
        grid = next(step for step in split["transform"] if step["type"] == "GridSample")
        collect = next(step for step in split["transform"] if step["type"] == "Collect")
        assert set(pipeline.LAB_POINT_KEYS) <= set(grid["keys"]), grid["keys"]
        assert set(pipeline.LAB_POINT_KEYS) <= set(collect["keys"]), collect["keys"]
        assert "lab_quality" in pipeline.LAB_POINT_KEYS
        # views=[0] 单路回归的 mask step
        single = train_split()
        pipeline.configure_front_data(single, dict(projection, views=[0]), expect_augmentation=True)
        assert single["transform"][4]["views"] == [0]
        # 剔除任一点增强 / 缺图像步骤都报错
        broken = train_split()
        broken["transform"] = [step for step in broken["transform"] if step["type"] != "RandomScale"]
        _expect_raises(lambda: pipeline.configure_front_data(broken, projection, expect_augmentation=True),
                       ValueError, "剔除点增强")
        missing = train_split()
        missing["transform"] = [step for step in missing["transform"] if not step["type"].startswith("Image")]
        _expect_raises(lambda: pipeline.configure_front_data(missing, projection), ValueError, "缺图像变换")

        # test split：单次恒等 + voxelize/post Collect 也带点键
        test = {"transform": [{"type": "ImageResize", "size": [378, 672]},
                              {"type": "Copy", "keys_dict": {"segment": "origin_segment"}},
                              {"type": "GridSample", "grid_size": 0.025, "keys": ("coord", "segment")}],
                "test_mode": True,
                "test_cfg": {"voxelize": {"type": "GridSample", "keys": ("coord", "image_coord", "image_mask")},
                             "crop": None,
                             "post_transform": [{"type": "ImageNormalize"}, {"type": "ToTensor"},
                                                {"type": "Collect", "keys": ("coord", "index", "image")}],
                             "aug_transform": [[{"type": "RandomScale", "scale": [1, 1]}]]}}
        pipeline.configure_front_data(test, projection, test_mode=True)
        assert test["test_cfg"]["aug_transform"] == [[]]
        names = [step["type"] for step in test["transform"]]
        assert names.index("LabFrontMask") == 1, names
        for step in (test["test_cfg"]["voxelize"], test["test_cfg"]["post_transform"][-1]):
            assert set(pipeline.LAB_POINT_KEYS) <= set(step["keys"]), step

        # 0-Cam 纯点 split：无 Image* 变换、无 image* 键、LabFrontMask 在最前、with_images=False
        point_split = json.loads(json.dumps(test))
        pipeline.configure_point_data(point_split, projection, test_mode=True)
        assert point_split["with_images"] is False
        pnames = [step["type"] for step in point_split["transform"]]
        assert pnames[0] == "LabFrontMask" and not any(name.startswith("Image") for name in pnames), pnames
        assert not any(step["type"].startswith("Image") for step in point_split["test_cfg"]["post_transform"])
        for step in (point_split["test_cfg"]["voxelize"], point_split["test_cfg"]["post_transform"][-1]):
            assert not any(str(key).startswith("image") for key in step["keys"]), step
            assert set(pipeline.LAB_POINT_KEYS) <= set(step["keys"]), step
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return {"insert_index": 4, "augmentations_kept": True, "keys_injected": True,
            "tta_off": True, "point_only_split": True}


def check_neighbor_mean():
    coord = torch.as_tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.4, 0.0, 0.0],
                             [50.0, 0.0, 0.0]], dtype=torch.float32)
    feature = torch.as_tensor([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [9.0, 0.0]], dtype=torch.float32)
    offsets = torch.as_tensor([4])
    mean = frozen.neighbor_mean(feature, coord, offsets, radius=1.0, k=8)
    assert torch.allclose(mean[0], torch.as_tensor([4.0, 0.0])) and torch.allclose(mean[1], torch.as_tensor([3.0, 0.0]))
    assert torch.allclose(mean[3], feature[3]), "空邻域必须取 h 本身"
    capped = frozen.neighbor_mean(feature, coord, offsets, radius=1.0, k=1)
    assert torch.allclose(capped[0], torch.as_tensor([3.0, 0.0]))
    two_frames = frozen.neighbor_mean(feature, coord, torch.as_tensor([3, 4]), radius=1.0, k=8)
    assert torch.allclose(two_frames[3], feature[3]), "近邻搜索不允许跨帧"
    return {"radius_rule": True, "empty_uses_self": True, "k_cap": True, "frame_isolation": True}


def check_pca():
    generator = np.random.default_rng(train.PROTOCOL["seed"])
    base = generator.normal(size=(256, 64)).astype(np.float32)
    data = base @ generator.normal(size=(64, 128)).astype(np.float32)
    data = data + generator.normal(size=(256, 128)).astype(np.float32) * 0.1
    state = pca.fit(data, dims=64)
    assert state["components"].shape == (64, 128) and state["mean"].shape == (128,)
    gram = state["components"] @ state["components"].T
    assert np.allclose(gram, np.eye(64), atol=1e-4), "主成分必须正交归一"
    explained = state["explained_variance_ratio"]
    assert 0.0 < float(explained.sum()) <= 1.0 + 1e-6 and np.all(np.diff(explained) <= 1e-6)
    projected = pca.transform(state, data[:32])
    mean, components = pca.to_torch(state)
    torch_projected = (torch.as_tensor(data[:32]) - mean) @ components.T
    assert torch.allclose(torch.as_tensor(projected), torch_projected, atol=1e-4)
    assert not np.allclose(projected.var(0), 1.0, atol=0.1), "白化会破坏协议口径"
    contract = {"layers": (12, 18, 24), "layer_count": 3, "sampling": "bilinear",
                "input_hw": (378, 672), "token_hw": (27, 48), "token_dims": 1024,
                "dims": 64, "feature_dims": 128, "code_sha": pca.code_sha(),
                "code_files": list(pca.CODE_FILES)}
    temporary = HERE / "_smoke_pca.npz"
    try:
        pca.save(temporary, state, frames=8, blocks_per_frame=128, source="smoke", contract=contract)
        loaded = pca.load(temporary, dims=64, contract=contract)
        assert np.allclose(loaded["components"], state["components"])
        for key, value in (("layers", (12, 18)), ("sampling", "floor"),
                           ("input_hw", (518, 924)), ("token_hw", (37, 66)),
                           ("code_sha", "0" * 64)):
            tampered = dict(contract, **{key: value})
            _expect_raises(lambda tampered=tampered: pca.load(temporary, dims=64, contract=tampered),
                           SystemExit, f"PCA 绑定 {key} 不一致")
    finally:
        temporary.unlink(missing_ok=True)
    # 真实配置的契约：层数×1024=3072 维、输出仍 64
    real = pca.contract_from_protocol(json.loads((HERE / "configs/correction_50ep.json").read_text(encoding="utf-8")))
    assert real["layers"] == (12, 18, 24) and real["feature_dims"] == 3072 and real["dims"] == 64
    assert len(real["code_sha"]) == 64
    return {"explained_total": float(explained.sum()), "whiten": bool(state["whiten"]),
            "bound_layers_sampling_resolution_code_sha": True}


def check_block_permutation():
    token_hw = (2, 2)
    front = torch.arange(4 * 4, dtype=torch.float32).reshape(1, 4, *token_hw)   # 旧单路 4D 回归
    protocol = {"image": {"patch": 1, "token_hw": token_hw},
                "evaluation": {"seed": train.PROTOCOL["seed"]},
                "condition_parameters": {"block_permute": {"depth_bin_m": 5.0}},
                "_frame_name": "smoke"}
    uv = np.asarray([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    depth = np.asarray([1.0, 1.5, 12.0, 12.5], dtype=np.float32)
    mask = np.ones(4, dtype=bool)
    permuted = evaluate.permute_front_blocks(front, uv, mask, depth, protocol)
    assert permuted.shape == front.shape
    assert bool((permuted != front).any()), "多块档应发生置换"
    near = permuted[0, :, 0, 0], permuted[0, :, 1, 0]
    far = permuted[0, :, 0, 1], permuted[0, :, 1, 1]
    assert not torch.equal(near[0], front[0, :, 0, 0]) and not torch.equal(near[1], front[0, :, 1, 0])
    assert not torch.equal(far[0], front[0, :, 0, 1]) and not torch.equal(far[1], front[0, :, 1, 1])
    single = evaluate.permute_front_blocks(front, uv[:1], mask[:1], depth[:1], protocol)
    assert torch.equal(single, front), "单块档必须保留原值"
    return {"derangement": True, "single_block_kept": True}


def check_change_counts():
    baseline = np.asarray([1, 2, 3, 5, 2, 1, 0, 0])
    corrected = np.asarray([1, 5, 2, 4, 0, 1, 5, 5])
    target = np.asarray([1, 0, 3, 4, 2, -1, 255, 16])
    measured = heads.correction_counts(baseline, corrected, target)
    assert measured["baseline_wrong_points"] == 2
    assert measured["changed_points"] == 4
    assert measured["corrected_points"] == 1
    assert measured["harmed_points"] == 2
    assert measured["wrong_to_other_wrong_points"] == 1
    assert measured["net_corrected_points"] == -1
    statistics = heads.mask_statistics(np.asarray([[True, False], [False, False], [True, True],
                                                   [True, True], [False, False], [True, False]]),
                                       np.asarray([1, 0, 3, 4, 2, -1]))
    assert statistics["correctable_points"] == 3
    assert statistics["outside_points"] == 2
    selected = train.select_training_points(torch.tensor([[True, False], [True, True], [True, True], [True, True]]),
                                            torch.tensor([1, -1, 255, 16]))
    assert selected.tolist() == [True, False, False, False], selected
    assert not bool(train.select_training_points(torch.ones(2, 6, dtype=torch.bool),
                                                 torch.tensor([255, -1])).any())
    return measured


def check_conditions():
    """条件解析：六单相机、0-Cam、blur/dark/exposure、yaw；旧 none 不是 0-Cam。"""
    for name in CAMERAS:
        condition = "only_" + name[4:].lower()
        spec = pipeline.condition_spec(condition)
        assert spec.keep_names == (name,) and spec.read_images and spec.image == "clean"
    zero = pipeline.condition_spec("zero_cam")
    assert zero.keep_names == () and not zero.read_images and zero.image is None
    assert "none" not in pipeline.ALLOWED_CONDITIONS, "none 不等于物理 0-Cam，不作为 FSC 条件"
    for name in ("blur", "dark", "exposure"):
        spec = pipeline.condition_spec(name)
        assert spec.keep_names == pipeline.CAMERA_ORDER and spec.image == name and spec.read_images
    for name in pipeline.YAW_CONDITIONS:
        spec = pipeline.condition_spec(name)
        assert spec.geometry == name and spec.image == "clean" and spec.read_images
    config = json.loads((HERE / "configs/correction_50ep.json").read_text(encoding="utf-8"))
    assert config["conditions"] == ["clean", "only_front", "only_front_right", "only_back_right",
                                    "only_back", "only_back_left", "only_front_left", "zero_cam",
                                    "blur", "dark", "exposure", "yaw_m3", "yaw_p3"]
    assert config["condition_parameters"]["zero_cam"]["not_none"]
    # exposure 确实抬亮并饱和；blur/dark 走共享腐蚀
    image = np.zeros((6, 32, 32, 3), np.uint8)
    image[:] = 100
    exposed = pipeline.corrupt_cameras(image, "exposure")
    assert int(exposed.min()) == 255, "exposure 应把 100 抬到过曝"
    dark = pipeline.corrupt_cameras(image, "dark")
    assert int(dark.min()) < int(image.min()), "dark 应使图像变暗"
    blurred = pipeline.corrupt_cameras(image, "blur")
    assert blurred.shape == image.shape
    return {"conditions": config["conditions"], "zero_cam_physical": True, "none_excluded": True}


def main():
    print("== 冻结学生修正头（六路 FSC 包链）· 纯 CPU 自检 ==")
    print(f"[协议常量] {check_protocol()}")
    print(f"[调度端点] {check_scheduler()}")
    parameters = check_parameters()
    print(f"[头] 可训练参数 = {parameters}（期望 9296，输入 128 不变）")
    print(f"[配对初始化/相机子集] {check_paired_initialization()}")
    print(f"[零等价/质量后调制] {check_zero_output()}")
    print(f"[概率基准] {check_probability_baseline()}")
    print(f"[原始点聚合] {check_aggregation()}")
    print(f"[逐视角深度掩码/views0] {check_projection_mask()}")
    print(f"[六路 reader/raw6/0-Cam] {check_six_view_reader()}")
    print(f"[图像批形状] {check_image_batch()}")
    print(f"[token 采样 floor/bilinear] {check_token_sampling()}")
    print(f"[多视角折叠/不串] {check_multiview_folding()}")
    print(f"[质量局部统计/g=1] {check_quality()}")
    print(f"[增强/Mix3D] {check_augmentation_contract()}")
    print(f"[transform 配置] {check_front_configuration()}")
    print(f"[1 m 邻域] {check_neighbor_mean()}")
    print(f"[PCA 绑定] {check_pca()}")
    print(f"[块置换] {check_block_permutation()}")
    print(f"[改对/改错/净改对/标签过滤] {check_change_counts()}")
    print(f"[条件集合] {check_conditions()}")
    print("全部自检通过（只证明接线与口径，不产生科研结论）")


if __name__ == "__main__":
    main()
