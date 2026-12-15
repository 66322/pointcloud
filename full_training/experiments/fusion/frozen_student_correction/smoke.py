"""纯 CPU 自检：协议常量、调度端点、参数量、零输出等价、掩码与聚合一致性、PCA、块置换。

只证明代码接线与口径，不产生任何科研结论；不需要 nuScenes、DITR 源码或 GPU。
真实数据、权重、GPU 前向与 6019 帧评测都只能上服务器验证。

    python experiments/fusion/frozen_student_correction/smoke.py
"""
import json
import math
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))

import numpy as np
import torch

import heads
import pca
import pipeline
import train


def _expect_raises(function, expected, label):
    try:
        function()
    except expected:
        return True
    raise AssertionError(f"{label}：应当抛出 {expected.__name__}")


def check_protocol():
    """§6.3 协议常量：50 轮 / 单卡 12 / 28024989 / 1e-3 / wd .005 / 预热 5% / 无 Mix3D。"""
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
    assert current["pca"]["frames"] == 1024 and current["pca"]["whiten"] is False
    assert current["neighbor_radius_m"] == 1.0 and current["max_neighbors"] == 8
    assert current["head_architecture"]["trainable_parameters"] == 9296
    assert current["students"]["t3"]["weight"] is None
    # 旧 6 轮配置必须被新协议断言拒绝，并且文件里写明「已撤回，仅存档」
    legacy = json.loads((configs / "correction_6ep.json").read_text(encoding="utf-8"))
    assert legacy["status"] == "withdrawn" and "已撤回" in legacy["withdrawn"]["note"]
    _expect_raises(lambda: train.check_protocol(legacy), SystemExit, "旧 6 轮协议")
    tampered = dict(current, epochs=6)
    _expect_raises(lambda: train.check_protocol(tampered), SystemExit, "被改回 6 轮")
    mixed = json.loads(json.dumps(current))
    mixed["mixture"]["mix3d"] = True
    mixed["mixture"]["mix_prob"] = 0.8
    _expect_raises(lambda: train.check_protocol(mixed), SystemExit, "Mix3D 被打开")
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
    # 50 轮真实总步数量级下的端点：仍是 1e-3 → 1e-5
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
    assert torch.count_nonzero(head.last.weight) == 0 and torch.count_nonzero(head.last.bias) == 0
    return count


def check_paired_initialization():
    """P/V 配对初始化：同 seed 构造的指纹相同，换 seed 不同。"""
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
    assert delta_empty is None and index_empty.numel() == 0 and torch.equal(empty, z)
    with torch.no_grad():
        head.last.weight.normal_(0, 0.05)
        head.last.bias.normal_(0, 0.05)
    perturbed, _, index = heads.corrected_scores(z, head, h, aux, mask)
    changed = (perturbed != z).any(-1)
    assert not bool(changed[~mask].any()), "掩码外的点不允许被修正"
    assert bool(changed[mask].any()), "掩码内点应有变化"
    assert torch.equal(index, mask.nonzero(as_tuple=True)[0])
    return {"zero_equivalence": True, "unmasked_unchanged": True, "masked_rows": int(mask.sum())}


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
    sampled_mask = torch.rand(11) < 0.5
    sampled_uv = torch.rand(11, 2)
    inverse = torch.as_tensor([0, 0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10])
    merged = heads.merge_origin(sampled_probability, sampled_feature, sampled_mask,
                                sampled_uv, inverse)
    assert merged["probability"].shape == (len(inverse), 16)
    assert torch.equal(merged["probability"], sampled_probability[inverse])
    assert torch.equal(merged["mask"], sampled_mask[inverse])
    assert torch.equal(merged["uv"], sampled_uv[inverse])
    assert int(merged["feature"].shape[0]) == len(inverse)
    return {"origin_points": int(len(inverse)), "sampled_points": int(len(sampled_mask))}


def check_projection_mask():
    """掩码语义：上游同步后的前视 uv + 3x3 最小原始深度参考 + 0.30 + 0.01*z。"""
    transform = pipeline.LabFrontMask(pixel_window=3, depth_tol_base_m=0.30, depth_tol_slope=0.01)
    height, width = 6, 6
    uv = np.asarray([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0], [2.0, 2.0],
                     [10.0, 2.0], [5.0, 5.0]], dtype=np.float32)
    depth = np.asarray([[5.0], [6.0], [5.2], [-1.0], [2.0], [3.0]], dtype=np.float32)
    visible = np.ones((len(uv), 1), dtype=bool)
    data = {"image": np.zeros((1, height, width, 3), np.uint8),
            "image_coord": uv[:, None, :], "image_mask": visible, "lab_depth": depth}
    result = transform(data)
    keep = result["lab_project_mask"].reshape(-1)
    expected = np.asarray([True, False, True, False, False, True])
    assert np.array_equal(keep, expected), f"掩码不符：{keep} vs {expected}"
    assert np.allclose(result["lab_uv"], uv)
    # 图像水平翻转同步后的镜像 uv：深度参考结构不变，掩码应完全相同
    mirrored = dict(data, image_coord=(width - 1 - uv)[:, None, :].astype(np.float32))
    mirrored_keep = transform(mirrored)["lab_project_mask"].reshape(-1)
    assert np.array_equal(mirrored_keep, expected), mirrored_keep
    # 上游可见掩码为 False 的点必须剔除；缺投影键必须报错
    hidden = dict(data, image_mask=np.zeros((len(uv), 1), dtype=bool))
    assert not bool(transform(hidden)["lab_project_mask"].any())
    _expect_raises(lambda: transform({"image": data["image"], "lab_depth": depth}),
                   ValueError, "缺 image_coord")
    # 视角越界报错
    _expect_raises(lambda: pipeline.LabFrontMask(view=3)(data), ValueError, "视角越界")
    return {"mask": keep.tolist(), "flip_invariant": True}


def check_image_batch():
    """训练批 [B*V,3,H,W] → get_image_feat 需要的 [B,V,3,H,W]（旧实现 batch>1 会错）。"""
    import frozen

    image = torch.zeros(12, 3, 8, 8)
    reshaped = frozen.image_batch(image)
    assert tuple(reshaped.shape) == (12, 1, 3, 8, 8), reshaped.shape
    single = frozen.image_batch(torch.zeros(1, 3, 8, 8))
    assert tuple(single.shape) == (1, 1, 3, 8, 8), single.shape
    five = torch.zeros(2, 1, 3, 8, 8)
    assert tuple(frozen.image_batch(five).shape) == (2, 1, 3, 8, 8)
    _expect_raises(lambda: frozen.image_batch(torch.zeros(12, 3, 8, 8, dtype=torch.uint8)),
                   ValueError, "未归一化的整数图像")
    _expect_raises(lambda: frozen.image_batch(torch.zeros(3, 2, 3, 8, 8)), ValueError,
                   "视角维与协议不一致")
    return {"batch_rows": 12, "shape": list(reshaped.shape)}


def check_augmentation_contract():
    """§6.3：点增强一步不删，Mix3D 必须关；collate 传非零 mix_prob 直接报错。"""
    steps = [{"type": "ImageResize"}, {"type": "RandomRotate", "angle": [-1, 1], "p": 0.5},
             {"type": "RandomScale", "scale": [0.9, 1.1]}, {"type": "RandomFlip", "p": 0.5},
             {"type": "RandomJitter", "sigma": 0.005, "clip": 0.02},
             {"type": "GridSample"}, {"type": "Collect"}]
    record = pipeline.augmentation_record(steps)
    for name in pipeline.AUGMENTATION_STEPS:
        assert name in record, name
    assert pipeline.AUGMENTATION_STEPS == ("RandomRotate", "RandomScale", "RandomFlip",
                                           "RandomJitter")
    _expect_raises(lambda: pipeline.FrontCollator(lambda batch, mix_prob: {}, 0, mix_probability=0.8),
                   ValueError, "Mix3D 未关闭")
    collator = pipeline.FrontCollator(lambda batch, mix_prob: {"mix_prob": mix_prob}, 0)
    assert collator.mix_probability == 0.0
    return {"augmentation_steps": list(pipeline.AUGMENTATION_STEPS), "mix_prob": 0.0}


def check_front_configuration():
    """用桩替换 pointcept：核对 §6.3 的 transform 配置（一步不删、插入位置、键注入）。"""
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
        projection = {"pixel_window": 3, "depth_tol_base_m": 0.30, "depth_tol_slope": 0.01}
        images = [{"type": "ImageResize", "size": [378, 672]},
                  {"type": "ImageColorJitter", "brightness": 0.4},
                  {"type": "ImageRandomHorizontalFlip", "p": 0.5},
                  {"type": "ImageNormalize"}]
        points = [{"type": "RandomRotate", "angle": [-1, 1], "axis": "z",
                   "center": [0, 0, 0], "p": 0.5},
                  {"type": "RandomScale", "scale": [0.9, 1.1]},
                  {"type": "RandomFlip", "p": 0.5},
                  {"type": "RandomJitter", "sigma": 0.005, "clip": 0.02}]
        split = {"transform": [dict(step) for step in images + points] + [
            {"type": "GridSample", "grid_size": 0.05,
             "keys": ("coord", "strength", "segment")},
            {"type": "Collect", "keys": ("coord", "grid_coord", "segment"),
             "feat_keys": ("coord", "strength")}]}
        pipeline.configure_front_data(split, projection, expect_augmentation=True)
        names = [step["type"] for step in split["transform"]]
        assert len(names) == len(images) + len(points) + 3, names      # 只插入 LabFrontMask
        assert names[4] == "LabFrontMask", names                        # 图像步骤之后、点增强之前
        for name in pipeline.AUGMENTATION_STEPS:
            assert name in names, (name, names)
        assert split["_augmentations"]["RandomRotate"]["angle"] == [-1, 1]
        grid = next(step for step in split["transform"] if step["type"] == "GridSample")
        assert set(pipeline.LAB_POINT_KEYS) <= set(grid["keys"]), grid["keys"]
        collect = next(step for step in split["transform"] if step["type"] == "Collect")
        assert set(pipeline.LAB_POINT_KEYS) <= set(collect["keys"]), collect["keys"]

        # 剔除任一 §2.2 点增强 → 报错（§6.3 要求保留）
        broken = {"transform": [dict(step) for step in images]
                  + [dict(step) for step in points if step["type"] != "RandomScale"]
                  + [{"type": "GridSample", "keys": ("coord",)},
                     {"type": "Collect", "keys": ("coord",)}]}
        _expect_raises(lambda: pipeline.configure_front_data(
            broken, projection, expect_augmentation=True), ValueError, "剔除点增强")
        # 缺图像步骤 → 报错
        missing = {"transform": [dict(step) for step in points]
                   + [{"type": "GridSample", "keys": ("coord",)},
                      {"type": "Collect", "keys": ("coord",)}]}
        _expect_raises(lambda: pipeline.configure_front_data(missing, projection),
                       ValueError, "缺图像变换")

        # 测试/验证 split：单次恒等变换（无 TTA）+ voxelize/post_transform 也要带点键
        test = {"transform": [{"type": "ImageResize", "size": [378, 672]},
                              {"type": "Copy", "keys_dict": {"segment": "origin_segment"}},
                              {"type": "GridSample", "grid_size": 0.025,
                               "keys": ("coord", "segment")}],
                "test_mode": True,
                "test_cfg": {"voxelize": {"type": "GridSample", "keys": ("coord",)},
                             "crop": None,
                             "post_transform": [{"type": "ImageNormalize"},
                                                {"type": "ToTensor"},
                                                {"type": "Collect", "keys": ("coord", "index")}],
                             "aug_transform": [[{"type": "RandomScale", "scale": [1, 1]}]]}}
        pipeline.configure_front_data(test, projection, test_mode=True)
        assert test["test_cfg"]["aug_transform"] == [[]], test["test_cfg"]["aug_transform"]
        names = [step["type"] for step in test["transform"]]
        assert names.index("LabFrontMask") == 1, names
        for step in (test["test_cfg"]["voxelize"], test["test_cfg"]["post_transform"][-1]):
            assert set(pipeline.LAB_POINT_KEYS) <= set(step["keys"]), step
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return {"insert_index": 4, "augmentations_kept": True, "keys_injected": True,
            "tta_off": True}


def check_neighbor_mean():
    import frozen

    coord = torch.as_tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.4, 0.0, 0.0],
                             [50.0, 0.0, 0.0]], dtype=torch.float32)
    feature = torch.as_tensor([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [9.0, 0.0]],
                              dtype=torch.float32)
    offsets = torch.as_tensor([4])
    mean = frozen.neighbor_mean(feature, coord, offsets, radius=1.0, k=8)
    assert torch.allclose(mean[0], torch.as_tensor([4.0, 0.0])), mean[0]
    assert torch.allclose(mean[1], torch.as_tensor([3.0, 0.0])), mean[1]
    assert torch.allclose(mean[3], feature[3]), "空邻域必须取 h 本身"
    capped = frozen.neighbor_mean(feature, coord, offsets, radius=1.0, k=1)
    assert torch.allclose(capped[0], torch.as_tensor([3.0, 0.0])), capped[0]
    two_frames = frozen.neighbor_mean(feature, coord, torch.as_tensor([3, 4]),
                                      radius=1.0, k=8)
    assert torch.allclose(two_frames[3], feature[3]), "近邻搜索不允许跨帧"
    return {"radius_rule": True, "empty_uses_self": True, "k_cap": True, "frame_isolation": True}


def check_pca():
    generator = np.random.default_rng(train.PROTOCOL["seed"])
    base = generator.normal(size=(1024, 64)).astype(np.float32)
    data = base @ generator.normal(size=(64, 1024)).astype(np.float32)
    data = data + generator.normal(size=(1024, 1024)).astype(np.float32) * 0.1
    state = pca.fit(data, dims=64)
    assert state["components"].shape == (64, 1024)
    assert state["mean"].shape == (1024,)
    gram = state["components"] @ state["components"].T
    assert np.allclose(gram, np.eye(64), atol=1e-4), "主成分必须正交归一"
    explained = state["explained_variance_ratio"]
    assert 0.0 < float(explained.sum()) <= 1.0 + 1e-6
    assert np.all(np.diff(explained) <= 1e-6), "解释方差必须单调下降"
    projected = pca.transform(state, data[:32])
    mean, components = pca.to_torch(state)
    torch_projected = (torch.as_tensor(data[:32]) - mean) @ components.T
    assert torch.allclose(torch.as_tensor(projected), torch_projected, atol=1e-4)
    variance = projected.var(0)
    assert not np.allclose(variance, 1.0, atol=0.1), "白化会破坏协议口径"
    temporary = HERE / "_smoke_pca.npz"
    try:
        pca.save(temporary, state, frames=8, blocks_per_frame=128, source="smoke")
        loaded = pca.load(temporary, dims=64)
    finally:
        temporary.unlink(missing_ok=True)
    assert np.allclose(loaded["components"], state["components"])
    return {"explained_total": float(explained.sum()), "whiten": bool(state["whiten"])}


def check_block_permutation():
    import evaluate

    token_hw = (2, 2)
    front = torch.arange(4 * 4, dtype=torch.float32).reshape(1, 4, *token_hw)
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
    baseline = np.asarray([1, 2, 3, 5, 2, 1])
    corrected = np.asarray([1, 5, 2, 4, 0, 1])
    target = np.asarray([1, 0, 3, 4, 2, -1])
    measured = heads.correction_counts(baseline, corrected, target)
    assert measured["baseline_wrong_points"] == 2
    assert measured["changed_points"] == 4
    assert measured["corrected_points"] == 1
    assert measured["harmed_points"] == 2
    assert measured["wrong_to_other_wrong_points"] == 1
    assert measured["net_corrected_points"] == -1
    statistics = heads.mask_statistics(np.asarray([True, False, True, True, False, True]), target)
    assert statistics["correctable_points"] == 3
    assert statistics["outside_points"] == 2
    return measured


def check_yaw_conditions():
    """可选偏航 ±3°：只改标定/投影，图像保持 clean。"""
    reader_class = pipeline.FrontFrameReader
    allowed = set(reader_class.IMAGE_CONDITIONS)
    for name in ("clean", "blur", "yaw_m3", "yaw_p3"):
        assert name in allowed, name
    assert reader_class.IMAGE_CONDITIONS["yaw_m3"] == "clean"
    assert reader_class.GEOMETRY_CONDITIONS == {"yaw_m3": "yaw_m3", "yaw_p3": "yaw_p3"}
    config = json.loads((HERE / "configs" / "correction_50ep.json").read_text(encoding="utf-8"))
    assert config["conditions"] == ["clean", "blur", "block_permute"]
    assert config["optional_conditions"] == ["yaw_m3", "yaw_p3"]
    assert config["condition_parameters"]["yaw"]["angles_deg"] == [-3, 3]
    return {"conditions": config["conditions"], "yaw": config["optional_conditions"]}


def main():
    print("== 冻结学生修正头 · 纯 CPU 自检 ==")
    print(f"[协议常量] {check_protocol()}")
    print(f"[调度端点] {check_scheduler()}")
    parameters = check_parameters()
    print(f"[头] 可训练参数 = {parameters}（期望 9296，不变）")
    print(f"[配对初始化] {check_paired_initialization()}")
    print(f"[零等价] {check_zero_output()}")
    print(f"[概率基准] {check_probability_baseline()}")
    print(f"[原始点聚合] {check_aggregation()}")
    print(f"[投影掩码] {check_projection_mask()}")
    print(f"[图像批形状] {check_image_batch()}")
    print(f"[增强/ Mix3D] {check_augmentation_contract()}")
    print(f"[transform 配置] {check_front_configuration()}")
    print(f"[1 m 邻域] {check_neighbor_mean()}")
    print(f"[PCA] {check_pca()}")
    print(f"[块置换] {check_block_permutation()}")
    print(f"[偏航条件] {check_yaw_conditions()}")
    print(f"[改对/改错/净改对] {check_change_counts()}")
    print("全部自检通过（只证明接线与口径，不产生科研结论）")


if __name__ == "__main__":
    main()
