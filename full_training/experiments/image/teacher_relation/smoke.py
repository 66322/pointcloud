"""纯 CPU 自检：数据对齐、Mix3D 索引映射、KL 温度与零关系项、图像口径。

**不产科研结论**，只证明本目录的机械实现是对的（真实 nuScenes/DITR/DINOv2 仍需服务器）：

1. 网格/patch/token/特征维/温度/权重常量与协议一致；`keys` 登记、`reader` 可导入；
2. 块深度分档 + 置换表：只在同档内、无不动点、同档双射、单块档不参与、种子可复现；
3. 点对构建：与逐锚点暴力实现逐项一致（每块最近一点、距离+原点号排序、≤8 块、<2 块丢弃）；
4. Mix3D 映射：两个副本拼接后，用 `slot*2^32+raw_index` + `searchsorted` 还原的行号在
   **含重复帧的槽位**上仍指向同一帧；覆盖率 1.0，同时演示「直接用采样后行号」会串到另一帧；
5. 关系损失：与独立暴力实现的 KL 数值一致；温度用 0.1；同块锚点取均值再对组取均值；
   空候选集合时关系项为 0；T2 用置换后块号、T3 用原位置块号；每类曝光字段齐备；
6. 增强后对齐：GridSample 透传、原始坐标不变、候选全命中、拼批后覆盖率 1.0；
7. collate 校验能挡住「按样本堆叠」；
8. **三组候选集合逐点相同**（T1/T2/T3 用同一 `relation_pairs`）、T2 点级置换无不动点、
   只有一个块的深度档在三组里都不出现（锚点与候选两侧）；
9. **辅助侧图像口径**：图像增强（ImageColorJitter/水平翻转）被数据侧关闭、只留
   ImageResize + ImageNormalize、归一化被固定为预训练值、T1/验证侧剔除全部图像；
10. 教师 token 数与冻结口径（`teacher.describe`），以及解码特征维数不符时报错。

运行：`python experiments/image/teacher_relation/smoke.py`
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import keys
import model as model_lib
import pairs
import pipeline
import record
import setup

PROTOCOL = json.loads((HERE / "configs/teacher_50ep.json").read_text(encoding="utf-8"))
PAIRING = PROTOCOL["pairing"]
CHECKS = []


def check(name):
    def decorator(function):
        CHECKS.append((name, function))
        return function
    return decorator


def synthetic_frame(z_by_block, points_per_block=6, spacing=1.0):
    """造一帧：每个块一个小簇，簇沿 x 排开；标签按块奇偶给两类。"""
    origin, raw, block, depth, label = [], [], [], [], []
    for block_id, z in enumerate(z_by_block):
        for position in range(points_per_block):
            origin.append([block_id * spacing + 0.01 * position, 0.01 * position, 0.0])
            raw.append(len(raw))
            block.append(block_id)
            depth.append(z)
            label.append(block_id % 2)
    frame = {"origin_xyz": np.asarray(origin, dtype=np.float64),
             "raw_index": np.asarray(raw, dtype=np.int64),
             "block": np.asarray(block, dtype=np.int64),
             "visible": np.ones(len(raw), dtype=bool),
             "depth": np.asarray(depth, dtype=np.float64),
             "label": np.asarray(label, dtype=np.int64)}
    return frame


@check("1 常量与协议一致（网格/token/特征维/温度/权重）")
def check_constants():
    import reader

    reader.check_grid(PROTOCOL)
    assert PROTOCOL["teacher"]["tokens"] == 27 * 48
    assert PROTOCOL["teacher"]["grid"] == [27, 48] and PROTOCOL["teacher"]["patch"] == 14
    assert PROTOCOL["teacher"]["channels"] == 1024
    assert PROTOCOL["teacher"]["camera"] == "CAM_FRONT"
    assert PROTOCOL["teacher"]["frozen"] is True
    assert PROTOCOL["teacher"]["persist_features"] is False
    assert PROTOCOL["loss"]["temperature"] == 0.1 and PROTOCOL["loss"]["relation"] == 0.1
    assert model_lib.FEATURE_DIMS == 64 == PROTOCOL["loss"]["student_feature_dims"]
    assert abs(PROTOCOL["block_lr_ratio"] - 0.0002 / 0.002) < 1e-12
    assert PROTOCOL["optimizer"]["weight_decay"] == PROTOCOL["weight_decay"] == 0.005
    assert PROTOCOL["loss"]["ce"] == 1.0 and PROTOCOL["loss"]["lovasz"] == 1.0
    for key in ("epochs", "plan_epochs", "batch_size", "seed", "max_lr", "block_lr_ratio",
                "mix_prob", "workers", "prefetch_factor", "flash_attention",
                "validation_frames", "scheduler", "pairing", "teacher", "augmentation"):
        assert key in PROTOCOL, f"协议缺少 train/setup 需要的键 {key}"
    registered = keys.describe()
    assert set(registered) == set(keys.POINT_KEYS)
    print(f"   网格 27x48/patch 14/token {PROTOCOL['teacher']['tokens']}、特征 64 维、"
          f"温度 {PROTOCOL['loss']['temperature']}、关系权重 {PROTOCOL['loss']['relation']}、"
          f"block 比率 {PROTOCOL['block_lr_ratio']}、lab_ 键 {len(registered)} 个")


@check("2 深度分档 + T2 置换表")
def check_permutation():
    frame = synthetic_frame([3.0, 3.2, 6.5, 7.0, 30.0, 8.0])
    qualified = frame["visible"] & (frame["block"] >= 0) & (frame["label"] >= 0)
    bins, size = pairs.block_depth_bins(frame["block"], frame["depth"], qualified,
                                        bin_m=PAIRING["depth_bin_m"])
    mapping = pairs.block_permutation(bins, size, seed=pairs.sample_seed(1, 2, 3))
    assert size[4] == 1 and mapping[4] == -1, "单块档必须不参与置换"
    for bin_id in np.unique(bins[size >= 2]):
        group = np.flatnonzero(bins == bin_id)
        assert np.array_equal(np.sort(mapping[group]), np.sort(group)), "同档内必须是双射"
        assert not (mapping[group] == group).any(), "不能有原地映射"
    same = pairs.block_permutation(bins, size, seed=pairs.sample_seed(1, 2, 3))
    other = pairs.block_permutation(bins, size, seed=pairs.sample_seed(1, 2, 4))
    assert np.array_equal(mapping, same), "置换必须由 (帧, 轮次, 配对种子) 唯一确定"
    assert not np.array_equal(mapping, other), "换种子应换置换"
    print(f"   分档 {bins.tolist()} 档大小 {size.tolist()} 映射 {mapping.tolist()}")


@check("3 点对构建与暴力实现一致")
def check_candidates():
    frame = synthetic_frame([3.0, 3.2, 6.5, 7.0, 30.0, 8.0], points_per_block=8, spacing=1.0)
    block_t2, cand_index, cand_valid, stats = pairs.build(
        frame, seed=pairs.sample_seed(9, 9, 9), pairing=PAIRING, classes=16)
    expected = reference_candidates(frame, PAIRING)
    found = {}
    for row in range(len(frame["raw_index"])):
        order = np.flatnonzero(cand_valid[row])
        if len(order):
            found[int(frame["raw_index"][row])] = [int(cand_index[row, column]) for column in order]
    assert set(found) == set(expected), f"锚点集合不一致：{sorted(found)} vs {sorted(expected)}"
    for row, values in expected.items():
        assert found[row] == values, f"锚点 {row} 候选不一致：{found[row]} vs {values}"
    assert max(len(values) for values in found.values()) <= PAIRING["max_blocks"]
    assert (block_t2[frame["block"] == 4] == -1).all(), "单块档的点不能进 T2"
    print(f"   锚点 {len(found)} 个、配对 {stats['pairs']} 条、候选数 "
          f"{[len(value) for value in found.values()]}")


def reference_candidates(frame, pairing):
    """逐锚点暴力实现（独立于 pairs.py 的向量化写法）。"""
    origin = frame["origin_xyz"]
    raw = frame["raw_index"]
    block = frame["block"]
    label = frame["label"]
    qualified = frame["visible"] & (block >= 0) & (label >= 0)
    bins, size = pairs.block_depth_bins(block, frame["depth"], qualified,
                                        bin_m=pairing["depth_bin_m"])
    usable = np.flatnonzero(qualified & (size[np.maximum(block, 0)] >= 2))
    output = {}
    for anchor in usable:
        best = {}
        for candidate in usable:
            if candidate == anchor or block[candidate] == block[anchor]:
                continue
            distance = float(np.linalg.norm(origin[candidate] - origin[anchor]))
            if distance > pairing["radius_m"]:
                continue
            previous = best.get(int(block[candidate]))
            key = (distance, int(raw[candidate]))
            if previous is None or key < previous:
                best[int(block[candidate])] = key
        ordered = sorted(best.values())
        if len(ordered) >= pairing["min_blocks"]:
            output[int(raw[anchor])] = [value[1] for value in ordered[:pairing["max_blocks"]]]
    return output


def two_sample_batch():
    """两帧、各 8 点，候选表写成「每点至多 2 个候选」。"""
    frames = []
    for sample in range(2):
        raw = np.arange(8, dtype=np.int64) + sample * 0
        cand = np.zeros((8, 2), dtype=np.int32)
        valid = np.zeros((8, 2), dtype=bool)
        block = np.zeros(8, dtype=np.int64)
        block_t2 = np.zeros(8, dtype=np.int64)
        depth = np.zeros(8, dtype=np.float64)
        visible = np.ones(8, dtype=bool)
        for row in range(4):
            cand[row, 0] = row + 4
            cand[row, 1] = (row + 1) % 4
            valid[row] = True
            block[row] = 10 + sample                # 同帧两块，不同样本不同块号
            block_t2[row] = 20 + sample
            depth[row] = 6.0 + row
        for row in range(4, 8):
            block[row] = 11 + sample
            block_t2[row] = 21 + sample
            depth[row] = 7.0
        frames.append({"raw_index": raw, "cand_index": cand, "cand_valid": valid,
                       "block": block, "block_t2": block_t2, "depth": depth,
                       "visible": visible, "label": np.zeros(8, dtype=np.int64)})
    return frames


@check("4 Mix3D 槽位映射（含重复帧）")
def check_mix3d_mapping():
    frames = two_sample_batch()
    # Mix3D：batch 与自身的一个排列拼接 → 槽位 [s0, s1, s1, s0]（第二半是排列后的副本）
    order = [0, 1, 1, 0]
    pieces = [frames[index] for index in order]
    sizes = [len(piece["raw_index"]) for piece in pieces]
    offset = torch.tensor(np.cumsum(sizes), dtype=torch.int64)
    concat = {name: np.concatenate([piece[name] for piece in pieces])
              for name in ("raw_index", "cand_index", "cand_valid", "block", "block_t2",
                           "depth", "visible", "label")}
    raw = torch.from_numpy(concat["raw_index"])
    slots = model_lib.frame_slots(offset, len(raw))
    assert slots.tolist() == [0] * 8 + [1] * 8 + [2] * 8 + [3] * 8
    keys = model_lib.point_keys(slots, raw)
    assert len(torch.unique(keys)) == len(keys), "64 位键必须在整批唯一"

    cand_index = torch.from_numpy(concat["cand_index"].astype(np.int64))
    cand_valid = torch.from_numpy(concat["cand_valid"])
    rows, found = model_lib.map_rows(
        model_lib.point_keys(slots.unsqueeze(1).expand_as(cand_index), cand_index), keys)
    assert bool(found[cand_valid].all()), "所有候选都必须命中（覆盖率 1.0）"
    coverage = float(found[cand_valid].float().mean())
    assert coverage == 1.0, f"Mix3D 拼接后 raw-index→行号映射覆盖率必须 = 1.0，实际 {coverage}"
    assert bool((slots[rows] == slots.unsqueeze(1).expand_as(cand_valid))[cand_valid].all()), \
        "候选必须落在同一帧槽位"

    # 学生特征按 (槽位, 原点号) 编码：映射取回的特征必须等于「按槽位直接算」的特征
    feature = (slots.float() * 100 + raw.float()).unsqueeze(1).repeat(1, 4)
    gathered = feature[rows]
    direct = (slots.unsqueeze(1).expand_as(cand_valid).float() * 100
              + cand_index.float()).unsqueeze(-1).repeat(1, 1, 4)
    assert torch.allclose(gathered, direct), "按 slot+raw_index 还原的行号取错帧"

    # 对照：把「采样后行号」当跨样本索引会串帧（同一 raw_index 在别的槽位也存在）
    naive = feature[cand_index]
    assert not torch.allclose(naive[cand_valid], direct[cand_valid]), \
        "本用例应能演示朴素行号会串帧（否则用例无效）"
    print(f"   键 {len(keys)} 个唯一、候选命中率 {coverage:.3f}、朴素行号会串到另一帧")


@check("5 关系损失：KL 数值、温度、分组平均、零关系项、T2/T3 差异")
def check_relation_loss():
    temperature = PROTOCOL["loss"]["temperature"]
    blocks_per_frame = PROTOCOL["teacher"]["tokens"]
    torch.manual_seed(7)
    frame = synthetic_frame([3.0, 3.2, 6.5, 7.0, 30.0, 8.0], points_per_block=5, spacing=1.0)
    block_t2, cand_index, cand_valid, _ = pairs.build(
        frame, seed=pairs.sample_seed(5, 5, 5), pairing=PAIRING, classes=16)
    count = len(frame["raw_index"])
    offset = torch.tensor([count], dtype=torch.int64)
    data = {"offset": offset,
            "lab_raw_index": torch.from_numpy(frame["raw_index"].astype(np.int32)),
            "lab_cand_index": torch.from_numpy(cand_index.astype(np.int32)),
            "lab_cand_valid": torch.from_numpy(cand_valid),
            "lab_block": torch.from_numpy(frame["block"].astype(np.int32)),
            "lab_block_t2": torch.from_numpy(block_t2),
            "lab_visible": torch.from_numpy(frame["visible"]),
            "segment": torch.from_numpy(frame["label"].astype(np.int64)),
            "coord": torch.zeros((count, 3))}
    feature = torch.randn(count, model_lib.FEATURE_DIMS, requires_grad=True)
    blocks = torch.nn.functional.normalize(torch.randn(1, blocks_per_frame, 16), dim=-1)

    for method in ("t1", "t2", "t3"):
        result = model_lib.relation_loss(
            feature, data, method=method, blocks=blocks if method != "t1" else None,
            temperature=temperature, min_blocks=PAIRING["min_blocks"],
            max_blocks=cand_index.shape[1], blocks_per_frame=blocks_per_frame)
        reference = reference_relation(feature, data, method, blocks, temperature,
                                       PAIRING["min_blocks"])
        assert abs(float(result["loss"]) - reference) < 2e-5, \
            f"{method} KL 与暴力实现不一致：{float(result['loss'])} vs {reference}"
        assert result["anchors"] > 0 and result["mapping_coverage"] == 1.0
        assert len(result["class_exposure"]) == record.CLASSES
        assert sum(result["anchor_class_exposure"]) == result["anchors"], \
            "每个有效锚点都应带一个类别（每类曝光口径）"
        print(f"   {method}: KL={float(result['loss']):.6f} anchors={result['anchors']} "
              f"pairs={result['pairs']} 熵={result['target_entropy']:.4f} "
              f"候选均值={result['candidates_mean']:.2f}")

    # 温度确实参与：换温度损失必须变
    warmer = model_lib.relation_loss(feature, data, method="t1", blocks=None,
                                     temperature=0.5, min_blocks=2,
                                     max_blocks=cand_index.shape[1],
                                     blocks_per_frame=blocks_per_frame)
    colder = model_lib.relation_loss(feature, data, method="t1", blocks=None,
                                     temperature=0.1, min_blocks=2,
                                     max_blocks=cand_index.shape[1],
                                     blocks_per_frame=blocks_per_frame)
    assert abs(float(warmer["loss"]) - float(colder["loss"])) > 1e-6, "温度应改变 KL"

    # 空候选集合 → 关系项恰为 0 且与计算图相连（可用于反传）
    empty = dict(data, lab_cand_valid=torch.zeros_like(data["lab_cand_valid"]))
    zero = model_lib.relation_loss(feature, empty, method="t1", blocks=None,
                                   temperature=temperature, min_blocks=2,
                                   max_blocks=cand_index.shape[1],
                                   blocks_per_frame=blocks_per_frame)
    assert float(zero["loss"]) == 0.0 and zero["anchors"] == 0
    zero["loss"].backward()
    assert feature.grad is not None and bool(torch.isfinite(feature.grad).all())
    feature.grad = None
    feature.requires_grad_(False)

    # 同块锚点取均值、再对组取均值：专门造一个两组锚点数 3:1 的用例
    uneven = {"offset": torch.tensor([6], dtype=torch.int64),
              "lab_raw_index": torch.arange(6, dtype=torch.int32),
              "lab_cand_index": torch.tensor([[4, 5], [4, 5], [4, 5], [4, 5],
                                              [0, 0], [0, 0]], dtype=torch.int32),
              "lab_cand_valid": torch.tensor([[1, 1], [1, 1], [1, 1], [1, 1],
                                              [0, 0], [0, 0]], dtype=torch.bool),
              "lab_block": torch.tensor([10, 10, 10, 20, 30, 30], dtype=torch.int32),
              "lab_block_t2": torch.tensor([11, 11, 11, 21, 31, 31], dtype=torch.int32),
              "lab_visible": torch.ones(6, dtype=torch.bool),
              "segment": torch.tensor([0, 0, 1, 1, 0, 1], dtype=torch.int64),
              "coord": torch.zeros(6, 3)}
    uneven_feature = torch.randn(6, model_lib.FEATURE_DIMS)
    result = model_lib.relation_loss(uneven_feature, uneven, method="t1", blocks=None,
                                     temperature=temperature, min_blocks=2, max_blocks=2,
                                     blocks_per_frame=blocks_per_frame)
    per_anchor, groups = reference_per_anchor(uneven_feature, uneven, "t1", None,
                                              temperature, 2, with_groups=True)
    mean_of_groups = mean_of_group_means(per_anchor, groups)
    sizes = [groups.count(group) for group in sorted(set(groups))]
    assert sizes == [3, 1], f"用例应形成 3:1 的分组，实际 {sizes}"
    assert abs(mean_of_groups - float(result["loss"])) < 2e-6, "分组均值口径不一致"
    assert abs(float(per_anchor.mean()) - mean_of_groups) > 1e-6, "用例未体现均值口径差异"
    print(f"   分组锚点数 {sizes}：组均值={mean_of_groups:.6f} "
          f"锚点均值={float(per_anchor.mean()):.6f}（前者才是本实验口径）")

    # 解码特征维数不符时必须报错（协议是 64 维）
    try:
        model_lib.relation_loss(torch.randn(count, 72), data, method="t1", blocks=None,
                                temperature=temperature, min_blocks=2,
                                max_blocks=cand_index.shape[1],
                                blocks_per_frame=blocks_per_frame)
    except RuntimeError as error:
        assert "解码特征维数" in str(error)
    else:
        raise AssertionError("非 64 维解码特征应直接报错")

    # T2 用置换块号：把 T2 的块号换成原块号后目标应变（否则置换没有生效）
    swapped = dict(data, lab_block_t2=data["lab_block"])
    left = model_lib.relation_loss(feature, data, method="t2", blocks=blocks,
                                   temperature=temperature, min_blocks=2,
                                   max_blocks=cand_index.shape[1],
                                   blocks_per_frame=blocks_per_frame)
    right = model_lib.relation_loss(feature, swapped, method="t2", blocks=blocks,
                                    temperature=temperature, min_blocks=2,
                                    max_blocks=cand_index.shape[1],
                                    blocks_per_frame=blocks_per_frame)
    assert abs(float(left["loss"]) - float(right["loss"])) > 1e-9, \
        "T2 目标必须来自置换后的块号"
    print("   T2 目标随置换块号改变；T1 目标为 0/1 且不回传梯度")


def reference_relation(feature, data, method, blocks, temperature, min_blocks):
    """独立暴力实现：逐锚点算 KL(q||p)，同块均值，再对组均值。"""
    values, groups = reference_per_anchor(feature, data, method, blocks, temperature,
                                          min_blocks, with_groups=True)
    return mean_of_group_means(values, groups)


def mean_of_group_means(values, groups):
    """同块锚点先取均值，再对组取（未加权的）平均。"""
    if len(values) == 0:
        return 0.0
    sums, counts = {}, {}
    for value, group in zip(values.tolist(), groups):
        sums[group] = sums.get(group, 0.0) + value
        counts[group] = counts.get(group, 0) + 1
    return float(np.mean([sums[group] / counts[group] for group in sums]))


def reference_per_anchor(feature, data, method, blocks, temperature, min_blocks,
                         with_groups=False):
    student = torch.nn.functional.normalize(feature[:, -64:].float(), dim=-1)
    raw = data["lab_raw_index"].long()
    slot = model_lib.frame_slots(data["offset"].long(), len(raw))
    keys = model_lib.point_keys(slot, raw)
    index = {int(key): row for row, key in enumerate(keys)}
    cand_index = data["lab_cand_index"].long()
    cand_valid = data["lab_cand_valid"].bool()
    blocks_per_frame = blocks.shape[1] if blocks is not None else 0
    target_block = (data["lab_block_t2"] if method == "t2" else data["lab_block"]).long()
    labels = data["segment"].long()
    values, groups = [], []
    for row in range(len(raw)):
        kept = [column for column in range(cand_index.shape[1]) if bool(cand_valid[row, column])]
        if len(kept) < min_blocks:
            continue
        rows = [index[int(model_lib.point_keys(slot[row], cand_index[row, column]))]
                for column in kept]
        left = student[row]
        cosine = torch.tensor([float((left * student[target]).sum()) for target in rows])
        if method == "t1":
            target = torch.tensor([1.0 if int(labels[target]) == int(labels[row]) else 0.0
                                   for target in rows])
        else:
            anchor_block = int(target_block[row])
            reference = blocks[slot[row], anchor_block]
            target = torch.tensor([float((reference * blocks[slot[row],
                                                             int(target_block[entry])]).sum())
                                   for entry in rows])
        log_p = torch.log_softmax(cosine / temperature, dim=-1)
        log_q = torch.log_softmax(target / temperature, dim=-1)
        values.append(float((log_q.exp() * (log_q - log_p)).sum()))
        groups.append(int(model_lib.point_keys(slot[row], target_block[row])))
    values = torch.tensor(values)
    return (values, groups) if with_groups else values


@check("6 增强后对齐：GridSample 透传 + 原始坐标不变 + 候选全命中")
def check_finalize_alignment():
    """模拟「旋转/缩放 → 网格采样」后调用 finalize_sample，再拼批验证映射覆盖率。"""
    generator = np.random.default_rng(0)
    angle = 0.7
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                         [np.sin(angle), np.cos(angle), 0.0],
                         [0.0, 0.0, 1.0]])
    pieces = []
    for _ in range(2):
        base = generator.normal(size=(30, 3)) * 0.3
        original = np.concatenate((base, base), axis=0)     # 故意让一半点落在同一体素里
        count = len(original)
        block = generator.integers(0, 5, size=count).astype(np.int64)
        sample = {"coord": original.copy(),
                  "segment": generator.integers(0, 3, size=count).astype(np.int64),
                  "lab_raw_index": np.arange(count, dtype=np.int32),
                  "lab_block": block.astype(np.int32),
                  "lab_visible": np.ones(count, dtype=bool),
                  "lab_depth": (6.0 + generator.random(count) * 3.0).astype(np.float32),
                  "lab_origin_xyz": original.astype(np.float32)}
        # 模拟三维增强 + 5 cm 网格采样：坐标被旋转/缩放，并按体素保留代表点（升序索引）
        moved = (original * 1.1) @ rotation.T
        _, keep = np.unique(np.floor(moved / 0.05), axis=0, return_index=True)
        keep = np.sort(keep)
        assert len(keep) < count, "该用例应真的发生网格下采样"
        transformed = {}
        for key, value in sample.items():
            transformed[key] = value[keep]
        transformed["coord"] = moved[keep]        # 增强后的坐标（lab_origin_xyz 仍是原始坐标）
        assert (transformed["coord"] != original[keep]).any(), "增强应真的改变了坐标"
        assert np.array_equal(transformed["lab_origin_xyz"], original[keep].astype(np.float32)), \
            "lab_origin_xyz 必须是未增强坐标"
        for key in keys.RAW_POINT_KEYS:
            assert len(transformed[key]) == len(keep), f"{key} 没有被采样索引同步保留"
        data, stats = pipeline.finalize_sample(
            transformed, seed=pairs.sample_seed(3, 1, len(pieces)), pairing=PAIRING, classes=16)
        assert stats["anchors"] > 0, "该用例应至少产生一个锚点"
        kept_raw = set(int(value) for value in data["lab_raw_index"])
        candidates = data["lab_cand_index"][data["lab_cand_valid"]]
        assert set(int(value) for value in candidates) <= kept_raw, "候选必须是保留下来的点"
        assert int(data["lab_block_t2"].max()) >= 0 and int(data["lab_block_t2"].min()) >= -1
        pieces.append({"data": data, "coord": transformed["coord"]})

    # 模拟上游 collate：按点拼接 + 前缀和 offset（无 Mix3D）
    collated = {"coord": torch.from_numpy(np.concatenate([piece["coord"] for piece in pieces]))}
    sizes = [len(piece["data"]["coord"]) for piece in pieces]
    collated["offset"] = torch.tensor(np.cumsum(sizes), dtype=torch.int32)
    for key in keys.POINT_KEYS:
        collated[key] = torch.cat([torch.as_tensor(piece["data"][key]) for piece in pieces])
    collated["segment"] = torch.cat([torch.as_tensor(piece["data"]["segment"]) for piece in pieces])
    pipeline.check_collated(collated)
    result = model_lib.relation_loss(
        torch.randn(len(collated["coord"]), model_lib.FEATURE_DIMS), collated, method="t1",
        blocks=None,
        temperature=PROTOCOL["loss"]["temperature"], min_blocks=2, max_blocks=8,
        blocks_per_frame=PROTOCOL["teacher"]["tokens"])
    assert result["mapping_coverage"] == 1.0, "拼接后候选必须 100% 命中"
    assert result["anchors"] > 0
    print(f"   采样后点数 {sizes}、拼接后锚点 {result['anchors']}、"
          f"映射覆盖率 {result['mapping_coverage']:.3f}")


@check("7 collate 校验能挡住按样本堆叠")
def check_collate_guard():
    count = 12
    good = {"coord": torch.zeros(count, 3)}
    for key in keys.POINT_KEYS:
        shape = (count, 8) if key.startswith("lab_cand") else (
            (count, 3) if key == "lab_origin_xyz" else (count,))
        good[key] = torch.zeros(*shape)
    pipeline.check_collated(good)
    bad = dict(good, lab_visible=torch.zeros(2, count // 2, dtype=torch.bool))
    try:
        pipeline.check_collated(bad)
    except RuntimeError as error:
        assert "待核对项 A" in str(error)
        print("   按样本堆叠的 lab_ 键会立刻报错（不会静默串味）")
        return
    raise AssertionError("check_collated 应拒绝按样本堆叠的 lab_ 键")


def relation_batch():
    """一帧、含「单块深度档」的批内字段（用于三组候选集合一致性检查）。"""
    frame = synthetic_frame([3.0, 3.2, 40.0, 6.5, 7.0, 8.0], points_per_block=6, spacing=1.0)
    block_t2, cand_index, cand_valid, _ = pairs.build(
        frame, seed=pairs.sample_seed(11, 7, 3), pairing=PAIRING, classes=16)
    count = len(frame["raw_index"])
    return frame, block_t2, cand_index, cand_valid, {
        "offset": torch.tensor([count], dtype=torch.int64),
        "lab_raw_index": torch.from_numpy(frame["raw_index"].astype(np.int32)),
        "lab_cand_index": torch.from_numpy(cand_index.astype(np.int32)),
        "lab_cand_valid": torch.from_numpy(cand_valid),
        "lab_block": torch.from_numpy(frame["block"].astype(np.int32)),
        "lab_block_t2": torch.from_numpy(block_t2),
        "lab_visible": torch.from_numpy(frame["visible"]),
        "segment": torch.from_numpy(frame["label"].astype(np.int64)),
        "coord": torch.zeros((count, 3)),
    }


@check("8 三组候选集合逐点相同 + T2 无不动点 + 单块档排除")
def check_identical_candidates():
    frame, block_t2, cand_index, cand_valid, data = relation_batch()
    singleton = frame["visible"] & (frame["block"] >= 0) & (block_t2 < 0)
    assert singleton.any(), "用例应包含「只有一个块的深度档」的点"

    usable = block_t2 >= 0
    assert not (block_t2[usable] == frame["block"][usable]).any(), "T2 置换不能有不动点"

    sets = {}
    for method in ("t1", "t2", "t3"):
        result = model_lib.relation_pairs(data, method=method,
                                          max_blocks=PAIRING["max_blocks"],
                                          min_blocks=PAIRING["min_blocks"])
        anchors, rows, valid = result["anchor_rows"], result["rows"], result["valid"]
        assert len(anchors) > 0, f"{method} 应有有效锚点"
        block_ids = result["block_ids"]
        assert bool((block_ids[anchors] >= 0).all()), f"{method} 锚点块号必须有效"
        assert bool((block_ids[rows][valid] >= 0).all()), f"{method} 候选块号必须有效"
        assert not singleton[anchors.numpy()].any(), f"{method} 单块档的点不能做锚点"
        assert not singleton[rows[valid].numpy()].any(), f"{method} 单块档的点不能做候选"
        sets[method] = (anchors.tolist(), rows.tolist(), valid.tolist())
    assert sets["t1"] == sets["t2"] == sets["t3"], \
        "T1/T2/T3 的（锚点, 候选行号, 候选掩码）必须逐点相同"
    print(f"   单块档点 {int(singleton.sum())} 个被三组共同排除；三组点对一致："
          f"锚点 {len(sets['t1'][0])} 个、候选 {sum(sum(row) for row in sets['t1'][2])} 条")


class Box(dict):
    """最小属性访问包装（只给 configure_data 的 data.train/data.test 用）。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self[name] = value


def box(value):
    """把嵌套 dict 递归包成 Box（模拟上游 ConfigDict 的属性访问）。"""
    if isinstance(value, dict):
        return Box({key: box(item) for key, item in value.items()})
    if isinstance(value, list):
        return [box(item) for item in value]
    return value


def image_split(mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375)):
    """模拟 DITR 图像配置的 train split（点侧增强 + 图像增强 + 采样/收集）。"""
    return {
        "with_images": True,
        "transform": [
            {"type": "RandomRotate", "angle": [-3.141592653589793, 3.141592653589793],
             "axis": "z", "p": 0.5, "keys": ("coord", "segment")},
            {"type": "RandomScale", "scale": [0.9, 1.1], "keys": ("coord", "segment")},
            {"type": "RandomFlip", "p": 0.5, "keys": ("coord", "segment")},
            {"type": "ImageResize", "size": [378, 672], "keys": ("image", "image_coord")},
            {"type": "ImageColorJitter", "brightness": 0.4, "contrast": 0.4,
             "saturation": 0.2, "hue": 0.1, "p": 0.5, "keys": ("image",)},
            {"type": "ImageRandomHorizontalFlip", "p": 0.5,
             "keys": ("image", "image_coord")},
            {"type": "ImageNormalize", "mean": list(mean), "std": list(std),
             "keys": ("image",)},
            {"type": "GridSample", "grid_size": 0.05,
             "keys": ("coord", "grid_coord", "segment")},
            {"type": "Collect", "keys": ("coord", "grid_coord", "feat", "segment", "offset",
                                         "image", "image_coord")},
        ],
    }


@check("9 辅助侧图像增强关闭 + 预训练归一化 + T1/验证纯点")
def check_auxiliary_image():
    split = image_split()
    audit = setup.configure_auxiliary_image(split, PROTOCOL)
    types = [step["type"] for step in split["transform"]]
    assert "ImageColorJitter" not in types and "ImageRandomHorizontalFlip" not in types, \
        "图像增强必须在数据侧关闭"
    assert audit["removed"] == ["ImageColorJitter", "ImageRandomHorizontalFlip"], audit
    assert audit["kept"] == ["ImageResize", "ImageNormalize"], audit
    assert audit["augmentation_applied"] is False
    assert split["with_images"] is True, "T2/T3 仍要把前视图读进来给教师"
    normalization = audit["normalization"]
    assert normalization["changed"] is False, "DITR 的 ImageNormalize 已是预训练口径"
    assert normalization["effective"]["mean"] == [123.675, 116.28, 103.53]
    assert any(step["type"] == "ImageNormalize"
               and list(step["mean"]) == normalization["effective"]["mean"]
               for step in split["transform"]), "实际生效的 mean 必须写回上游变换"

    # 与预训练口径不同的配置会被改写并记录（0–1 尺度配置按 /255 换算）
    wrong = image_split(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    audit = setup.configure_auxiliary_image(wrong, PROTOCOL)
    normalization = audit["normalization"]
    assert normalization["changed"] is True and normalization["effective"]["scale"] == 1
    assert abs(normalization["effective"]["mean"][0] - 123.675 / 255) < 1e-9

    # T1：训练集纯点（不读图像像素），点侧增强原样保留
    t1_split = image_split()
    setup.configure_point_only(t1_split)
    assert t1_split["with_images"] is False
    assert [step["type"] for step in t1_split["transform"]] == [
        "RandomRotate", "RandomScale", "RandomFlip", "GridSample", "Collect"], \
        "T1 训练集应剔除全部 Image* 变换、点侧增强原样保留"
    collected = next(step for step in t1_split["transform"] if step["type"] == "Collect")
    assert not [key for key in collected["keys"] if key.startswith("image")], \
        "T1 训练集不应收集 image* 键"

    # 验证/终评：纯点（含 test_cfg 的分片链路）
    test_split = {
        "with_images": True,
        "transform": [{"type": "Collect", "keys": ("coord", "feat", "image")}],
        "test_cfg": {
            "aug_transform": [[{"type": "ImageRandomHorizontalFlip", "p": 0.5}]],
            "voxelize": {"type": "GridSample", "grid_size": 0.05,
                         "keys": ("coord", "grid_coord", "segment", "image")},
            "post_transform": [{"type": "ImageResize", "size": [378, 672]},
                               {"type": "ImageNormalize", "mean": [1, 2, 3]},
                               {"type": "Collect", "keys": ("coord", "feat", "image")}],
        },
    }
    data_cfg = Box(data=box({"train": image_split(), "test": test_split}))
    audit = setup.configure_data(data_cfg, PROTOCOL, method="t3")
    assert audit["augmentation_applied"] is False
    assert data_cfg.data.test["with_images"] is False
    assert data_cfg.data.test["test_cfg"]["aug_transform"] == [[]], "验证用单次恒等变换"
    for step in [*data_cfg.data.test["transform"],
                 *data_cfg.data.test["test_cfg"]["post_transform"]]:
        assert not step["type"].startswith("Image"), "验证链路不应再解图像"
        if "keys" in step:
            assert not [key for key in step["keys"] if key.startswith("image")], \
                "验证链路不应收集 image* 键"
    print("   图像增强已关（移除 ImageColorJitter/水平翻转）、只留 ImageResize+预训练归一化；"
          "T1 与验证链路纯点")


@check("10 教师口径（1296 token / 冻结 / 不落盘）")
def check_teacher_describe():
    described = __import__("teacher").describe(PROTOCOL)
    assert described["tokens"] == 1296 == 27 * 48
    assert described["channels"] == 1024 and described["patch"] == 14
    assert described["input_hw"] == [378, 672] and described["grid"] == [27, 48]
    assert described["camera"] == "CAM_FRONT"
    assert described["frozen"] is True and described["requires_grad"] is False
    assert described["persist_features"] is False
    assert described["t1_reads_images"] is False
    assert described["normalization"]["mean"] == [123.675, 116.28, 103.53]
    print(f"   教师 {described['model']}：{described['tokens']} token / "
          f"{described['channels']} 通道、冻结、特征不落盘、只有 {described['camera']}")


def main():
    if hasattr(sys.stdout, "reconfigure"):     # Windows 控制台默认 GBK，避免 print 崩溃
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    failures = 0
    for name, function in CHECKS:
        print(f"[检查] {name}")
        try:
            function()
        except AssertionError as error:
            failures += 1
            print(f"   [失败] {error}")
        else:
            print("   [通过]")
    print(f"\n合计 {len(CHECKS)} 项，失败 {failures} 项")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
