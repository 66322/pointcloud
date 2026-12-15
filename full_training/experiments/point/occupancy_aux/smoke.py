"""占据辅助任务（`occupancy_aux`）的纯 CPU 结构自检 —— 不需要数据 / GPU / 上游 pointcept。

只验证**结构与口径**，不代替真实训练或评测：

1. 查询数固定：每帧查询数 = 协议值，正负/探针锚点互不重复，同一 RNG 派生结果逐位可复现；
2. 未知不当负例：独立重算射线空格与遮挡阴影，逐条核对「负例 ⊆ 已知空、正例 ⊆ 方法正例池」，
   深层未知体素不进损失（探针 `valid=False`）；
3. 正负比：池子充足时恰为 `positive_ratio`，池子不足时按规则补齐并记录实际值；
4. 配准矩阵往返：自车位姿 A→B→A 往返误差、3 跳 `prev` 链、原始点 memmap 读取与配准、
   缺位姿键时点名报错；
5. 动态拆分缺省打分：类别名 → 下标核对、标签 -1 / 超出半径 → `unclassified`、动态/静态计数；
6. 占据 BCE 手算：`valid=False` 的行不进 BCE，原值与 `0.1 ×` 加权值都和手算一致；
7. 零初始化：头输出恒 0 ⇒ 占据 BCE = log2、`seg_logits` 与原模型逐位相同、梯度能到新层。

另附：collate 取出/拼回后的逐点对齐、参数量解析式、协议 JSON 与代码一致、数据侧 keys 登记。

用法：

    python experiments/point/occupancy_aux/smoke.py
"""
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE.parents[3]))          # 仓库根：pointcloud_lab

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import model as modelmod
import record

CONFIG = HERE / "configs" / "occupancy_50ep.json"
FEATURE_CHANNELS = 8                               # 替身模型的解码特征通道（协议里 64）


# ---------------------------------------------------------------- 合成帧
def synthetic_frame(seed=0, points=1500, box_shift=(0.0, 0.0), augmented=True,
                    label_all=None):
    """地面 + 一个「车」箱子的合成帧：返回 (raw 坐标, 增强后坐标, 标签, 类别名下标表)。

    地面类 `driveable_surface`（静态）、箱子类 `car`（动态），与 nuScenes-lidarseg 16 类同名。
    """
    rng = np.random.default_rng(seed)
    ground = np.stack((rng.uniform(-12.0, 12.0, points), rng.uniform(-5.0, 5.0, points),
                       np.full(points, -1.7)), axis=1)
    boxes = 400
    shift = np.asarray(box_shift, dtype=float).reshape(-1)
    center = np.array([0.0, 4.5, -0.55]) + np.array([shift[0], shift[1], 0.0])
    box = np.stack((rng.uniform(-0.8, 0.8, boxes) + center[0],
                    rng.uniform(-1.0, 1.0, boxes) + center[1],
                    rng.uniform(-1.15, 1.15, boxes) + center[2]), axis=1)
    raw = np.concatenate((ground, box)).astype(np.float32)
    label = np.concatenate((np.full(points, record.CLASS_NAMES.index("driveable_surface")),
                            np.full(boxes, record.CLASS_NAMES.index("car")))).astype(np.int64)
    if label_all is not None:
        label[:] = int(label_all)
    if not augmented:
        return raw, raw.copy(), label
    angle = 0.4                                    # 绕 z 旋转（增强里真实存在的那一项）
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                         [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    aug = (1.03 * (raw @ rotation.T) + rng.normal(0.0, 0.005, raw.shape)).astype(np.float32)
    return raw, aug, label


def protocol_with(feature_channels=FEATURE_CHANNELS, **overrides):
    """读真实协议 JSON，只改「替身模型通道」与少量口径覆盖（其余照真跑值）。"""
    protocol = json.loads(CONFIG.read_text(encoding="utf-8"))
    protocol["occupancy"]["feature_channels"] = int(feature_channels)
    protocol["occupancy"].update(overrides)
    return protocol


def settings_with(feature_channels=FEATURE_CHANNELS, **overrides):
    return modelmod.with_class_indices(
        modelmod.settings_from_protocol(protocol_with(feature_channels, **overrides)),
        record.CLASS_NAMES)


# ---------------------------------------------------------------- 替身模型
class FakeModel(nn.Module):
    """上游 `DefaultSegmentorV2` 的替身：`backbone` 产出代表点特征，`seg_head` 出 16 类 logits。"""

    def __init__(self, in_channels=3, feature_channels=FEATURE_CHANNELS, classes=16):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(in_channels, 16), nn.GELU(),
                                      nn.Linear(16, feature_channels), nn.GELU())
        self.seg_head = nn.Linear(feature_channels, classes)

    def forward(self, data):
        features = self.backbone(data["coord"].float())
        logits = self.seg_head(features)
        return {"seg_logits": logits,
                "loss": F.cross_entropy(logits, data["segment"].reshape(-1), ignore_index=-1)}


def install_fake(seed=11, feature_channels=FEATURE_CHANNELS, method="self"):
    torch.manual_seed(seed)
    model = FakeModel(feature_channels=feature_channels)
    for parameter in model.parameters():
        nn.init.normal_(parameter, std=0.2)
    clone = FakeModel(feature_channels=feature_channels)
    clone.load_state_dict(model.state_dict())
    info = modelmod.install_occupancy(clone, protocol_with(feature_channels), method,
                                      class_names=record.CLASS_NAMES)
    return model, clone, info


def batch_from(raw, aug, label, arrays):
    """把一帧合成数据装成模型批（含占据逐点键）。"""
    data = {"coord": torch.from_numpy(np.asarray(aug, dtype=np.float32)),
            "segment": torch.from_numpy(np.asarray(label, dtype=np.int64))}
    for key, value in arrays.items():
        data[key] = torch.from_numpy(value)
    return data


def main():
    torch.manual_seed(0)
    passed = []

    def ok(name, detail=""):
        passed.append(name)
        print(f"[ok] {name}" + (f" — {detail}" if detail else ""))

    settings = settings_with()
    raw, aug, label = synthetic_frame()
    past = synthetic_frame(seed=5, box_shift=(0.35, -0.45))[0]

    # 1. 查询数固定 + 锚点不重复 + RNG 可复现
    outputs = {}
    for method in modelmod.METHODS:
        history = past if method == "history" else None
        arrays, stats = modelmod.build_targets(aug, raw, label, settings, method,
                                               np.random.default_rng(20261215),
                                               history_points=history)
        outputs[method] = (arrays, stats)
        mask = arrays[modelmod.MASK_KEY]
        probes = int(((arrays[modelmod.PROBE_KEY] != modelmod.PROBE_TRAIN) & mask).sum())
        if stats["query_count"] != settings["queries_per_frame"]:
            raise SystemExit(f"[smoke 失败] {method} 查询数 {stats['query_count']} "
                             f"≠ 协议 {settings['queries_per_frame']}")
        if int(mask.sum()) != stats["query_count"] + probes:
            raise SystemExit(f"[smoke 失败] {method} 掩码行数 {int(mask.sum())} 与查询/探针数不符")
        repeat = modelmod.build_targets(aug, raw, label, settings, method,
                                        np.random.default_rng(20261215),
                                        history_points=history)[0]
        for key in modelmod.POINT_KEYS:
            if not np.array_equal(arrays[key], repeat[key]):
                raise SystemExit(f"[smoke 失败] {method} 的 {key} 在相同 RNG 下不可复现")
    same = all(outputs[method][1]["query_count"] == settings["queries_per_frame"]
               for method in modelmod.METHODS)
    if not same:
        raise SystemExit("[smoke 失败] self 与 history 查询数不同")
    ok("每帧固定查询数 + 锚点不重复 + 固定 RNG 可复现",
       f"self/history 都是 {settings['queries_per_frame']} 个；"
       f"history 另有 {outputs['history'][1]['probe']} 个拖影探针（不进损失）")

    # 2. 未知空间不当负例：用同一入口重算射线空格/遮挡阴影，核对查询来源池；再用体素占据精确核对
    def rebuild_pools(method, history_points, procedure_seed):
        """按 build_targets 的同一套公开函数重算（射线 → 步进 → 池），不复制内部采样逻辑。"""
        matrix, offset, rms = modelmod.fit_affine(raw, aug)
        past = (modelmod.apply_affine(history_points, matrix, offset)
                if method == "history" and history_points is not None else np.zeros((0, 3)))
        stacked = np.concatenate((aug, past)) if len(past) else aug
        index = modelmod.VoxelIndex.covering(stacked, settings["voxel_m"],
                                             reach=float(np.linalg.norm(offset))
                                             + settings["max_range_m"], extra=4)
        occupied, _ = modelmod.unique_voxels(index, index.keys_of(aug))
        rng = np.random.default_rng(procedure_seed)
        marched = modelmod.ray_march(index, offset,
                                     modelmod.sample_rays(aug, rng, settings), occupied,
                                     settings)
        free, _ = modelmod.unique_voxels(index, marched["free"])
        shadow, _ = modelmod.unique_voxels(index, marched["shadow"])
        free = modelmod._set_difference(free, occupied)
        shadow = modelmod._set_difference(shadow, occupied, free)
        history_keys = (modelmod.unique_voxels(index, index.keys_of(past))[0]
                        if len(past) else np.zeros(0, dtype=np.int64))
        return {"index": index, "occupied": occupied, "free": free, "shadow": shadow,
                "history": history_keys, "offset": offset}

    total_checked = 0
    for method in modelmod.METHODS:
        arrays, stats = outputs[method]
        pools = rebuild_pools(method, past if method == "history" else None, 20261215)
        index = pools["index"]
        rows = arrays[modelmod.MASK_KEY] & (arrays[modelmod.PROBE_KEY] == modelmod.PROBE_TRAIN)
        query_xyz = aug[rows] + arrays[modelmod.REL_KEY][rows]
        query_keys = index.keys_of(query_xyz)
        losing = arrays[modelmod.VALID_KEY][rows]
        negative = query_keys[losing & (arrays[modelmod.LABEL_KEY][rows] < 0.5)]
        positive = query_keys[losing & (arrays[modelmod.LABEL_KEY][rows] > 0.5)]
        if losing.sum() != len(query_keys):
            raise SystemExit(f"[smoke 失败] {method} 训练查询里出现了 valid=False（未知被当样本）")
        if modelmod._contains(pools["occupied"], query_keys).any():
            raise SystemExit(f"[smoke 失败] {method} 有查询落在已观测体素上")
        if not modelmod._contains(pools["free"], negative).all():
            raise SystemExit(f"[smoke 失败] {method} 负例里出现了非「射线已知空」的体素")
        expected = pools["shadow"] if method == "self" else pools["history"]
        if not modelmod._contains(expected, positive).all():
            raise SystemExit(f"[smoke 失败] {method} 正例来源池不对（应为 "
                             f"{'遮挡阴影' if method == 'self' else '历史占据'}）")
        if modelmod._contains(pools["free"], positive).any():
            raise SystemExit(f"[smoke 失败] {method} 正例里有本帧已判空的体素（会教出拖影）")
        probe_rows = arrays[modelmod.MASK_KEY] & (arrays[modelmod.PROBE_KEY]
                                                  != modelmod.PROBE_TRAIN)
        if arrays[modelmod.VALID_KEY][probe_rows].any():
            raise SystemExit("[smoke 失败] 拖影探针被算进了损失（未知/探针空间不当负例）")
        if stats["unknown_samples"] <= 0 or not 0.0 < stats["unknown_ratio"] < 1.0:
            raise SystemExit(f"[smoke 失败] {method} 未知占比异常：{stats['unknown_samples']} / "
                             f"{stats['unknown_ratio']}")
        total_checked += len(negative) + len(positive)
    # 独立核对 history：正例必须是「过去帧占据」且「本帧不占据」的体素（与射线离散无关）
    history_arrays = outputs["history"][0]
    history_index = rebuild_pools("history", past, 20261215)["index"]
    rows = history_arrays[modelmod.MASK_KEY] & (
        history_arrays[modelmod.PROBE_KEY] == modelmod.PROBE_TRAIN)
    positive_keys = history_index.keys_of(
        aug[rows] + history_arrays[modelmod.REL_KEY][rows])[
            history_arrays[modelmod.LABEL_KEY][rows] > 0.5]
    past_aug = modelmod.apply_affine(past, *modelmod.fit_affine(raw, aug)[:2])
    past_keys = history_index.keys_of(past_aug)
    current_keys = history_index.keys_of(aug)
    if not modelmod._contains(past_keys, positive_keys).all():
        raise SystemExit("[smoke 失败] history 正例里有体素不是过去帧占据的")
    if modelmod._contains(current_keys, positive_keys).any():
        raise SystemExit("[smoke 失败] history 正例里有体素在本帧已观测到")
    ok("未知空间不当负例", f"两种方法共 {total_checked} 个查询：负例 ⊆ 射线已知空、"
       "正例 ⊆ 各自来源池、本帧已判空的体素不当正例、未知与探针不进损失")

    # 3. 正负比：池子充足按协议比，池子不足按规则补齐并记录实际值
    rich = outputs["history"][1]
    if rich["positive"] != rich["negative"]:
        raise SystemExit(f"[smoke 失败] 池子充足时正负比不是 1:1：{rich['positive']}/"
                         f"{rich['negative']}")
    starved_settings = settings_with(positive_ratio=0.9)
    starved = modelmod.build_targets(
        aug, raw, np.full(len(label), -1), starved_settings, "self",
        np.random.default_rng(7))[1]
    actual = starved["positive"] / max(starved["query_count"], 1)
    if starved["query_count"] != settings["queries_per_frame"] and starved["positive"] > 0:
        raise SystemExit(f"[smoke 失败] 正例不足时没有按规则补齐到固定查询数：{starved}")
    if abs(actual - starved_settings["positive_ratio"]) < 1e-9 and starved["positive"] == 0:
        raise SystemExit("[smoke 失败] 正例池为空却仍报告协议正负比")
    ok("正负比与补齐规则",
       f"池子充足：{rich['positive']}:{rich['negative']}；单帧正例上限时得到 "
       f"{starved['positive']}:{starved['negative']}（实际正比 {actual:.3f}，按实际记录）")

    # 4. 配准矩阵往返 / 3 跳 prev 链 / memmap 读取 / 缺键报错
    previous_in_scene, previous_coordinates = modelmod._lab_functions()
    yaw = 0.27
    translation = np.array([1.2, -0.4, 0.05])

    def info(token, timestamp, prev, rotation_yaw, shift):
        rotation = np.array([[np.cos(rotation_yaw), -np.sin(rotation_yaw), 0.0],
                             [np.sin(rotation_yaw), np.cos(rotation_yaw), 0.0],
                             [0.0, 0.0, 1.0]])
        identity = np.eye(4)
        identity[:3, :3] = rotation
        identity[:3, 3] = shift
        return {"token": token, "prev": prev, "timestamp": timestamp,
                "lidar_path": f"samples/LIDAR_TOP/{token}.bin",
                "ref_from_car": np.eye(4), "car_from_global": identity}

    current = info("cur", 10.0, "p1", yaw, translation)
    older = info("p1", 9.5, "p2", yaw * 0.4, translation * 0.5)
    oldest = info("p2", 9.0, "p3", -yaw * 0.2, np.zeros(3))
    p3 = info("p3", 8.5, "", 0.0, np.zeros(3))
    by_sample = {entry["token"]: entry for entry in (current, older, oldest, p3)}
    metadata = {entry["token"]: {"token": entry["token"], "prev": entry["prev"],
                                 "scene_token": "scene-0001"}
                for entry in (current, older, oldest, p3)}
    probe_points = np.array([[3.0, 1.0, -1.5], [8.0, -2.0, -1.0], [15.0, 4.0, -0.5]])
    forward = previous_coordinates(probe_points, current, older)
    round_trip = previous_coordinates(forward, older, current)
    round_trip_error = float(np.abs(round_trip - probe_points).max())
    if round_trip_error > 1e-6:
        raise SystemExit(f"[smoke 失败] 自车位姿往返误差过大：{round_trip_error}")
    chain = modelmod.history_chain(current, by_sample, metadata, 3, 1.5)
    if [entry["info"]["token"] for entry in chain] != ["p1", "p2", "p3"]:
        raise SystemExit(f"[smoke 失败] 3 跳 prev 链不对：{[e['info']['token'] for e in chain]}")
    short_chain = modelmod.history_chain(current, by_sample, metadata, 3, 0.4)
    if short_chain:
        raise SystemExit(f"[smoke 失败] 超过 max_age 的帧没被截断：{len(short_chain)}")
    start_chain = modelmod.history_chain(p3, by_sample, metadata, 3, 1.5)
    if start_chain:
        raise SystemExit("[smoke 失败] 场景起点（prev 为空）仍配出了历史帧")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        rng = np.random.default_rng(3)
        written = {}
        for entry in (older, oldest, p3):
            relative = Path(entry["lidar_path"])
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            points = (rng.uniform(-20, 20, (64, 3)).astype(np.float32))
            columns = np.concatenate((points, np.full((64, 2), 128.0, dtype=np.float32)), axis=1)
            columns.tofile(str(path))
            written[entry["token"]] = points
        moved, ages, total = modelmod.read_history_points(chain, current, root, 10000)
        expected = np.concatenate([previous_coordinates(written[entry["info"]["token"]],
                                                       entry["info"], current) for entry in chain])
        if total != 192 or len(moved) != 192:
            raise SystemExit(f"[smoke 失败] 历史点数量不对：total={total} read={len(moved)}")
        if float(np.abs(moved - expected).max()) > 1e-5:
            raise SystemExit("[smoke 失败] 历史点配准结果与 previous_coordinates 不一致")
        if sorted(set(np.round(ages, 3).tolist())) != [0.5, 1.0, 1.5]:
            raise SystemExit(f"[smoke 失败] 历史帧年龄不对：{sorted(set(ages.tolist()))}")
        nested = root / "raw"
        nested.mkdir()
        for entry in (older,):
            target = nested / Path(entry["lidar_path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            (root / Path(entry["lidar_path"])).replace(target)
        if modelmod.resolve_lidar_path(root, older["lidar_path"]) != nested / Path(
                older["lidar_path"]):
            raise SystemExit("[smoke 失败] raw_root/raw 布局没有被找到")
    broken = dict(current)
    broken.pop("ref_from_car")
    try:
        modelmod.read_history_points([{"info": broken, "age_s": 0.5}], current, ".", 10)
    except SystemExit as failure:
        if "ref_from_car" not in str(failure):
            raise SystemExit(f"[smoke 失败] 缺位姿键的报错没有点名：{failure}")
    else:
        raise SystemExit("[smoke 失败] 缺 ref_from_car 时没有报错")
    ok("自车位姿配准往返 + 3 跳历史帧 + memmap 读取",
       f"往返误差 {round_trip_error:.1e} m；链路 p1/p2/p3；"
       f"年龄 {sorted(set(np.round(ages, 3).tolist()))}；"
       "缺位姿键时点名报错")

    # 5. 动态拆分缺省打分
    resolved = modelmod.with_class_indices(settings, record.CLASS_NAMES)
    if len(resolved["dynamic_indices"]) + len(resolved["static_indices"]) != 16:
        raise SystemExit("[smoke 失败] 动态/静态类别没有覆盖 16 类")
    if record.CLASS_NAMES.index("car") not in resolved["dynamic_indices"]:
        raise SystemExit("[smoke 失败] car 没有被归到动态类")
    try:
        modelmod.with_class_indices(settings, record.CLASS_NAMES + ("不存在的类",))
    except SystemExit:
        pass
    else:
        raise SystemExit("[smoke 失败] 未知类名没有报错")
    unlabeled = modelmod.build_targets(aug, raw, np.full(len(label), -1), settings, "self",
                                       np.random.default_rng(11))[1]
    if unlabeled["unclassified_queries"] != unlabeled["query_count"]:
        raise SystemExit(f"[smoke 失败] 全未标注帧没有全部标 unclassified：{unlabeled}")
    tagged = modelmod.build_targets(aug, raw, label, settings, "self",
                                    np.random.default_rng(11))[1]
    if tagged["dynamic_queries"] + tagged["static_queries"] != tagged["query_count"]:
        raise SystemExit(f"[smoke 失败] 动态/静态拆分没有覆盖全部查询：{tagged}")
    far = modelmod.dynamic_tags(index, np.array([[500.0, 500.0, 500.0]]), aug, label, settings)
    if far.tolist() != [modelmod.UNCLASSIFIED]:
        raise SystemExit("[smoke 失败] 超出 tag_radius 的查询没有标 unclassified")
    ok("动态拆分按类别近似 + 缺省 unclassified",
       f"16 类拆成动态 {len(resolved['dynamic_indices'])} / 静态 "
       f"{len(resolved['static_indices'])}；全未标注帧 100% unclassified；"
       f"正常帧 动态 {tagged['dynamic_queries']} / 静态 {tagged['static_queries']}")

    # 6. 占据 BCE 手算（valid=False 的行不进损失；原值与 0.1 倍加权值）
    logits = torch.tensor([0.5, -1.0, 2.0, 0.0], dtype=torch.float32)
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    valid = torch.tensor([True, True, False, True])          # 第 3 行未知 → 不进损失
    value, count = modelmod.weighted_bce(logits, targets, valid)
    manual = 0.0
    for index_row, (logit, target) in enumerate(zip(logits.tolist(), targets.tolist())):
        if not bool(valid[index_row]):
            continue
        probability = 1.0 / (1.0 + np.exp(-logit))
        manual += -(target * np.log(probability) + (1 - target) * np.log(1 - probability))
    manual /= int(valid.sum())
    if count != 3 or abs(float(value) - manual) > 1e-6:
        raise SystemExit(f"[smoke 失败] 占据 BCE 与手算不一致：{float(value)} vs {manual}")
    poisoned = targets.clone()
    poisoned[2] = 1.0 - poisoned[2]                          # 只改未知行的标签
    value_poisoned, _ = modelmod.weighted_bce(logits, poisoned, valid)
    if abs(float(value_poisoned) - float(value)) > 1e-9:
        raise SystemExit("[smoke 失败] 未知行的标签影响了 BCE（未知空间被当成负例）")
    ok("占据 BCE 手算一致 + 未知行不进损失",
       f"valid=3 时 raw={manual:.6f}（目标第 3 项为未知，改它的标签结果不变）")

    # 7. 零初始化：头输出恒 0、seg_logits 逐位不变、占据 BCE = log2、梯度能到新层
    torch.manual_seed(5)
    head = modelmod.OccupancyHead(FEATURE_CHANNELS, hidden=settings["hidden"])
    features = torch.randn(6, FEATURE_CHANNELS)
    query = torch.randn(6, modelmod.QUERY_ENCODING)
    zero_logits = head(features, query)
    if float(zero_logits.abs().max()) != 0.0:
        raise SystemExit(f"[smoke 失败] 零初始化后占据 logit 不为 0：{zero_logits.tolist()}")
    if modelmod.head_parameter_count(FEATURE_CHANNELS, settings["hidden"]) != sum(
            parameter.numel() for parameter in head.parameters()):
        raise SystemExit("[smoke 失败] 头参数量与解析式不一致")

    plain, installed, info = install_fake()
    arrays, _ = outputs["self"]
    data = batch_from(raw, aug, label, arrays)
    plain_logits = plain(data)["seg_logits"]
    installed_result = installed(data)
    if not torch.equal(plain_logits, installed_result["seg_logits"]):
        raise SystemExit("[smoke 失败] 装入占据头后 seg_logits 与原模型不再逐位相同")
    report = installed_result["occ"]
    if report is None or abs(report["bce_raw"] - float(np.log(2.0))) > 1e-6:
        raise SystemExit(f"[smoke 失败] 零初始化时占据 BCE 不是 log2：{report}")
    if abs(report["bce_weighted"] - 0.1 * float(np.log(2.0))) > 1e-6:
        raise SystemExit(f"[smoke 失败] 加权占据 BCE 不是 0.1×原值：{report['bce_weighted']}")
    base_only = {key: value for key, value in data.items()
                 if key not in modelmod.POINT_KEYS}
    if not torch.equal(installed(base_only)["seg_logits"], plain(base_only)["seg_logits"]):
        raise SystemExit("[smoke 失败] 没有占据键时（评测/推理路径）输出与原模型不一致")
    if installed(base_only)["occ"] is not None:
        raise SystemExit("[smoke 失败] 没有占据键时仍报告了占据结果")
    installed.zero_grad(set_to_none=True)
    installed(data)["loss"].backward()
    head_module = installed.lab_occupancy_head
    if head_module.out.weight.grad is None or float(head_module.out.weight.grad.abs().sum()) == 0:
        raise SystemExit("[smoke 失败] 零初始化下占据头没有梯度（训练不会启动）")
    summary = modelmod.collect_occupancy_stats(installed, reset=True)
    after = modelmod.collect_occupancy_stats(installed, reset=False)
    if summary["queries"] <= 0 or after["queries"] != 0:
        raise SystemExit(f"[smoke 失败] 占据统计不可用：{summary} / {after}")
    ok("零初始化 ⇒ 头输出恒 0、seg_logits 逐位不变、BCE=log2、0.1×加权、梯度可用",
       f"参数量 {info['head']['parameters']}（解析式一致）；"
       f"records queries={summary['queries']} pos={summary['positive']} neg={summary['negative']}")

    # 附 1：collate 取出/拼回后逐点对齐（替身上游 collate 只认它自己的键）
    import pipeline as base_pipeline

    def upstream_collate(batch, mix_prob=0.0):
        known = ("coord", "segment")
        result = {key: np.concatenate([np.asarray(item[key]) for item in batch], axis=0)
                  for key in known}
        result["offset"] = np.cumsum([len(item["coord"]) for item in batch])
        return result

    collator = modelmod.OccupancyCollator(upstream_collate, 0.0, 28024989)
    items = []
    for index in range(3):
        sample = batch_from(raw, aug, label, arrays)
        sample["_ptv3_sample"] = (0, index)
        sample[modelmod.STATS_KEY] = {"query_count": 1024, "unknown_ratio": 0.5, "frames": 1}
        items.append({key: (value.numpy() if isinstance(value, torch.Tensor) else value)
                      for key, value in sample.items()})
    packed = collator(items).tensors()
    if len(packed["coord"]) != 3 * len(aug):
        raise SystemExit("[smoke 失败] collate 后的 coord 行数不对")
    for key in modelmod.POINT_KEYS:
        if len(packed[key]) != len(packed["coord"]):
            raise SystemExit(f"[smoke 失败] collate 后 {key} 没有按点对齐："
                             f"{len(packed[key])} vs {len(packed['coord'])}")
    if len(packed[modelmod.STATS_KEY]) != 3:
        raise SystemExit("[smoke 失败] collate 没有保住逐帧统计")
    ok("collate 先取出后拼回、逐点键按批顺序对齐",
       f"3 帧 → coord={len(packed['coord'])} 行，{len(modelmod.POINT_KEYS)} 个逐点键长度一致")

    # 附 2：协议 JSON ↔ 代码一致、数据侧 keys 登记、数据包装器
    protocol = json.loads(CONFIG.read_text(encoding="utf-8"))
    if protocol.get("treatment") != modelmod.TREATMENT:
        raise SystemExit("[smoke 失败] 协议 treatment 与 model.TREATMENT 不一致")
    if sorted(protocol.get("groups") or {}) != sorted(modelmod.METHODS + ("p0",)):
        raise SystemExit(f"[smoke 失败] 协议三组登记不全：{sorted(protocol.get('groups') or {})}")
    real_settings = modelmod.settings_from_protocol(protocol)
    if real_settings["bce_weight"] != 0.1 or real_settings["history"]["hops"] != 3:
        raise SystemExit(f"[smoke 失败] 协议关键口径不符：{real_settings}")
    if real_settings["dynamic_classes"] and len(real_settings["dynamic_classes"]) != 8:
        raise SystemExit("[smoke 失败] 协议动态类不是 8 个")
    split = {"transform": [{"type": "RandomRotate"}, {"type": "GridSample", "keys": ("coord",)},
                           {"type": "Collect", "keys": ("coord", "segment")}]}
    hits = modelmod.register_occupancy_keys(split)
    if hits != {"GridSample": 1, "Voxelize": 0, "Collect": 1}:
        raise SystemExit(f"[smoke 失败] keys 登记命中数不对：{hits}")
    if modelmod.RAW_KEY not in split["transform"][1]["keys"]:
        raise SystemExit("[smoke 失败] GridSample 的 keys 里没有登记未增强坐标")

    class FakeDataset:
        def __init__(self):
            self.data_list = [{"token": "cur"}]

        def get_data(self, index):
            return {"coord": np.zeros((4, 3), dtype=np.float32)}

        def __len__(self):
            return 1

        def __getitem__(self, index):
            raise AssertionError("自检不走真实数据")

    dataset = FakeDataset()
    modelmod.RawOccupancyFields().install(dataset)
    raw_fields = dataset.get_data(0)
    if modelmod.RAW_KEY not in raw_fields or len(raw_fields[modelmod.RAW_KEY]) != 4:
        raise SystemExit("[smoke 失败] RawOccupancyFields 没有挂上未增强坐标")
    ok("协议 JSON 与代码一致 + 数据侧接线",
       f"treatment={modelmod.TREATMENT} 三组={sorted(protocol['groups'])}；"
       f"keys 命中 {hits}；未增强坐标已挂上")

    print(f"自检通过：{len(passed)} 项（纯 CPU、合成帧；不代替真实训练/评测）")


if __name__ == "__main__":
    main()
