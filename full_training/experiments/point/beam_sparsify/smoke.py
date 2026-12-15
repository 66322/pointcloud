"""整束/均匀回波稀疏的纯 CPU 结构自检（合成点云，不需要数据/GPU/上游 pointcept）。

只验证**结构与契约**，不代替真实训练或评测：

 1. 协议 JSON 与底座常量一致（verify_protocol）、sparsity 段与模块常量一致、线号参数与
    `pointcloud_lab.sensor_profile.NUSCENES` 一致；
 2. 整束抽样确定性：同一 (seed, epoch, index) 任意次重跑结果逐位相同；
 3. 移除比例≈20%：每帧移除比有界、整轮均值贴近 0.2；
 4. 束内一致性：整束组每个束要么整条移除、要么一条都不移；
 5. 帧级 0.5 概率：稀疏帧比例≈0.5；未抽中的帧完全不改点；
 6. 均匀组等点数：同帧同 (seed, epoch, index) 下 uniform 的移除点数与 beam 完全相同，
    且几乎不会整束移除（说明两组只差“结构性”）；
 7. 近似线号：只有角度时按俯仰带分带、`approx_ring=true`、`ring_source=approx`，
    真实 ring 列不可用时 auto 模式会记录失败原因再退回近似；
 8. 与原采样索引同步：稀疏掩码作用在原始点上，保留点“帧内原始点号”严格递增；
    该键经 GridSample/Collect 的 keys 随采样索引透传，长度与增强后点数一致；
 9. 插入点生效：上游 `__getitem__` 若绕过 `get_data`，显式报错（不静默训练）；
10. 透传键被增强链丢掉时显式报错（不假装同步成功）；
11. 多进程安全：稀疏视图可 pickle/unpickle 后继续工作（spawn worker 的序列化路径）；
12. 批处理：`SparseCollator` 在交给上游 collate（含 Mix3D）之前摘掉统计键，批内容不变。

用法：

    python experiments/point/beam_sparsify/smoke.py
"""
import importlib.util
import json
import pickle
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))

import numpy as np

import augmentation


def load_base_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base_paths = load_base_module("ptv3_base_paths", "paths.py")
base_pipeline = load_base_module("ptv3_base_pipeline", "pipeline.py")


# --------------------------------------------------------------- 合成线号（32 线，低束更密）
LINES = 32


def synthetic_rings(points, rng, lines=LINES):
    """低俯仰束更密的 32 线分布（接近真实机械雷达的密度不均）。"""
    weights = np.linspace(3.0, 0.4, lines)
    return rng.choice(lines, size=points, p=weights / weights.sum()).astype(np.int64)


def synthetic_coord(points, rng):
    """聚簇点云：保证 5 cm 体素抽样真的会合并点数（机制自检需要）。"""
    centers = rng.uniform(-6.0, 6.0, (max(points // 20, 1), 3))
    pick = rng.integers(0, len(centers), points)
    return (centers[pick] + rng.normal(0.0, 0.01, (points, 3))).astype(np.float32)


# --------------------------------------------------------------- 上游替身（仅模拟文档化的组合）
DEFAULT_STEPS = [
    {"type": "RandomRotate", "angle": [-1, 1], "axis": "z", "p": 0.5},
    {"type": "RandomScale", "scale": [0.9, 1.1]},
    {"type": "RandomFlip", "p": 0.5},
    {"type": "RandomJitter", "sigma": 0.005, "clip": 0.02},
    {"type": "GridSample", "grid_size": 0.05, "keys": ("coord", "segment", "grid_coord")},
    {"type": "Collect", "keys": ("coord", "grid_coord", "segment")},
]


def mock_transform(data, steps):
    """按 steps 逐条执行：几何增强 → 5 cm 体素抽样（keys 同步抽样）→ Collect。"""
    rng = np.random.default_rng(12345)
    data = dict(data)
    for step in steps:
        kind = str(step.get("type"))
        if kind == "RandomRotate":
            angle = rng.uniform(*step["angle"]) * np.pi
            cos, sin = np.cos(angle), np.sin(angle)
            coord = data["coord"].astype(np.float64)
            data["coord"] = np.stack((cos * coord[:, 0] - sin * coord[:, 1],
                                      sin * coord[:, 0] + cos * coord[:, 1],
                                      coord[:, 2]), axis=1).astype(np.float32)
        elif kind == "RandomScale":
            data["coord"] = (data["coord"] * float(rng.uniform(*step["scale"]))).astype(np.float32)
        elif kind == "RandomFlip":
            if rng.random() < float(step.get("p", 0.5)):
                data["coord"] = data["coord"] * np.asarray([1, -1, 1], dtype=np.float32)
        elif kind == "RandomJitter":
            jitter = np.clip(rng.normal(0.0, float(step["sigma"]), data["coord"].shape),
                             -float(step["clip"]), float(step["clip"]))
            data["coord"] = (data["coord"] + jitter).astype(np.float32)
        elif kind == "GridSample":
            cell = np.floor(data["coord"] / float(step["grid_size"])).astype(np.int64)
            _, first = np.unique(cell, axis=0, return_index=True)
            index = np.sort(first)                # 每格保留一个点：同一 index 抽样所有 keys
            for key in step["keys"]:
                if key in data:
                    data[key] = data[key][index]
            data["grid_coord"] = cell[index].astype(np.int32)
        elif kind == "Collect":
            data = {key: data[key] for key in step["keys"] if key in data}
        else:
            raise AssertionError(f"替身不认识 transform：{kind}")
    return data


class FakeDataset:
    """上游数据集替身：`get_data`（原始点）+ `transform`（官方链组合）+ `__getitem__`。"""

    def __init__(self, root, frames, steps=None):
        self.data_root = str(root)
        self.data_list = [{"lidar_path": name, "name": name} for name in frames]
        self.steps = [dict(step) for step in (steps or DEFAULT_STEPS)]
        self.bypass_get_data = False
        self.points_only = False

    def get_data(self, index):
        info = self.data_list[index % len(self.data_list)]
        if self.points_only:          # 没有 raw/*.bin：只有坐标（模拟“只有角度”的数据）
            rng = np.random.default_rng(index)
            coord = synthetic_coord(400, rng)
            return {"coord": coord, "segment": (np.arange(len(coord)) % 16).astype(np.int64),
                    "name": str(info["lidar_path"])}
        path = Path(self.data_root) / "raw" / info["lidar_path"]
        points = np.fromfile(path, dtype="<f4").reshape(-1, 5)
        return {"coord": points[:, :3].copy(), "strength": points[:, 3:4].copy(),
                "segment": (np.arange(len(points)) % 16).astype(np.int64),
                "name": str(info["lidar_path"])}

    def __len__(self):
        return len(self.data_list)

    def transform(self, data):
        return mock_transform(data, self.steps)

    def __getitem__(self, index):
        if self.bypass_get_data:                 # 模拟上游改了取值路径
            return self.transform(type(self).get_data(self, index))
        return self.transform(self.get_data(index))


def write_frames(root, frames=3, points=1500, seed=0):
    """写 5 列 <f4 原始文件：x,y,z,intensity,ring（ring 在列号 4，与 NUSCENES 一致）。"""
    rng = np.random.default_rng(seed)
    names = []
    for number in range(frames):
        name = f"samples/LIDAR_TOP/frame{number:04d}.pcd.bin"
        path = Path(root) / "raw" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        values = np.concatenate((synthetic_coord(points, rng),
                                 rng.uniform(0, 255, (points, 1)),
                                 synthetic_rings(points, rng).astype(np.float64)[:, None]),
                                axis=1)
        values.astype("<f4").tofile(path)
        names.append(name)
    return names


def settings(**overrides):
    values = {"method": "beam", "ratio": augmentation.RATIO, "prob": augmentation.PROB,
              "ring_source": "raw", "passthrough_origin_index": True}
    values.update(overrides)
    return values


class Packed:
    """替身上游 collate 的返回值（真实对象是底座 pipeline.PipeBatch）。"""

    def __init__(self, points, mix_prob, keys):
        self.points, self.mix_prob, self.keys = points, mix_prob, keys


def main():
    print(f"整束/均匀回波稀疏自检（Python {sys.version.split()[0]}，numpy {np.__version__}，CPU）")
    passed = []

    def ok(name, detail=""):
        passed.append(name)
        print(f"[ok] {name}" + (f" — {detail}" if detail else ""))

    # 1 协议与常量 ------------------------------------------------------------
    protocol = json.loads((HERE / "configs" / "beam_50ep.json").read_text(encoding="utf-8"))
    values = base_paths.verify_protocol(protocol)
    parsed = augmentation.settings_from_protocol(protocol)
    if (parsed["prob"] != augmentation.PROB or parsed["ratio"] != augmentation.RATIO
            or parsed["eval_phase"] != augmentation.EVAL_PHASE
            or parsed["eval_sparsities"] != (0.0, 0.2, 0.5, 0.7)):
        raise SystemExit(f"[自检失败] sparsity 段与模块常量不一致：{parsed}")
    sensor = augmentation.sensor_profile()
    if parsed["lidar_lines"] != sensor.lidar_lines or parsed["ring_column"] != sensor.ring_column:
        raise SystemExit("[自检失败] 协议的线数/ring 列号与 sensor_profile 不一致")
    broken = json.loads(json.dumps(protocol))
    broken["protocol"]["epochs"] = 10
    try:
        base_paths.verify_protocol(broken)
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] 协议被改后 verify_protocol 未报错")
    ok("协议与常量", f"epochs={values['epochs']} batch={values['batch_size']} "
                     f"seed={values['seed']} prob={augmentation.PROB} ratio={augmentation.RATIO} "
                     f"lines={sensor.lidar_lines} ring_column={sensor.ring_column}")

    if augmentation.sample_seed(7, 3, 11, augmentation.TAG_BEAM) != base_pipeline.sample_seed(
            7, 3, 11, augmentation.TAG_BEAM):
        raise SystemExit("[自检失败] 稀疏 RNG 混合式与底座 pipeline.sample_seed 不一致")
    ok("RNG 派生与底座一致", "sample_seed 混合式与 _ptv3_base/pipeline.sample_seed 逐位相同")

    # 2~6 抽样本身 -----------------------------------------------------------
    rng = np.random.default_rng(20261215)
    frames = 120
    frame_rings = [synthetic_rings(8000, rng) for _ in range(frames)]
    seed = values["seed"]
    beams = [augmentation.sample_frame(rings, method="beam", ratio=augmentation.RATIO,
                                       prob=augmentation.PROB, seed=seed, epoch=0, index=index)
             for index, rings in enumerate(frame_rings)]
    uniforms = [augmentation.sample_frame(rings, method="uniform", ratio=augmentation.RATIO,
                                          prob=augmentation.PROB, seed=seed, epoch=0,
                                          index=index)
                for index, rings in enumerate(frame_rings)]
    repeat = augmentation.sample_frame(frame_rings[0], method="beam", ratio=augmentation.RATIO,
                                       prob=augmentation.PROB, seed=seed, epoch=0, index=0)
    if not np.array_equal(beams[0][0], repeat[0]) or beams[0][1] != repeat[1]:
        raise SystemExit("[自检失败] 同一 (seed, epoch, index) 的整束抽样不确定")
    first_applied = next(index for index, (_, meta) in enumerate(beams) if meta["applied"])
    other_epoch = augmentation.sample_frame(
        frame_rings[first_applied], method="beam", ratio=augmentation.RATIO,
        prob=augmentation.PROB, seed=seed, epoch=1, index=first_applied)
    if other_epoch[1]["removed_beams"] == beams[first_applied][1]["removed_beams"]:
        raise SystemExit("[自检失败] 不同 epoch 的整束抽样完全相同（RNG 未按轮次派生）")
    ok("整束抽样确定性", "同 (seed, epoch, index) 逐位相同；不同 epoch 抽样不同")

    applied = [meta for _, meta in beams if meta["applied"]]
    ratios = np.asarray([meta["removed_ratio"] for meta in applied])
    fraction = len(applied) / frames
    if not 0.17 <= ratios.mean() <= 0.23 or not (0.10 <= ratios.min() and ratios.max() <= 0.30):
        raise SystemExit(f"[自检失败] 移除比例不在≈20%：mean={ratios.mean():.4f} "
                         f"min={ratios.min():.4f} max={ratios.max():.4f}")
    if not 0.35 <= fraction <= 0.65:
        raise SystemExit(f"[自检失败] 帧级 0.5 概率偏离：稀疏帧比例={fraction:.4f}")
    ok("移除比例≈20% 与帧级 0.5 概率",
       f"稀疏帧 {len(applied)}/{frames}={fraction:.3f}；每帧移除比 mean={ratios.mean():.4f} "
       f"min={ratios.min():.4f} max={ratios.max():.4f}")

    bad = []
    for (keep, meta), rings in zip(beams, frame_rings):
        if not meta["applied"]:
            continue
        for beam in np.unique(rings):
            removed = float((~keep[rings == beam]).mean())
            if removed not in (0.0, 1.0):
                bad.append((int(beam), removed))
    if bad:
        raise SystemExit(f"[自检失败] 整束组出现束内部分移除：{bad[:5]}")
    if int(beams[0][0].sum()) + int((~beams[0][0]).sum()) != len(frame_rings[0]):
        raise SystemExit("[自检失败] 保留+移除点数不等于原始点数")
    ok("束内一致性", "整束组每个束的移除比例只有 0 或 1（无束内部分移除）")

    mismatched = [(index, beam[1]["removed"], uniform[1]["removed"])
                  for index, (beam, uniform) in enumerate(zip(beams, uniforms))
                  if (beam[1]["applied"] != uniform[1]["applied"]
                      or beam[1]["removed"] != uniform[1]["removed"])]
    if mismatched:
        raise SystemExit(f"[自检失败] 两组注入点数不等：{mismatched[:5]}")
    uniform_whole = [meta["beams_fully_removed"] for _, meta in uniforms if meta["applied"]]
    whole_free = float(np.mean([value == 0 for value in uniform_whole]))
    if whole_free < 0.8:
        raise SystemExit(f"[自检失败] 均匀组频繁整束移除（应几乎不整束）：{uniform_whole[:10]}")
    ok("均匀组等点数", f"逐帧与 beam 组点数完全相同；整束移除为 0 的帧占 {whole_free:.2f}")

    untouched = [index for index, (keep, meta) in enumerate(beams)
                 if not meta["applied"] and not keep.all()]
    if untouched:
        raise SystemExit(f"[自检失败] 未抽中的帧改了点：{untouched[:5]}")
    ok("未抽中帧不改点", "0.5 概率未命中的帧保留全部原始点")

    # 7 近似线号 -------------------------------------------------------------
    coord = synthetic_coord(4000, np.random.default_rng(7))
    approximate = augmentation.approximate_rings(coord, LINES)
    if approximate.min() < 0 or approximate.max() >= LINES or approximate.dtype.kind not in "iu":
        raise SystemExit(f"[自检失败] 近似线号越界：{approximate.min()}..{approximate.max()}")
    if len(np.unique(approximate)) < LINES // 2:
        raise SystemExit("[自检失败] 近似线号分带过粗（俯仰带未覆盖）")
    ok("近似线号（俯仰带）", f"bands={len(np.unique(approximate))}/{LINES}，越界检查通过；"
                             "缺真实 ring 时使用并写 approx_ring=true")

    # 8~11 端到端：get_data 覆盖 + 透传 + pickle ------------------------------
    with tempfile.TemporaryDirectory() as directory:
        names = write_frames(directory, frames=8, points=1500)
        dataset = FakeDataset(directory, names)
        passthrough = augmentation.enable_origin_index_passthrough(dataset.steps)
        if passthrough["key"] != augmentation.ORIGIN_KEY or passthrough["grid_sample"] != 1:
            raise SystemExit(f"[自检失败] 透传键未写入 GridSample/Collect keys：{passthrough}")
        sparse = augmentation.attach_sparsity(dataset, settings(), seed=seed,
                                              epoch_value=augmentation.FixedEpoch(0))
        index = next((number for number in range(len(dataset))
                      if sparse[number][augmentation.STATUS_KEY]["applied"]), None)
        if index is None:
            raise SystemExit("[自检失败] 合成帧里没有一帧被稀疏命中（0.5 概率未生效）")
        sample = sparse[index]
        if augmentation.STATUS_KEY not in sample:
            raise SystemExit("[自检失败] 稀疏视图没有附带帧级统计")
        meta = sample[augmentation.STATUS_KEY]
        if meta["index"] != index or meta["ring_source"] != "raw" or meta["approx_ring"]:
            raise SystemExit(f"[自检失败] 真实 ring 读取标记错误：{meta}")
        if not meta["origin_index_synced"] or meta["points_after_transform"] != len(sample["coord"]):
            raise SystemExit(f"[自检失败] 原点号未随采样索引同步：{meta}")
        if "lab_ring" in sample or "lab_scan_index" in sample:
            raise SystemExit("[自检失败] ring 辅助键漏进了增强后的样本")
        raw_points = len(dataset.get_data(index)["coord"])
        transformed = len(sample["coord"])
        if not 0 < transformed < raw_points:
            raise SystemExit(f"[自检失败] 5 cm 抽样后点数异常：{transformed} / {raw_points}")
        if not 0 < meta["kept"] < raw_points:
            raise SystemExit(f"[自检失败] 保留点数记录异常：kept={meta['kept']}")
        restored = pickle.loads(pickle.dumps(sparse))
        if augmentation.STATUS_KEY not in restored[index]:
            raise SystemExit("[自检失败] pickle 往返后稀疏视图失效（spawn worker 路径）")
        ok("get_data 插入 + 原点号透传 + pickle",
           f"原始 {raw_points} 点 → 稀疏保留 {meta['kept']} → 增强后 {transformed} 点；"
           "点号严格递增、与 coord 等长，pickle 往返后仍生效")

        bypass = FakeDataset(directory, names)
        bypass.bypass_get_data = True
        bypass_sparse = augmentation.attach_sparsity(bypass, settings(), seed=seed,
                                                     epoch_value=augmentation.FixedEpoch(0))
        try:
            bypass_sparse[0]
        except RuntimeError as error:
            if "get_data" not in str(error):
                raise
        else:
            raise SystemExit("[自检失败] 上游绕过 get_data 时未显式报错")

        dropped = FakeDataset(directory, names)
        spanning = augmentation.attach_sparsity(dropped, settings(), seed=seed,
                                                epoch_value=augmentation.FixedEpoch(0))
        try:
            spanning[0]
        except RuntimeError as error:
            if augmentation.ORIGIN_KEY not in str(error):
                raise
        else:
            raise SystemExit("[自检失败] 透传键丢失时未显式报错")
        ok("插入点/透传失效时显式报错", "上游绕过 get_data、或增强链丢掉点号键，都直接抛错")

        # 近似回退：数据里没有 raw/*.bin 时 auto 退回俯仰带并记录原因
        missing = FakeDataset(directory, ["samples/LIDAR_TOP/missing.pcd.bin"])
        missing.points_only = True
        augmentation.enable_origin_index_passthrough(missing.steps)
        fallback = augmentation.attach_sparsity(missing, settings(ring_source="auto"), seed=seed,
                                                epoch_value=augmentation.FixedEpoch(0))
        fallback[0]
        fallback_meta = fallback.reader.last
        if not (fallback_meta["ring_source"] == "approx" and fallback_meta["approx_ring"]
                and fallback_meta["raw_error"]):
            raise SystemExit(f"[自检失败] auto 回退未记录近似与原因：{fallback_meta}")
        ok("缺真实 ring 时 auto 回退",
           f"ring_source=approx approx_ring=True raw_error={str(fallback_meta['raw_error'])[:48]}…")

    # 12 批处理：先摘统计键，再交给上游 collate（含 Mix3D） -------------------
    def frame_meta(applied, points, removed, beams_removed, source, approx):
        return {"index": 0, "method": "beam", "applied": applied, "points": points,
                "kept": points - removed, "removed": removed,
                "removed_ratio": removed / points, "beams_present": LINES,
                "beams_removed": beams_removed, "beams_touched": beams_removed,
                "beams_fully_removed": beams_removed, "removed_beams": [],
                "origin_index_synced": True, "ring_source": source, "approx_ring": approx}

    class FakeCollate:
        def __call__(self, batch, mix_prob=0.0):
            return Packed(sum(len(item["coord"]) for item in batch), mix_prob,
                          [sorted(item) for item in batch])

    collator = augmentation.SparseCollator(FakeCollate())
    items = [
        {augmentation.STATUS_KEY: frame_meta(True, 10, 2, 3, "raw", False),
         "coord": np.zeros((4, 3), dtype=np.float32)},
        {augmentation.STATUS_KEY: frame_meta(False, 8, 0, 0, "approx", True),
         "coord": np.zeros((6, 3), dtype=np.float32)},
    ]
    packed = collator(list(items))
    if any(augmentation.STATUS_KEY in keys for keys in packed.keys):
        raise SystemExit("[自检失败] 统计键漏进上游 collate（会破坏 Mix3D 批）")
    if packed.points != 10:
        raise SystemExit("[自检失败] 批内容被稀疏统计改动")
    meta = packed.sparse
    if (meta["frames"] != 2 or meta["sparse_frames"] != 1 or meta["removed"] != 2
            or meta["ring_sources"] != {"raw": 1, "approx": 1} or meta["synced_frames"] != 2):
        raise SystemExit(f"[自检失败] 批级稀疏统计不正确：{meta}")
    row = augmentation.epoch_stats_row(1, augmentation.accumulate_epoch_stats(
        augmentation.empty_epoch_stats(), meta))
    for field in ("removed_points", "removed_fraction", "frame_removed_ratio",
                  "frame_removed_ratio_hist", "whole_beams_removed", "approx_ring_frames"):
        if field not in row:
            raise SystemExit(f"[自检失败] 每轮稀疏记录缺字段 {field}：{sorted(row)}")
    ok("批处理与每轮记录", "统计键在 Mix3D 之前摘掉；每轮记录含总移除数/每帧移除比分布/整束数")

    # 13 与底座 PairedCollator 组合（Mix3D 在那里发生） -----------------------
    observed = {}

    def original_collate(batch, mix_prob=0.0):
        observed["keys"] = [sorted(item) for item in batch]
        observed["mix_prob"] = float(mix_prob)
        return {"coord": np.concatenate([item["coord"] for item in batch], axis=0)}

    composed = augmentation.SparseCollator(
        base_pipeline.PairedCollator(original_collate, 0.8, values["seed"]))
    paired_items = [
        {augmentation.STATUS_KEY: frame_meta(True, 10, 2, 3, "raw", False),
         "_ptv3_sample": (3, 5), "coord": np.zeros((2, 3), dtype=np.float32)},
        {augmentation.STATUS_KEY: frame_meta(False, 8, 0, 0, "raw", False),
         "_ptv3_sample": (3, 9), "coord": np.zeros((3, 3), dtype=np.float32)},
    ]
    composed_packed = composed(paired_items)
    if any(augmentation.STATUS_KEY in keys or "_ptv3_sample" in keys
           for keys in observed["keys"]):
        raise SystemExit("[自检失败] 内部键漏进上游 collate")
    if observed["mix_prob"] != 0.8 or composed_packed.sparse["frames"] != 2:
        raise SystemExit(f"[自检失败] 与底座 PairedCollator 组合异常：{observed}")
    ok("与底座 PairedCollator 组合", "底座照原样拿到 mix_prob=0.8 的批；稀疏统计随后挂回批对象")

    print(f"自检通过：{len(passed)} 项（合成点云与替身，不代替真实训练/评测）")


if __name__ == "__main__":
    main()
