"""数据管道：RNG 隔离三件套（复制 P1）、点对构造、批处理与 DataLoader。

迁移自 `experiments/point/local_structure_residual/pipeline.py`（`sample_seed` / `isolated_seed`
/ `PairedDataset` / `EpochSampler` / `PipeBatch` / `PairedCollator` / `build_train_loader`
逐字复制），只加两件事：

1. `PairedDataset` 在**网格采样之后、Mix3D 之前**调用 `pairs.build`，把 T2 置换块号与
   「锚点→候选块最近点」的**原始点号**挂到样本上（§7「构造」第 3–4 步）；
2. `PairedCollator` 在调上游 collate 前后做一致性核对，上游没把 `lab_` 点级键拼接进来时
   立刻报错而不是静默串味（这是 README「需要服务器核对的项 A」的守卫）。

点对随机流用 `pairs.sample_seed(seed, epoch, index, PAIR_STREAM)` 单独派生，
不消费全局 RNG；因此同 (seed, epoch, index) 下三组的增强与点对**逐字节相同**。
"""
import random
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

import keys
import pairs
from pairs import sample_seed          # noqa: F401 - 与 pairs 共用同一条派生式

PAIR_STREAM = 7717
MIX_STREAM = 313


@contextmanager
def isolated_seed(seed):
    """临时替换三处全局随机流，退出时原样恢复（P1 原文）。"""
    python_state, numpy_state, torch_state = (random.getstate(), np.random.get_state(),
                                              torch.get_rng_state())
    random.seed(seed)
    np.random.seed(seed)
    torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


def _as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def finalize_sample(data, *, seed, pairing, classes):
    """变换之后：核对 `lab_` 字段对齐，再建 T2 置换与点对。"""
    if "segment" not in data:
        raise RuntimeError("样本没有 segment：训练 split 必须带标签（T1 的 0/1 目标需要标签）")
    count = len(_as_numpy(data["coord"]))
    for key in keys.RAW_POINT_KEYS:
        if key not in data:
            raise RuntimeError(f"样本缺少 {key}：reader 没有装上，或 GridSample 丢了该键")
        value = np.asarray(_as_numpy(data[key]))
        if key == "lab_origin_xyz":
            if value.shape != (count, 3):
                raise RuntimeError(f"{key} 形状 {value.shape} 与变换后点数 {count} 不一致："
                                   "GridSample 没有透传 lab_ 键（README 待核对项 A）")
        elif len(value) != count:
            raise RuntimeError(f"{key} 长度 {len(value)} 与变换后点数 {count} 不一致："
                               "GridSample 没有透传 lab_ 键（README 待核对项 A）")
        data[key] = torch.from_numpy(value.copy())
    raw = _as_numpy(data["lab_raw_index"]).astype(np.int64)
    if len(np.unique(raw)) != len(raw):
        raise RuntimeError("lab_raw_index 在采样后出现重复：GridSample 的 keys 语义与预期不同")
    frame = {"origin_xyz": _as_numpy(data["lab_origin_xyz"]),
             "raw_index": raw,
             "block": _as_numpy(data["lab_block"]),
             "visible": _as_numpy(data["lab_visible"]),
             "depth": _as_numpy(data["lab_depth"]),
             "label": _as_numpy(data["segment"]).reshape(-1)}
    block_t2, cand_index, cand_valid, stats = pairs.build(frame, seed=seed, pairing=pairing,
                                                          classes=classes)
    data["lab_block_t2"] = torch.from_numpy(block_t2)
    data["lab_cand_index"] = torch.from_numpy(cand_index)
    data["lab_cand_valid"] = torch.from_numpy(cand_valid)
    return data, stats


class PairedDataset:
    """按 (epoch, index) 派生样本种子，保证同一帧在不同 epoch 的增强可复现。"""

    def __init__(self, dataset, epoch, seed, *, pairing, classes):
        self.dataset, self.epoch, self.seed = dataset, epoch, seed
        self.pairing, self.classes = pairing, classes

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        epoch = self.epoch.value
        with isolated_seed(sample_seed(self.seed, epoch, index)):
            data = dict(self.dataset[index])
        data, _ = finalize_sample(data, seed=sample_seed(self.seed, epoch, index, PAIR_STREAM),
                                  pairing=self.pairing, classes=self.classes)
        data["_lab_sample"] = (epoch, index)
        return data


class EpochSampler:
    def __init__(self, dataset, epoch, seed):
        self.dataset, self.epoch, self.seed = dataset, epoch, seed

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        generator = torch.Generator().manual_seed(sample_seed(self.seed, self.epoch.value, 991))
        return iter(torch.randperm(len(self.dataset), generator=generator).tolist())


@dataclass
class TensorPayload:
    array: np.ndarray


def pack(value):
    if isinstance(value, torch.Tensor):
        return TensorPayload(value.detach().cpu().numpy())
    if isinstance(value, dict):
        return {key: pack(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(pack(item) for item in value)
    if isinstance(value, list):
        return [pack(item) for item in value]
    return value


def unpack(value, pin=False):
    if isinstance(value, TensorPayload):
        tensor = torch.from_numpy(value.array)
        return tensor.pin_memory() if pin else tensor
    if isinstance(value, dict):
        return {key: unpack(item, pin) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(unpack(item, pin) for item in value)
    if isinstance(value, list):
        return [unpack(item, pin) for item in value]
    return value


class PipeBatch:
    def __init__(self, data):
        self.payload, self.data = pack(data), None

    def pin_memory(self):
        if self.data is None:
            self.data = unpack(self.payload, pin=True)
            self.payload = None
        return self

    def tensors(self):
        if self.data is None:
            self.data = unpack(self.payload)
            self.payload = None
        return self.data


def check_collated(result):
    """上游 collate 之后：`lab_` 点级键必须与 coord 等长地拼接进来。"""
    coord = result.get("coord")
    if not isinstance(coord, torch.Tensor):
        raise RuntimeError("上游 collate 没有返回 coord 张量")
    for key in keys.POINT_KEYS:
        value = result.get(key)
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(f"上游 collate 丢了点级键 {key}（类型 {type(value).__name__}）："
                               "README 待核对项 A")
        if len(value) != len(coord):
            raise RuntimeError(f"点级键 {key} 长度 {len(value)} != coord 长度 {len(coord)}："
                               "上游 collate 把它按样本堆叠而不是按点拼接（README 待核对项 A）")
    return result


class PairedCollator:
    def __init__(self, original, mix_probability, seed):
        self.original, self.mix_probability, self.seed = original, mix_probability, seed

    def __call__(self, batch):
        identities = [item.pop("_lab_sample") for item in batch]
        epoch = identities[0][0]
        if any(item[0] != epoch for item in identities):
            raise ValueError("同一批内出现不同 epoch 的样本")
        with isolated_seed(sample_seed(self.seed, epoch, *(item[1] for item in identities),
                                      MIX_STREAM)):
            try:
                result = self.original(batch, mix_prob=self.mix_probability)
            except Exception as error:                      # noqa: BLE001 - 统一成可读报错
                raise RuntimeError(
                    "上游 point_collate_fn 无法拼接纳入的 lab_ 点级键；"
                    "请在服务器核对 GridSample/Collect keys 与 collate 的点级拼接规则"
                    "（README 待核对项 A）") from error
        check_collated(result)
        return PipeBatch(result)


def initialize_worker(worker_id):
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def build_train_loader(torch_module, protocol, *, dataset, sampler, context, collate_fn,
                       worker_init_fn):
    kwargs = dict(dataset=dataset, sampler=sampler, collate_fn=collate_fn,
                  batch_size=protocol["batch_size"], num_workers=protocol["workers"],
                  drop_last=True, pin_memory=True,
                  generator=torch_module.Generator().manual_seed(protocol["seed"] + 503))
    if protocol["workers"]:
        kwargs.update(multiprocessing_context=context, persistent_workers=True,
                      prefetch_factor=protocol["prefetch_factor"], worker_init_fn=worker_init_fn)
    return torch_module.utils.data.DataLoader(**kwargs)


def inspect(data):
    """首步核对：批内形状（Mix3D、图像、点对）一次打印清楚。"""
    visible = data["lab_visible"].bool()
    permutable = data["lab_block_t2"].long() >= 0
    report = {"points": int(len(data["coord"])),
              "slots": int(len(data["offset"])),
              "offset": [int(value) for value in data["offset"]],
              "lab_keys": {key: list(data[key].shape) for key in keys.POINT_KEYS},
              "visible_points": int(visible.sum()),
              "eligible_points": int((visible & permutable).sum()),
              "singleton_bin_points": int((visible & (data["lab_block"].long() >= 0)
                                           & ~permutable).sum()),
              "anchors": int(data["lab_cand_valid"].any(-1).sum()),
              "candidate_pairs": int(data["lab_cand_valid"].sum()),
              "permutable_points": int(permutable.sum())}
    if "image" in data:
        report["image_shape"] = list(data["image"].shape)
    report["unmix3d_offset"] = ([int(value) for value in data["unmix3d_offset"]]
                               if "unmix3d_offset" in data else None)
    return report
