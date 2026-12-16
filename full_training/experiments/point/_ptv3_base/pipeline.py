"""PTv3 底座的数据管道：官方 base 配置原样的数据集/增强 + RNG 隔离 + DataLoader。

数据与增强**不改动**：训练/验证/测试变换全部来自官方 base 配置（`paths.ptv3_config`），
本模块只负责按 (seed, epoch, index) 派生可复现样本种子、批处理与 DataLoader 构造。
结构迁移自已验证入口模板 `experiments/point/local_structure_residual/pipeline.py`
（`PairedDataset` / `EpochSampler` / `PairedCollator` / `PipeBatch`）。
"""
from contextlib import contextmanager
import random
from dataclasses import dataclass

import numpy as np
import torch


def sample_seed(*parts):
    value = 0xA511E9B3
    for part in parts:
        value = (value * 1664525 + int(part) + 1013904223) & 0xFFFFFFFF
    return value


@contextmanager
def isolated_seed(seed):
    """在隔离的随机状态下跑数据增强，结束后恢复外层 RNG（不消耗训练主随机流）。"""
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


class PairedDataset:
    """按 (epoch, index) 派生样本种子，保证同一帧在不同 epoch 的增强可复现。"""

    def __init__(self, dataset, epoch, seed):
        self.dataset, self.epoch, self.seed = dataset, epoch, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        epoch = self.epoch.value
        seed = sample_seed(self.seed, epoch, index)
        with isolated_seed(seed):
            data = dict(self.dataset[index])
        data["_ptv3_sample"] = (epoch, index)
        return data


class EpochSampler:
    """每轮用同一 seed 派生固定顺序的随机排列（跨进程一致，便于断点续训）。"""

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


class PairedCollator:
    """用隔离随机流跑上游 `point_collate_fn`（含 Mix3D），同批必须来自同一 epoch。"""

    def __init__(self, original, mix_probability, seed):
        self.original, self.mix_probability, self.seed = original, mix_probability, seed

    def __call__(self, batch):
        identities = [item.pop("_ptv3_sample") for item in batch]
        # 每帧 inverse 都从 0 开始，拼接前转换成批内代表点索引。
        offset = 0
        for sample in batch:
            if "origin_index" in sample and "origin_segment" in sample:
                sample["origin_index"] = sample["origin_index"] + offset
                offset += len(sample["coord"])
        epoch = identities[0][0]
        if any(item[0] != epoch for item in identities):
            raise ValueError("同一批内出现不同 epoch 的样本")
        with isolated_seed(sample_seed(self.seed, epoch, *(item[1] for item in identities), 313)):
            result = self.original(batch, mix_prob=self.mix_probability)
        return PipeBatch(result)


def initialize_worker(worker_id):
    torch.set_num_threads(1)


def build_train_loader(protocol, *, dataset, sampler, context, collate_fn, worker_init_fn):
    """与模板一致：独立 Generator、spawn context、持久 worker、drop_last。"""
    kwargs = dict(dataset=dataset, sampler=sampler, collate_fn=collate_fn,
                  batch_size=protocol["batch_size"], num_workers=protocol["workers"],
                  drop_last=True, pin_memory=True,
                  generator=torch.Generator().manual_seed(protocol["seed"] + 503))
    if protocol["workers"]:
        kwargs.update(multiprocessing_context=context, persistent_workers=True,
                      prefetch_factor=protocol["prefetch_factor"],
                      worker_init_fn=worker_init_fn)
    return torch.utils.data.DataLoader(**kwargs)


class OriginTransform:
    """在上游 5 cm GridSample 处保留真实逆映射，避免增强后用最近点猜测。"""
    def __init__(self, transform):
        self.steps = transform.transforms
        self.grid = next(t for t in self.steps if type(t).__name__ == "GridSample")
        self.grid.return_inverse = True
        self.grid.keys = tuple(self.grid.keys) + ("rep_row",)

    def __call__(self, data):
        for step in self.steps:
            if step is self.grid:
                origin = {"origin_" + k: torch.as_tensor(data[k]) for k in ("segment", "coord", "strength")}
                data["rep_row"] = np.arange(len(data["coord"]), dtype=np.int64)
                data = step(data)
                origin["origin_index"] = torch.as_tensor(data.pop("inverse")).long()
                origin["rep_row"] = torch.as_tensor(data.pop("rep_row")).long()
            else:
                data = step(data)
        return {**data, **origin}


class TestOrigin:
    """单帧评测时在 2.5 cm 预采样之前保存本次真实输入，包括指定稀疏化。"""
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, data):
        self.coord = np.asarray(data["coord"]).copy()
        self.strength = np.asarray(data["strength"]).copy()
        return self.transform(data)

    def inputs(self, frame, fragment, operations, device):
        xyz = self.coord.copy()
        for operation in operations:
            if operation["type"] == "RandomScale" and operation["scale"][0] == operation["scale"][1]:
                xyz *= operation["scale"][0]
            elif operation["type"] == "RandomFlip" and operation["p"] == 1:
                xyz[:, :2] *= -1
            else:
                raise ValueError(f"回填头未支持该几何变换 {operation}")
        inverse = np.asarray(frame["inverse"]).reshape(-1)
        lookup = np.full(len(frame["segment"]), -1, dtype=np.int64)
        ids = np.asarray(fragment["index"]).reshape(-1)
        lookup[ids] = np.arange(len(ids))
        local = lookup[inverse]
        keep = local >= 0
        rows = torch.as_tensor(np.flatnonzero(keep), device=device)
        fields = {"origin_index": torch.as_tensor(local[keep], device=device),
                  "origin_coord": torch.as_tensor(xyz[keep], device=device),
                  "origin_strength": torch.as_tensor(self.strength[keep], device=device)}
        return rows, fields
