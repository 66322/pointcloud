"""P1 纯点实验的数据管道：点云数据集配置、按 epoch 确定性增强、批处理与 DataLoader。

来源：

- 数据集裁剪：``origin/codex/redesign-202612-implementation:pointcloud_lab/phase4_data.py``
  的 ``configure_phase4_data`` 中 ``point_only`` 分支（关闭图像、剔除 Image* 变换与 image* 键）
- 采样/批处理：同分支 ``training_data.py``（``PairedDataset``/``EpochSampler``/``PairedCollator``）
- DataLoader：同分支 ``train.py::build_train_loader``（独立 Generator + spawn context）
"""
import random
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

IMAGE_PREFIX = "image"


def sample_seed(*parts):
    value = 0xA511E9B3
    for part in parts:
        value = (value * 1664525 + int(part) + 1013904223) & 0xFFFFFFFF
    return value


def configure_point_only(split, *, test_mode=False):
    """关闭图像输入：剔除 Image* 变换与 Collect/GridSample 里的 image* 键。"""
    split["with_images"] = False
    split["transform"] = [step for step in split["transform"]
                          if not step["type"].startswith("Image")]
    transforms = list(split["transform"])
    if split.get("test_mode") or test_mode:
        test = split["test_cfg"]
        test["post_transform"] = [step for step in test["post_transform"]
                                  if not step["type"].startswith("Image")]
        transforms += [test["voxelize"], *test["post_transform"]]
    for step in transforms:
        if step["type"] in {"GridSample", "Collect"}:
            step["keys"] = tuple(key for key in step["keys"] if not key.startswith(IMAGE_PREFIX))


@contextmanager
def isolated_seed(seed):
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


class PairedCollator:
    def __init__(self, original, mix_probability, seed):
        self.original, self.mix_probability, self.seed = original, mix_probability, seed

    def __call__(self, batch):
        identities = [item.pop("_lab_sample") for item in batch]
        epoch = identities[0][0]
        if any(item[0] != epoch for item in identities):
            raise ValueError("同一批内出现不同 epoch 的样本")
        with isolated_seed(sample_seed(self.seed, epoch, *(item[1] for item in identities), 313)):
            result = self.original(batch, mix_prob=self.mix_probability)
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
