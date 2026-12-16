"""D0 数据管道与模型接线：数据配置、DistributedSampler、Mix3D collate、相机条件、冻结视觉编码器。

**不改上游前向。** D0 是作者条件的完整复现，点云骨干、图像编码、特征赋值与解码注入都用上游
``build_model`` 的结果；本模块只做三件事：

1. 训练数据顺序：``torch.utils.data.DistributedSampler``（shuffle、drop_last、每轮 ``set_epoch``），
   每卡 batch 6，全局 12；collate 用上游 ``point_collate_fn`` 并传 ``mix_prob=0.8``（Mix3D 在
   collate 内完成，与原版一致）。
2. 评测相机条件：只改 ``image_mask``（clean 全开 / only_front 只留 CAM_FRONT / none 全关），
   模型结构与图像前向不跳过；分层的"视锥内/外"直接用当前条件的逐点投影掩码，
   不额外注入字段（不依赖上游对未知键的保留行为）。
3. 视觉编码器冻结：``requires_grad_(False)`` + ``eval()`` + 覆盖 ``train()``，并提供 ``train()``
   之后的复核函数（``verify_vision_frozen``）。

相机条件与 ``image_mask`` 的写法逐字沿用 ``experiments/invalid_visual_feature_isolation/pipeline.py``
（``selected_views`` / ``spawn_safe_reader`` / ``NamedCameraReader``），行为不变：只去掉被请求的
相机证据，保留相机槽位与点顺序。
"""
import functools
import multiprocessing as mp
from types import MethodType

import numpy as np
import torch
from torch import nn

RING = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
CONDITIONS = ("clean", "only_front", "none")
MISSING = {"none": (), "only_front": ("CAM_FRONT",)}


# ---------------------------------------------------------------- 训练数据
def build_sampler(dataset, protocol, rank, world_size):
    """单卡或双卡 DistributedSampler：shuffle、drop_last（不 padding），每轮 set_epoch 对齐顺序。"""
    return torch.utils.data.DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True,
        seed=protocol["seed"], drop_last=True)


def mix3d_collator(cfg):
    """上游 collate + Mix3D：只在 collate 内混合，点与图像的原始增强不动。"""
    from pointcept.datasets import point_collate_fn

    return functools.partial(point_collate_fn, mix_prob=float(cfg.mix_prob))


def initialize_worker(worker_id):
    torch.set_num_threads(1)
    try:
        import cv2

        cv2.setNumThreads(1)
    except ImportError:
        pass


def build_train_loader(protocol, dataset, sampler, collate_fn, context):
    """DataLoader：独立 Generator、spawn context、持久 worker（与原版适配器一致）。"""
    kwargs = dict(dataset=dataset, sampler=sampler, batch_size=protocol["batch_size"],
                  num_workers=protocol["workers"], collate_fn=collate_fn, drop_last=True,
                  pin_memory=True,
                  generator=torch.Generator().manual_seed(protocol["seed"] + 503))
    if protocol["workers"]:
        kwargs.update(multiprocessing_context=context, persistent_workers=True,
                      prefetch_factor=protocol["prefetch_factor"],
                      worker_init_fn=initialize_worker)
    return torch.utils.data.DataLoader(**kwargs)


def spawn_context():
    return mp.get_context("spawn")


# ---------------------------------------------------------------- 评测相机条件
def selected_views(names, condition):
    """按条件挑相机：clean 全开；only_front 只前视；none 全关。"""
    if condition == "clean":
        return tuple(names)
    selected = MISSING[condition]
    if set(selected) - set(names):
        raise ValueError(f"该帧相机集合无法实现条件 {condition}：{names}")
    return selected


def spawn_safe_reader(dataset, reader):
    """替换 dataset.get_data 之后，原读取函数仍可调用。"""
    if getattr(reader, "__self__", None) is dataset and hasattr(reader, "__func__"):
        return functools.partial(reader.__func__, dataset)
    return reader


class NamedCameraReader:
    """只屏蔽被去掉的相机（原版口径），保留相机槽位与点顺序。"""

    def __init__(self, dataset, reader, condition):
        if condition not in CONDITIONS:
            raise ValueError(f"未知相机条件：{condition}（可选 {CONDITIONS}）")
        self.dataset = dataset
        self.reader = spawn_safe_reader(dataset, reader)
        self.condition = condition

    def __call__(self, index):
        frame = self.reader(index)
        names = tuple(self.dataset.data_list[index % len(self.dataset.data_list)]["cams"])
        chosen = selected_views(names, self.condition)
        if frame["image_mask"].shape[1] != len(names) or set(names) != set(RING):
            raise ValueError("原始 image_mask 的列必须与 nuScenes 六个具名相机一致")
        keep = np.array([name in chosen for name in names], dtype=bool)
        mask = frame["image_mask"] & keep
        # 上游 prepare_test_data 不保留原点掩码，分片后不能再拿代表点的可见性代替它。
        self.original = (frame["coord"].copy(), mask.any(-1), frame["segment"].copy())
        return dict(frame, image_mask=mask)


def condition_dataset(dataset, condition):
    """把 data_root 数据集接到某个相机条件上（评测入口用，训练期用 clean 原样数据集）。"""
    dataset.get_data = NamedCameraReader(dataset, dataset.get_data, condition)
    return dataset


# ---------------------------------------------------------------- 冻结视觉编码器
def frozen_train(self, mode=True):
    """保持原始注册的模块名与权重名，但 train() 不会把冻结编码器切回训练态。"""
    return nn.Module.train(self, False)


def vision_encoder(model):
    """取上游骨干的 DINO 编码器；结构不是 DITR image 版时直接报错，不静默跳过。

    作者配置 ``dinov2_frozen=True`` 时 ``img_enc`` 是不带参数、不能 ``requires_grad_``
    的冻结包装（``FrozenDINOv2``），不是 ``nn.Module``；它本身就是冻结态。
    """
    base = getattr(model, "module", model)
    encoder = getattr(getattr(base, "backbone", None), "img_enc", None)
    if encoder is None:
        raise RuntimeError("上游骨干没有 img_enc（不是 DITR image 版骨干？）")
    return encoder


def freeze_vision(model):
    """显式冻结：requires_grad=False + eval() + 覆盖 train()；返回冻结审计信息。"""
    encoder = vision_encoder(model)
    if not isinstance(encoder, nn.Module):
        # 作者给出的冻结包装：本身无参数、无训练态，不需要也不能改写
        return {"trainable_parameters": 0, "parameters": 0, "training": False,
                "wrapper": type(encoder).__name__,
                "note": "img_enc 为上游冻结包装（dinov2_frozen=True），未做任何改写"}
    encoder.requires_grad_(False)
    encoder.eval()
    encoder.train = MethodType(frozen_train, encoder)
    trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    if trainable:
        raise RuntimeError(f"冻结后视觉编码器仍有 {trainable} 个可训练参数")
    return {"trainable_parameters": trainable,
            "parameters": sum(p.numel() for p in encoder.parameters()),
            "training": bool(encoder.training)}


def verify_vision_frozen(model):
    """每个 epoch 的 model.train() 之后复核：编码器仍在 eval 且没有任何可训练参数。"""
    encoder = vision_encoder(model)
    if not isinstance(encoder, nn.Module):
        return {"training": False, "trainable_parameters": 0,
                "wrapper": type(encoder).__name__}
    trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    if encoder.training or trainable:
        raise RuntimeError(
            f"冻结失效：img_enc.training={encoder.training} 可训练参数={trainable}"
            "（model.train() 之后必须保持 eval 且 requires_grad=False）")
    return {"training": False, "trainable_parameters": 0}
