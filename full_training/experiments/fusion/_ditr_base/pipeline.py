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
import importlib
import multiprocessing as mp
from pathlib import Path
import sys
from types import MethodType

import numpy as np
import torch
from torch import nn

RING = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
CONDITIONS = ("clean", "only_front", "none")
MISSING = {"none": (), "only_front": ("CAM_FRONT",)}


def _v3_masks():
    """V3 掩码模块：把 full_training 根目录显式加入 sys.path（上游会 chdir 到 ditr_root）。"""
    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module("experiments.v3.masks")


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
    """只屏蔽被去掉的相机（原版口径），保留相机槽位与点顺序；另存 V3 原始六路与原点身份。

    - ``original`` 保持旧语义不变：``(coord.copy(), 切换后 mask.any(-1), segment.copy())``，
      旧调用 ``coords, frustum, labels = dataset.get_data.original`` 逐项兼容。
    - 新增（V3，不替换旧字段）：
      ``raw6`` 未施加工况的六列布尔掩码（按相机名重排为 ``RING`` 规范列序）；
      ``origin_index`` 原点行号；``origin_coord`` / ``origin_labels`` 原点坐标与标签副本；
      ``origin_image_coord`` 原点像素坐标副本（原始列序）；``origin_available`` 与
      ``origin_legal_views``（``raw6 & keep & finite & 图内``，规范列序，逐视角布尔）；
      ``origin_identity`` 帧身份（dataset 行号、frame name、原点数、相机名、工况）与
      ``origin_meta``（data_list 条目副本）。
    - 有 worker 时这些属性属于执行 ``__call__`` 的进程；需要随帧显式传递时用
      ``attach_extras=True``，返回字典带 ``v3_frame_info``（是否被上游 Collect/collate 保留
      未在本机核对，默认关闭，避免给旧训练批引入未知键）。
    """

    def __init__(self, dataset, reader, condition, *, attach_extras=False, blank_images=False):
        if condition not in CONDITIONS:
            raise ValueError(f"未知相机条件：{condition}（可选 {CONDITIONS}）")
        self.dataset = dataset
        self.reader = spawn_safe_reader(dataset, reader)
        self.condition = condition
        self.attach_extras = bool(attach_extras)
        self.blank_images = bool(blank_images)

    def __call__(self, index):
        frame = self.reader(index)
        names = tuple(self.dataset.data_list[index % len(self.dataset.data_list)]["cams"])
        chosen = selected_views(names, self.condition)
        if frame["image_mask"].shape[1] != len(names) or set(names) != set(RING):
            raise ValueError("原始 image_mask 的列必须与 nuScenes 六个具名相机一致")
        keep = np.array([name in chosen for name in names], dtype=bool)
        raw_mask = frame["image_mask"]
        mask = raw_mask & keep
        # 上游 prepare_test_data 不保留原点掩码，分片后不能再拿代表点的可见性代替它。
        self.original = (frame["coord"].copy(), mask.any(-1), frame["segment"].copy())

        # ---- V3 附加信息：未切换 raw6 与原点身份（不改变上面 original 的旧语义）
        v3_masks = _v3_masks()
        permutation = list(v3_masks.camera_permutation(names))
        raw6 = np.asarray(v3_masks.canonicalize_views(raw_mask, names), dtype=bool)
        keep_canonical = v3_masks.keep_camera_mask(self.condition, v3_masks.CAMERA_ORDER)
        available = raw6 & keep_canonical[None, :]
        coord = frame.get("image_coord")
        legal = None
        bounds_checked = False
        if coord is not None:
            coord_array = np.asarray(coord)
            if coord_array.ndim != 3 or coord_array.shape[:2] != raw_mask.shape \
                    or coord_array.shape[-1] != 2:
                raise ValueError(f"image_coord{tuple(coord_array.shape)} 与 image_mask"
                                 f"{tuple(raw_mask.shape)} 不匹配，无法计算原点合法视角")
            coord_canonical = coord_array[:, permutation, :]
            finite = np.isfinite(coord_canonical).all(-1)
            image = frame.get("image")
            if image is not None and hasattr(image, "shape") and len(image.shape) in (3, 4, 5):
                shape = tuple(int(size) for size in image.shape)
                if len(shape) in (3, 4) and shape[-1] == 3:
                    # 上游 NuScenesDataset.get_data 返回 np.stack(images)：原始帧是通道在最后的
                    # (CAM, H, W, 3)（如 (6, 900, 1600, 3)），不是训练批的 (B, V, C, H, W)。
                    height, width = shape[-3], shape[-2]
                else:
                    height, width = shape[-2], shape[-1]
                u, v = coord_canonical[..., 0], coord_canonical[..., 1]
                inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
                bounds_checked = True
            else:
                inside = np.ones_like(finite, dtype=bool)
            legal = available & finite & inside
        self.raw6 = raw6
        self.camera_names = names
        self.origin_available = available
        self.origin_legal_views = legal
        self.origin_legal_bounds_checked = bounds_checked
        self.origin_index = np.arange(len(raw6), dtype=np.int64)
        self.origin_coord = np.array(frame["coord"], copy=True)
        self.origin_labels = np.array(frame["segment"], copy=True)
        self.origin_image_coord = None if coord is None else np.array(coord, copy=True)
        self.origin_identity = {
            "dataset_index": int(index % len(self.dataset.data_list)),
            "frame_name": frame.get("name"),
            "n_origin": int(len(raw6)),
            "camera_names": tuple(names),
            "condition": self.condition,
        }
        meta = self.dataset.data_list[index % len(self.dataset.data_list)]
        self.origin_meta = {key: value for key, value in dict(meta).items() if key != "cams"}
        if self.blank_images:
            from experiments.v3.data_wiring import blank_camera_pixels

            frame = dict(frame, image=blank_camera_pixels(frame["image"], keep))
        if self.attach_extras:
            extras = {
                "raw6": raw6, "origin_index": self.origin_index.copy(),
                "origin_coord": self.origin_coord.copy(),
                "origin_labels": self.origin_labels.copy(),
                "origin_image_coord": None if self.origin_image_coord is None
                else self.origin_image_coord.copy(),
                "camera_names": tuple(names), "condition": self.condition,
                "frame_name": frame.get("name"),
                "origin_legal_views": None if legal is None else legal.copy(),
                "origin_available": available.copy(),
                "origin_identity": dict(self.origin_identity),
            }
            return dict(frame, image_mask=mask, v3_frame_info=extras)
        return dict(frame, image_mask=mask)


def condition_dataset(dataset, condition, *, attach_extras=False, blank_images=False):
    """把 data_root 数据集接到某个相机条件上（评测入口用，训练期用 clean 原样数据集）。"""
    dataset.get_data = NamedCameraReader(dataset, dataset.get_data, condition,
                                         attach_extras=attach_extras, blank_images=blank_images)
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
