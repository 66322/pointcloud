"""§5.1 图像细节、网格与偏航 —— 固定 L2 四层 control 权重的推理期图像输入评测。

同一份 EXP-L2 末轮权重（`paired_mixed_14_2ep` 两轮微调末轮）、同一 6019 帧、单次恒等变换、
同一归一化与同一 patch 网格，只改**推理期图像输入**：

* `a_baseline`：原图 resize 到 378×672（已有三项 82.320 / 78.656 / 78.859 直接引用；
  本变体只用于口径自检，不需要跑）。
* `b_upsampled`：先到 378×672，再双三次放大到 518×924（插值在归一化之前）。
* `c_direct`：原图直接 resize 到 518×924。

偏航 ±3° 用 `pointcloud_lab.proposal_data.camera_geometry(xyz, cams, (518, 924), ...)` 在目标
分辨率直接重算 `image_coord`/`image_mask`，并在 Image* 变换之后覆盖，避免被 `ImageResize`
二次缩放。该几何由 `LargeImageReader` 在原始帧上算好并暂存，`LabLargeImageGeometry`
只负责在图像变换之后把暂存值写回。

用法（服务器，仓库根目录，GPU 0 或 1）：

    python experiments/image/large_image_inference/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/image/large_image_inference/configs/large_image_inference.json \\
        --variant c_direct --condition clean --gpu 0 \\
        --out runs/large_image_inference/c_direct_clean/eval
"""
import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

import paths as experiment_paths
import preprocess

CLASSES = experiment_paths.CLASSES
CLASS_NAMES = experiment_paths.CLASS_NAMES
IGNORE = experiment_paths.IGNORE


# ---------------------------------------------------------------- 命令行与装配

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True, help="paths.local.json")
    parser.add_argument("--config", required=True, help="本组协议配置 large_image_inference.json")
    parser.add_argument("--variant", choices=experiment_paths.VARIANTS, required=True)
    parser.add_argument("--condition", choices=experiment_paths.CONDITIONS, required=True)
    parser.add_argument("--weight", help="覆盖 paths.local.json 的 l2_control_weight")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", required=True, help="评测输出目录（写 summary.json / eval_config.py）")
    parser.add_argument("--warmup", type=int, default=20, help="计时前跳过的帧数（指标仍计全部帧）")
    parser.add_argument("--limit", type=int, help="只跑前 N 帧；必须同时给 --allow-subset")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args()


def absolute(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def build_config(paths, protocol, output, weight):
    from pointcept.engines.defaults import default_config_parser
    overrides = {"save_path": str(output), "weight": str(weight), "resume": False,
                 "seed": protocol["seed"], "wandb_project": None, "evaluate": True,
                 "model.backbone.dinov2_frozen": False}
    cfg = default_config_parser(paths["config"], overrides)
    for split in ("train", "val", "test"):
        cfg.data[split].data_root = paths["data_root"]
    cfg.hooks = []
    return cfg


def register_transforms():
    from pointcept.datasets.transform import TRANSFORMS
    for name, module in (("LabBicubicUpsample", LabBicubicUpsample),
                         ("LabLargeImageGeometry", LabLargeImageGeometry)):
        if name not in TRANSFORMS.module_dict:
            TRANSFORMS.register_module(name=name, module=module)


def transform_groups(split):
    """按实际应用顺序返回待扫描的变换列表（split transform → test post_transform）。"""
    groups = [split["transform"]]
    test_config = split.get("test_cfg")
    if test_config and test_config.get("post_transform"):
        groups.append(test_config["post_transform"])
    return groups


def step_type(step):
    if isinstance(step, dict):
        return step.get("type")
    return getattr(step, "type", None)


def configure_image_input(cfg, variant, hw, baseline_hw):
    """把上游 Image* 流水线改成目标变体，并放入几何覆盖步骤。

    * 变体 C：ImageResize 直接改成目标尺寸（同上游核，一次重采样）。
    * 变体 B：ImageResize 保持普通分辨率，紧跟双三次放大（在归一化之前）。
    * 三个变体都在最后一个 Image* 步骤之后覆盖 image_coord/image_mask。
    """
    split = cfg.data.test
    if not split.get("test_cfg"):
        raise SystemExit("该 DITR 配置的 test split 没有 test_cfg（test_mode 流水线），"
                         "无法保证与历史评测相同的单次恒等变换；请核对 paths.local.json 的 config")
    split.test_mode = True
    split.test_cfg.aug_transform = [[]]  # 单次恒等变换，不做 TTA
    groups = transform_groups(split)
    order = []
    for group in groups:
        for index, step in enumerate(group):
            name = step_type(step)
            if name:
                order.append((group, index, name))
    resizes = [item for item in order if item[2] == "ImageResize"]
    if len(resizes) != 1:
        raise SystemExit(f"期望恰好一个 ImageResize，实际 {len(resizes)} 个：{[i[2] for i in order]}")
    if any(item[0] is not groups[0] for item in order if item[2].startswith("Image")):
        raise SystemExit("Image* 变换不全在 split['transform'] 里（有的在 test post_transform，"
                         "会在体素采样之后才跑）；本入口的整帧几何覆盖不支持这种顺序，"
                         "请核对 paths.local.json 的 config")
    resize_group, resize_index, _ = resizes[0]
    resize_step = resize_group[resize_index]
    current = tuple(int(value) for value in resize_step["size"])
    if current != tuple(baseline_hw):
        raise SystemExit(f"配置里的 ImageResize 尺寸 {current} 与登记基线 {tuple(baseline_hw)} 不同，"
                         "先核对 paths.local.json 的 config 是否是 378×672 的 DITR 配置")
    images = [item for item in order if item[2].startswith("Image")]
    last_group, last_index, last_name = images[-1]
    resize_position = order.index(resizes[0])
    for position, item in enumerate(order):
        if item[2] == "ImageNormalize" and position < resize_position:
            raise SystemExit("ImageNormalize 出现在 ImageResize 之前，插值就不再在归一化之前完成")
    insertions = []
    if variant == "c_direct":
        resize_step["size"] = [int(hw[0]), int(hw[1])]
    elif variant == "b_upsampled":
        insertions.append((resize_group, resize_index + 1,
                           {"type": "LabBicubicUpsample", "size": [int(hw[0]), int(hw[1])]}))
    insertions.append((last_group, last_index + 1,
                       {"type": "LabLargeImageGeometry", "size": [int(hw[0]), int(hw[1])]}))
    # 同一下标时先插几何、再插双三次，保证顺序为 [ImageResize, 双三次, 几何覆盖]。
    rank = {"LabLargeImageGeometry": 1, "LabBicubicUpsample": 0}
    for group, index, step in sorted(insertions, key=lambda item: (item[1], rank[item[2]["type"]]),
                                     reverse=True):
        group.insert(index, step)
    names = [step_type(step) for group in transform_groups(cfg.data.test) for step in group]
    if names.index("LabLargeImageGeometry") < (names.index("LabBicubicUpsample")
                                              if "LabBicubicUpsample" in names else -1):
        raise SystemExit(f"变换顺序错误：{names}")
    return {group_index: [step_type(step) for step in group]
            for group_index, group in enumerate(transform_groups(cfg.data.test))}


def configure_image_keys(split):
    """保证 image_coord/image_mask 作为逐点字段穿过测试期采样并进入 Collect。"""
    transforms = list(split["transform"])
    if split.get("test_mode"):
        test_config = split["test_cfg"]
        transforms += [test_config["voxelize"], *test_config["post_transform"]]
    for step in transforms:
        if step_type(step) in {"GridSample", "Collect"}:
            step["keys"] = tuple(dict.fromkeys((*step["keys"], "image_coord", "image_mask")))


def normalisation_spec(cfg):
    """记录上游 ImageNormalize 的 mean/std（运行时读取，不猜）。"""
    for group in transform_groups(cfg.data.test):
        for step in group:
            if step_type(step) != "ImageNormalize":
                continue
            mean = list(step.get("mean", [])) if isinstance(step, dict) else []
            std = list(step.get("std", [])) if isinstance(step, dict) else []
            if len(mean) == 3 and len(std) == 3:
                return {"mean": [float(value) for value in mean],
                        "std": [float(value) for value in std],
                        "source": "上游 DITR 配置的 ImageNormalize（B/C 与 A 相同，插值在它之前）"}
    return {"mean": None, "std": None, "source": "未在 test 变换里找到 ImageNormalize"}


# ---------------------------------------------------------------- 两个变换

class LabBicubicUpsample:
    """ImageResize 之后、归一化之前，把普通图双三次放大到目标分辨率（变体 B）。"""

    def __init__(self, size=(518, 924)):
        self.size = (int(size[0]), int(size[1]))

    def __call__(self, data):
        current = preprocess.image_hw(data["image"])
        if current == self.size:
            return data
        if current != experiment_paths.BASELINE_HW:
            raise ValueError(f"双三次放大前图像尺寸 {current} 不是约定的 "
                             f"{experiment_paths.BASELINE_HW}；核对 ImageResize 是否被改动")
        data["image"] = preprocess.bicubic_resize(data["image"], self.size)
        if "image_coord" in data:
            data["image_coord"] = preprocess.scale_coords(data["image_coord"], current, self.size)
        return data


class LabLargeImageGeometry:
    """Image* 变换之后，写回目标分辨率重算的 image_coord/image_mask。"""

    def __init__(self, size=(518, 924)):
        self.size = (int(size[0]), int(size[1]))

    def __call__(self, data):
        stash = data.pop("lab_geometry", None)
        if stash is None:
            raise ValueError("缺少 LargeImageReader 暂存的几何；确认 dataset.get_data 已被本入口接管")
        size = preprocess.image_hw(data["image"])
        if size != self.size:
            raise ValueError(f"图像实际尺寸 {size} 与目标 {self.size} 不一致："
                             "ImageResize 未被改到目标分辨率或其它变换又缩放了图像")
        coord = np.asarray(data["coord"]).reshape(-1, 3)
        image_coord = np.ascontiguousarray(stash["image_coord"], dtype=np.float32)
        image_mask = np.ascontiguousarray(stash["image_mask"], dtype=bool)
        if len(image_coord) != len(coord):
            raise ValueError(f"暂存投影点数 {len(image_coord)} 与当前点数 {len(coord)} 不一致")
        data["image_coord"] = image_coord
        data["image_mask"] = image_mask
        return data


class LargeImageReader:
    """把上游原始帧投影到目标分辨率，并暂存一份供 Image* 变换后覆盖。

    原始图像（原生尺寸）保持不动，由上游 ImageResize 负责重采样；本读取器只做投影：
    `camera_geometry(xyz, cams 内参按目标比例换算, hw, condition)`。因为直接算在目标分辨率，
    后续 ImageResize 对坐标的任何缩放都会被 `LabLargeImageGeometry` 覆盖掉。

    同时把本帧原始点（未做任何三维增强）、标签、相机与外参留在 `self.last`，供距离分层、
    覆盖率与「同块异类点」离线诊断使用。
    """

    def __init__(self, dataset, hw, condition):
        self.dataset = dataset
        self.reader = dataset.get_data
        self.hw = (int(hw[0]), int(hw[1]))
        self.condition = condition
        self.last = {}

    def __call__(self, index):
        from pointcloud_lab.proposal_data import camera_geometry

        raw = self.reader(index)
        info = self.dataset.data_list[index % len(self.dataset.data_list)]
        cameras = info["cams"]
        images = np.asarray(raw["image"])
        if images.ndim != 4:
            raise ValueError(f"期望逐相机 NHWC 原始图像，实际 shape={images.shape}")
        native_hw = preprocess.image_hw(images)
        xyz = np.asarray(raw["coord"], dtype=np.float64).reshape(-1, 3)
        geometry = camera_geometry(xyz, preprocess.scale_intrinsics(cameras, native_hw, self.hw),
                                   self.hw, self.condition)
        image_coord = np.ascontiguousarray(geometry["image_coord"], dtype=np.float32)
        image_mask = np.ascontiguousarray(geometry["image_mask"], dtype=bool)
        raw["image_coord"] = image_coord
        raw["image_mask"] = image_mask
        raw["lab_geometry"] = {"image_coord": image_coord.copy(),
                               "image_mask": image_mask.copy()}
        self.last = {"xyz": xyz, "label": np.asarray(raw["segment"]).reshape(-1),
                     "cams": cameras, "native_hw": native_hw,
                     "projected_mask": image_mask, "name": raw.get("name")}
        return raw


# ---------------------------------------------------------------- 计时

class Timeline:
    """GPU 事件计时（图像编码/对应/整次前向）与 CPU 墙钟计时（读盘/端到端）。"""

    def __init__(self, torch_module, device):
        self.torch = torch_module
        self.device = device
        self.active = False
        self.events = {}
        self.walls = {}
        self.counts = {}

    def open(self, kind):
        if not self.active:
            return None
        start = self.torch.cuda.Event(enable_timing=True)
        end = self.torch.cuda.Event(enable_timing=True)
        start.record()
        return kind, start, end

    def close(self, pair):
        if pair is not None:
            pair[2].record()
            self.events.setdefault(pair[0], []).append((pair[1], pair[2]))

    def add_wall(self, kind, seconds):
        self.walls[kind] = self.walls.get(kind, 0.0) + seconds
        self.counts[kind] = self.counts.get(kind, 0) + 1

    def gpu_totals(self):
        self.torch.cuda.synchronize(self.device)
        return {kind: sum(start.elapsed_time(end) for start, end in pairs) / 1000.0
                for kind, pairs in self.events.items()}


def instrument_model(model, api, timeline):
    """给冻结图像编码器与跨模态对应分别加计时；不改前向数值。"""
    backbone = model.module.backbone if hasattr(model, "module") else model.backbone
    encoder = backbone.img_enc
    state = {"pairs": []}

    def before_encoder(module, inputs):
        state["pairs"].append(timeline.open("image_encode"))

    def after_encoder(module, inputs, output):
        timeline.close(state["pairs"].pop() if state["pairs"] else None)

    encoder.register_forward_pre_hook(before_encoder)
    encoder.register_forward_hook(after_encoder)
    original = api.assign_image_feat

    def timed_assign(*args, **kwargs):
        pair = timeline.open("correspondence")
        result = original(*args, **kwargs)
        timeline.close(pair)
        return result

    api.assign_image_feat = timed_assign
    return backbone


# ---------------------------------------------------------------- 指标

def check_labels(label):
    label = np.asarray(label).reshape(-1)
    invalid = (label < -1) | ((label >= CLASSES) & (label != IGNORE))
    if invalid.any():
        values = sorted({int(value) for value in label[invalid]})
        raise ValueError(f"标签超出合法范围（0..{CLASSES - 1} / -1 / {IGNORE}）：{values[:8]}")
    return label


def confusion(predicted, target):
    target = np.asarray(target).reshape(-1)
    keep = (target >= 0) & (target < CLASSES)
    return np.bincount(CLASSES * target[keep] + np.asarray(predicted)[keep],
                       minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)


def scores(matrix):
    support = matrix.sum(1)
    intersection = matrix.diagonal()
    union = support + matrix.sum(0) - intersection
    iou = np.where(union > 0, intersection / np.maximum(union, 1), 0.0)
    accuracy = np.where(support > 0, intersection / np.maximum(support, 1), 0.0)
    return {
        "miou_pct": float(100 * iou.mean()),
        "macc_pct": float(100 * accuracy.mean()),
        "oa_pct": float(100 * intersection.sum() / max(int(support.sum()), 1)),
        "labelled_points": int(support.sum()),
        "per_class": {
            name: {"iou_pct": float(100 * iou[index]),
                   "accuracy_pct": float(100 * accuracy[index]),
                   "support": int(support[index]), "union": int(union[index]),
                   "tp": int(intersection[index]),
                   "fp": int(matrix[:, index].sum() - intersection[index]),
                   "fn": int(support[index] - intersection[index])}
            for index, name in enumerate(CLASS_NAMES) if support[index] > 0},
    }


def distance_masks(xyz):
    distance = np.linalg.norm(np.asarray(xyz, dtype=np.float64).reshape(-1, 3)[:, :3], axis=1)
    return {name: (distance >= low) & (distance < high)
            for name, low, high in experiment_paths.DISTANCE_BANDS}


def frame_probabilities(model, frame, device, collate_fn, timeline):
    """逐片段前向 → index 累加概率 → 原始点还原；同时带回逐点 image_mask。"""
    labels = frame["segment"]
    probabilities = np.zeros((len(labels), CLASSES), dtype=np.float32)
    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"测试帧缺少 fragment_list：{frame.get('name')}")
    point_mask = None
    with torch.inference_mode():
        for fragment in fragments:
            collated = collate_fn([fragment])
            data = {key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor)
                          else value) for key, value in collated.items()}
            pair = timeline.open("model_forward")
            logits = model(data)["seg_logits"]
            timeline.close(pair)
            index = data["index"].reshape(-1).long().cpu().numpy()
            soft = logits.reshape(-1, CLASSES).float().softmax(-1).detach().cpu().numpy()
            np.add.at(probabilities, index, soft)
            mask = data.get("image_mask")
            if mask is None:
                raise ValueError("片段缺少 image_mask：确认 image_coord/image_mask 已加入 GridSample/Collect keys")
            mask = mask.detach().cpu().numpy().reshape(-1, mask.shape[-1])
            if len(mask) != len(index):
                raise ValueError(f"image_mask 行数 {len(mask)} 与 index 数 {len(index)} 不一致")
            if point_mask is None:
                point_mask = np.zeros((len(labels), mask.shape[1]), dtype=bool)
            np.logical_or.at(point_mask, index, mask)
    masses = probabilities.sum(-1, keepdims=True)
    if not np.all(masses > 0):
        raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
    probabilities = probabilities / masses
    if point_mask is None:
        point_mask = np.zeros((len(labels), len(experiment_paths.EXPECTED_CAMERAS)), dtype=bool)
    labels = check_labels(labels)
    if "origin_segment" in frame:
        origin = check_labels(frame["origin_segment"])
        inverse = np.asarray(frame["inverse"])
        if (inverse.shape != (len(origin),) or not np.issubdtype(inverse.dtype, np.integer)
                or (inverse < 0).any() or (inverse >= len(probabilities)).any()):
            raise ValueError(f"原始点 inverse 映射非法：{frame.get('name')}")
        probabilities = probabilities[inverse]
        point_mask = point_mask[inverse]
        labels = origin
    if len(labels) != len(probabilities):
        raise ValueError(f"原始点标签与概率数量不一致：{frame.get('name')}")
    return probabilities, labels, point_mask


# ---------------------------------------------------------------- 主流程

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    output = absolute(args.out)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    status_path.write_text(json.dumps({"status": "running", "variant": args.variant,
                                       "condition": args.condition, "gpu": args.gpu},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    try:
        report = _main(args, output)
    except BaseException as error:
        status_path.write_text(json.dumps(
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise
    status_path.write_text(json.dumps({"status": "completed", "variant": args.variant,
                                       "condition": args.condition},
                                      ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{args.variant}/{args.condition}] frames={report['frames']} "
          f"mIoU={report['miou_pct']:.3f} mAcc={report['macc_pct']:.3f} "
          f"OA={report['oa_pct']:.3f} coverage={report['coverage']['projected_pct']:.2f}% "
          f"-> {output}", flush=True)


def _main(args, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol = json.loads(absolute(args.config).read_text(encoding="utf-8"))
    paths = experiment_paths.load_paths(args.paths)
    weight_path = absolute(args.weight) if args.weight else Path(paths["weight"])
    if not weight_path.is_file():
        raise SystemExit(f"找不到 L2 control 末轮权重：{weight_path}")
    if protocol["validation_frames"] != experiment_paths.VALIDATION_FRAMES:
        raise SystemExit("协议配置的 validation_frames 与 paths 常量不一致")
    hw = experiment_paths.input_hw(args.variant)
    baseline_hw = experiment_paths.BASELINE_HW
    if tuple(protocol["target_hw"]) != experiment_paths.TARGET_HW:
        raise SystemExit("协议配置的 target_hw 与 paths 常量不一致")

    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    import timm
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset
    from pointcept.datasets.utils import collate_fn
    from pointcept.utils.env import set_seed
    from pointcloud_lab.model_init import checkpoint_only_dino_init

    cfg = build_config(paths, protocol, output, weight_path)
    pipeline = configure_image_input(cfg, args.variant, hw, baseline_hw)
    configure_image_keys(cfg.data.test)
    normalisation = normalisation_spec(cfg)
    register_transforms()
    cfg = default_setup(cfg)
    set_seed(protocol["seed"])
    cfg.dump(str(output / "eval_config.py"))

    dataset = build_dataset(cfg.data.test)
    frames = len(dataset)
    expected = protocol["validation_frames"]
    if args.limit:
        if not args.allow_subset:
            raise SystemExit("--limit 必须与 --allow-subset 同时使用；子集结果不能当主比较")
        if args.limit < 1 or args.limit > frames:
            raise SystemExit(f"--limit 需在 1..{frames}")
        frames = args.limit
    if frames != expected and not args.allow_subset:
        raise SystemExit(f"验证集帧数 {frames} 与协议登记值 {expected} 不一致"
                         "（确需子集请加 --allow-subset）")

    api = importlib.import_module("pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
    with checkpoint_only_dino_init(timm):
        model = build_model(cfg.model)
    state = torch.load(weight_path, map_location="cpu", weights_only=False)
    lab = state.get("lab") or {}
    method = lab.get("method")
    protocol_id = (lab.get("protocol") or {}).get("id")
    if method != "control" or protocol_id != protocol["reuse_weights"]["protocol_id"]:
        raise SystemExit(f"该权重不是登记的 L2 四层 control 末轮：method={method!r} "
                         f"protocol={protocol_id!r}（期望 control / "
                         f"{protocol['reuse_weights']['protocol_id']!r}）")
    model.load_state_dict({key.removeprefix("module."): value
                           for key, value in state["state_dict"].items()}, strict=True)
    device = torch.device("cuda")
    model.to(device).eval()
    registry = {"path": str(weight_path), "bytes": int(weight_path.stat().st_size),
                "task": protocol["reuse_weights"]["task"], "method": method,
                "protocol_id": protocol_id, "epoch": state.get("epoch"),
                "strict_load": True}

    reader = LargeImageReader(dataset, hw, args.condition)
    dataset.get_data = reader
    timeline = Timeline(torch, device)
    backbone = instrument_model(model, api, timeline)
    backbone.img_enc.requires_grad_(False)
    backbone.img_enc.eval()

    matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    band_matrices = {name: np.zeros((CLASSES, CLASSES), dtype=np.int64)
                     for name, _, _ in experiment_paths.DISTANCE_BANDS}
    coverage = {"labelled_points": 0, "projected": 0, "model_input": 0,
                "per_camera": np.zeros(len(experiment_paths.EXPECTED_CAMERAS), dtype=np.int64)}
    diagnostic = {"patches_nonempty": 0, "patches_mixed": 0,
                  "labelled_point_camera_pairs": 0, "pairs_in_mixed_patch": 0}
    total_wall_start = time.perf_counter()
    try:
        for position in range(frames):
            timeline.active = position >= args.warmup
            frame_start = time.perf_counter()
            frame = dataset[position]
            if timeline.active:
                timeline.add_wall("read", time.perf_counter() - frame_start)
            probabilities, labels, point_mask = frame_probabilities(
                model, frame, device, collate_fn, timeline)
            predicted = probabilities.argmax(-1)
            matrix += confusion(predicted, labels)
            last = reader.last
            if last.get("xyz") is None:
                raise SystemExit("LargeImageReader 未留下本帧原始点；确认 dataset.get_data 已被接管")
            xyz = np.asarray(last["xyz"], dtype=np.float64).reshape(-1, 3)
            if len(xyz) != len(labels):
                raise SystemExit(f"原始点数 {len(xyz)} 与打分点数 {len(labels)} 不一致；"
                                 "检查上游 val split 是否丢弃了点或改变了原始点顺序")
            for name, mask in distance_masks(xyz).items():
                band_matrices[name] += confusion(predicted[mask], labels[mask])
            scored = (labels >= 0) & (labels < CLASSES)
            coverage["labelled_points"] += int(scored.sum())
            projected = np.asarray(last["projected_mask"], dtype=bool)
            if projected.shape[1] != len(coverage["per_camera"]):
                raise SystemExit(f"投影相机数 {projected.shape[1]} 与登记的六路不一致")
            coverage["projected"] += int((projected.any(1) & scored).sum())
            coverage["per_camera"] += (projected & scored[:, None]).sum(0)
            coverage["model_input"] += int((point_mask.any(1) & scored).sum())
            if last.get("cams") is not None:
                begin = time.perf_counter()
                stats = preprocess.mixed_patch_stats(xyz, last["cams"], labels, last["native_hw"])
                if timeline.active:
                    timeline.add_wall("mixed_patch_diagnostic", time.perf_counter() - begin)
                for key, value in stats.items():
                    diagnostic[key] += int(value)
            if timeline.active:
                timeline.add_wall("end_to_end", time.perf_counter() - frame_start)
    finally:
        dataset.get_data = reader.reader
    total_wall = time.perf_counter() - total_wall_start

    overall = scores(matrix)
    gpu = timeline.gpu_totals()
    timed = max(frames - args.warmup, 1)
    walls = {kind: value / timed for kind, value in timeline.walls.items()}
    image_encode = gpu.get("image_encode", 0.0)
    correspondence = gpu.get("correspondence", 0.0)
    model_forward = gpu.get("model_forward", 0.0)
    timing = {
        "frames": frames, "frames_timed": timed,
        "wall_seconds_total": total_wall,
        "wall_seconds_per_frame": {kind: round(value, 6) for kind, value in walls.items()},
        "gpu_seconds_per_frame": {kind: round(value / timed, 6) for kind, value in gpu.items()},
        "point_network_seconds_per_frame": round(
            max(model_forward - image_encode - correspondence, 0.0) / timed, 6),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "scope": ("读盘=数据流水线墙钟（含解码与 CPU 变换）；图像编码=冻结 DINOv2 前向的 "
                  "GPU 事件；对应=assign_image_feat；点网络=整次前向减前两项；"
                  "端到端=每帧读盘到指标累加，含离线诊断与逐帧同步"),
    }

    denominator = max(coverage["labelled_points"], 1)
    coverage_report = {
        "denominator_labelled_points": coverage["labelled_points"],
        "projected_pct": 100.0 * coverage["projected"] / denominator,
        "model_input_pct": 100.0 * coverage["model_input"] / denominator,
        "per_camera_projected_pct": {name: 100.0 * int(coverage["per_camera"][index]) / denominator
                                     for index, name in enumerate(experiment_paths.EXPECTED_CAMERAS)},
        "definition": "投影=当前条件下至少一路相机有效的原始点；模型输入=片段 image_mask 回填后的同一批点",
    }
    mixed_report = {
        **diagnostic,
        "mixed_patch_pct": (100.0 * diagnostic["patches_mixed"]
                            / max(diagnostic["patches_nonempty"], 1)),
        "pairs_in_mixed_patch_pct": (100.0 * diagnostic["pairs_in_mixed_patch"]
                                     / max(diagnostic["labelled_point_camera_pairs"], 1)),
        "definition": (f"普通分辨率 {experiment_paths.BASELINE_HW} 的 "
                       f"{experiment_paths.PATCH}×{experiment_paths.PATCH} 块内出现多于一个类别；"
                       "按 clean 几何定义，仅诊断，不进主指标"),
    }

    baseline = protocol["baseline_scores"][args.condition]
    report = {
        "experiment": experiment_paths.EXPERIMENT_ID,
        "schema": protocol["schema"],
        "variant": args.variant,
        "condition": args.condition,
        "angle_degrees": experiment_paths.ANGLE_DEGREES[args.condition],
        "frames": frames,
        "seed": protocol["seed"],
        "batch_size": experiment_paths.BATCH_SIZE,
        "weights": registry,
        "image_input": {"hw": list(hw), "patch": experiment_paths.PATCH,
                        "grid": list(preprocess.patch_grid(hw)), "normalisation": normalisation,
                        "single_identity_transform": True,
                        "variant_definition": {"a_baseline": "原图直接 resize 到 378×672（复用已有三项）",
                                               "b_upsampled": "378×672 再双三次放大到 518×924",
                                               "c_direct": "原图直接 resize 到 518×924"}[args.variant]},
        "pipeline_steps": pipeline,
        "point_level": "fragment_index_accumulation_then_origin_inverse",
        "protocol": protocol,
        "config_path": str(absolute(args.config)),
        "paths_source": paths["source"],
        **overall,
        "strata": {name: scores(value) for name, value in sorted(band_matrices.items())},
        "coverage": coverage_report,
        "diagnostics": {"mixed_patch": mixed_report},
        "timing": timing,
        "reference": {"variant": "a_baseline", "condition": args.condition,
                      "miou_pct": baseline["miou_pct"], "receipt": baseline["receipt"],
                      "delta_pp": float(overall["miou_pct"] - baseline["miou_pct"])},
        "subset": bool(args.allow_subset and frames != protocol["validation_frames"]),
    }
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
