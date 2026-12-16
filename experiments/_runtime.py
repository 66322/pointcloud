"""实验运行时：训练循环、两个后端、16 类指标。

**属于 experiments/，不依赖 `pointcloud_lab`。** 每个实验目录只需要提供
``model.py``（自己的机制 + ``install(model, api, ...)``）与 ``configs/*.json``，
再用本模块跑训练/评测，不必各自复制 200 行循环。

两个后端：

``mock``
    本机 CPU 可跑的最小 DITR 替身：4 级池化/反池化、图像编码器（把像素图当特征图）、
    投影赋值、分割头。它**不是**真实精度，只用来证明"入口 → 配置 → 模型 → 机制 → 指标"连通。

``upstream``
    固定版本的 DITR 源码（``paths.local.json`` 的 ``ditr_root``），服务器专用。
"""
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

CLASS_NAMES = (
    "barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
    "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
    "other_flat", "sidewalk", "terrain", "manmade", "vegetation",
)


# ------------------------------------------------------------------ 基础类
class Point(dict):
    """模拟上游 ``Point``：同时支持 ``point.feat`` 与 ``point["feat"]``。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


class PointLinear(nn.Module):
    """作用在 Point 上的线性层（上游 ``proj`` / ``proj_skip`` 的语义）。"""

    def __init__(self, channels):
        super().__init__()
        self.linear = nn.Linear(channels, channels)

    def forward(self, point):
        if isinstance(point, dict):
            result = Point(point)
            result["feat"] = self.linear(point["feat"])
            return result
        return self.linear(point)


class SerializedPooling(nn.Module):
    """每 2 个点并成 1 簇；朴素地把图像特征一起 max 池化（基线行为）。"""

    def __init__(self, channels):
        super().__init__()
        self.reduce = "max"
        self.linear = nn.Linear(channels, channels)

    def forward(self, point):
        inverse = torch.arange(len(point["coord"]), device=point["coord"].device) // 2
        size = int(inverse.max().item()) + 1 if len(inverse) else 0
        feat = self.linear(point["feat"])
        pooled = feat.new_full((size, feat.shape[1]), -torch.inf)
        pooled.scatter_reduce_(0, inverse[:, None].expand_as(feat), feat, reduce="amax")
        coord = point["coord"].new_zeros((size, 3))
        coord.index_add_(0, inverse, point["coord"])
        coord = coord / torch.bincount(inverse, minlength=size)[:, None].clamp_min(1)
        result = Point(coord=coord, feat=pooled, pooling_parent=point, pooling_inverse=inverse)
        for key in ("image_feat", "lab_image_valid"):
            if key in point:
                value = point[key]
                if value.dim() == 2:
                    pooled_value = value.new_full((size, value.shape[1]), -torch.inf)
                    pooled_value.scatter_reduce_(0, inverse[:, None].expand_as(value), value, reduce="amax")
                    result[key] = pooled_value
                else:
                    reduced = torch.zeros(size, dtype=torch.int32, device=value.device)
                    reduced.scatter_reduce_(0, inverse, value.int(), reduce="amax")
                    result[key] = reduced.bool()
        return result


class SerializedUnpooling(nn.Module):
    """朴素反池化：proj + proj_skip + 全点图像注入（不区分有效性）。"""

    def __init__(self, channels):
        super().__init__()
        self.proj = PointLinear(channels)
        self.proj_skip = PointLinear(channels)
        self.proj_image_feat = nn.Linear(channels, channels)
        self.traceable = False

    def forward(self, point):
        parent = point.pop("pooling_parent")
        inverse = point.pop("pooling_inverse")
        point, parent = self.proj(point), self.proj_skip(parent)
        image = self.proj_image_feat(parent["image_feat"])
        parent["feat"] = parent["feat"] + point["feat"][inverse] + image
        return parent


class MockImageEncoder(nn.Module):
    """把像素图直接当特征图（``output_channels`` = 像素通道数）。"""

    def __init__(self, channels):
        super().__init__()
        self.output_channels = channels

    def forward(self, data):
        return data["image_pixels"]


# ------------------------------------------------------------------ mock 后端
def _point_validity(data, features, patch):
    uv = data["image_coord"] / patch
    height, width = features.shape[-2:]
    return (data["image_mask"].bool() & torch.isfinite(uv).all(-1)
            & (uv[..., 0] >= 0) & (uv[..., 0] < width)
            & (uv[..., 1] >= 0) & (uv[..., 1] < height))


point_validity = _point_validity


def get_image_feat(encoder, data):
    """上游契约：返回 (每视角特征图, 辅助信息, patch)。"""
    maps = encoder(data)
    return maps, None, data.get("patch", 1)


def assign_image_feat(data, maps, patch, missing=None):
    """把每视角特征图按 image_coord 取到点上（无效点用 missing 或 0）。

    上游 ``maps`` 是 5 维 ``(B, V, C, H, W)``；mock 只支持单帧批（B=1）。
    """
    if maps.dim() == 5:
        if maps.shape[0] != 1:
            raise ValueError("mock 后端只支持单帧批的图像特征")
        maps = maps[0]
    views, channels, height, width = maps.shape
    coord = (data["image_coord"] / patch)
    x = coord[..., 0].long().clamp(0, width - 1)
    y = coord[..., 1].long().clamp(0, height - 1)
    view_index = torch.arange(views, device=maps.device)[None, :].expand_as(y)
    gathered = maps[view_index, :, y, x]                          # (N, V, C)
    valid = _point_validity(data, maps, patch)
    weights = valid.to(gathered.dtype)[..., None]
    total = (gathered * weights).sum(1)
    count = weights.sum(1).clamp_min(1)
    features = total / count
    if missing is not None and missing.shape[0] == features.shape[1]:
        features = torch.where(valid.any(1, keepdim=True), features, missing.to(features.dtype))
    return features


def run_point_backbone(backbone, point_class, data):
    """跑 4 级编码/解码（图像特征已在 data["image_feat"] 里）。"""
    point = point_class(coord=data["coord"], feat=data["feat"])
    point["image_feat"] = data["image_feat"]
    point["lab_image_valid"] = _point_validity(data, data["image_pixels"], data.get("patch", 1)).any(-1)
    # 实验自带的辅助张量（投票谱系、支撑度、质量等）原样带入
    for key, value in data.items():
        if key.startswith("lab_") and key not in {"lab_image_valid", "lab_image_feat"}:
            point[key] = value
    for pool in backbone.enc:
        point = pool(point)
    for unpool in backbone.dec:
        point = unpool(point)
    return point


class MockDITR(nn.Module):
    def __init__(self, channels=16, classes=16, stages=4, classes_input=4):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.img_enc = MockImageEncoder(channels)
        self.backbone.enc = nn.ModuleList([SerializedPooling(channels) for _ in range(stages)])
        self.backbone.dec = nn.ModuleList([SerializedUnpooling(channels) for _ in range(stages)])
        self.backbone.missing_feature_embedding = nn.Parameter(torch.zeros(channels))
        self.seg_head = nn.Linear(channels, classes)
        self.criteria = nn.CrossEntropyLoss(ignore_index=-1)
        self.classes_input = classes_input

    def forward(self, data):
        maps, _, patch = get_image_feat(self.backbone.img_enc, data)
        inputs = dict(data, image_mask=_point_validity(data, maps, patch))
        inputs["image_feat"] = assign_image_feat(inputs, maps, patch,
                                                 self.backbone.missing_feature_embedding)
        point = run_point_backbone(self.backbone, Point, inputs)
        return {"seg_logits": self.seg_head(point.feat)}


MOCK_API = SimpleNamespace(
    Point=Point, SerializedPooling=SerializedPooling, SerializedUnpooling=SerializedUnpooling,
    get_image_feat=get_image_feat, assign_image_feat=assign_image_feat,
    run_point_backbone=run_point_backbone,
)


def build_mock(config):
    channels = config.get("mock_channels", 16)
    return MockDITR(channels=channels, classes=config.get("classes", 16)), MOCK_API


def synthetic_batch(config, generator, *, vision=True):
    """形状与真实数据一致的合成批（无真实场景）。"""
    points = config.get("mock_points", config["batch_size"] * 4)
    views = config.get("cameras", 6)
    channels = config.get("mock_channels", 16)
    data = {
        "coord": torch.randn(points, 3, generator=generator) * config.get("mock_coord_scale", 5),
        "feat": torch.randn(points, channels, generator=generator),
        "offset": torch.tensor([points]),
        "segment": torch.randint(0, 16, (points,), generator=generator),
        "image_coord": torch.rand(points, views, 2, generator=generator) * 6 - 1,
        "image_mask": torch.rand(points, views, generator=generator) > 0.55,
        "patch": 1,
    }
    data["segment"][::11] = -1
    if vision:
        size = config.get("mock_image_size", 8)
        # 上游契约：图像特征是 5 维 (B, V, C, H, W)，mock 只跑单帧批
        data["image_pixels"] = torch.randn(1, views, channels, size, size, generator=generator)
        data["image"] = torch.randn(points, channels, generator=generator)
        data["image_coord"] = torch.rand(points, views, 2, generator=generator) * size
    return data


def mock_batches(config, seed, *, vision=True):
    generator = torch.Generator().manual_seed(seed)
    while True:
        yield synthetic_batch(config, generator, vision=vision)


def build_upstream(paths, config):
    """固定 DITR 源码（服务器）。"""
    import sys as _sys
    ditr_root = Path(paths["ditr_root"])
    if not ditr_root.exists():
        raise FileNotFoundError(f"上游 DITR 源码不存在：{ditr_root}；本机只能跑 mock 后端")
    _sys.path.insert(0, str(ditr_root))
    from pointcept.engines.defaults import default_config_parser
    from pointcept.models import build_model, build_dataset
    import pointcept.models.point_transformer_v3.point_transformer_v3m1_image as api

    cfg = default_config_parser(str(ditr_root / paths["config"]), {})
    cfg.data[config.get("train_split", "train")].data_root = paths["data_root"]
    return build_model(cfg.model), api, cfg, build_dataset(cfg.data[config.get("train_split", "train")])


# ------------------------------------------------------------------ 训练/评测
def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def train_steps(model, batches, config, steps):
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config["max_lr"])
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    losses, extras = [], []
    model.train()
    for _ in range(steps):
        data = next(batches)
        output = model(data)
        logits, targets = output["seg_logits"], data["segment"]
        # 模型自己拥有目标函数（可能含额外正则）；没有提供时用标准交叉熵
        if "loss" in output:
            loss = output["loss"]
        else:
            valid = targets >= 0
            loss = (F.cross_entropy(logits[valid].float(), targets[valid])
                    if valid.any() else logits.float().sum() * 0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        extra = {key: float(value.detach()) for key, value in output.items()
                 if key.startswith("lab_") and torch.is_tensor(value) and value.numel() == 1}
        if extra:
            extras.append(extra)
    after = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    changed = sum(1 for n, v in before.items() if n in after and not torch.equal(v, after[n]))
    added = sorted(set(after) - set(before))
    return {"losses": losses, "changed_parameters": changed, "added_parameters": added,
            "extra_losses": extras}


def confusion(pred, target, classes=16):
    pred, target = pred.reshape(-1), target.reshape(-1)
    mask = target != -1
    return torch.bincount(classes * target[mask].long() + pred[mask].long(),
                          minlength=classes * classes).reshape(classes, classes)


def scores(matrix):
    support = matrix.sum(1)
    intersection = matrix.diagonal()
    union = support + matrix.sum(0) - intersection
    iou = torch.where(union > 0, intersection / union.clamp_min(1), torch.zeros_like(intersection))
    accuracy = torch.where(support > 0, intersection / support.clamp_min(1),
                           torch.zeros_like(intersection))
    return {
        "miou_pct": float(100 * iou.mean()),
        "macc_pct": float(100 * accuracy.mean()),
        "oa_pct": float(100 * intersection.sum() / support.sum().clamp_min(1)),
        "labelled_points": int(support.sum()),
        "per_class_iou_pct": {name: (float(100 * value) if union[index] > 0 else None)
                              for index, (name, value) in enumerate(zip(CLASS_NAMES, iou))},
        "target_support": support.tolist(),
    }


def evaluate_batches(model, batches, count):
    matrix = torch.zeros(16, 16, dtype=torch.int64)
    model.eval()
    with torch.no_grad():
        for _ in range(count):
            data = next(batches)
            logits = model(data)["seg_logits"]
            matrix += confusion(logits.argmax(-1), data["segment"]).cpu()
    return scores(matrix)
