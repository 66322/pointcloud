"""两个后端：本地 CPU 的 mock 骨干（可跑通）与服务器上的真实 DITR。

``mock`` 用来在本机验证"入口 → 配置 → 模型 → 训练循环 → 指标"整条链真的连通，
它复刻了 F0 需要的最小结构（4 级池化/反池化 + 图像特征 + 分割头），不是真实精度。

``upstream`` 用固定的 DITR 源码（``paths.local.json`` 的 ``ditr_root``）构建真实模型，
**只在服务器使用**；本机没有上游源码与数据，不假装能跑。

依赖：torch + 固定上游（仅 upstream 后端）。不导入 pointcloud_lab。
"""
import sys
from pathlib import Path

import json
from pathlib import Path

import torch
from torch import nn

try:
    from .model import point_validity
except ImportError:
    from model import point_validity


# ---------------------------------------------------------------- mock 后端
class SerializedPooling(nn.Module):
    """最小可用的池化：每 2 个点并成 1 个簇，记录 inverse 供反池化使用。"""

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
        if "image_feat" in point:
            # 朴素池化：图像特征一起 max 池化（不区分有效/无效点，这是基线行为）
            image = point["image_feat"]
            pooled_image = image.new_full((size, image.shape[1]), -torch.inf)
            pooled_image.scatter_reduce_(0, inverse[:, None].expand_as(image), image, reduce="amax")
            result["image_feat"] = pooled_image
        return result


class PointLinear(nn.Module):
    """作用在 Point 上的线性层（上游 proj/proj_skip 的语义：吃 Point，吐 Point）。"""

    def __init__(self, channels):
        super().__init__()
        self.linear = nn.Linear(channels, channels)

    def forward(self, point):
        if isinstance(point, dict):
            result = Point(point)
            result["feat"] = self.linear(point["feat"])
            return result
        return self.linear(point)


class SerializedUnpooling(nn.Module):
    """最小可用的反池化：proj + proj_skip + 图像特征注入（未被 F0 替换时的基线路径）。"""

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
        # 朴素注入（对照基线）：不区分有效/无效点，正是 F0 要修掉的行为
        image = self.proj_image_feat(parent["image_feat"])
        parent["feat"] = parent["feat"] + point["feat"][inverse] + image
        return parent


class Point(dict):
    """提供属性访问的 dict，模拟上游 Point 的用法（``point.feat`` / ``point["feat"]``）。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


class MockDITR(nn.Module):
    """4 级编码/解码 + 图像特征注入的最小 DITR 替身。"""

    def __init__(self, channels=16, classes=16, stages=4):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.img_enc = nn.Module()
        self.backbone.img_enc.output_channels = channels
        self.backbone.enc = nn.ModuleList([SerializedPooling(channels) for _ in range(stages)])
        self.backbone.dec = nn.ModuleList([SerializedUnpooling(channels) for _ in range(stages)])
        self.seg_head = nn.Linear(channels, classes)
        self.criteria = nn.CrossEntropyLoss(ignore_index=-1)

    def forward(self, data):
        point = Point(coord=data["coord"], feat=data["feat"])
        if "image" in data and data["image"] is not None:
            point["image_feat"] = data["image"]
            # point_validity 需要特征图的 (H, W)；mock 里用与 image_coord 范围一致的 4×4 占位
            views = data["image_coord"].shape[1]
            dummy = data["image"].new_zeros(views, 4, 4)
            point["lab_image_valid"] = point_validity(data, dummy, data.get("patch", 1)).any(-1)
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        return {"seg_logits": self.seg_head(point["feat"])}


MOCK_API = sys.modules[__name__]          # mock 后端的 api 就是本模块的序列化类


def build_mock(config, *, channels=16, classes=16):
    return MockDITR(channels=channels, classes=classes), MOCK_API


# ------------------------------------------------------------ upstream 后端
def build_upstream(paths, config):
    """用固定的 DITR 源码构建真实模型与数据（服务器用）。"""
    ditr_root = Path(paths["ditr_root"])
    if not ditr_root.exists():
        raise FileNotFoundError(f"上游 DITR 源码不存在：{ditr_root}；本机只能跑 --backend mock")
    sys.path.insert(0, str(ditr_root))

    from pointcept.engines.defaults import default_config_parser
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset
    import pointcept.models.point_transformer_v3.point_transformer_v3m1_image as api

    cfg = default_config_parser(str(ditr_root / paths["config"]), {})
    split = config.get("train_split", "train")
    cfg.data[split].data_root = paths["data_root"]
    model = build_model(cfg.model)
    dataset = build_dataset(cfg.data[split])
    return model, api, cfg, dataset


# ---------------------------------------------------------------- 链路检查辅助
def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def synthetic_batch(config, generator):
    """mock 后端用的合成批：形状与真实数据一致，但不含真实场景。"""
    points = config["batch_size"] * 4
    cameras = config.get("cameras", 6)
    channels = config.get("mock_channels", 16)
    data = {
        "coord": torch.randn(points, 3, generator=generator) * 5,
        "feat": torch.randn(points, channels, generator=generator),
        "image": torch.randn(points, channels, generator=generator),
        # 约 1/6 的投影落在图像外（[-1,5) 配 4×4 假特征图），掩码再随机挡掉一部分，
        # 合成数据的"有效比例"因此接近真实的 ~60%，否则隔离与否无法区分。
        "image_coord": torch.rand(points, cameras, 2, generator=generator) * 6 - 1,
        "image_mask": torch.rand(points, cameras, generator=generator) > 0.55,
        "segment": torch.randint(0, 16, (points,), generator=generator),
        "offset": torch.tensor([points]),
        "patch": 1,
    }
    data["segment"][::11] = -1          # 忽略标签，与真实数据一致
    return data


def mock_loader(config, seed):
    generator = torch.Generator().manual_seed(seed)
    while True:
        yield synthetic_batch(config, generator)


def trainable_snapshot(model):
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()
            if parameter.requires_grad}
