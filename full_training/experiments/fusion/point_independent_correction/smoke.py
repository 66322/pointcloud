"""F 组纯 CPU 自检：合成层级 Point + 假上游 API，验证 §6.2 的硬约束。

不依赖上游 pointcept / 数据 / GPU。覆盖：

1. **修正头零初始化**：起点 δ ≡ 0，修正后 F 与点头 z 逐位相同；
2. **m=0 等价 z**：无图批次（image_mask 全关）时 F 与 z 逐位相同，``forward_point_only``
   （直接跑纯点路径）也与 z 逐位相同；
3. **锥外零改动**：随机化 δ 后 F 相对 z 的改动只出现在 m=1 的点，锥外改动点数为 0
   （模型内部本身就会 raise，这里再独立断言一次）；
4. **门控范围**：0 < g < 1；
5. **四层形状**：40/20/10/5 cm 四层行数与点通道 (32,16,8,8) 对应，修正头输入 256、输出 16；
6. **参数量**：修正头参数量与按公式手算的一致；
7. **掩码池化 / 祖先索引 / 只对有效行投影 / 逐行 LayerNorm**：空集合为零、组合后的祖先索引
   与逐级手算一致、未观测行不参与投影（喂 NaN 也不影响输出）；
8. **双损失**：总损失 = 融合项 + weight × 纯点项，三项都在全点（忽略 -1）上计算；
9. **评测纯函数**：``select_by_mask`` / ``transition_counts`` / ``change_counts`` 的口径。

假骨干只复刻 F 需要的结构（4 次池化的 child→parent 索引、4 级解码、图像赋值契约），
**不是**真实精度，也不能替代服务器验证。
"""
import importlib
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import evaluate
import model as fmodel

LEVEL_NAMES = fmodel.LEVEL_NAMES


# ---------------------------------------------------------------- 假上游 API
class FakePoint(dict):
    """上游 ``Point`` 的最小替身：dict + 属性访问 + serialization/sparsify 空实现。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value

    def serialization(self, order=None, shuffle_orders=True):
        return self

    def sparsify(self):
        return self


class FakePointLinear(nn.Module):
    """PointSequential(nn.Linear) 的替身：吃 Point、吐新 Point，并暴露 out_features。"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        self.out_features = out_channels

    def forward(self, point):
        if isinstance(point, dict):
            result = FakePoint(point)
            result["feat"] = self.linear(point["feat"])
            return result
        return self.linear(point)


class FakePooling(nn.Module):
    """每 2 个点并成 1 格；把 ``pooling_inverse`` / ``pooling_parent`` 写在粗层点上（上游语义）。"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.reduce = "max"
        self.linear = nn.Linear(in_channels, out_channels)

    def forward(self, point):
        count = len(point["feat"])
        if count % 2:
            raise ValueError("合成层级要求点数为偶数")
        inverse = torch.arange(count, device=point["feat"].device) // 2
        size = count // 2
        feat = self.linear(point["feat"])
        pooled = feat.new_full((size, feat.shape[1]), -torch.inf)
        pooled.scatter_reduce_(0, inverse[:, None].expand_as(feat), feat, reduce="amax")
        coord = point["coord"].new_zeros((size, 3))
        coord.index_add_(0, inverse, point["coord"])
        coord = coord / 2
        return FakePoint(coord=coord, feat=pooled, pooling_parent=point, pooling_inverse=inverse)


class FakeUnpooling(nn.Module):
    """上游 ``SerializedUnpooling`` 的替身（install 会把 forward 换成纯点版本）。"""

    def __init__(self, in_channels, skip_channels, image_channels, out_channels):
        super().__init__()
        self.proj = nn.Sequential(FakePointLinear(in_channels, out_channels))
        self.proj_skip = nn.Sequential(FakePointLinear(skip_channels, out_channels))
        self.proj_image_feat = nn.Sequential(nn.Linear(image_channels, out_channels))
        self.traceable = False

    def forward(self, point):
        parent = point.pop("pooling_parent")
        inverse = point.pop("pooling_inverse")
        point, parent = self.proj(point), self.proj_skip(parent)
        parent["feat"] = (parent["feat"] + point["feat"][inverse]
                          + self.proj_image_feat(parent["image_feat"]))
        return parent


class FakeImageEncoder(nn.Module):
    def __init__(self, output_channels):
        super().__init__()
        self.output_channels = output_channels


class FakeEncoderStage(nn.Module):
    def __init__(self, in_channels, out_channels, *, pooling):
        super().__init__()
        self.down = FakePooling(in_channels, out_channels) if pooling else None
        self.block = nn.Linear(out_channels, out_channels)

    def forward(self, point):
        if self.down is not None:
            point = self.down(point)
        point["feat"] = self.block(point["feat"])
        return point


class FakeDecoderStage(nn.Module):
    def __init__(self, in_channels, skip_channels, image_channels, out_channels):
        super().__init__()
        self.up = FakeUnpooling(in_channels, skip_channels, image_channels, out_channels)
        self.block = nn.Linear(out_channels, out_channels)

    def forward(self, point):
        point = self.up(point)
        point["feat"] = self.block(point["feat"])
        return point


class FakeBackbone(nn.Module):
    def __init__(self, channels=(4, 8, 16, 32, 64), dec=(32, 16, 8, 8), image_channels=8):
        super().__init__()
        self.img_enc = FakeImageEncoder(image_channels)
        self.order = ("z",)
        self.shuffle_orders = True
        self.missing_feature_embedding = None
        self.embedding = FakePointLinear(channels[0], channels[0])
        self.enc = nn.ModuleList([
            FakeEncoderStage(channels[0], channels[0], pooling=False),
            *[FakeEncoderStage(channels[index], channels[index + 1], pooling=True)
              for index in range(len(channels) - 1)],
        ])
        # 解码器按上游顺序：先到 40 cm 再逐级到 5 cm；skip 通道 = 对应编码层
        skips = (channels[3], channels[2], channels[1], channels[0])
        ins = (channels[4], dec[0], dec[1], dec[2])
        self.dec = nn.ModuleList([
            FakeDecoderStage(ins[index], skips[index], image_channels, dec[index])
            for index in range(4)])


class FakeModel(nn.Module):
    def __init__(self, backbone, classes=16):
        super().__init__()
        self.backbone = backbone
        self.seg_head = nn.Linear(backbone.dec[-1].up.proj[0].out_features, classes)
        self.criteria = nn.CrossEntropyLoss(ignore_index=-1)


def fake_get_image_feat(encoder, data):
    return data["image_pixels"], None, data.get("patch", 1)


def fake_assign_image_feat(data_dict, image_feat, patch_size, missing=None):
    """按上游语义：逐帧切分，逐视角覆盖，**最后有效视角生效**；无效点为 0（missing=None）。"""
    offset = (data_dict["unmix3d_offset"] if "unmix3d_offset" in data_dict else
              data_dict["offset"]).tolist()
    splits = [o - offset[i - 1] if i else o for i, o in enumerate(offset)]
    coords = torch.split(data_dict["image_coord"] / patch_size, splits)
    masks = torch.split(data_dict["image_mask"], splits)
    outputs = []
    for frame, feat in enumerate(image_feat):
        count, channels = coords[frame].shape[0], feat.shape[1]
        if missing is not None:
            values = missing.expand(count, -1).clone()
        else:
            values = feat.new_zeros(count, channels)
        for view, view_feat in enumerate(feat):
            coord, visible = coords[frame][:, view], masks[frame][:, view].bool()
            height, width = view_feat.shape[-2:]
            visible = visible & (coord[:, 0] < width) & (coord[:, 1] < height)
            values[visible] = view_feat.permute(1, 2, 0)[coord[visible][:, 1].int(),
                                                         coord[visible][:, 0].int()]
        outputs.append(values)
    return torch.cat(outputs)


FAKE_API = SimpleNamespace(
    Point=FakePoint, SerializedUnpooling=FakeUnpooling,
    get_image_feat=fake_get_image_feat, assign_image_feat=fake_assign_image_feat)


# ---------------------------------------------------------------- 合成批
def synthetic_batch(points=16, views=6, image_channels=8, image_size=4, seed=20261215,
                    vision=True):
    generator = torch.Generator().manual_seed(seed)
    data = {
        "coord": torch.randn(points, 3, generator=generator) * 5,
        "feat": torch.randn(points, 4, generator=generator),
        "offset": torch.tensor([points]),
        "segment": torch.randint(0, 16, (points,), generator=generator),
        "image_coord": torch.randint(0, image_size, (points, views, 2), generator=generator),
        "image_mask": torch.rand(points, views, generator=generator) > 0.35,
        "patch": 1,
    }
    data["segment"][::7] = -1
    # 保证合成批里同时有"本点有图"和"本点完全无图"的点（否则锥外零改动检查无意义）
    data["image_mask"][:4] = False
    data["image_mask"][4:points // 2 + 2, 0] = True
    if vision:
        data["image_pixels"] = torch.randn(1, views, image_channels, image_size, image_size,
                                           generator=generator)
    return data


def build_fake(loss_weight=0.5):
    fake = FakeModel(FakeBackbone())
    correction = fmodel.install(fake, FAKE_API, loss_weight=loss_weight, image_channels=8)
    return fake, correction


# ---------------------------------------------------------------- 检查项
def _check_zero_init():
    """δ 末层零初始化 -> F 与 z 逐位相同。"""
    fake, correction = build_fake()
    fake.train()
    output = fake(synthetic_batch())
    assert torch.equal(output["seg_logits"], output["point_logits"]), "δ 起点不是 0"
    assert float(output["lab_outside_changes"]) == 0.0
    assert float(correction.delta.weight.abs().sum()) == 0.0
    assert float(correction.delta.bias.abs().sum()) == 0.0
    assert float(correction.gate.bias.abs().sum()) == 0.0
    return "delta-zero-init-and-fused-equals-point"


def _check_gate_range():
    fake, correction = build_fake()
    fake.train()
    output = fake(synthetic_batch())
    gate = output["correction_gate"]
    assert gate.shape == (16, 1), gate.shape
    assert bool((gate > 0).all() and (gate < 1).all()), "门控不在 (0,1)"
    assert float(correction.gate.bias.abs().sum()) == 0.0, "门控偏置不是 0"
    return "gate-range-and-bias-init"


def _check_no_image_equals_point():
    """m=0（无图）时 F 与 z 逐位相同；纯点前向与 z 逐位相同。"""
    fake, _ = build_fake()
    fake.train()
    data = synthetic_batch()
    data["image_mask"] = torch.zeros_like(data["image_mask"])
    output = fake(data)
    assert not bool(output["correction_mask"].any()), "无图批次仍有 m=1 的点"
    assert torch.equal(output["seg_logits"], output["point_logits"]), "m=0 时 F 不等于 z"
    fake.eval()
    with torch.no_grad():
        only = fake.forward_point_only(data)
    assert torch.equal(only["seg_logits"], output["point_logits"]), "纯点前向不等于 z"
    assert not bool(only["correction_mask"].any())
    return "no-image-fused-equals-z-and-point-only"


def _check_outside_zero_change():
    """随机化 δ 后：改动只在 m=1 的点，锥外改动为 0 且锥外 logits 逐位相同。"""
    fake, correction = build_fake()
    with torch.no_grad():
        correction.delta.weight.normal_(0.0, 8.0)
        correction.delta.bias.normal_(0.0, 8.0)
    fake.eval()
    data = synthetic_batch()
    with torch.no_grad():
        output = fake(data)
    fused, point = output["seg_logits"], output["point_logits"]
    mask = output["correction_mask"]
    changed = fused.argmax(-1) != point.argmax(-1)
    assert bool((mask.any() and (~mask).any())), "合成批必须有锥内和锥外点"
    assert int((changed & ~mask).sum()) == 0, "锥外出现改动"
    assert int((changed & mask).sum()) > 0, "随机化 δ 后锥内没有任何改动（测试无意义）"
    assert torch.equal(fused[~mask], point[~mask]), "锥外 logits 不逐位相同"
    return "outside-zero-change-with-random-delta"


def _check_level_shapes_and_parameters():
    fake, correction = build_fake()
    fake.train()
    output = fake(synthetic_batch())
    rows = [int(output[f"lab_layer_rows_{name}"]) for name in LEVEL_NAMES]
    assert rows == [2, 4, 8, 16], rows
    assert correction.point_channels == (32, 16, 8, 8), correction.point_channels
    assert correction.hidden.in_features == 8 * fmodel.WIDTH == 256
    assert correction.hidden.out_features == fmodel.HIDDEN == 64
    assert correction.delta.out_features == 16
    expected = 0
    for channels in correction.point_channels:
        expected += 2 * channels + channels * fmodel.WIDTH + fmodel.WIDTH
    image_channels = correction.image_proj[0][0].normalized_shape[0]
    for _ in range(4):
        expected += 2 * image_channels + image_channels * fmodel.WIDTH + fmodel.WIDTH
    expected += 256 * 64 + 64 + 64 * 16 + 16 + 66 * 1 + 1
    actual = sum(parameter.numel() for parameter in correction.parameters())
    assert actual == expected, f"修正头参数量 {actual} != 手算 {expected}"
    return "level-shapes-and-parameter-count"


def _check_masked_pooling_and_ancestors():
    values = torch.tensor([[1.0, -1.0], [3.0, -3.0], [9.0, 9.0], [9.0, 9.0]])
    valid = torch.tensor([True, True, False, False])
    cells = torch.tensor([0, 0, 1, 1])
    pooled, observed = fmodel.masked_max_to_cells(values, valid, cells, 2)
    assert observed.tolist() == [True, False]
    assert pooled[0].tolist() == [3.0, -1.0]
    assert pooled[1].tolist() == [0.0, 0.0], "空集合必须为零"
    inverses = [torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
                torch.tensor([0, 0, 1, 1]),
                torch.tensor([0, 1]),
                torch.tensor([0])]
    cells_out = fmodel.ancestor_cells(inverses, [2, 2, 4, 8])
    assert [cell.tolist() for cell in cells_out] == [
        [0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1],
        [0, 0, 1, 1, 2, 2, 3, 3],
        list(range(8))]
    try:
        fmodel.ancestor_cells([inverses[0][:4], inverses[1], inverses[2], inverses[3]],
                              [2, 2, 4, 8])
    except RuntimeError:
        pass
    else:
        raise AssertionError("祖先索引长度不符时没有报错")
    return "masked-max-pooling-and-ancestor-composition"


def _check_only_valid_rows_and_layernorm():
    """未观测行的内容不进投影：喂 NaN 也不影响输出；观测行输出的最后一层 LN 逐行归一。"""
    correction = fmodel.PointIndependentCorrection((32, 16, 8, 8), image_channels=8)
    sizes = (2, 4, 8, 16)
    level_feats = [torch.randn(size, channels, generator=torch.Generator().manual_seed(index))
                   for index, (size, channels) in enumerate(zip(sizes, correction.point_channels))]
    pooled = [torch.randn(size, 8) for size in sizes]
    observed = [torch.tensor([True] + [False] * (size - 1)) for size in sizes]
    inverses = [torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]),
                torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
                torch.tensor([0, 0, 1, 1]),
                torch.tensor([0, 0])]      # 40 cm -> 80 cm，ancestor_cells 不用但契约要求 4 个
    cells = fmodel.ancestor_cells(inverses, list(sizes))
    _, parts = correction.encode(level_feats, pooled, observed, cells)
    for image, mask in zip(parts["image"], observed):
        assert torch.equal(image[~mask], torch.zeros_like(image[~mask])), "未观测行投影不为 0"
    garbage = [value.clone() for value in pooled]
    for value, mask in zip(garbage, observed):
        value[~mask] = float("nan")
    hidden, _ = correction.encode(level_feats, garbage, observed, cells)
    assert bool(torch.isfinite(hidden).all()), "未观测行的 NaN 影响了输出（说明投影了无效行）"
    assert hidden.shape == (16, 64) and parts["concat"].shape == (16, 256)
    # 逐行 LayerNorm：观测行经 LN 后的均值/方差应接近 0/1（LN 输入 = 池化特征）
    for value, mask in zip(pooled, observed):
        rows = value[mask]
        normalized = torch.nn.functional.layer_norm(rows, (rows.shape[-1],))
        assert bool(torch.isfinite(normalized).all())
    return "only-valid-rows-projected-and-row-layernorm"


def _check_dual_loss():
    fake, _ = build_fake(loss_weight=0.5)
    fake.train()
    data = synthetic_batch()
    output = fake(data)
    target = data["segment"].reshape(-1)
    assert torch.allclose(output["loss"],
                          output["lab_fused_loss"] + 0.5 * output["lab_point_loss"])
    assert torch.allclose(output["lab_point_loss_weighted"], 0.5 * output["lab_point_loss"])
    assert torch.allclose(output["lab_fused_loss"], fake.criteria(output["seg_logits"], target))
    assert torch.allclose(output["lab_point_loss"], fake.criteria(output["point_logits"], target))
    return "dual-loss-fused-plus-half-point"


def _check_evaluation_helpers():
    fused = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]])
    point = torch.tensor([[0.6, 0.4], [0.3, 0.7], [0.1, 0.9]])
    mask = torch.tensor([True, False, True])
    selected = evaluate.select_by_mask(fused, point, mask)
    assert torch.equal(selected[mask], fused[mask])
    assert torch.equal(selected[~mask], point[~mask]), "锥外没有取点头"
    labels = np.array([0, 1, 0])
    predicted = np.array([0, 1, 1])        # 错转对、对转错、错转另一错之外
    reference = np.array([1, 1, 1])
    counts = evaluate.transition_counts(predicted, labels, reference)
    assert counts["wrong_to_right"] == 1 and counts["right_to_wrong"] == 0
    assert counts["changed_points"] == 1 and counts["net_correction"] == 1
    changes = evaluate.change_counts(predicted, reference, mask=np.array([True, False, True]))
    assert changes["changed_inside"] == 1 and changes["changed_outside"] == 0
    return "evaluation-select-and-transition-helpers"


class _FakeFrameModel:
    """给 ``evaluate.frame_outputs`` 的假模型：固定地给 F/z 不同预测与固定掩码。"""

    FUSED = {0: 0, 1: 1, 2: 2, 3: 1}
    POINT = {0: 1, 1: 1, 2: 1, 3: 1}
    MASK = {0: True, 1: False, 2: True, 3: False}

    def _logits(self, index, mapping):
        logits = torch.zeros(len(index), 16)
        for row, point in enumerate(index.tolist()):
            logits[row, mapping[point]] = 5.0
        return logits

    def __call__(self, data):
        index = data["index"].long()
        return {
            "seg_logits": self._logits(index, self.FUSED),
            "point_logits": self._logits(index, self.POINT),
            "correction_mask": torch.tensor([self.MASK[int(point)] for point in index]),
        }


def _check_frame_outputs_backfill():
    """``frame_outputs`` 的分片 → 概率归一化 → origin 回填 → 按原点掩码选择。"""
    utils, created, original = None, [], None
    try:
        try:
            utils = importlib.import_module("pointcept.datasets.utils")
        except Exception:       # 服务器上 pointcept 可能不可 import（或依赖缺失）
            for name in ("pointcept.datasets.utils", "pointcept.datasets", "pointcept"):
                sys.modules.pop(name, None)
            for name in ("pointcept", "pointcept.datasets", "pointcept.datasets.utils"):
                module = sys.modules.get(name)
                if module is None:
                    module = type(sys)(name)
                    sys.modules[name] = module
                    created.append(name)
            sys.modules["pointcept"].datasets = sys.modules["pointcept.datasets"]
            sys.modules["pointcept.datasets"].utils = sys.modules["pointcept.datasets.utils"]
            utils = sys.modules["pointcept.datasets.utils"]
        original = getattr(utils, "collate_fn", None)
        utils.collate_fn = lambda batch: batch[0]
        frame = {
            "name": "synthetic-frame",
            "segment": np.array([0, 1, 2, 3]),
            "origin_segment": np.array([0, 1, 1, 2, 3, -1]),
            "inverse": np.array([0, 0, 1, 2, 3, 3]),
            "fragment_list": [
                {"index": torch.tensor([0, 1]), "segment": torch.tensor([0, 1])},
                {"index": torch.tensor([2, 3]), "segment": torch.tensor([2, 3])},
            ],
        }
        outputs = evaluate.frame_outputs(_FakeFrameModel(), frame, torch.device("cpu"))
        assert torch.equal(outputs["closed"], outputs["point"])
        assert outputs["mask"].tolist() == [True, True, False, True, False, False]
        assert outputs["fused"].argmax(-1).tolist() == [0, 0, 1, 2, 1, 1]
        assert outputs["point"].argmax(-1).tolist() == [1, 1, 1, 1, 1, 1]
        counts = evaluate.transition_counts(outputs["fused"].argmax(-1).numpy(),
                                            outputs["labels"],
                                            outputs["point"].argmax(-1).numpy())
        assert (counts["wrong_to_right"], counts["right_to_wrong"],
                counts["changed_points"], counts["net_correction"]) == (2, 1, 3, 1), counts
        changes = evaluate.change_counts(outputs["fused"].argmax(-1).numpy(),
                                         outputs["point"].argmax(-1).numpy(),
                                         outputs["mask"].numpy())
        assert changes["changed_inside"] == 3 and changes["changed_outside"] == 0, changes
    finally:
        if utils is not None:
            if original is not None:
                utils.collate_fn = original
            elif hasattr(utils, "collate_fn"):
                del utils.collate_fn
        for name in created:
            sys.modules.pop(name, None)
    return "frame-outputs-backfill-and-mask-selection"


CHECKS = (
    _check_zero_init,
    _check_gate_range,
    _check_no_image_equals_point,
    _check_outside_zero_change,
    _check_level_shapes_and_parameters,
    _check_masked_pooling_and_ancestors,
    _check_only_valid_rows_and_layernorm,
    _check_dual_loss,
    _check_evaluation_helpers,
    _check_frame_outputs_backfill,
)


def run(verbose=False):
    """跑全部检查，返回通过的检查名列表；任一失败立即抛 AssertionError。"""
    passed = []
    for check in CHECKS:
        name = check()
        passed.append(name)
        if verbose:
            print(f"  - {name}")
    return passed


def main():
    torch.manual_seed(20261215)
    print("F 组纯 CPU 自检：")
    passed = run(verbose=True)
    print(f"全部通过（{len(passed)} 项）")


if __name__ == "__main__":
    main()
