"""原始点回填头（§3.4 第一行）—— 纯 CPU 结构自检（不需要数据/GPU/上游 pointcept）。

核对的是**计算口径与接线契约**，不代替真实训练或评测：

1. 协议 JSON 与底座协议常量一致；`raw_head.methods` 只含 zero/geom，缺 --method 时拒绝。
2. 格内 1/n 权重：每个已标注 5 cm 格总权重恰为 1（忽略点 0），跨帧不串格。
3. 加权 CE 数值 = 「格内平均 → 格间平均」的独立 numpy 手算。
4. 附加通道：`geom` = (原点坐标 − 代表点坐标)/0.05 与强度差；`zero` 全零、形状一致。
5. 零初始化：两组残差恒为 0，`origin_logits == origin_base_logits`（装头 = 原版 + 额外监督）。
6. 参数量：两组相同，等于 68→32→16 的公式值。
7. 回填索引校验：缺 origin_segment / 缺索引 / 越界 / 负值 / 坐标行数不符都点名报错。
8. install：重复安装拒绝、无 seg_head 拒绝、训练态缺原点字段报错、
   评测态无原点字段只返回代表点结果、`model.criteria` 前向后被还原。
9. 损失组合：原点加权 CE + 代表点 Lovász（权重各 1），四项原值/加权值都记录。
10. 逐轮统计：原始点/代表点比例、单类/多类格比例、各类支持、残差范数。

用法：`python experiments/point/raw_point_head/smoke.py`（纯 CPU，秒级）。
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import model as modelmod
import paths as pathmod

PROTOCOL = HERE / "configs" / "raw_head_50ep.json"
CLASSES = modelmod.CLASSES


# ------------------------------------------------------------------ 上游契约替身
class FakeLovasz(nn.Module):
    """替身 Lovász：只检查调用契约（logits, target）与权重，不实现作者算法。"""

    def __init__(self, value=1.25):
        super().__init__()
        self.value = float(value)
        self.calls = 0
        self.shapes = []

    def forward(self, logits, target):
        self.calls += 1
        self.shapes.append((tuple(logits.shape), tuple(target.shape)))
        return logits.sum() * 0.0 + self.value


class PlaceholderCriterion(nn.Module):
    """可调用的占位 criteria，避免把字符串误当成损失函数。"""

    def forward(self, logits, target):
        del target
        return logits.sum() * 0.0


class FakeModel(nn.Module):
    """替身 segmentor：`seg_head` 前的逐点特征就是「代表点解码特征」。"""

    def __init__(self, channels=8, classes=CLASSES):
        super().__init__()
        self.seg_head = nn.Linear(channels, classes)
        self.criteria = [nn.CrossEntropyLoss()]

    def forward(self, data):
        logits = self.seg_head(data["feat"])
        loss = sum((criterion(logits, data["segment"].reshape(-1)) for criterion in self.criteria),
                   logits.sum() * 0.0)
        return {"seg_logits": logits, "loss": loss}


def synthetic(cells=3, per_cell=3, frames=2, channels=8, seed=7):
    """构造带完整原点字段的小批：每个 5 cm 格有 1 个代表点、per_cell 个原始点。"""
    generator = torch.Generator().manual_seed(seed)
    half = modelmod.GRID / 2
    origin_coord, origin_label, origin_strength, inverse = [], [], [], []
    rep_coord, rep_strength, rep_label = [], [], []
    cursor = 0
    for _frame in range(frames):
        for cell in range(cells):
            # 代表点取 5 cm 格中心，原始点在格内 ±0.02（保证同格，格内偏移才非零且有界）
            base = torch.tensor([cell * 0.2 + half, half, half], dtype=torch.float32)
            sub = (torch.rand((per_cell, 3), generator=generator) * 0.04) - 0.02
            rep_coord.append(base)
            rep_strength.append(torch.tensor([0.4 + 0.01 * cell]))
            rep_label.append(torch.tensor(cell % 2))
            for row in range(per_cell):
                origin_coord.append(base + sub[row])
                origin_label.append(torch.tensor(cell % 2 if row != per_cell - 1 else 1 - cell % 2))
                origin_strength.append(torch.tensor([0.4 + 0.01 * cell + 0.02 * row]))
                inverse.append(torch.tensor(cursor))
            cursor += 1
    rep_coord = torch.stack(rep_coord)
    rep_strength = torch.stack(rep_strength)
    rep_label = torch.stack(rep_label)
    batch = {
        "feat": torch.randn((len(rep_coord), channels), generator=generator),
        "coord": rep_coord,
        "strength": rep_strength,
        "segment": rep_label,
        # 代表点按原帧给 offset（Mix3D 拼接后用 unmix3d_offset/offset 分帧）
        "offset": torch.tensor([cells * (_frame + 1) for _frame in range(frames)]),
        "origin_coord": torch.stack(origin_coord),
        "origin_strength": torch.stack(origin_strength),
        "origin_segment": torch.stack(origin_label),
        "inverse": torch.stack(inverse),
    }
    return batch


def install(method="geom", batch=None, lovasz=None):
    model = FakeModel(channels=(batch["feat"].shape[-1] if batch is not None else 8))
    report = modelmod.install_raw_point_head(
        model, method=method, grid=modelmod.GRID, hidden=modelmod.HIDDEN,
        lovasz=lovasz if lovasz is not None else FakeLovasz())
    return model, report


# ------------------------------------------------------------------ 独立手算
def hand_weights(label, cell):
    """独立 numpy 手算：每格已标注点权重 1/n。"""
    label = np.asarray(label).reshape(-1)
    cell = np.asarray(cell).reshape(-1)
    weight = np.zeros(len(label), dtype=np.float64)
    for value in np.unique(cell):
        rows = np.where((cell == value) & (label >= 0))[0]
        if len(rows):
            weight[rows] = 1.0 / len(rows)
    return weight


def hand_weighted_ce(logits, label, weight):
    logits = np.asarray(logits, dtype=np.float64)
    label = np.asarray(label).reshape(-1)
    weight = np.asarray(weight, dtype=np.float64)
    shift = logits - logits.max(1, keepdims=True)
    log_prob = shift - np.log(np.exp(shift).sum(1, keepdims=True))
    valid = label >= 0
    nll = -log_prob[np.arange(len(label)), label]
    return float((nll[valid] * weight[valid]).sum() / weight[valid].sum())


def main():
    print(f"原始点回填头自检（Python {sys.version.split()[0]}，torch {torch.__version__}，CPU）")
    passed = []

    def ok(name, detail=""):
        passed.append(name)
        print(f"[ok] {name}" + (f" — {detail}" if detail else ""))

    if "pointcept" in sys.modules:
        raise SystemExit("[自检失败] 自检不应导入上游 pointcept")
    ok("导入本包模块（未加载上游 pointcept）")

    # ---------------------------------------------------------------- 1 协议
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol)
    settings = modelmod.settings_from_protocol(protocol, "geom")
    if settings["methods"] != ("zero", "geom") or settings["grid"] != 0.05:
        raise SystemExit(f"[自检失败] raw_head 块解析不对：{settings}")
    try:
        modelmod.settings_from_protocol(protocol)
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] 没给 --method 时应拒绝（两组是两次训练）")
    ok("协议与底座常量一致、raw_head.methods 只含 zero/geom",
       f"epochs={values['epochs']} batch={values['batch_size']} seed={values['seed']} "
       f"grid={settings['grid']} hidden={settings['hidden']} rep_channels={settings['rep_channels']}")

    # ---------------------------------------------------------------- 2/3 格内权重与加权 CE
    batch = synthetic()
    label = batch["origin_segment"]
    # 帧号按代表点给（批里 offset 是代表点的），原始点继承代表点帧号
    frames = modelmod.point_frame_ids(batch, len(batch["coord"]))[batch["inverse"]]
    cell = modelmod.cell_ids(batch["origin_coord"], frames)
    weight, stats = modelmod.cell_statistics(label, cell)
    hand = hand_weights(label, cell.numpy())
    if not np.allclose(weight.numpy(), hand, atol=1e-9):
        raise SystemExit("[自检失败] 格内 1/n 权重与手算不一致")
    labelled = label >= 0
    sums = torch.zeros(int(cell.max()) + 1).index_add(0, cell[labelled], weight[labelled])
    per_cell = sums[(sums > 0)]
    if per_cell.numel() and not torch.allclose(per_cell, torch.ones_like(per_cell), atol=1e-6):
        raise SystemExit(f"[自检失败] 每格总权重不是 1：{per_cell.tolist()}")
    if float(weight[~labelled].abs().sum()) != 0.0:
        raise SystemExit("[自检失败] 忽略点仍带权重")
    if stats["labelled_cells"] != int((torch.unique(cell[labelled]).numel())):
        raise SystemExit(f"[自检失败] 已标注格数不对：{stats}")
    cross = modelmod.cell_ids(torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                              torch.tensor([0, 1]))
    if int(cross[0]) == int(cross[1]):
        raise SystemExit("[自检失败] 两帧同一坐标被并进同一格（Mix3D 串格）")
    ok("格内 1/n 权重：每格总权重 1、忽略点 0、跨帧不串格",
       f"格={stats['cells']} 已标注格={stats['labelled_cells']} "
       f"单类={stats['single_class_cells']} 多类={stats['multi_class_cells']}")

    generator = torch.Generator().manual_seed(11)
    logits = torch.randn((len(label), CLASSES), generator=generator)
    weighted, raw = modelmod.weighted_origin_ce(logits, label, weight)
    expected = hand_weighted_ce(logits.numpy(), label.numpy(), weight.numpy())
    if abs(float(weighted) - expected) > 1e-6:
        raise SystemExit(f"[自检失败] 加权 CE 与手算不一致：{float(weighted)} vs {expected}")
    if abs(float(raw) - float(F.cross_entropy(logits[labelled], label[labelled]))) > 1e-6:
        raise SystemExit("[自检失败] 未加权 CE 原值不对")
    ok("加权 CE = 格内平均→格间平均（独立 numpy 手算一致）",
       f"加权={float(weighted):.6f} 原值={float(raw):.6f}")

    # 每格点数不同：加权值与未加权值必须不同（否则 1/n 权重没生效）
    uneven_label = torch.tensor([1, 2, 3])
    uneven_cell = torch.tensor([0, 0, 1])
    uneven_weight, _ = modelmod.cell_statistics(uneven_label, uneven_cell)
    uneven_logits = torch.tensor([[0.5, -0.5, 1.0, 0.0] + [0.0] * (CLASSES - 4),
                                  [0.2, 0.7, -0.3, 0.1] + [0.0] * (CLASSES - 4),
                                  [-0.1, 0.4, 0.9, -0.2] + [0.0] * (CLASSES - 4)])
    uneven_weighted, uneven_raw = modelmod.weighted_origin_ce(uneven_logits, uneven_label,
                                                              uneven_weight)
    if uneven_weight.tolist() != [0.5, 0.5, 1.0]:
        raise SystemExit(f"[自检失败] 不等点数格的权重不对：{uneven_weight.tolist()}")
    if abs(float(uneven_weighted)
           - hand_weighted_ce(uneven_logits.numpy(), uneven_label.numpy(),
                              uneven_weight.numpy())) > 1e-6:
        raise SystemExit("[自检失败] 不等点数格的加权 CE 与手算不一致")
    if abs(float(uneven_weighted) - float(uneven_raw)) < 1e-6:
        raise SystemExit("[自检失败] 不等点数格上加权 CE 不应等于未加权 CE")
    ok("每格点数不同时 1/n 加权确实改变 CE（加权≠原值）",
       f"加权={float(uneven_weighted):.6f} 原值={float(uneven_raw):.6f}")

    # ---------------------------------------------------------------- 4 附加通道
    index = batch["inverse"]
    rep_coord = batch["coord"][index]
    rep_strength = batch["strength"][index]
    geom = modelmod.extra_channels("geom", batch["origin_coord"], rep_coord,
                                   batch["origin_strength"], rep_strength, modelmod.GRID)
    zero = modelmod.extra_channels("zero", batch["origin_coord"], rep_coord,
                                   batch["origin_strength"], rep_strength, modelmod.GRID)
    expected_offset = (batch["origin_coord"] - rep_coord) / modelmod.GRID
    expected_diff = batch["origin_strength"] - rep_strength
    if not torch.allclose(geom[:, :3], expected_offset) or not torch.allclose(geom[:, 3:], expected_diff):
        raise SystemExit("[自检失败] geom 附加通道数值与手算不一致")
    if geom.shape != zero.shape or float(zero.abs().sum()) != 0.0:
        raise SystemExit("[自检失败] zero 组附加通道不是同形状全零")
    if float(geom[:, :3].abs().max()) <= 0.0 or float(geom[:, 3:].abs().max()) <= 0.0:
        raise SystemExit("[自检失败] geom 附加通道没有实际变化（偏移/强度差恒为 0）")
    ok("附加通道：geom=(原点−代表点)/5cm + 强度差；zero 同形状全零",
       f"|offset|max={float(geom[:, :3].abs().max()):.4f} "
       f"|diff|max={float(geom[:, 3:].abs().max()):.4f}")

    # ---------------------------------------------------------------- 5/6 零初始化与参数量
    reports = {}
    for method in modelmod.METHODS:
        model, report = install(method, batch)
        head = model.lab_raw_point_head
        reports[method] = (report, sum(parameter.numel() for parameter in head.parameters()))
        if float(head.projection.weight.abs().sum()) != 0.0 or float(head.projection.bias.abs().sum()) != 0.0:
            raise SystemExit(f"[自检失败] {method} 组末层不是零初始化")
        result = model(modify(batch))
        if not torch.equal(result["origin_logits"], result["origin_base_logits"]):
            raise SystemExit(f"[自检失败] {method} 组零初始化时残差不为 0")
        expected_base = result["seg_logits"][result["origin_index"]]
        if not torch.allclose(result["origin_base_logits"], expected_base):
            raise SystemExit(f"[自检失败] {method} 组回填的基础分数不是代表点分数的按索引取值")
    zero_parameters = reports["zero"][1]
    geom_parameters = reports["geom"][1]
    formula = modelmod.head_parameters(batch["feat"].shape[-1], CLASSES, modelmod.HIDDEN)
    if zero_parameters != geom_parameters or zero_parameters != formula:
        raise SystemExit(f"[自检失败] 两组参数量应相同且等于公式值：zero={zero_parameters} "
                         f"geom={geom_parameters} 公式={formula}")
    ok("零初始化残差=0、回填=代表点分数按索引取值、两组参数量相同",
       f"params={formula}（68→32→16 同构）")

    # 残差头有非零权重时：zero 组输出与几何坐标无关（只增监督），geom 组必须随格内几何变化
    for method, expect_change in (("zero", False), ("geom", True)):
        model, _ = install(method, batch)
        head = model.lab_raw_point_head
        generator = torch.Generator().manual_seed(13)
        with torch.no_grad():
            head.projection.weight.normal_(generator=generator)
            head.projection.bias.normal_(generator=generator)
        first = model(modify(batch))["origin_logits"]
        shifted = modify(batch)
        # 只移动一个格内原始点。整批平移会连同格内质心一起平移，
        # 对 (原点坐标 - 格内质心) 不产生变化，不能检验 geom 通道。
        shifted["origin_coord"][0, 0] += 0.012
        second = model(shifted)["origin_logits"]
        changed = not torch.allclose(first, second)
        if changed != expect_change:
            raise SystemExit(f"[自检失败] {method} 组对格内几何的依赖不对"
                             f"（改了原点坐标后输出是否变化={changed}，期望={expect_change}）")
    ok("置零组只增监督：非零头权重下 zero 输出与几何无关、geom 随格内偏移/强度变化")

    # ---------------------------------------------------------------- 7 回填索引校验
    cases = {
        "缺 origin_segment": lambda b: b.pop("origin_segment"),
        "缺索引": lambda b: (b.pop("inverse"), b.pop("origin_index", None)),
        "缺 origin_coord": lambda b: b.pop("origin_coord"),
        "缺 origin_strength": lambda b: b.pop("origin_strength"),
    }
    for name, mutate in cases.items():
        data = modify(batch)
        mutate(data)
        try:
            modelmod.resolve_origin(data, f"自检（{name}）")
        except RuntimeError as error:
            if not any(key in str(error) for key in ("origin_segment", "inverse", "origin_coord",
                                                     "origin_strength", "索引")):
                raise SystemExit(f"[自检失败] {name} 的报错没点名缺哪个字段：{error}")
        else:
            raise SystemExit(f"[自检失败] {name} 应报错")
    bad = modify(batch)
    bad["inverse"] = bad["inverse"].clone()
    bad["inverse"][0] = len(bad["coord"])
    try:
        modelmod.resolve_origin(bad, "自检（越界）", rep_points=len(bad["coord"]))
    except RuntimeError as error:
        if "超出代表点数" not in str(error):
            raise SystemExit(f"[自检失败] 越界索引报错不对：{error}")
    else:
        raise SystemExit("[自检失败] 越界索引应报错")
    negative = modify(batch)
    negative["inverse"] = negative["inverse"].clone()
    negative["inverse"][0] = -1
    try:
        modelmod.resolve_origin(negative, "自检（负值）", rep_points=len(negative["coord"]))
    except RuntimeError as error:
        if "负值" not in str(error):
            raise SystemExit(f"[自检失败] 负索引报错不对：{error}")
    else:
        raise SystemExit("[自检失败] 负索引应报错")
    short = modify(batch)
    short["origin_coord"] = short["origin_coord"][:-1]
    try:
        modelmod.resolve_origin(short, "自检（坐标行数）")
    except RuntimeError as error:
        if "不一致" not in str(error):
            raise SystemExit(f"[自检失败] 坐标行数不符的报错不对：{error}")
    else:
        raise SystemExit("[自检失败] 坐标行数不符应报错")
    ok("回填索引/原点字段校验：缺字段点名报错、越界/负值/行数不符拒绝",
       "字段名沿用 origin_segment / inverse / origin_coord / origin_strength")

    # ---------------------------------------------------------------- 8 install 契约
    model, _ = install("geom", batch)
    try:
        modelmod.install_raw_point_head(model, method="geom")
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] 重复安装应被拒绝")
    bare = nn.Module()
    bare.forward = lambda data: {"seg_logits": torch.zeros((1, CLASSES))}
    try:
        modelmod.install_raw_point_head(bare, method="geom")
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] 没有 seg_head 应被拒绝")
    model, _ = install("geom", batch)
    model.train()
    try:
        model(modify(batch, drop_origin=True))
    except RuntimeError as error:
        if "origin_segment" not in str(error):
            raise SystemExit(f"[自检失败] 训练态缺原点字段报错没点名：{error}")
    else:
        raise SystemExit("[自检失败] 训练态缺原点字段应报错（不静默降级）")
    model.eval()
    result = model(modify(batch, drop_origin=True))
    if "origin_logits" in result:
        raise SystemExit("[自检失败] 评测态缺原点字段时应只返回代表点结果")
    model.train()
    sentinel = PlaceholderCriterion()
    model.criteria = [sentinel]
    result = model(modify(batch))
    if len(model.criteria) != 1 or model.criteria[0] is not sentinel:
        raise SystemExit("[自检失败] 前向后 model.criteria 没有还原")
    if "loss" not in result:
        raise SystemExit("[自检失败] 训练态没有返回本组损失")
    ok("install 契约：重复安装/无 seg_head 拒绝，训练态缺字段报错，评测态降级为代表点，criteria 还原")

    # ---------------------------------------------------------------- 9 损失组合
    lovasz = FakeLovasz(1.25)
    model, _ = install("geom", batch, lovasz=lovasz)
    model.train()
    result = model(modify(batch))
    parts = result["loss_parts"]
    expected_loss = parts["origin_ce_weighted"] + 1.25 * 1.0
    if abs(parts["loss"] - expected_loss) > 1e-6:
        raise SystemExit(f"[自检失败] 损失不是 原点加权 CE + 代表点 Lovász：{parts}")
    if abs(parts["lovasz_raw"] - 1.25) > 1e-9 or abs(parts["lovasz_weighted"] - 1.25) > 1e-9:
        raise SystemExit(f"[自检失败] Lovász 原值/加权值记录不对：{parts}")
    if lovasz.calls != 1 or lovasz.shapes[0][0][0] != len(batch["coord"]):
        raise SystemExit(f"[自检失败] Lovász 应沿代表点调用：{lovasz.shapes}")
    if abs(parts["origin_ce_raw"] - parts["origin_ce_weighted"]) < 1e-9:
        print("  注意：本合成批上原点 CE 原值与加权值恰好相同（每格点数相同），不视为失败")
    ok("损失 = 原点加权 CE + 代表点 Lovász（权重各 1），四项原值/加权值都记录",
       f"loss={parts['loss']:.6f} ce_w={parts['origin_ce_weighted']:.6f} "
       f"ce_raw={parts['origin_ce_raw']:.6f} lovasz={parts['lovasz_raw']:.6f}")

    # ---------------------------------------------------------------- 10 逐轮统计
    summary = modelmod.collect_backfill_stats(model, reset=True)
    if summary["per_class_origin_support"].__len__() != CLASSES:
        raise SystemExit("[自检失败] 逐类原点支持数长度不对")
    if sum(summary["per_class_origin_support"]) != summary["labelled_points"]:
        raise SystemExit(f"[自检失败] 逐类支持数与已标注原始点数不一致：{summary}")
    if summary["origin_points"] <= summary["rep_points"]:
        raise SystemExit(f"[自检失败] 原始点应多于代表点：{summary}")
    head_stats = summary.get("head") or {}
    if head_stats.get("residual_norm_mean") is None or head_stats["residual_norm_mean"] > 1e-12:
        raise SystemExit(f"[自检失败] 零初始化时残差范数应为 0：{head_stats.get('residual_norm_mean')}")
    if head_stats.get("residual_abs_max") is None or head_stats["residual_abs_max"] > 1e-12:
        raise SystemExit(f"[自检失败] 零初始化时残差最大绝对值应为 0：{head_stats}")
    for key in ("origin_ce_weighted_mean", "origin_ce_raw_mean", "lovasz_raw_mean",
                "lovasz_weighted_mean", "single_class_cell_ratio", "multi_class_cell_ratio",
                "origin_rep_ratio"):
        if summary.get(key) is None:
            raise SystemExit(f"[自检失败] 逐轮统计缺 {key}")
    if summary["single_class_cells"] + summary["multi_class_cells"] != summary["labelled_cells"]:
        raise SystemExit(f"[自检失败] 单类/多类格数之和 != 已标注格数：{summary}")
    reset = modelmod.collect_backfill_stats(model, reset=False)
    if reset["steps"] != 0:
        raise SystemExit("[自检失败] reset=True 后统计未清零")
    ok("逐轮统计：原点/代表点比例、单类/多类格比例、各类支持、残差范数、损失原值/加权值",
       f"origin/rep={summary['origin_rep_ratio']:.2f} "
       f"多类格比例={summary['multi_class_cell_ratio']:.2f} "
       f"支持数={sum(summary['per_class_origin_support'])}")

    # ---------------------------------------------------------------- 11 评测侧：复合回填索引、冲突格、净纠错
    import evaluate as evaluation

    frame_inverse = np.array([0, 1, 2, 2, 3])
    frag_index = np.array([0, 1, 2, 3])            # 代表点 → 帧点
    composed = evaluation.compose_origin_index(frag_index, frame_inverse, 4, 4, "自检")
    if composed.tolist() != [0, 1, 2, 2, 3]:
        raise SystemExit(f"[自检失败] 原点→代表点复合索引不对：{composed.tolist()}")
    if composed.shape != (len(frame_inverse),):
        raise SystemExit("[自检失败] 复合索引长度应等于原始点数")
    try:
        evaluation.compose_origin_index(np.array([0, 1]), frame_inverse, 2, 4, "自检")
    except SystemExit as error:
        if "没有对应的" not in str(error):
            raise SystemExit(f"[自检失败] 未覆盖原始点的报错不对：{error}")
    else:
        raise SystemExit("[自检失败] 原始点没有代表点时应报错，不能静默补零")

    xyz = np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02],
                    [0.06, 0.01, 0.01], [0.07, 0.02, 0.02]])
    conflict_label = np.array([3, 3, 5, 6])
    masks, counts = evaluation.cell_conflict_masks(xyz, conflict_label)
    if (counts["cells"] != 2 or counts["single_class_cells"] != 1
            or counts["multi_class_cells"] != 1
            or counts["points_single_class_cell"] != 2
            or counts["points_multi_class_cell"] != 2
            or masks["multi_class_cell"].tolist() != [False, False, True, True]):
        raise SystemExit(f"[自检失败] 5 cm 格单类/多类分层不对：{counts}")

    reference = np.array([3, 0, 5, 4])             # 原点头：第 2、4 点错
    improved = np.array([3, 3, 5, 6])              # 回填头：全对
    cell = evaluation.new_head_cell()
    evaluation.accumulate_head(cell, improved, conflict_label, reference)
    report = evaluation.head_report(cell, with_reference=True)
    correction = report["correction"]
    if (correction["fixed"] != 2 or correction["worsened"] != 0
            or correction["net_fixed"] != 2 or correction["both_right"] != 2):
        raise SystemExit(f"[自检失败] 净纠错统计不对：{correction}")
    # 真类：点 1 标签 3=car，点 3 标签 6=pedestrian，各纠对 1 个
    if (correction["fixed_by_true"]["car"] != 1
            or correction["fixed_by_true"]["pedestrian"] != 1):
        raise SystemExit(f"[自检失败] 逐真类错转对统计不对：{correction['fixed_by_true']}")
    # record 口径对 16 类等权平均（这里只出现 3 类，故 mIoU 不是 100）；OA 与在场类 IoU 必须是 100
    if abs(report["oa_pct"] - 100.0) > 1e-6 \
            or abs(report["per_class"]["car"]["iou_pct"] - 100.0) > 1e-6 \
            or abs(report["per_class"]["pedestrian"]["iou_pct"] - 100.0) > 1e-6:
        raise SystemExit(f"[自检失败] 全对时 OA/在场类 IoU 应为 100：{report}")
    ok("评测侧：原点→代表点复合索引、5 cm 冲突格分层、错转对/对转错与逐真类统计")

    frame = {"name": "self-check", "segment": np.array([0, 1, 2, 3]),
             "origin_segment": np.array([0, 1, 2, 3]), "inverse": np.arange(4),
             "coord": np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0],
                                [0.4, 0.0, 0.0]]),
             "strength": np.array([0.1, 0.2, 0.3, 0.4])}
    origin = evaluation.frame_origin(frame, "geom")
    if not np.allclose(origin["coord"], frame["coord"]) \
            or not np.allclose(origin["strength"], frame["strength"]):
        raise SystemExit("[自检失败] frame_origin 没有按 inverse 回填原始点坐标/强度")
    missing = dict(frame)
    missing.pop("coord")
    try:
        evaluation.frame_origin(missing, "geom")
    except SystemExit as error:
        if "coord" not in str(error):
            raise SystemExit(f"[自检失败] geom 缺坐标时报错没点名：{error}")
    else:
        raise SystemExit("[自检失败] geom 组缺原始点坐标应报错（偏移会退化）")
    fallback = evaluation.frame_origin(missing, "zero")
    if fallback["coord"].shape != (4, 3) or float(np.abs(fallback["coord"]).max()) != 0.0:
        raise SystemExit("[自检失败] zero 组缺坐标时应给零占位（附加通道恒 0）")
    ok("评测侧：原点字段优先级与缺字段报错（geom 不静默降级、zero 恒零）")

    print(f"自检通过：{len(passed)} 项（只做结构与口径检查，不代替真实训练/评测）")


def modify(batch, drop_origin=False):
    """深拷贝小批（tensor 克隆），可选去掉原点字段以测降级/报错路径。"""
    data = {}
    for key, value in batch.items():
        data[key] = value.clone() if torch.is_tensor(value) else value
    if drop_origin:
        for key in ("origin_coord", "origin_strength", "origin_segment", "inverse", "origin_index"):
            data.pop(key, None)
    return data


if __name__ == "__main__":
    main()
