"""类别均衡与背景误报混淆项 —— 损失组件、训练集类频统计与背景点选择（纯 CPU 可测）。

本模块是 `class_balance` 组的**方法本体**，只含与 P0 不同的两项东西，不碰网络、数据读取、
增强、优化器与调度：

    freq  按训练集类别频率的平方根倒数加权 CE（权重归一后截断到 [0.5,2]），Lovász 项不变
    bgfp  原 CE + 背景误报项：每帧取最高前景置信的 10% 背景点加 0.2 倍 CE，
          类别对事先固定（植被→摩托车、人造物→挂车），禁用验证集动态挖例

`docs/EXPERIMENT_PROPOSALS.md` §3.4 第四行；协议与三组定义见 `configs/class_balance_50ep.json`。

口径要点（写进代码而不是靠注释约定）：

- 类别频率只用**训练集**统计（`dataset.get_data(index)`，增强/体素化之前）；验证集不参与任何
  统计或挑例。统计结果落 `class_frequency.json`，续训时读回并逐项校验。
- 权重公式固定：`w_raw_c = 1 / sqrt(p_c)` → 除以 support>0 类的均值（归一）→ 截断到 [0.5,2]；
  support=0 的类按最稀类处理（截断到上界），并显式记录。
- 背景误报项的候选点 = 真值属于**固定类别对**的背景大类（默认 `pairs_only=true`），得分 =
  模型对该点“所属类别对的前景类”的 softmax 概率；每段（offset 切分）取 k = max(1, round(比例×候选数))，
  确定性降序、平局按点号升序。
- 损失分项记录：原始 CE、加权 CE、额外项、Lovász 各自单独累计，总损失 = 监督 CE + Lovász + 额外项，
  逐项相加，不做隐式缩放（`assemble_total` 只做加法，smoke 断言相加等于总）。
- Lovász 不重写：直接调用作者配置里 build 出来的 Lovász 准则对象（`model.criteria`，权重 1）；
  找不到唯一一项就报错，不降级、不自己实现一份 Lovász。
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import record

CLASS_NAMES = record.CLASS_NAMES
CLASSES = record.CLASSES

# 方法 / 组（p0 不训练，只做评测复用）
METHODS = ("freq", "bgfp")
TREATMENTS = {"freq": "class_balance_freq", "bgfp": "class_balance_bgfp"}
TREATMENT = "class_balance"

# 类频加权（§3.4 第四行）：平方根倒数 → 归一 → 截断，三者顺序固定
FORMULA = "w_raw_c = 1 / sqrt(p_c)"
NORMALIZATION = "divide_by_mean_over_present_classes"
CLIP = (0.5, 2.0)

# 背景误报项（§3.4 第四行）：比例、倍数、类别对全部事先固定
RATIO = 0.1
EXTRA_WEIGHT = 0.2
BACKGROUND_CLASSES = ("driveable_surface", "other_flat", "sidewalk", "terrain",
                      "manmade", "vegetation")
PAIRS = (("vegetation", "motorcycle"), ("manmade", "trailer"))
FOREGROUND_CLASSES = tuple(name for name in CLASS_NAMES if name not in BACKGROUND_CLASSES)
SCORE_RULE = "paired_foreground_probability"
PER_FRAME_RULE = "offset_segments"
FORBIDDEN_SELECTION_TOKENS = ("val_dataset", "validation", "evaluate", "test_dataset")

COMPONENT_COLUMNS = ["train_loss_raw_ce", "train_loss_weighted_ce",
                     "train_loss_extra", "train_loss_lovasz"]
WEIGHT_COLUMNS = ["class_weight_min", "class_weight_max", "class_weight_mean",
                  "class_weight_clipped"]
BGFP_COLUMNS = ["bgfp_steps", "bgfp_segments", "bgfp_eligible_points", "bgfp_selected_points",
                "bgfp_selected_ratio", "bgfp_empty_steps", "bgfp_selected_argmax_foreground",
                "bgfp_selected_argmax_paired_foreground",
                "bgfp_pair_vegetation_to_motorcycle", "bgfp_pair_manmade_to_trailer",
                "bgfp_selected_vegetation", "bgfp_selected_manmade", "bgfp_per_frame_source"]
EXTRA_COLUMNS = (COMPONENT_COLUMNS + WEIGHT_COLUMNS
                 + [f"w_{name}" for name in CLASS_NAMES] + BGFP_COLUMNS)


def class_index(name):
    if name not in CLASS_NAMES:
        raise SystemExit(f"类别名 {name!r} 不在底座 16 类里：{CLASS_NAMES}")
    return CLASS_NAMES.index(name)


def background_index():
    return tuple(class_index(name) for name in BACKGROUND_CLASSES)


def foreground_index():
    return tuple(class_index(name) for name in FOREGROUND_CLASSES)


def pair_index():
    """固定类别对 → (背景大类号, 该对被监督的前景类号)。"""
    return tuple((class_index(background), class_index(foreground))
                 for background, foreground in PAIRS)


def treatment(method):
    if method not in TREATMENTS:
        raise SystemExit(f"没有可训练的组 {method!r}（只有 {METHODS}；p0 复用已有自训，不训练）")
    return TREATMENTS[method]


def check_weight_treatment(recorded, method):
    """评测前核对权重来自哪一组：freq/bgfp 必须精确匹配；p0 不得是本组产物。"""
    ours = sorted(TREATMENTS.values())
    if method in TREATMENTS:
        expected = TREATMENTS[method]
        if recorded != expected:
            raise SystemExit(f"权重不是 {method} 组的检查点（lab.treatment={recorded}，"
                             f"应为 {expected}）")
        return recorded
    if method == "p0":
        if recorded in ours:
            raise SystemExit(f"p0 组复用已有自训 P0，但给定权重是本组检查点（lab.treatment={recorded}）")
        return recorded
    raise SystemExit(f"method 只支持 p0/{'/'.join(METHODS)}，实际 {method!r}")


# --------------------------------------------------------------- 协议解析与核对
def settings_from_protocol(protocol_json):
    """把协议 JSON 的方法段摊平成训练/评测直接使用的值，并与模块常量逐项核对。"""
    if protocol_json.get("treatment") != TREATMENT:
        raise SystemExit(f"协议 JSON 的 treatment 应为 {TREATMENT}，"
                         f"实际 {protocol_json.get('treatment')!r}；拒绝用错配置")
    frequency = protocol_json.get("class_frequency") or {}
    background = protocol_json.get("background_false_positive") or {}
    evaluation = protocol_json.get("eval") or {}

    mismatches = []

    def check(name, actual, expected):
        if actual != expected:
            mismatches.append(f"{name}: 配置={actual} 模块常量={expected}")

    clip = tuple(float(value) for value in frequency.get("clip") or ())
    pairs = tuple((str(background_class), str(foreground))
                  for background_class, foreground in background.get("pairs") or ())
    background_classes = tuple(str(name) for name in background.get("background_classes") or ())
    foreground_classes = tuple(str(name) for name in background.get("foreground_classes") or ())
    check("class_frequency.source", frequency.get("source"), "train")
    check("class_frequency.formula", frequency.get("formula"), FORMULA)
    check("class_frequency.normalization", frequency.get("normalization"), NORMALIZATION)
    check("class_frequency.clip", clip, CLIP)
    check("background_false_positive.pairs", pairs, PAIRS)
    check("background_false_positive.background_classes", background_classes,
          BACKGROUND_CLASSES)
    check("background_false_positive.foreground_classes", foreground_classes,
          FOREGROUND_CLASSES)
    check("background_false_positive.ratio", float(background.get("ratio", -1)), RATIO)
    check("background_false_positive.extra_weight",
          float(background.get("extra_weight", -1)), EXTRA_WEIGHT)
    if mismatches:
        raise SystemExit("协议 JSON 与本模块常量不一致（改方法必须两边同时改，自检会核对）："
                         + "；".join(mismatches))
    if not isinstance(background.get("pairs_only"), bool):
        raise SystemExit("background_false_positive.pairs_only 必须是布尔值"
                         "（true=只取固定类别对的背景大类；false=全部背景大类）")
    if not 0.0 < RATIO <= 1.0:
        raise SystemExit(f"背景点比例必须在 (0,1]，实际 {RATIO}")
    if set(background_classes) & set(foreground_classes):
        raise SystemExit("背景大类与前景类不得重叠")
    if set(background_classes) | set(foreground_classes) != set(CLASS_NAMES):
        raise SystemExit("背景大类 ∪ 前景类必须正好覆盖底座 16 类")
    split = str(frequency.get("split") or "")
    if not split.startswith("cfg.data.train"):
        raise SystemExit(f"类频统计只允许来自训练划分，配置写的是 {split!r}")
    max_frames = int(frequency.get("max_frames") or 0)
    if max_frames < 0:
        raise SystemExit(f"class_frequency.max_frames 必须 >=0，实际 {max_frames}")
    bins = int(evaluation.get("confidence_bins") or 1000)
    if bins < 10:
        raise SystemExit(f"eval.confidence_bins 太小：{bins}")
    return {
        "method_pairs": pairs,
        "pairs_index": pair_index(),
        "background_index": background_index(),
        "foreground_index": foreground_index(),
        "pair_background_index": tuple(class_index(pair[0]) for pair in PAIRS),
        "background_classes": BACKGROUND_CLASSES,
        "foreground_classes": FOREGROUND_CLASSES,
        "ratio": RATIO,
        "extra_weight": EXTRA_WEIGHT,
        "pairs_only": bool(background.get("pairs_only")),
        "score_rule": SCORE_RULE,
        "per_frame_rule": PER_FRAME_RULE,
        "class_frequency": {
            "clip": CLIP,
            "formula": FORMULA,
            "normalization": NORMALIZATION,
            "max_frames": max_frames,
            "label_key": str(frequency.get("label_key") or "segment"),
            "split": split,
        },
        "evaluation": {
            "confusion_pairs": tuple(
                (str(background_class), str(foreground))
                for background_class, foreground in evaluation.get("confusion_pairs") or PAIRS),
            "confidence_bins": bins,
            "confidence_groups": tuple(evaluation.get("confidence_groups") or ()),
        },
    }


# --------------------------------------------------------------- 训练集类频统计
def sample_frame_indices(total, max_frames):
    """确定性的帧子集：0 或 >=total 用全部帧，否则按等距抽样（不用随机数）。"""
    if total <= 0:
        raise SystemExit("训练集为空，无法统计类别频率")
    if not max_frames or int(max_frames) >= total:
        return list(range(total))
    chosen = sorted({int(round(value))
                     for value in np.linspace(0, total - 1, int(max_frames))})
    return chosen


def label_array(data, index, label_key="segment"):
    """从 `dataset.get_data(index)` 的结果取标签；键缺失/类型不认识直接报错，不猜字段。"""
    if not isinstance(data, dict):
        raise SystemExit(f"训练帧 {index} 的 get_data 结果不是 dict（{type(data).__name__}）")
    if label_key not in data:
        raise SystemExit(f"训练帧 {index} 的 get_data 结果没有 {label_key!r} 键"
                         f"（实际键 {sorted(data)}）；拒绝猜标签字段名")
    segment = data[label_key]
    if isinstance(segment, (str, Path)):
        segment = np.load(str(segment))
    label = np.asarray(segment).reshape(-1)
    if label.dtype.kind not in "iu":
        raise SystemExit(f"训练帧 {index} 的标签不是整数类型（{label.dtype}），拒绝按类频统计")
    return label


def count_train_labels(dataset, settings, log=None):
    """只用训练集统计类频（`dataset.get_data`，增强/体素化之前）；返回可落盘的统计字典。"""
    frequency = settings["class_frequency"]
    if not hasattr(dataset, "get_data"):
        raise SystemExit("训练数据集没有 get_data 方法：无法在增强之前读原始标签，"
                         "拒绝改用 __getitem__（那会统计到增强后的体素点）")
    total = len(dataset)
    indices = sample_frame_indices(total, frequency["max_frames"])
    support = np.zeros(CLASSES, dtype=np.int64)
    frames = points = 0
    for position, index in enumerate(indices):
        label = record.check_labels(label_array(dataset.get_data(int(index)), index,
                                                frequency["label_key"]))
        keep = (label >= 0) & (label < CLASSES)
        support += np.bincount(label[keep], minlength=CLASSES)
        points += int(keep.sum())
        frames += 1
        if log is not None and (position + 1) % 2000 == 0:
            log(f"类频统计 {position + 1}/{len(indices)} 帧 有效点 {points}")
    if points <= 0:
        raise SystemExit("训练集类频统计得到 0 个有效标注点，拒绝按空统计加权")
    return {
        "schema": "class_balance_frequency_v1",
        "split": "train",
        "source": "dataset.get_data(index)（训练划分，几何增强/5 cm 体素化/Mix3D 之前）",
        "split_check": "底座 setup.check_splits 强制 cfg.data.train.split=='train'",
        "label_key": frequency["label_key"],
        "dataset_frames": total,
        "frames": frames,
        "subset": frames != total,
        "indices": "all" if frames == total else f"等距抽样 {frames}/{total}（确定性，无随机数）",
        "points": points,
        "support": [int(value) for value in support],
        "class_names": list(CLASS_NAMES),
    }


def class_weights(statistics, settings):
    """从训练集统计得到权重三向量：平方根倒数 → 归一 → 截断 [0.5,2]。"""
    clip_low, clip_high = settings["class_frequency"]["clip"]
    support = np.asarray(statistics["support"], dtype=np.float64)
    points = float(statistics["points"])
    if support.shape != (CLASSES,):
        raise SystemExit(f"support 长度应为 {CLASSES}，实际 {support.shape}")
    if points <= 0 or abs(support.sum() - points) > 1e-6:
        raise SystemExit(f"support 合计 {support.sum()} 与有效点数 {points} 不一致")
    present = support > 0
    if not present.any():
        raise SystemExit("所有类 support 都为 0，无法加权")
    frequency = support / points
    inverse_sqrt = np.full(CLASSES, np.inf)
    inverse_sqrt[present] = 1.0 / np.sqrt(frequency[present])
    normalization = float(inverse_sqrt[present].mean())
    normalized = inverse_sqrt / normalization
    clipped = np.clip(normalized, clip_low, clip_high)
    if not np.isfinite(clipped).all():
        raise SystemExit("截断后仍有非有限权重，拒绝训练")
    clipped_classes = [CLASS_NAMES[index] for index in range(CLASSES)
                       if not np.isclose(normalized[index], clipped[index])]
    return {
        "schema": "class_balance_weights_v1",
        "formula": settings["class_frequency"]["formula"],
        "normalization": settings["class_frequency"]["normalization"],
        "clip": [clip_low, clip_high],
        "clip_order": "先归一后截断",
        "class_names": list(CLASS_NAMES),
        "support": [int(value) for value in support],
        "frequency": [float(value) for value in frequency],
        "inverse_sqrt": [float(value) if np.isfinite(value) else None
                         for value in inverse_sqrt],
        "normalized": [float(value) for value in normalized],
        "clipped": [float(value) for value in clipped],
        "present_classes": [CLASS_NAMES[index] for index in range(CLASSES) if present[index]],
        "zero_support_classes": [CLASS_NAMES[index] for index in range(CLASSES)
                                 if not present[index]],
        "zero_support_rule": "support=0 的类按最稀类处理：归一后截断到上界",
        "clipped_classes": clipped_classes,
        "normalization_mean_present": normalization,
        "mean_before_clip_present": float(normalized[present].mean()),
        "mean_after_clip": float(clipped.mean()),
        "min_after_clip": float(clipped.min()),
        "max_after_clip": float(clipped.max()),
    }


def weight_tensor(weights, device, dtype=torch.float32):
    return torch.tensor(weights["clipped"], dtype=dtype, device=device)


def unit_weights(reason):
    """不加权组的权重向量（全 1）。bgfp 组不统计类频，但仍按同一表头逐轮记录。"""
    return {
        "schema": "class_balance_weights_v1",
        "formula": None, "normalization": None, "clip": list(CLIP),
        "clip_order": None,
        "class_names": list(CLASS_NAMES),
        "support": [0] * CLASSES,
        "frequency": [0.0] * CLASSES,
        "inverse_sqrt": [None] * CLASSES,
        "normalized": [1.0] * CLASSES,
        "clipped": [1.0] * CLASSES,
        "present_classes": [], "zero_support_classes": list(CLASS_NAMES),
        "zero_support_rule": None, "clipped_classes": [],
        "normalization_mean_present": None, "mean_before_clip_present": None,
        "mean_after_clip": 1.0, "min_after_clip": 1.0, "max_after_clip": 1.0,
        "reason": reason,
    }


def save_class_frequency(path, statistics, weights):
    """把训练集统计与权重三向量写进本次 run 目录（续训读回，逐项校验）。"""
    record.write_json(Path(path), {"statistics": statistics, "weights": weights})


def verify_class_frequency(payload, settings, dataset_frames):
    """校验读回的类频/权重与配置、训练集帧数、support 一致；返回权重字典。"""
    statistics = payload.get("statistics") or {}
    weights = payload.get("weights") or {}
    if statistics.get("split") != "train":
        raise SystemExit(f"类频统计不是训练划分（split={statistics.get('split')!r}）")
    if int(statistics.get("dataset_frames", -1)) != int(dataset_frames):
        raise SystemExit(f"类频统计的训练集帧数 {statistics.get('dataset_frames')} "
                         f"与当前训练集 {dataset_frames} 不一致，拒绝续训")
    support = np.asarray(statistics.get("support") or [], dtype=np.float64)
    points = float(statistics.get("points") or 0)
    if support.shape != (CLASSES,) or points <= 0 or abs(support.sum() - points) > 1e-6:
        raise SystemExit("类频统计的 support/points 自相矛盾，拒绝使用")
    recomputed = class_weights(statistics, settings)
    recorded = np.asarray(weights.get("clipped") or [], dtype=np.float64)
    if recorded.shape != (CLASSES,) or not np.allclose(
            recorded, np.asarray(recomputed["clipped"], dtype=np.float64), atol=1e-9, rtol=0.0):
        raise SystemExit("落盘权重与按 support 重算的权重不一致，拒绝续训")
    clip_low, clip_high = settings["class_frequency"]["clip"]
    if recorded.min() < clip_low - 1e-12 or recorded.max() > clip_high + 1e-12:
        raise SystemExit(f"落盘权重越界 {recorded.min()}–{recorded.max()}，"
                         f"截断区间应为 [{clip_low}, {clip_high}]")
    return recomputed


def load_class_frequency(path, settings, dataset_frames):
    source = Path(path)
    if not source.is_file():
        raise SystemExit(f"找不到类频缓存 {source}（续训必须复用同一份训练集统计）")
    payload = json.loads(source.read_text(encoding="utf-8"))
    return verify_class_frequency(payload, settings, dataset_frames)


# --------------------------------------------------------------- 损失组件
def plain_ce(logits, target, ignore_index=-1):
    """原始 CE（无权）：既作 bgfp 的监督项，也作两组共同的记录项。"""
    return F.cross_entropy(logits, target, ignore_index=ignore_index, reduction="mean")


def weighted_ce(logits, target, weight, ignore_index=-1):
    """加权 CE：weight 为 [0.5,2] 截断后的 16 类权重（点权 = weight[真值类]）。"""
    if weight is None:
        raise SystemExit("加权 CE 缺少类别权重")
    return F.cross_entropy(logits, target, weight=weight, ignore_index=ignore_index,
                           reduction="mean")


def criteria_modules(model):
    """取作者配置 build 出来的 criteria 列表（不自己实现损失）。"""
    criteria = getattr(model, "criteria", None)
    if criteria is None:
        raise SystemExit("模型没有 criteria 属性：无法复用作者配置的 Lovász 准则")
    criteria = getattr(criteria, "criteria", criteria)
    if isinstance(criteria, (list, tuple)):
        return list(criteria)
    if isinstance(criteria, torch.nn.ModuleList):
        return list(criteria)
    if isinstance(criteria, torch.nn.Module):
        children = list(criteria.children())
        return children or [criteria]
    raise SystemExit(f"无法识别的 criteria 容器：{type(criteria).__name__}")


def find_criterion(model, keyword):
    """按类名挑出唯一一项准则（CE/Lovász）；数量不对直接报错，不猜。"""
    modules = criteria_modules(model)
    names = [type(module).__name__ for module in modules]
    matched = [module for module in modules if keyword in type(module).__name__.lower()]
    if len(matched) != 1:
        raise SystemExit(f"作者配置 criteria 里 {keyword!r} 项应恰好 1 个，"
                         f"实际 {len(matched)} 个（criteria={names}）")
    return matched[0]


def lovasz_term(model, logits, target):
    """Lovász 项：直接调用作者配置的 Lovász 准则（权重 1），不加权、不重写。"""
    module = find_criterion(model, "lovasz")
    term = module(logits, target)
    if not torch.is_tensor(term) or term.numel() != 1:
        raise SystemExit(f"Lovász 准则返回的不是标量 tensor：{type(term).__name__}")
    return term.reshape(())


def assemble_total(*, supervised_ce, lovasz, extra=None):
    """总损失 = 监督 CE（原始或加权）+ Lovász + 背景误报项（仅 bgfp）；只做加法。"""
    total = supervised_ce + lovasz
    if extra is not None:
        total = total + extra
    return total


# --------------------------------------------------------------- 背景误报项
def selected_count(eligible, ratio):
    """每段选择数：max(1, round(比例×候选数))；没有候选点时为 0。"""
    if eligible <= 0:
        return 0
    return max(1, int(math.floor(ratio * eligible + 0.5)))


def segment_bounds(total, offset):
    """按上游 offset（累计点数）切出每段；缺失或格式不对时显式记录/报错。"""
    if offset is None:
        return [(0, total)], "whole_batch（offset 缺失，整批当作一段）"
    ends = [int(value) for value in torch.as_tensor(offset).reshape(-1).tolist()]
    if not ends or ends[-1] != total or any(end <= 0 for end in ends):
        raise SystemExit(f"offset 不是累计点数（末项 {ends[-1] if ends else None} vs 总点数 "
                         f"{total}），拒绝按错误分段挖背景点")
    if any(later <= earlier for earlier, later in zip(ends[:-1], ends[1:])):
        raise SystemExit(f"offset 非严格递增：{ends}")
    bounds, start = [], 0
    for end in ends:
        bounds.append((start, end))
        start = end
    return bounds, "offset（上游 point_collate_fn 累计点数）"


def select_background_points(probabilities, target, settings):
    """单段背景点选择：只用当前训练段的 softmax 概率与真值，不接收任何数据集对象。

    返回 (被选点号升序 int64 tensor, 统计字典)。得分 = 该点真值所属固定类别对的
    “前景类”softmax 概率；确定性降序取前 k，平局按点号升序。
    """
    probabilities = probabilities.detach()
    target = target.reshape(-1)
    if probabilities.dim() != 2 or probabilities.shape[0] != target.numel():
        raise SystemExit(f"概率/真值形状不匹配：{tuple(probabilities.shape)} vs {target.shape}")
    if probabilities.shape[1] != CLASSES:
        raise SystemExit(f"概率类别数应为 {CLASSES}，实际 {probabilities.shape[1]}")
    n = target.numel()
    device = probabilities.device
    score = torch.full((n,), float("-inf"), dtype=torch.float32, device=device)
    eligible = torch.zeros(n, dtype=torch.bool, device=device)
    pair_background = set()
    for background, foreground in settings["pairs_index"]:
        mask = target == background
        if bool(mask.any()):
            score[mask] = probabilities[mask][:, foreground]
            eligible |= mask
        pair_background.add(background)
    if not settings["pairs_only"]:
        foreground = list(settings["foreground_index"])
        for name in BACKGROUND_CLASSES:
            index = class_index(name)
            if index in pair_background:
                continue
            mask = target == index
            if bool(mask.any()):
                score[mask] = probabilities[mask][:, foreground].max(-1).values
                eligible |= mask
    candidate = torch.nonzero(eligible).reshape(-1)
    chosen = candidate[torch.argsort(-score[candidate], stable=True)[
        :selected_count(int(candidate.numel()), settings["ratio"])]]
    chosen = chosen.sort().values
    predicted = probabilities[chosen].argmax(-1) if chosen.numel() else chosen
    foreground_flag = torch.zeros(CLASSES, dtype=torch.bool, device=device)
    foreground_flag[list(settings["foreground_index"])] = True
    pairs_hit = {}
    selected_by_background = {}
    for background, foreground in settings["pairs_index"]:
        pairs_hit[f"{CLASS_NAMES[background]}_to_{CLASS_NAMES[foreground]}"] = int(
            ((target[chosen] == background) & (predicted == foreground)).sum())
        selected_by_background[CLASS_NAMES[background]] = int((target[chosen] == background).sum())
    if not settings["pairs_only"]:
        for name in BACKGROUND_CLASSES:
            selected_by_background.setdefault(name, int((target[chosen] == class_index(name)).sum()))
    statistics = {
        "eligible": int(candidate.numel()),
        "selected": int(chosen.numel()),
        "ratio": (float(chosen.numel()) / candidate.numel()) if candidate.numel() else 0.0,
        "selected_argmax_foreground": int(foreground_flag[predicted].sum()) if chosen.numel() else 0,
        "selected_argmax_paired_foreground": int(sum(pairs_hit.values())),
        "pair_hit": pairs_hit,
        "selected_by_background": selected_by_background,
    }
    return chosen, statistics


def background_false_positive_term(logits, target, settings, offset=None, ignore_index=-1):
    """背景误报项 = 0.2 × CE(每段被选背景点)；返回 (可微损失, 本步累计统计)。"""
    if settings["pairs_only"] and not settings["pairs_index"]:
        raise SystemExit("pairs_only=true 但没有固定类别对")
    probabilities = logits.detach().float().softmax(-1)
    target = target.reshape(-1)
    bounds, source = segment_bounds(int(target.numel()), offset)
    chosen_all = []
    step = empty_epoch_stats(settings)
    step["per_frame_source"] = source
    for start, end in bounds:
        chosen, segment_statistics = select_background_points(
            probabilities[start:end], target[start:end], settings)
        accumulate_epoch_stats(step, {
            "segments": 1, "eligible": segment_statistics["eligible"],
            "selected": segment_statistics["selected"],
            "selected_argmax_foreground": segment_statistics["selected_argmax_foreground"],
            "selected_argmax_paired_foreground":
                segment_statistics["selected_argmax_paired_foreground"],
            "pair_hit": segment_statistics["pair_hit"],
            "selected_by_background": segment_statistics["selected_by_background"],
        })
        if chosen.numel():
            chosen_all.append(chosen + start)
    step["steps"] = 1
    if not chosen_all:
        step["empty_steps"] = 1
        return logits.sum() * 0.0, step
    chosen = torch.cat(chosen_all).sort().values
    loss = settings["extra_weight"] * F.cross_entropy(
        logits[chosen], target[chosen], ignore_index=ignore_index, reduction="mean")
    return loss, step


# --------------------------------------------------------------- 每轮统计
def empty_epoch_stats(settings):
    return {
        "steps": 0, "segments": 0, "eligible": 0, "selected": 0, "empty_steps": 0,
        "selected_argmax_foreground": 0, "selected_argmax_paired_foreground": 0,
        "pair_hit": {f"{CLASS_NAMES[background]}_to_{CLASS_NAMES[foreground]}": 0
                     for background, foreground in settings["pairs_index"]},
        "selected_by_background": {name: 0 for name in BACKGROUND_CLASSES},
        "per_frame_source": None,
    }


def accumulate_epoch_stats(total, step):
    for key in ("steps", "segments", "eligible", "selected", "empty_steps",
                "selected_argmax_foreground", "selected_argmax_paired_foreground"):
        total[key] += int(step.get(key, 0))
    for name, value in (step.get("pair_hit") or {}).items():
        total["pair_hit"][name] = total["pair_hit"].get(name, 0) + int(value)
    for name, value in (step.get("selected_by_background") or {}).items():
        total["selected_by_background"][name] = (
            total["selected_by_background"].get(name, 0) + int(value))
    if step.get("per_frame_source"):
        total["per_frame_source"] = step["per_frame_source"]
    return total


def epoch_stats_row(epoch, stats, settings, enabled=True):
    """每轮背景误报项统计行（disabled 时全 0 并写来源说明）。"""
    if not enabled:
        row = {"epoch": epoch, "bgfp_steps": 0, "bgfp_segments": 0,
               "bgfp_eligible_points": 0, "bgfp_selected_points": 0,
               "bgfp_selected_ratio": 0.0, "bgfp_empty_steps": 0,
               "bgfp_selected_argmax_foreground": 0,
               "bgfp_selected_argmax_paired_foreground": 0,
               "bgfp_pair_vegetation_to_motorcycle": 0,
               "bgfp_pair_manmade_to_trailer": 0,
               "bgfp_selected_vegetation": 0, "bgfp_selected_manmade": 0,
               "bgfp_per_frame_source": "未启用（该组不加背景误报项）"}
        return row
    eligible = int(stats["eligible"])
    selected = int(stats["selected"])
    return {
        "epoch": epoch,
        "bgfp_steps": int(stats["steps"]),
        "bgfp_segments": int(stats["segments"]),
        "bgfp_eligible_points": eligible,
        "bgfp_selected_points": selected,
        "bgfp_selected_ratio": (float(selected) / eligible) if eligible else 0.0,
        "bgfp_empty_steps": int(stats["empty_steps"]),
        "bgfp_selected_argmax_foreground": int(stats["selected_argmax_foreground"]),
        "bgfp_selected_argmax_paired_foreground":
            int(stats["selected_argmax_paired_foreground"]),
        "bgfp_pair_vegetation_to_motorcycle":
            int(stats["pair_hit"].get("vegetation_to_motorcycle", 0)),
        "bgfp_pair_manmade_to_trailer": int(stats["pair_hit"].get("manmade_to_trailer", 0)),
        "bgfp_selected_vegetation": int(stats["selected_by_background"].get("vegetation", 0)),
        "bgfp_selected_manmade": int(stats["selected_by_background"].get("manmade", 0)),
        "bgfp_per_frame_source": stats.get("per_frame_source") or "offset",
    }


# --------------------------------------------------------------- epochs.csv 扩展
def epoch_columns_extended(groups):
    """底座每轮字段 + 损失分量/类别权重/背景误报项字段（表头顺序固定）。"""
    return record.epoch_columns(groups) + EXTRA_COLUMNS


def attach_extra(row, extras):
    """把扩展字段并进底座行；缺字段或多字段直接报错（不写半张表）。"""
    missing = [column for column in EXTRA_COLUMNS if column not in extras]
    unexpected = [column for column in extras if column not in EXTRA_COLUMNS]
    if missing or unexpected:
        raise SystemExit(f"epochs.csv 扩展字段不匹配：缺 {missing} 多 {unexpected}")
    merged = dict(row)
    merged.update(extras)
    return merged


def weight_columns(weights):
    """每轮记录的类别权重向量与标量摘要。"""
    clipped = [float(value) for value in weights["clipped"]]
    row = {"class_weight_min": float(weights["min_after_clip"]),
           "class_weight_max": float(weights["max_after_clip"]),
           "class_weight_mean": float(weights["mean_after_clip"]),
           "class_weight_clipped": len(weights["clipped_classes"])}
    for name, value in zip(CLASS_NAMES, clipped):
        row[f"w_{name}"] = value
    return row
