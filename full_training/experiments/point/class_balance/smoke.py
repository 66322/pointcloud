"""类别均衡 / 背景误报组的纯 CPU 结构自检（合成数据，不需要数据/GPU/上游 pointcept）。

只验证**结构与契约**，不代替真实训练或评测：

 1. 协议 JSON 与底座常量一致（`paths.verify_protocol`）、方法段与 `model.py` 常量一致；
    改 clip/ratio/类别对/来源会被拒绝；
 2. 类别权重：平方根倒数 → 除以 present 类均值（截断前均值为 1）→ 截断 [0.5,2]；
    频率越低权重越高、零支持类落到上界、全部落在区间内、重复计算逐位相同；
 3. 类频统计只读**训练集**：`dataset.get_data` 计数正确、忽略 -1/255、记录 split=train；
    缺 `segment` 键 / 加载器没有 `get_data` 直接报错（不猜字段、不改用 `__getitem__`）；
    落盘后读回校验通过，篡改权重或训练集帧数被拒绝；
 4. 每帧 10% 选择确定性：按 offset 分段各自取 k=max(1,round(0.1×候选数))、三次调用逐位相同、
    平局按点号升序、空段选 0 个、被选点必为固定类别对的背景大类、offset 非法时报错；
 5. 禁止验证集挖例：选择函数签名里没有任何数据集参数，函数体内不出现验证集相关标识；
 6. 损失分量相加等于总：加权 CE 与手算一致（含 ignore_index）、额外项 = 0.2×被选点 CE、
    总损失 = 监督 CE + Lovász（替身）+ 额外项，且对 logits 可回传梯度；
 7. 指定类别对固定：植被↔摩托车、人造物↔挂车；背景 6 类 + 前景 10 类不交叠且覆盖 16 类；
 8. epochs.csv 扩展字段：底座全部字段 + 损失分量 + 类别权重向量 + 背景误报项；落盘读回对齐，
    缺字段拒绝写行；
 9. 评测报告函数：固定混淆对两方向计数/占比与手算一致；置信分位数与已知分布一致、空组为 None；
10. 三组定义：只有 freq/bgfp 可训练（p0 不训练）、treatment 精确匹配、错权重被拒绝。

用法：

    python experiments/point/class_balance/smoke.py
"""
import copy
import csv
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

import model as modelmod
import record
import evaluate as evaluation_module

PROTOCOL_CONFIG = HERE / "configs" / "class_balance_50ep.json"


def load_base_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base_paths = load_base_module("ptv3_base_paths", "paths.py")


def expect_exit(action, label):
    """断言 action() 以 SystemExit 拒绝（配置/输入被篡改时不允许静默继续）。"""
    try:
        action()
    except SystemExit:
        return
    raise SystemExit(f"[自检失败] {label} 没有被拒绝")


class FakeDataset:
    """最小训练集替身：只有 get_data（增强之前），用来验证“只读训练集统计”。"""

    def __init__(self, frames, with_segment=True):
        self.frames = frames
        self.data_list = [{"name": str(index)} for index in range(len(frames))]
        self.with_segment = with_segment

    def __len__(self):
        return len(self.frames)

    def get_data(self, index):
        data = {"name": str(index)}
        if self.with_segment:
            data["segment"] = self.frames[index]
        return data


def synthetic_labels(rng, counts):
    label = np.concatenate([np.full(count, index, dtype=np.int64)
                            for index, count in enumerate(counts)])
    rng.shuffle(label)
    return label


def main():
    print(f"类别均衡自检（Python {sys.version.split()[0]}，torch {torch.__version__}，CPU）")
    passed = []

    def ok(name, detail=""):
        passed.append(name)
        print(f"[ok] {name}" + (f" — {detail}" if detail else ""))

    if "pointcept" in sys.modules:
        raise SystemExit("[自检失败] 自检不应导入上游 pointcept")

    protocol_json = json.loads(PROTOCOL_CONFIG.read_text(encoding="utf-8"))
    values = base_paths.verify_protocol(protocol_json)
    settings = modelmod.settings_from_protocol(protocol_json)

    # 1 协议核对 -------------------------------------------------------------
    broken_clip = copy.deepcopy(protocol_json)
    broken_clip["class_frequency"]["clip"] = [0.4, 2.0]
    expect_exit(lambda: modelmod.settings_from_protocol(broken_clip), "截断区间被改")
    broken_ratio = copy.deepcopy(protocol_json)
    broken_ratio["background_false_positive"]["ratio"] = 0.2
    expect_exit(lambda: modelmod.settings_from_protocol(broken_ratio), "10% 比例被改")
    broken_pairs = copy.deepcopy(protocol_json)
    broken_pairs["background_false_positive"]["pairs"] = [["vegetation", "bicycle"]]
    expect_exit(lambda: modelmod.settings_from_protocol(broken_pairs), "固定类别对被改")
    broken_source = copy.deepcopy(protocol_json)
    broken_source["class_frequency"]["source"] = "val"
    expect_exit(lambda: modelmod.settings_from_protocol(broken_source), "类频来源被改成验证集")
    broken_treatment = copy.deepcopy(protocol_json)
    broken_treatment["treatment"] = "something_else"
    expect_exit(lambda: modelmod.settings_from_protocol(broken_treatment), "treatment 被改")
    broken_amp = copy.deepcopy(protocol_json)
    broken_amp["protocol"]["epochs"] = 10
    expect_exit(lambda: base_paths.verify_protocol(broken_amp), "协议轮数被改")
    ok("协议常量与方法段逐项核对",
       f"epochs={values['epochs']} batch={values['batch_size']} seed={values['seed']} "
       f"ratio={settings['ratio']} extra={settings['extra_weight']} "
       f"clip={settings['class_frequency']['clip']} pairs={settings['method_pairs']}")

    # 2 类别权重：平方根倒数 → 归一 → 截断 -----------------------------------
    support = np.array([1_000_000, 50_000, 40_000, 30_000, 20_000, 10_000, 2_000, 200,
                        2_000, 10_000, 900_000, 500_000, 400_000, 300_000, 60_000, 1],
                       dtype=np.int64)
    statistics = {"support": support.tolist(), "points": int(support.sum()), "frames": 28130,
                  "dataset_frames": 28130, "subset": False, "split": "train"}
    weights = modelmod.class_weights(statistics, settings)
    frequency = support / support.sum()
    present = support > 0
    expected_inverse = 1.0 / np.sqrt(frequency)
    expected_normalized = expected_inverse / expected_inverse[present].mean()
    expected_clipped = np.clip(expected_normalized, *modelmod.CLIP)
    for name, actual, wanted in (
            ("inverse_sqrt", np.asarray([value for value in weights["inverse_sqrt"]]),
             expected_inverse),
            ("normalized", np.asarray(weights["normalized"]), expected_normalized),
            ("clipped", np.asarray(weights["clipped"]), expected_clipped)):
        if not np.allclose(actual, wanted, atol=1e-12, rtol=0.0):
            raise SystemExit(f"[自检失败] {name} 与手算不一致")
    if abs(float(np.mean(expected_normalized[present])) - 1.0) > 1e-12:
        raise SystemExit("[自检失败] 截断前归一均值不为 1")
    if np.asarray(weights["clipped"]).min() < modelmod.CLIP[0] - 1e-12:
        raise SystemExit("[自检失败] 权重低于截断下界")
    if np.asarray(weights["clipped"]).max() > modelmod.CLIP[1] + 1e-12:
        raise SystemExit("[自检失败] 权重高于截断上界")
    expected_clipped = sorted(set(modelmod.CLASS_NAMES) - {"traffic_cone"})   # 只有中间频率不被截断
    if sorted(weights["clipped_classes"]) != expected_clipped:
        raise SystemExit(f"[自检失败] 极端频率下截断类记录不符：{weights['clipped_classes']}")
    if not (math.isclose(min(weights["clipped"]), modelmod.CLIP[0], abs_tol=1e-12)
            and math.isclose(max(weights["clipped"]), modelmod.CLIP[1], abs_tol=1e-12)):
        raise SystemExit(f"[自检失败] 极端频率下两端截断值不符：{weights['clipped']}")
    ordered = sorted(range(len(support)), key=lambda index: support[index])
    clipped_values = np.asarray(weights["clipped"])
    for lower, higher in zip(ordered[:-1], ordered[1:]):
        if support[lower] < support[higher] and clipped_values[lower] < clipped_values[higher]:
            raise SystemExit("[自检失败] 类别权重与频率不单调（越稀应越高）")
    zero_statistics = dict(statistics, support=[0] * 16, points=100)
    expect_exit(lambda: modelmod.class_weights(zero_statistics, settings), "全零 support")
    zero_one = dict(statistics, support=[100] * 15 + [0], points=1500)
    zero_weights = modelmod.class_weights(zero_one, settings)
    if zero_weights["zero_support_classes"] != ["vegetation"]:
        raise SystemExit("[自检失败] 零支持类未记录")
    if not math.isclose(zero_weights["clipped"][15], modelmod.CLIP[1], rel_tol=0.0, abs_tol=1e-12):
        raise SystemExit("[自检失败] 零支持类未落到截断上界")
    repeated = modelmod.class_weights(statistics, settings)
    if repeated["clipped"] != weights["clipped"]:
        raise SystemExit("[自检失败] 权重计算不确定")
    ok("类别权重：平方根倒数 → 归一 → 截断 [0.5,2]",
       f"极端频率下截断类={len(weights['clipped_classes'])}/{len(modelmod.CLASS_NAMES)}"
       f"（例 {weights['clipped_classes'][:2]}），零支持类→上界 "
       f"{zero_weights['zero_support_classes']}，截前 present 均值=1")

    # 3 类频统计只读训练集 + 缓存校验 ---------------------------------------
    rng = np.random.default_rng(20261215)
    counts = [12, 3, 8, 40, 2, 6, 9, 5, 4, 7, 200, 60, 80, 30, 50, 100]
    frames = [synthetic_labels(rng, counts) for _ in range(6)]
    frames[0] = np.concatenate([frames[0], np.array([-1, 255], dtype=np.int64)])
    dataset = FakeDataset(frames)
    counted = modelmod.count_train_labels(dataset, settings)
    expected_support = np.zeros(16, dtype=np.int64)
    for frame in frames:
        keep = (frame >= 0) & (frame < 16)
        expected_support += np.bincount(frame[keep], minlength=16)
    if not np.array_equal(np.asarray(counted["support"]), expected_support):
        raise SystemExit(f"[自检失败] 类频 support 与手算不一致：{counted['support']}")
    if counted["points"] != int(expected_support.sum()) or counted["frames"] != 6:
        raise SystemExit("[自检失败] 类频点数/帧数不符")
    if counted["split"] != "train" or counted["dataset_frames"] != 6 or counted["subset"]:
        raise SystemExit("[自检失败] 类频统计没有标成训练集全量")
    expect_exit(lambda: modelmod.count_train_labels(FakeDataset(frames, with_segment=False),
                                                    settings), "缺 segment 键")
    expect_exit(lambda: modelmod.count_train_labels([frames[0]], settings), "加载器没有 get_data")
    subset_settings = copy.deepcopy(settings)
    subset_settings["class_frequency"]["max_frames"] = 3
    subset = modelmod.count_train_labels(dataset, subset_settings)
    if subset["frames"] != 3 or not subset["subset"] or subset["dataset_frames"] != 6:
        raise SystemExit(f"[自检失败] 等距抽样统计不符：{subset['frames']}/{subset['dataset_frames']}")
    if modelmod.count_train_labels(dataset, subset_settings)["support"] != subset["support"]:
        raise SystemExit("[自检失败] 等距抽样不确定")
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory) / "class_frequency.json"
        counted_weights = modelmod.class_weights(counted, settings)
        modelmod.save_class_frequency(cache, counted, counted_weights)
        loaded = modelmod.load_class_frequency(cache, settings, 6)
        if not np.allclose(loaded["clipped"], counted_weights["clipped"], atol=1e-12, rtol=0.0):
            raise SystemExit("[自检失败] 缓存读回的权重与写入不一致")
        expect_exit(lambda: modelmod.load_class_frequency(cache, settings, 7), "训练集帧数不符")
        payload = json.loads(cache.read_text(encoding="utf-8"))
        tampered = copy.deepcopy(payload)
        tampered["weights"]["clipped"][0] = 1.9
        cache.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
        expect_exit(lambda: modelmod.load_class_frequency(cache, settings, 6), "权重被篡改")
        inconsistent = copy.deepcopy(payload)
        inconsistent["statistics"]["points"] = 999999
        cache.write_text(json.dumps(inconsistent, ensure_ascii=False), encoding="utf-8")
        expect_exit(lambda: modelmod.load_class_frequency(cache, settings, 6),
                    "support/points 自相矛盾")
        cache.write_text(json.dumps(dict(payload, statistics=dict(payload["statistics"],
                                                                  split="val")),
                                    ensure_ascii=False), encoding="utf-8")
        expect_exit(lambda: modelmod.load_class_frequency(cache, settings, 6), "来源被改成验证集")
    ok("类频统计只读训练集（get_data/增强之前）与缓存校验",
       f"frames={counted['frames']} points={counted['points']} "
       f"support={counted['support'][:4]}… 缺键/无 get_data/篡改全部被拒")

    # 4 每帧 10% 选择确定性 --------------------------------------------------
    total = 100
    vegetation = modelmod.class_index("vegetation")
    manmade = modelmod.class_index("manmade")
    motorcycle = modelmod.class_index("motorcycle")
    trailer = modelmod.class_index("trailer")
    target = np.full(total, modelmod.class_index("car"), dtype=np.int64)
    target[:40] = vegetation
    target[40:50] = manmade
    probabilities = torch.full((total, 16), 1e-6)
    probabilities[:, motorcycle] = torch.linspace(0.0, 1.0, total)
    probabilities[:, trailer] = torch.linspace(1.0, 0.0, total)
    probabilities[:, modelmod.class_index("car")] = 0.5
    offset = torch.tensor([50, 61, 100], dtype=torch.int64)    # 50 + 11 + 39 点
    chosen, statistics = modelmod.select_background_points(
        probabilities[:50], torch.as_tensor(target[:50]), settings)
    expected_k = max(1, int(math.floor(0.1 * 50 + 0.5)))
    if chosen.numel() != expected_k or chosen.numel() != statistics["selected"]:
        raise SystemExit(f"[自检失败] 单段选择数不符：{chosen.numel()} vs {expected_k}")
    if not torch.equal(chosen, chosen.sort().values):
        raise SystemExit("[自检失败] 被选点号没有升序")
    if not set(target[chosen.numpy()].tolist()) <= {vegetation, manmade}:
        raise SystemExit("[自检失败] 选中了非固定类别对的点")
    top = torch.argsort(torch.as_tensor(
        np.where(target[:50] == vegetation, probabilities[:50][:, motorcycle].numpy(),
                 probabilities[:50][:, trailer].numpy())), descending=True, stable=True)[:expected_k]
    if sorted(chosen.tolist()) != sorted(top.tolist()):
        raise SystemExit("[自检失败] 选择不是按“前景置信”取前 k")
    for _ in range(3):
        again, _ = modelmod.select_background_points(
            probabilities[:50], torch.as_tensor(target[:50]), settings)
        if not torch.equal(again, chosen):
            raise SystemExit("[自检失败] 单段选择不确定")
    flat = torch.full((total, 16), 0.01)
    flat[:40, motorcycle] = 0.7
    tied, _ = modelmod.select_background_points(
        flat[:40], torch.full((40,), vegetation, dtype=torch.int64), settings)
    if tied.tolist() != list(range(4)):
        raise SystemExit(f"[自检失败] 平局未按点号升序：{tied.tolist()}")
    empty, empty_stats = modelmod.select_background_points(
        probabilities[50:61], torch.as_tensor(target[50:61]), settings)
    if empty.numel() != 0 or empty_stats["selected"] != 0:
        raise SystemExit("[自检失败] 空段应选 0 个点")
    loss, step_stats = modelmod.background_false_positive_term(
        torch.log(probabilities).detach().requires_grad_(True), torch.as_tensor(target),
        settings, offset)
    if step_stats["segments"] != 3 or step_stats["steps"] != 1:
        raise SystemExit(f"[自检失败] 分段统计不符：{step_stats['segments']}/{step_stats['steps']}")
    first_segment_k = max(1, int(math.floor(0.1 * 50 + 0.5)))
    if step_stats["eligible"] != 50 or step_stats["selected"] != first_segment_k:
        raise SystemExit(f"[自检失败] 分段 k 不符：候选 {step_stats['eligible']} "
                         f"被选 {step_stats['selected']}（第 1 段应 {first_segment_k}）")
    if step_stats["per_frame_source"] != "offset（上游 point_collate_fn 累计点数）":
        raise SystemExit(f"[自检失败] per_frame_source 未记录：{step_stats['per_frame_source']}")
    whole_loss, whole_stats = modelmod.background_false_positive_term(
        torch.log(probabilities).detach().requires_grad_(True), torch.as_tensor(target), settings)
    if whole_stats["segments"] != 1 or whole_stats["per_frame_source"] is None:
        raise SystemExit("[自检失败] offset 缺失时未降级为整批一段")
    all_background = copy.deepcopy(settings)
    all_background["pairs_only"] = False
    walkable = modelmod.class_index("sidewalk")
    mixed_target = np.concatenate([np.full(20, vegetation), np.full(20, walkable),
                                   np.full(10, modelmod.class_index("car"))])
    mixed_probabilities = torch.full((50, 16), 1e-6)
    mixed_probabilities[:40, motorcycle] = torch.linspace(0.0, 1.0, 40)
    mixed_probabilities[20:40, trailer] = torch.linspace(1.0, 0.0, 20)
    mixed_probabilities[:, modelmod.class_index("car")] = 0.5
    mixed_chosen, mixed_stats = modelmod.select_background_points(
        mixed_probabilities, torch.as_tensor(mixed_target), all_background)
    if mixed_stats["eligible"] != 40 or mixed_chosen.numel() != 4:
        raise SystemExit(f"[自检失败] pairs_only=false 时候选/选择数不符："
                         f"{mixed_stats['eligible']}/{mixed_chosen.numel()}")
    if set(mixed_stats["selected_by_background"]) != set(modelmod.BACKGROUND_CLASSES):
        raise SystemExit("[自检失败] pairs_only=false 时背景类统计不完整")
    expect_exit(lambda: modelmod.background_false_positive_term(
        torch.log(probabilities).detach().requires_grad_(True), torch.as_tensor(target),
        settings, torch.tensor([50, 60, 80])), "offset 末项与总点数不符")
    ok("每帧 10% 背景点选择确定性",
       f"k=round(0.1×候选数) 且至少 1；平局按点号；空段 0；"
       f"分段来源={step_stats['per_frame_source']}；pairs_only=false 分支候选=40 选 4")

    # 5 禁止验证集挖例 -------------------------------------------------------
    selection_parameters = list(inspect.signature(
        modelmod.select_background_points).parameters)
    if selection_parameters != ["probabilities", "target", "settings"]:
        raise SystemExit(f"[自检失败] 选择函数参数变了：{selection_parameters}")
    term_parameters = list(inspect.signature(
        modelmod.background_false_positive_term).parameters)
    if any("dataset" in name or "loader" in name for name in term_parameters):
        raise SystemExit(f"[自检失败] 背景误报项接收了数据集参数：{term_parameters}")
    for function in (modelmod.select_background_points, modelmod.background_false_positive_term):
        body = inspect.getsource(function)
        hits = [token for token in modelmod.FORBIDDEN_SELECTION_TOKENS if token in body]
        if hits:
            raise SystemExit(f"[自检失败] {function.__name__} 出现验证集相关标识：{hits}")
    ok("禁用验证集动态挖例（结构断言）",
       f"select_background_points{tuple(selection_parameters)} 无数据集参数、"
       f"函数体无 {modelmod.FORBIDDEN_SELECTION_TOKENS}")

    # 6 损失分量相加等于总 ---------------------------------------------------
    torch.manual_seed(0)
    logits = torch.randn(24, 16, requires_grad=True)
    labels = torch.randint(0, 16, (24,))
    labels[:3] = -1
    labels[12:] = torch.tensor([15] * 6 + [14] * 6)      # 保证第 2 段有固定类别对候选
    weight = torch.tensor(np.linspace(0.5, 2.0, 16), dtype=torch.float32)
    manual = modelmod.plain_ce(logits, labels).item()
    log_softmax = torch.log_softmax(logits, dim=-1)
    keep = labels >= 0
    manual_reference = float(-log_softmax[keep][torch.arange(int(keep.sum())),
                                                labels[keep]].mean())
    if abs(manual - manual_reference) > 1e-6:
        raise SystemExit(f"[自检失败] 原始 CE 与手算不一致：{manual} vs {manual_reference}")
    weighted = modelmod.weighted_ce(logits, labels, weight).item()
    # F.cross_entropy(weight=..., reduction="mean") 的语义：按权重点数和归一
    point_weights = weight[labels[keep]]
    weighted_reference = float(
        (-log_softmax[keep][torch.arange(int(keep.sum())), labels[keep]]
         * point_weights).sum() / point_weights.sum())
    if abs(weighted - weighted_reference) > 1e-6:
        raise SystemExit(f"[自检失败] 加权 CE 与手算不一致：{weighted} vs {weighted_reference}")
    loss_bgfp, bgfp_stats = modelmod.background_false_positive_term(
        logits, labels, settings, torch.tensor([12, 24]))
    detach_probabilities = logits.detach().softmax(-1)
    chosen_parts = []
    for start, end in ((0, 12), (12, 24)):
        part, _ = modelmod.select_background_points(detach_probabilities[start:end],
                                                    labels[start:end], settings)
        if part.numel():
            chosen_parts.append(part + start)
    chosen_all = torch.cat(chosen_parts).sort().values
    expected_extra = 0.2 * torch.nn.functional.cross_entropy(
        logits[chosen_all], labels[chosen_all], reduction="mean")
    if abs(float(loss_bgfp.detach()) - float(expected_extra.detach())) > 1e-6:
        raise SystemExit("[自检失败] 额外项不等于 0.2×被选点 CE")
    lovasz_stand_in = torch.tensor(0.7, requires_grad=True)
    for method, supervised in (("freq", modelmod.weighted_ce(logits, labels, weight)),
                               ("bgfp", modelmod.plain_ce(logits, labels))):
        extra = loss_bgfp if method == "bgfp" else None
        total = modelmod.assemble_total(supervised_ce=supervised, lovasz=lovasz_stand_in,
                                       extra=extra)
        expected = float(supervised.detach()) + 0.7 + (float(extra.detach())
                                                       if extra is not None else 0.0)
        if abs(float(total.detach()) - expected) > 1e-6:
            raise SystemExit(f"[自检失败] {method} 总损失不等于分量相加："
                             f"{float(total.detach())} vs {expected}")
        total.backward(retain_graph=True)
    if logits.grad is None or not bool(torch.isfinite(logits.grad).all()):
        raise SystemExit("[自检失败] 总损失没有回传到 logits")
    ok("损失分量相加等于总（含 ignore_index 与 0.2 倍额外项）",
       f"原始 CE={manual:.6f} 加权 CE={weighted:.6f} 额外项={float(loss_bgfp):.6f} "
       f"总=监督CE+0.7(Lovász替身)+额外项")

    # 7 指定类别对 -----------------------------------------------------------
    if modelmod.PAIRS != (("vegetation", "motorcycle"), ("manmade", "trailer")):
        raise SystemExit(f"[自检失败] 固定类别对不符：{modelmod.PAIRS}")
    if settings["method_pairs"] != modelmod.PAIRS:
        raise SystemExit("[自检失败] 协议里的类别对与模块常量不一致")
    if set(modelmod.BACKGROUND_CLASSES) & set(modelmod.FOREGROUND_CLASSES):
        raise SystemExit("[自检失败] 背景大类与前景类重叠")
    if set(modelmod.BACKGROUND_CLASSES) | set(modelmod.FOREGROUND_CLASSES) != set(
            modelmod.CLASS_NAMES):
        raise SystemExit("[自检失败] 背景+前景没有覆盖 16 类")
    if len(modelmod.BACKGROUND_CLASSES) != 6 or len(modelmod.FOREGROUND_CLASSES) != 10:
        raise SystemExit("[自检失败] 背景/前景类数量不符（应为 6/10）")
    if settings["pairs_index"] != ((15, 5), (14, 8)):
        raise SystemExit(f"[自检失败] 类别对的类号不符：{settings['pairs_index']}")
    ok("固定类别对：植被↔摩托车、人造物↔挂车",
       f"pairs={modelmod.PAIRS} 背景{len(modelmod.BACKGROUND_CLASSES)}类/前景"
       f"{len(modelmod.FOREGROUND_CLASSES)}类 覆盖16类")

    # 8 epochs.csv 扩展字段 --------------------------------------------------
    matrix = record.new_matrix()
    matrix[0, 0], matrix[0, 1], matrix[1, 1], matrix[1, 2], matrix[2, 2] = 10, 2, 5, 3, 4
    scores = record.scores(matrix)
    validation = {"frames": 25, "labelled_points": 25, "loss": 1.5, **scores}
    columns = modelmod.epoch_columns_extended(2)
    base_columns = record.epoch_columns(2)
    if columns[:len(base_columns)] != base_columns:
        raise SystemExit("[自检失败] 底座字段没有原样排在前面")
    missing = [column for column in base_columns + modelmod.EXTRA_COLUMNS
               if column not in columns]
    if missing or len(columns) != len(set(columns)):
        raise SystemExit(f"[自检失败] 扩展表头缺失/重复：{missing}")
    extras = {
        "train_loss_raw_ce": 1.0, "train_loss_weighted_ce": 1.2, "train_loss_extra": 0.05,
        "train_loss_lovasz": 0.3, **modelmod.weight_columns(weights),
        **{key: value for key, value in
           modelmod.epoch_stats_row(1, modelmod.accumulate_epoch_stats(
               modelmod.empty_epoch_stats(settings), step_stats), settings).items()
           if key != "epoch"},
    }
    row = record.epoch_row(
        epoch=1, train_steps=2, updates=2, amp_skipped=0, loss_total=1.55, loss_main=1.2,
        loss_aux=0.35,
        lr_stats={"first": [0.002, 0.0002], "last": [0.0019, 0.00019],
                  "min": [0.0019, 0.00019], "max": [0.002, 0.0002]},
        validation=validation, best={"epoch": 1, "validation": {"miou_pct": scores["miou_pct"]}},
        train_seconds=1.0, val_seconds=2.0, train_peak_bytes=1024 ** 3,
        val_peak_bytes=512 * 1024 ** 2, scene_confusion="scene_confusion.npz",
        scene_frames=25, scene_source="self-check")
    if set(row) & set(modelmod.EXTRA_COLUMNS):
        raise SystemExit("[自检失败] 底座行里出现了扩展字段（应分开合并）")
    merged = modelmod.attach_extra(row, extras)
    expect_exit(lambda: modelmod.attach_extra(row, {k: v for k, v in extras.items()
                                                    if k != "w_vegetation"}),
                "扩展字段缺失")
    unit_row = modelmod.epoch_stats_row(1, modelmod.empty_epoch_stats(settings), settings,
                                       enabled=False)
    if sorted(unit_row) != sorted(["epoch"] + modelmod.BGFP_COLUMNS):
        raise SystemExit("[自检失败] 未启用组的背景误报项字段不全")
    unit_weight_columns = modelmod.weight_columns(
        modelmod.unit_weights("bgfp 不加权"))
    if (unit_weight_columns["class_weight_mean"] != 1.0
            or any(unit_weight_columns[f"w_{name}"] != 1.0 for name in modelmod.CLASS_NAMES)):
        raise SystemExit("[自检失败] 不加权组的权重向量应为全 1")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "epochs.csv"
        record.write_epoch_row(path, merged, columns)
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 1 or set(rows[0]) != set(columns):
            raise SystemExit("[自检失败] epochs.csv 表头/字段数不符")
        if abs(float(rows[0]["train_loss_weighted_ce"]) - 1.2) > 1e-9:
            raise SystemExit("[自检失败] 加权 CE 列值不符")
        if int(float(rows[0]["bgfp_selected_points"])) != step_stats["selected"]:
            raise SystemExit("[自检失败] 背景误报项列值不符")
        if abs(float(rows[0]["w_motorcycle"]) - weights["clipped"][5]) > 1e-9:
            raise SystemExit("[自检失败] 类别权重列值不符")
    ok("epochs.csv 扩展字段", f"底座 {len(base_columns)} 列 + 扩展 {len(modelmod.EXTRA_COLUMNS)} 列")

    # 9 评测报告函数 ---------------------------------------------------------
    report_matrix = np.zeros((16, 16), dtype=np.int64)
    report_matrix[3, 3], report_matrix[3, 5] = 40, 5           # 汽车真值 → 摩托车 5
    report_matrix[15, 15], report_matrix[15, 5] = 100, 20      # 植被真值 → 摩托车 20
    report_matrix[14, 14], report_matrix[14, 8] = 80, 10       # 人造物真值 → 挂车 10
    report_matrix[5, 5], report_matrix[5, 15] = 30, 5          # 摩托车真值 → 植被 5
    report_matrix[8, 8], report_matrix[8, 14] = 25, 4          # 挂车真值 → 人造物 4
    report_scores = record.scores(report_matrix)
    detail = evaluation_module.confusion_pair_report(report_matrix, modelmod.PAIRS, report_scores)
    if len(detail) != 2:
        raise SystemExit("[自检失败] 混淆对报告条数不符")
    vegetation_entry, manmade_entry = detail
    if (vegetation_entry["gt_background_pred_foreground"] != 20
            or vegetation_entry["gt_foreground_pred_background"] != 5):
        raise SystemExit(f"[自检失败] 植被↔摩托车计数不符：{vegetation_entry}")
    if abs(vegetation_entry["share_of_foreground_fp"] - 20 / 25) > 1e-12:
        raise SystemExit("[自检失败] FP 来源占比不符")
    if (manmade_entry["gt_background_pred_foreground"] != 10
            or manmade_entry["gt_foreground_pred_background"] != 4):
        raise SystemExit(f"[自检失败] 人造物↔挂车计数不符：{manmade_entry}")
    if abs(manmade_entry["share_of_foreground_fp"] - 10 / 10) > 1e-12:
        raise SystemExit("[自检失败] 挂车 FP 来源占比不符")
    edges = np.linspace(0.0, 1.0, 1001)
    values = np.full(10000, 0.7)
    counts = np.histogram(values, bins=edges)[0]
    quantiles = evaluation_module.histogram_quantiles(counts, edges)
    if any(value is None or abs(value - 0.7) > 2e-3 for value in quantiles.values()):
        raise SystemExit(f"[自检失败] 置信分位数与已知分布不符：{quantiles}")
    empty_quantiles = evaluation_module.histogram_quantiles(np.zeros(1000), edges)
    if any(value is not None for value in empty_quantiles.values()):
        raise SystemExit("[自检失败] 空组的置信分位数应为 None")
    ok("评测：固定混淆对两方向计数/占比 + 置信分位数",
       f"植被→摩托车 {vegetation_entry['gt_background_pred_foreground']}"
       f"（占该前景类 FP {vegetation_entry['share_of_foreground_fp']:.2f}），"
       f"已知分布 p50={quantiles['p50']:.4f}")

    # 10 三组定义 ------------------------------------------------------------
    if modelmod.METHODS != ("freq", "bgfp"):
        raise SystemExit(f"[自检失败] 可训练组应为 freq/bgfp：{modelmod.METHODS}")
    expect_exit(lambda: modelmod.treatment("p0"), "p0 被当成可训练组")
    if modelmod.treatment("freq") != "class_balance_freq" or \
            modelmod.treatment("bgfp") != "class_balance_bgfp":
        raise SystemExit("[自检失败] treatment 命名不符")
    if modelmod.check_weight_treatment(None, "p0") is not None:
        raise SystemExit("[自检失败] p0 权重不应带本组 treatment")
    expect_exit(lambda: modelmod.check_weight_treatment("class_balance_freq", "bgfp"),
                "用错组的权重")
    expect_exit(lambda: modelmod.check_weight_treatment("class_balance_freq", "p0"),
                "把本组权重当 p0")
    expect_exit(lambda: modelmod.check_weight_treatment("ptv3_base", "freq"), "用底座权重当 freq")
    ok("三组定义与权重归属校验",
       f"p0 复用自训（不训练）；treatment={sorted(modelmod.TREATMENTS.values())}")

    print(f"自检通过：{len(passed)} 项（只做结构与数值契约检查，不代替真实训练/评测）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
