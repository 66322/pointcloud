"""D0 记录与指标：混淆矩阵 -> 指标、逐类 TP/FP/FN、分布式折算、逐轮 CSV、场景矩阵、summary。

口径（与 ``experiments/invalid_visual_feature_isolation`` 与
``experiments/point/local_structure_residual`` 的真实评测一致，不改写）：

- 测试帧按 ``fragment_list`` 逐片段前向，用片段 ``index`` 把 softmax 概率累加回帧，按总质量归一化；
- 带 ``origin_segment``/``inverse`` 时先回填原始点再计分；
- 标签只允许 0..15 与 -1/255，异常类别直接报错（不静默丢弃）；
- **先合并各卡混淆计数再算指标**（``reduce_int_arrays`` → ``scores``），分布式补齐的重复样本只计一次；
- 16 类宏平均；空并集记 0，不把无样本当满分。

训练期验证与正式评测共用 ``frame_probabilities``，因此选模口径与终评口径一致。
验证 loss 是逐片段的交叉熵（未加权和 / 有效点数），训练目标仍是上游的 CE+Lovász，
两者不能互相替代（上游 forward 只返回一个总损失，分项未拆分，见 README）。
"""
import csv
import json
import math
from pathlib import Path
import pickle

import numpy as np
import torch

CLASS_NAMES = ("barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
               "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
               "other_flat", "sidewalk", "terrain", "manmade", "vegetation")
CLASSES = 16
IGNORE = 255

# 协议常量（与 configs/ditr_nuscenes_50ep.json 一致；--self-check 逐项核对，不静默改）
EPOCHS = 50
BATCH_PER_GPU = 12
GPUS = 1
GLOBAL_BATCH = BATCH_PER_GPU * GPUS
SEED = 24549500
VALIDATION_FRAMES = 6019


# ---------------------------------------------------------------- 指标
def check_labels(labels):
    """标签合法范围检查：只允许 0..15 与 -1/255；其余直接报错。"""
    labels = np.asarray(labels)
    invalid = (labels < -1) | ((labels >= CLASSES) & (labels != IGNORE))
    if invalid.any():
        values = sorted({int(value) for value in labels[invalid]})
        raise ValueError(f"标签超出合法范围（0..{CLASSES - 1} / -1 / {IGNORE}）：{values[:8]}")
    return labels


def matrix_from(predicted, labels, class_names=CLASS_NAMES):
    """(预测, 标签) -> 16×16 整数混淆矩阵；忽略标签不计入。"""
    classes = len(class_names)
    predicted = np.asarray(predicted).reshape(-1)
    labels = check_labels(np.asarray(labels).reshape(-1))
    keep = (labels >= 0) & (labels < classes)
    return np.bincount(classes * labels[keep] + predicted[keep],
                       minlength=classes * classes).reshape(classes, classes).astype(np.int64)


def scores(matrix, class_names=CLASS_NAMES):
    """混淆矩阵 -> 全场指标与逐类 IoU/TP/FP/FN/支持数/预测数。"""
    matrix = np.asarray(matrix, dtype=np.int64)
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    tp = matrix.diagonal()
    fp = predicted - tp
    fn = support - tp
    union = support + predicted - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), 0.0)
    accuracy = np.where(support > 0, tp / np.maximum(support, 1), 0.0)
    per_class = {}
    for index, name in enumerate(class_names):
        per_class[name] = {
            "iou_pct": float(100 * iou[index]) if union[index] > 0 else None,
            "tp": int(tp[index]), "fp": int(fp[index]), "fn": int(fn[index]),
            "support": int(support[index]), "predicted": int(predicted[index])}
    return {"miou_pct": float(100 * iou.mean()), "macc_pct": float(100 * accuracy.mean()),
            "oa_pct": float(100 * tp.sum() / max(int(support.sum()), 1)),
            "labelled_points": int(support.sum()), "classes": len(class_names),
            "per_class": per_class}


def origin_recovery_tickets(result, inverse_rows):
    """Count reconstructed logits only for the original H fragment vote support.

    The C0 head sees every original point of each 5cm cell for its geometry
    statistics, even when a different presampled point represents that cell in
    the current fragment. Only the selected 2.5cm rows cast votes in H's TTA.
    """
    recovered = result["v3_origin_global"]
    keep = inverse_rows[recovered] >= 0
    recovered = recovered[keep]
    if not torch.equal(result["v3_origin_rep"][keep], inverse_rows[recovered]):
        raise RuntimeError("C0 recovery and original fragment inverse disagree")
    return recovered, keep


def frame_probabilities(model, frame, device, *, with_loss=True, class_names=CLASS_NAMES):
    """单帧：逐片段前向 -> 概率累加 -> 归一化 -> 回填原始点。返回 6 元组。

    返回 ``(概率, 原始点标签, 变换点概率, 变换点标签, ce 和, ce 有效点数)``。
    """
    from pointcept.datasets.utils import collate_fn

    classes = len(class_names)
    labels = frame["segment"]
    probabilities = torch.zeros((len(labels), classes), device=device)
    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"测试帧缺少 fragment_list：{frame.get('name')}")
    origin_probabilities = None
    if "v3_origin_global" in fragments[0]:
        origin_probabilities = torch.zeros((len(frame["origin_segment"]), classes), device=device)
        origin_inverse = torch.as_tensor(frame["inverse"], dtype=torch.long, device=device)
        fragment_rows = torch.empty(len(labels), dtype=torch.long, device=device)
    ce_sum, ce_points = 0.0, 0
    for fragment in fragments:
        collated = collate_fn([fragment])
        data = {key: (value.to(device, non_blocking=True) if hasattr(value, "to") else value)
                for key, value in collated.items()}
        output = model(data)
        logits = output["seg_logits"].float()
        fragment_probability = logits.softmax(-1)
        index = data["index"].long()
        probabilities.index_add_(0, index, fragment_probability)
        if origin_probabilities is not None:
            fragment_rows.fill_(-1)
            fragment_rows[index] = torch.arange(len(index), device=device)
            inverse_rows = fragment_rows[origin_inverse]
            recovered, keep = origin_recovery_tickets(output, inverse_rows)
            origin_probabilities.index_add_(0, recovered, output["v3_origin_logits"][keep].softmax(-1))
            # If a transformed original cell has no representative, retain that original point's normal inverse vote.
            fallback = inverse_rows >= 0
            fallback[recovered] = False
            fallback_rows = torch.nonzero(fallback, as_tuple=True)[0]
            origin_probabilities.index_add_(0, fallback_rows, fragment_probability[inverse_rows[fallback_rows]])
        if with_loss:
            segment = torch.as_tensor(labels, device=device, dtype=torch.long).reshape(-1)[data["index"].long()]
            keep = (segment >= 0) & (segment < classes)
            if bool(keep.any()):
                ce_sum += float(torch.nn.functional.cross_entropy(
                    logits[keep], segment[keep], reduction="sum"))
                ce_points += int(keep.sum())
    masses = probabilities.sum(-1, keepdim=True)
    if not bool(masses.gt(0).all()):
        raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
    probabilities = probabilities / masses
    transformed_probabilities = probabilities
    transformed_labels = check_labels(np.asarray(labels).reshape(-1))
    if "origin_segment" in frame:
        labels = frame["origin_segment"]
        inverse = np.asarray(frame["inverse"])
        if (inverse.shape != (len(labels),) or not np.issubdtype(inverse.dtype, np.integer)
                or (inverse < 0).any() or (inverse >= len(probabilities)).any()):
            raise ValueError(f"原始点 inverse 映射非法：{frame.get('name')}")
        probabilities = probabilities[inverse]
        if origin_probabilities is not None:
            masses = origin_probabilities.sum(-1, keepdim=True)
            if not bool(masses.gt(0).all()):
                raise ValueError(f"原点恢复缺少分片覆盖：{frame.get('name')}")
            probabilities = origin_probabilities / masses
    labels = check_labels(np.asarray(labels).reshape(-1))
    if len(labels) != len(probabilities):
        raise ValueError(f"原始点标签与概率数量不一致：{frame.get('name')}")
    return probabilities, labels, transformed_probabilities, transformed_labels, ce_sum, ce_points


# ---------------------------------------------------------------- 分布式折算
def _distributed():
    import torch.distributed as dist

    return dist.is_available() and dist.is_initialized()


def reduce_int_arrays(device, *arrays):
    """各卡整数矩阵逐元素求和（SUM all_reduce）。未初始化分布式时原样返回副本。"""
    if not _distributed():
        return [np.array(array, copy=True) for array in arrays]
    import torch.distributed as dist

    tensors = [torch.from_numpy(np.ascontiguousarray(array, dtype=np.int64)).to(device)
               for array in arrays]
    flat = torch.cat([tensor.reshape(-1) for tensor in tensors])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    out, offset = [], 0
    for array in arrays:
        shape = np.shape(array)
        count = int(np.asarray(array).size)
        out.append(flat[offset:offset + count].reshape(shape).cpu().numpy())
        offset += count
    return out


def reduce_float_scalars(device, *values):
    """各卡浮点标量求和（如 CE 和与有效点数）。"""
    if not _distributed():
        return [float(value) for value in values]
    import torch.distributed as dist

    flat = torch.tensor([float(value) for value in values], dtype=torch.float64, device=device)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    return [float(value) for value in flat.cpu().tolist()]


def validation_loss(ce_sum, ce_points):
    """验证 loss = 有效点上的逐点交叉熵均值；无有效点返回 None（不写 0）。"""
    return (ce_sum / ce_points) if ce_points else None


# ---------------------------------------------------------------- 场景
def frame_scene_map(paths, frame_names):
    """lidar_token -> scene_token：经 info 文件取 sample_token，再由 sample.json 取 scene_token。"""
    with Path(paths["info"]).open("rb") as stream:
        infos = pickle.load(stream)
    rows = infos.values() if isinstance(infos, dict) else infos
    lidar_to_sample = {str(row["lidar_token"]): str(row["token"]) for row in rows}
    source = paths.get("nuscenes_samples") or str(
        Path(paths["data_root"]) / "v1.0-trainval/sample.json")
    if not Path(source).is_file() and not paths.get("nuscenes_samples"):
        source = Path(paths["data_root"]) / "raw/v1.0-trainval/sample.json"
    samples = json.loads(Path(source).read_text(encoding="utf-8"))
    sample_to_scene = {str(row["token"]): str(row["scene_token"]) for row in samples}
    mapping = {}
    for name in frame_names:
        name = str(name)
        sample = lidar_to_sample.get(name)
        if sample is None:
            raise ValueError(f"info 文件里找不到该 lidar_token：{name}")
        scene = sample_to_scene.get(sample)
        if scene is None:
            raise ValueError(f"sample.json 里找不到 sample_token：{sample}")
        mapping[name] = scene
    return mapping


def scene_layout(mapping, frame_names):
    """返回 (场景 token 排序表, 每帧的场景行号)，用于 (n_scenes, 256) 的场景混淆矩阵。"""
    tokens = sorted({mapping[str(name)] for name in frame_names})
    order = {token: index for index, token in enumerate(tokens)}
    rows = np.array([order[mapping[str(name)]] for name in frame_names], dtype=np.int64)
    return tokens, rows


# ---------------------------------------------------------------- 逐轮记录
def epoch_columns(class_names=CLASS_NAMES, groups=2, peak_ranks=2):
    columns = ["epoch", "steps_per_rank", "global_updates", "amp_skipped",
               "train_total_loss", "train_main_loss"]
    columns += [f"lr_g{index}" for index in range(groups)]
    columns += ["val_loss", "val_miou", "val_macc", "val_oa", "val_frames",
                "val_labelled_points"]
    for prefix in ("iou", "tp", "fp", "fn", "support"):
        columns += [f"{prefix}_{name}" for name in class_names]
    columns += ["best_miou", "best_epoch", "train_seconds", "val_seconds"]
    columns += [f"peak_bytes_rank{index}" for index in range(peak_ranks)]
    return tuple(columns)


def metrics_fields(metrics):
    """把 ``scores`` 的结果摊平成本轮 CSV 的字段（逐类 IoU/TP/FP/FN/支持数）。"""
    row = {"val_miou": metrics["miou_pct"], "val_macc": metrics["macc_pct"],
           "val_oa": metrics["oa_pct"], "val_labelled_points": metrics["labelled_points"]}
    for name in CLASS_NAMES:
        entry = metrics["per_class"][name]
        row[f"iou_{name}"] = entry["iou_pct"]
        for prefix in ("tp", "fp", "fn", "support"):
            row[f"{prefix}_{name}"] = entry[prefix]
    return row


def ensure_epochs_csv(path, columns):
    """建立/核对 epochs.csv 表头：已有文件必须与当前列完全一致（续训不换列）。"""
    path = Path(path)
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle), None)
        if header != list(columns):
            raise SystemExit(f"epochs.csv 表头与当前协议不一致：{path}")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow(columns)


def append_epoch_row(path, columns, row):
    values = []
    for column in columns:
        value = row.get(column)
        values.append("" if value is None else value)
    with Path(path).open("a", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow(values)


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                          encoding="utf-8")


# ---------------------------------------------------------------- 自检
def self_check(config_path):
    """无数据、无 GPU 的自检：import + 指标折算 + TP/FP/FN + 协议常量。

    返回已通过的检查名列表；任一项不成立立即抛 AssertionError。
    """
    import sys

    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    passed = []

    def ok(name):
        passed.append(name)

    # 1) import 自检（不触发上游 pointcept / 数据 / GPU）
    import checkpoint  # noqa: F401
    import paths  # noqa: F401
    import pipeline  # noqa: F401
    import setup  # noqa: F401
    ok("import:paths,pipeline,setup,checkpoint")

    # 2) 协议常量与 JSON 一致
    protocol = json.loads(Path(config_path).read_text(encoding="utf-8"))
    body = protocol["protocol"]
    expected = {"id": "ditr_d0_nuscenes_50ep", "epochs": EPOCHS, "batch_size": BATCH_PER_GPU,
                "gpus": GPUS, "global_batch_size": GLOBAL_BATCH, "seed": SEED}
    for key, value in expected.items():
        target = protocol["id"] if key == "id" else body[key]
        assert target == value, f"协议常量不一致：{key} JSON={target} 代码={value}"
    assert body["batch_size"] * body["gpus"] == body["global_batch_size"] == 12
    assert (body["epochs"], body["batch_size"], body["gpus"], body["seed"]) == (50, 12, 1, 24549500)
    assert protocol["validation_frames"] == VALIDATION_FRAMES == 6019
    ok("constants:epochs/batch/gpus/global/seed/frames")

    # 3) 优化器/调度/初始化常量
    assert body["optimizer"] == "AdamW" and body["weight_decay"] == 0.005
    assert body["max_lr"] == 0.002 and body["block_lr"] == 0.0002
    assert math.isclose(body["block_lr"], body["max_lr"] * 0.1)
    assert body["param_group_keyword"] == "^(?!.*img_enc).*block"
    scheduler = body["scheduler"]
    assert (scheduler["type"], scheduler["pct_start"], scheduler["div_factor"],
            scheduler["final_div_factor"], scheduler["anneal_strategy"]) == (
                "OneCycleLR", 0.04, 10, 100, "cos")
    assert body["mix_prob"] == 0.8 and body["sync_bn"] is False
    assert body["initial_weight"] == "empty"
    assert body["dino"]["name"] == "vit_large_patch14_dinov2" and body["dino"]["frozen"] is True
    ok("constants:optimizer/scheduler/mix/sync_bn/init/dino")

    # 4) 基准三者分列且来源非空
    baseline = protocol["baseline"]
    assert (baseline["author_published_miou_pct"], baseline["author_log_final_eval_miou_pct"],
            baseline["project_compat_weight_miou_pct"]) == (83.1, 83.06, 82.48)
    for key in ("author_published_source", "author_log_source", "project_compat_weight_source"):
        assert baseline[key].strip(), f"缺少来源：{key}"
    assert set(protocol["eval"]["conditions"]) == {"clean", "only_front", "none"}
    assert protocol["eval"]["tta"] == 10 and len(protocol["eval"]["tta_scales"]) == 5
    ok("baseline-and-eval-declaration")

    # 5) TP/FP/FN 与指标：合成混淆矩阵断言
    matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    matrix[3, 3] = 8     # car 判对 8
    matrix[3, 4] = 2     # car 误判 construction_vehicle 2
    matrix[5, 5] = 6     # motorcycle 判对 6
    matrix[6, 5] = 2     # pedestrian 误判 motorcycle 2
    result = scores(matrix)
    car, motorcycle = result["per_class"]["car"], result["per_class"]["motorcycle"]
    pedestrian = result["per_class"]["pedestrian"]
    construction = result["per_class"]["construction_vehicle"]
    assert (car["tp"], car["fp"], car["fn"], car["support"]) == (8, 0, 2, 10)
    assert (motorcycle["tp"], motorcycle["fp"], motorcycle["fn"], motorcycle["support"]) == (6, 2, 0, 6)
    assert (pedestrian["tp"], pedestrian["fp"], pedestrian["fn"], pedestrian["support"]) == (0, 0, 2, 2)
    assert (construction["tp"], construction["fp"], construction["fn"],
            construction["support"]) == (0, 2, 0, 0)
    assert construction["iou_pct"] == 0.0 and construction["predicted"] == 2
    assert math.isclose(result["miou_pct"], 100 * (0.8 + 0.75) / 16, rel_tol=1e-12)
    assert math.isclose(result["macc_pct"], 100 * (0.8 + 1.0) / 16, rel_tol=1e-12)
    assert math.isclose(result["oa_pct"], 100 * 14 / 18, rel_tol=1e-12)
    assert result["labelled_points"] == 18
    ok("tp/fp/fn-and-miou/macc/oa")

    # 6) all_reduce 之前的折算：分卡矩阵先求和再算指标，等于整块矩阵
    first, second = np.zeros_like(matrix), matrix.copy()
    first[3, 3], second[3, 3] = 5, 3
    first[5, 5], second[5, 5] = 2, 4
    folded = scores(first + second)
    for key in ("miou_pct", "macc_pct", "oa_pct", "labelled_points"):
        assert folded[key] == result[key], f"合并后 {key} 不一致"
    for name in CLASS_NAMES:
        for prefix in ("tp", "fp", "fn", "support", "iou_pct"):
            assert folded["per_class"][name][prefix] == result["per_class"][name][prefix]
    reduced = reduce_int_arrays("cpu", first, second)
    assert np.array_equal(reduced[0] + reduced[1], matrix) and len(reduced) == 2
    assert np.array_equal(reduce_int_arrays("cpu", matrix)[0], matrix)
    assert reduce_float_scalars("cpu", 1.5, 2.5) == [1.5, 2.5]
    ok("all_reduce-fold-before-metrics")

    # 7) 空混淆矩阵不产生 NaN / 假满分
    empty = scores(np.zeros((CLASSES, CLASSES), dtype=np.int64))
    assert empty["miou_pct"] == 0.0 and empty["macc_pct"] == 0.0 and empty["oa_pct"] == 0.0
    assert all(entry["iou_pct"] is None for entry in empty["per_class"].values())
    assert validation_loss(0.0, 0) is None and math.isclose(validation_loss(6.0, 3), 2.0)
    ok("empty-matrix-and-validation-loss")

    # 8) 场景布局与逐轮表头
    mapping = {"a": "scene_1", "b": "scene_0", "c": "scene_1"}
    tokens, rows = scene_layout(mapping, ["a", "b", "c"])
    assert tokens == ["scene_0", "scene_1"] and rows.tolist() == [1, 0, 1]
    columns = epoch_columns()
    assert len(columns) == len(set(columns))
    row = {"epoch": 1, "steps_per_rank": 2344, "global_updates": 2344, "amp_skipped": 0,
           "train_total_loss": 1.0, "train_main_loss": 1.0, "lr_g0": 0.002, "lr_g1": 0.0002}
    row.update(metrics_fields(result))
    assert set(row) <= set(columns), sorted(set(row) - set(columns))
    ok("scene-layout-and-epoch-columns")
    return passed


def validation_predictions(model, sample, device):
    """作者 data.val 为已采样的 Tensor 字典，不经过测试分片和逆映射。"""
    from pointcept.datasets.utils import collate_fn
    batch = {k: v.to(device) if torch.is_tensor(v) else v
             for k, v in collate_fn([sample]).items()}
    target = batch.pop("segment").long().reshape(-1)
    result = model(batch)
    if "v3_origin_logits" in result:
        # C0 predictions on the very same original rows selected by the usual
        # 5cm GridSample; keep the sampled validation population and score its
        # trained recovery head, as in formal evaluation.
        sampled = batch["v3_sample_origin_index"].long().reshape(-1)
        result["seg_logits"] = result["v3_origin_logits"][sampled]
        if "v3_origin_point_logits" in result:
            result["point_logits"] = result["v3_origin_point_logits"][sampled]
    logits = result["seg_logits"].float()
    valid = (target >= 0) & (target < CLASSES)
    ce = torch.nn.functional.cross_entropy(logits[valid], target[valid], reduction="sum")
    return result, target.cpu().numpy(), float(ce), int(valid.sum())


def tta_pipelines(protocol, tta):
    """与作者配置一致，先五尺度原向、再五尺度翻转。"""
    if tta == 1:
        return [[]]
    scales = protocol["eval"]["tta_scales"]
    return [[{"type": "RandomScale", "scale": [float(scale), float(scale)]}]
            + ([{"type": "RandomFlip", "p": 1}] if flip else [])
            for flip in (False, True) for scale in scales]


def finish_probe(output, body, attempts, updates, validate, write_status, epoch_started, vision_init):
    """单卡实测。只报告运行证据，不保存模型或子集精度。"""
    import time
    if updates < 3:
        raise RuntimeError(f"实测尝试 {attempts} 批，成功更新 {updates} 次，请检查 AMP 和梯度")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - epoch_started
    peak = torch.cuda.max_memory_allocated()
    metrics = validate()[0]
    if metrics["loss"] is None or not math.isfinite(metrics["loss"]):
        raise RuntimeError("实测验证损失缺失或非有限")
    evidence = dict(mode="probe_only", gpu=torch.cuda.get_device_name(), dino=vision_init,
                    total_bytes=torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
                    batch_size=body["batch_size"], seed=body["seed"], attempts=attempts,
                    updates=updates, train_seconds_with_startup=elapsed, train_peak_bytes=peak,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    val_frames=metrics["frames"], val_ce=metrics["loss"])
    write_json(output / "probe.json", evidence)
    write_status("probe_completed", **evidence)
    print(json.dumps(evidence, ensure_ascii=False), flush=True)
