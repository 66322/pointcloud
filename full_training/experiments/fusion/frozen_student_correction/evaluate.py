"""冻结学生修正头 —— 真实评测入口：一个学生一次前向输出 O / P / V，多个输入条件。

口径（docs/EXPERIMENT_PROPOSALS.md §6.3、§10.1；docs/RESEARCH_PLAN.md §23.5）：

1. 逐 ``fragment_list`` 前向冻结学生 → 片段内平均概率累加 → 按原始点号聚合原点预测与特征；
2. 基准分数 = **平均概率的对数**（argmax 与原预测一致，关闭修正必须恢复同一基准）；
3. 统一原始掩码修正一次：``z + m × δ``，修正后不再池化、传播、归一化或回写点特征；
4. 主条件 ``clean``（仅前视）；另用同一最佳 V 头各评一次 ``blur``（31x31、sigma=8 中央模糊）、
   ``block_permute``（5 m 深度分档块置换，单块档保留原值）；可选 ``yaw_m3`` / ``yaw_p3``
   （偏航 ±3°，只扰动标定/投影，图像保持 clean）。前三项只改视觉数据，保留修正掩码；
5. 报锥内/锥外、可修正点数、实际改变点数、改对/改错/净改对、全场 mIoU/mAcc/OA 与逐类 IoU；
6. 评测前核对同一学生的 P/V 两份 ``initial_parameters.json``：配对初始化指纹必须一致（§6.3）。

用法（服务器；每个学生一条命令）：

    python experiments/fusion/frozen_student_correction/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/fusion/frozen_student_correction/configs/correction_50ep.json \\
        --student t0 --student-out runs/fsc_t0 --pca runs/fsc_pca/dino_pca_1024_64.npz \\
        --gpu 0 --out runs/fsc_t0/eval
"""
import argparse
import json
import os
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

CLASS_NAMES = ("barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
               "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
               "other_flat", "sidewalk", "terrain", "manmade", "vegetation")
CLASSES = 16
IGNORE = 255


def absolute_path(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


def check_labels(label):
    label = np.asarray(label)
    invalid = (label < -1) | ((label >= CLASSES) & (label != IGNORE))
    if invalid.any():
        values = sorted({int(value) for value in label[invalid]})
        raise ValueError(f"标签超出合法范围（0..{CLASSES - 1} / -1 / {IGNORE}）：{values[:8]}")
    return label


def scores(matrix):
    support = matrix.sum(1)
    intersection = matrix.diagonal()
    union = support + matrix.sum(0) - intersection
    iou = np.where(union > 0, intersection / np.maximum(union, 1), 0.0)
    accuracy = np.where(support > 0, intersection / np.maximum(support, 1), 0.0)
    predicted = matrix.sum(0)
    return {"miou_pct": float(100 * iou.mean()),
            "macc_pct": float(100 * accuracy.mean()),
            "oa_pct": float(100 * intersection.sum() / max(int(support.sum()), 1)),
            "labelled_points": int(support.sum()),
            "per_class": {name: {"iou_pct": float(100 * iou[index]),
                                 "support": int(support[index]),
                                 "tp": int(intersection[index]),
                                 "fp": int(predicted[index] - intersection[index]),
                                 "fn": int(support[index] - intersection[index])}
                          for index, name in enumerate(CLASS_NAMES) if support[index] > 0}}


def confusion(prediction, label):
    keep = (label >= 0) & (label < CLASSES)
    return np.bincount(CLASSES * label[keep] + np.asarray(prediction)[keep],
                       minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)


def frame_outputs(model, api, frame, device, *, heads_map, pca_state, protocol):
    """单帧：片段累加 → 原始点聚合 → 基准分数 → O/P/V 修正分数。"""
    import frozen
    import heads

    from pointcept.datasets.utils import collate_fn

    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"测试帧缺少 fragment_list：{frame.get('name')}")
    points = len(frame["segment"])
    probabilities = torch.zeros((points, CLASSES), device=device)
    features = torch.zeros((points, model.seg_head.in_features), device=device)
    counts = torch.zeros(points, device=device)
    coords = torch.zeros((points, 3), device=device)
    mask = torch.zeros(points, dtype=torch.bool, device=device)
    uv = torch.zeros((points, 2), device=device)
    depth = torch.zeros(points, device=device)

    with torch.no_grad():
        for fragment in fragments:
            fragment = dict(fragment)
            local_uv = torch.as_tensor(fragment.pop("lab_uv")).float()
            local_mask = torch.as_tensor(fragment.pop("lab_project_mask")).bool()
            local_depth = torch.as_tensor(fragment.pop("lab_depth")).float()
            collated = collate_fn([fragment])
            data = {key: (value.to(device, non_blocking=True) if torch.is_tensor(value) else value)
                    for key, value in collated.items()}
            index = data["index"].long()
            output = model(data)
            probabilities.index_add_(0, index, output["z"].float().softmax(-1))
            features.index_add_(0, index, output["h"].float())
            counts.index_add_(0, index, torch.ones(len(index), device=device))
            coords[index] = data["coord"].float()
            mask[index] |= local_mask.reshape(-1).to(device)
            uv[index] = local_uv.reshape(-1, 2).to(device)
            depth[index] = local_depth.reshape(-1).to(device)

        if not bool(counts.gt(0).all()):
            raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
        probability = probabilities / counts[:, None]           # 片段平均概率
        feature = features / counts[:, None]                    # 原点特征均值
        inverse = torch.as_tensor(frame["inverse"], dtype=torch.long, device=device) \
            if "inverse" in frame else None
        if inverse is not None:
            if (inverse < 0).any() or (inverse >= points).any() or len(inverse) != len(
                    frame["origin_segment"]):
                raise ValueError(f"原始点 inverse 映射非法：{frame.get('name')}")
        else:
            inverse = torch.arange(points, device=device)
        merged = heads.merge_origin(probability, feature, mask, uv, inverse)
        origin_depth = depth[inverse]
        origin_coord = coords[inverse]
        baseline = heads.baseline_scores(merged["probability"])
        origin_mask = merged["mask"].to(device).bool()
        origin_uv = merged["uv"].to(device).float()

        result = {"scores": {"o": baseline}, "mask": origin_mask, "uv": origin_uv,
                  "coord": origin_coord, "depth": origin_depth}
        if heads_map.get("p") is not None:
            context = heads.aux_p(merged["feature"].to(device), origin_coord,
                                  torch.as_tensor([len(origin_coord)], device=device),
                                  radius=float(protocol["neighbor_radius_m"]),
                                  neighbors=int(protocol["max_neighbors"]))
            result["scores"]["p"], _, _ = heads.corrected_scores(
                baseline, heads_map["p"], merged["feature"].to(device), context, origin_mask)
        if heads_map.get("v") is not None:
            front, patch = frozen.front_tokens(
                model, api, {"image": frozen.image_batch(frame["image"]).to(device)},
                token_hw=tuple(protocol["image"]["token_hw"]),
                token_dims=int(protocol["image"]["token_dims"]))
            if protocol["_condition"] == "block_permute":
                front = permute_front_blocks(front, origin_uv.cpu().numpy(),
                                             origin_mask.cpu().numpy(),
                                             origin_depth.cpu().numpy(), protocol)
            context = heads.aux_v(pca_state, front, origin_uv,
                                  torch.as_tensor([len(origin_uv)], device=device),
                                  patch=patch,
                                  token_hw=tuple(protocol["image"]["token_hw"]),
                                  dims=int(protocol["pca"]["dims"]))
            result["scores"]["v"], _, _ = heads.corrected_scores(
                baseline, heads_map["v"], merged["feature"].to(device), context, origin_mask)

    label = check_labels(np.asarray(frame["origin_segment"] if "origin_segment" in frame
                                    else frame["segment"]).reshape(-1))
    result["label"] = label
    for key in result["scores"]:
        result["scores"][key] = result["scores"][key].float().cpu().numpy()
    result["mask"] = result["mask"].cpu().numpy()
    result["uv"] = result["uv"].cpu().numpy()
    result["coord"] = result["coord"].cpu().numpy()
    result["depth"] = result["depth"].cpu().numpy()
    result["prediction"] = {key: value.argmax(-1) for key, value in result["scores"].items()}
    return result


def permute_front_blocks(front, uv, mask, depth, protocol):
    """§6.3 的无固定点块置换：5 m 深度分档内随机排列后循环移位一位；单块档保留原值。

    每档内沿随机排列形成一个单循环（``A→B→C→A``），因此**没有块映射到自身**。
    """
    patch = int(protocol["image"]["patch"])
    height, width = (int(value) for value in protocol["image"]["token_hw"])
    seed = int(protocol["evaluation"]["seed"])
    name = str(protocol["_frame_name"])
    bin_size = float(protocol["condition_parameters"]["block_permute"]["depth_bin_m"])
    tokens = front[0].reshape(front.shape[1], -1)                 # [1024, 27*48]
    valid = np.asarray(mask).astype(bool) & np.isfinite(uv).all(1) & np.isfinite(depth)
    if not valid.any():
        return front
    columns = np.clip((uv[valid, 0] / patch).astype(np.int64), 0, width - 1)
    rows = np.clip((uv[valid, 1] / patch).astype(np.int64), 0, height - 1)
    flat = rows * width + columns
    measured = np.asarray(depth)[valid]
    blocks = np.unique(flat)
    medians = np.asarray([float(np.median(measured[flat == identifier]))
                          for identifier in blocks])
    bins = np.floor(medians / bin_size).astype(np.int64)
    generator = np.random.default_rng(zlib.crc32(f"{name}:block_permute:{seed}".encode()))
    source = np.arange(len(blocks))                              # 每个位置指回原始块
    for bin_index in np.unique(bins):
        positions = np.flatnonzero(bins == bin_index)
        if positions.size < 2:
            continue                                             # 单块档保留原值
        shuffled = generator.permutation(positions)
        for order, position in enumerate(shuffled):
            source[position] = shuffled[(order + 1) % len(shuffled)]
    result = tokens.clone()
    targets = torch.as_tensor(blocks, dtype=torch.long, device=tokens.device)
    sources = torch.as_tensor(blocks[source], dtype=torch.long, device=tokens.device)
    result[:, targets] = tokens[:, sources]
    return result.reshape(front[0].shape).unsqueeze(0)


def validation_miou(model, api, head, head_kind, dataset, pca_state, protocol, device):
    """训练期验证：固定前视、修正后预测、全场 mIoU（选最佳头的唯一依据，§10.2）。"""
    import heads

    matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    correctable = outside = labelled = 0
    heads_map = {head_kind: head}
    for index in range(len(dataset)):
        frame = dataset[index]
        local = dict(protocol, _condition="clean", _frame_name=str(frame.get("name", index)))
        output = frame_outputs(model, api, frame, device, heads_map=heads_map,
                               pca_state=pca_state, protocol=local)
        statistics = heads.mask_statistics(output["mask"], output["label"])
        correctable += statistics["correctable_points"]
        outside += statistics["outside_points"]
        labelled += int((np.asarray(output["label"]).reshape(-1) >= 0).sum())
        matrix += confusion(output["prediction"][head_kind], output["label"])
    return {"frames": len(dataset), "correctable_points": correctable,
            "outside_points": outside, "labelled_points": labelled, **scores(matrix)}


def condition_report(model, api, heads_map, dataset, pca_state, protocol, condition, device):
    """一个输入条件的一次完整前视评测：O/P/V 指标 + 改变点数 + 锥内锥外。"""
    import heads

    variants = ("o", *heads_map)
    matrices = {variant: {"all": np.zeros((CLASSES, CLASSES), dtype=np.int64),
                          "inside": np.zeros((CLASSES, CLASSES), dtype=np.int64),
                          "outside": np.zeros((CLASSES, CLASSES), dtype=np.int64)}
                for variant in variants}
    counts = {f"{left}_to_{right}": {} for left, right in
              (("o", "p"), ("o", "v"), ("p", "v"))}
    correctable = outside = labelled = 0
    for index in range(len(dataset)):
        frame = dataset[index]
        local = dict(protocol, _condition=condition,
                     _frame_name=str(frame.get("name", index)))
        output = frame_outputs(model, api, frame, device, heads_map=heads_map,
                               pca_state=pca_state, protocol=local)
        label, mask = output["label"], output["mask"]
        statistics = heads.mask_statistics(mask, label)
        correctable += statistics["correctable_points"]
        outside += statistics["outside_points"]
        labelled += int((label >= 0).sum())
        for variant in variants:
            prediction = output["prediction"][variant]
            matrices[variant]["all"] += confusion(prediction, label)
            matrices[variant]["inside"] += confusion(prediction[mask], label[mask])
            matrices[variant]["outside"] += confusion(prediction[~mask], label[~mask])
        for left, right in (("o", "p"), ("o", "v"), ("p", "v")):
            if left in output["prediction"] and right in output["prediction"]:
                measured = heads.correction_counts(output["prediction"][left],
                                                   output["prediction"][right], label)
                bucket = counts[f"{left}_to_{right}"]
                for key, value in measured.items():
                    bucket[key] = bucket.get(key, 0) + value
    report = {"condition": condition, "frames": len(dataset),
              "projection": {"correctable_points": correctable, "outside_points": outside,
                             "labelled_points": labelled,
                             "projection_coverage_pct": float(100.0 * correctable
                                                              / max(labelled, 1))},
              "variants": {}, "changes": counts}
    for variant, groups in matrices.items():
        report["variants"][variant] = {group: scores(matrix) for group, matrix in groups.items()}
    for left, right in (("o", "p"), ("o", "v"), ("p", "v")):
        key = f"{left}_to_{right}"
        report[f"delta_{key}"] = {
            group: float(report["variants"][right][group]["miou_pct"]
                         - report["variants"][left][group]["miou_pct"])
            for group in ("all", "inside", "outside")}
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--student", choices=("t0", "t3"), required=True)
    parser.add_argument("--student-out", required=True,
                        help="两个头的最佳权重目录：<student-out>/p/model/model_best.pth、.../v/...")
    parser.add_argument("--pca", help="PCA npz；默认取配置 pca.npz")
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="默认取配置 conditions（clean blur block_permute）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output = absolute_path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    status_path.write_text(json.dumps({"status": "running", "gpu": args.gpu,
                                       "student": args.student},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    try:
        _main(args, output)
    except BaseException as error:
        status_path.write_text(json.dumps(
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise
    status_path.write_text(json.dumps({"status": "completed", "student": args.student},
                                      ensure_ascii=False) + "\n", encoding="utf-8")


def _main(args, output):
    if args.student == "t3":
        raise SystemExit("T3 学生未就绪：本分支只实现 --student t0；T3 需先产出最佳权重并另行确认。")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    import checkpoint
    import frozen
    import heads
    import paths as paths_module
    import pca
    import pipeline
    import train

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    train.check_protocol(protocol)              # 与训练入口同一份 §6.3 协议常量断言
    loaded = paths_module.load(args.paths)
    weight = paths_module.student_weight(loaded, args.student)
    protocol["_student"] = args.student
    # 所有用户路径都在 chdir 之前解析完
    student_out = absolute_path(args.student_out)
    pca_path = absolute_path(args.pca if args.pca else protocol["pca"]["npz"])
    for key in ("ditr_root", "data_root", "config", "hf_cache"):
        loaded[key] = str(absolute_path(loaded[key]))
    if loaded.get("hf_cache"):
        os.environ.setdefault("HF_HOME", loaded["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, loaded["ditr_root"])
    os.chdir(loaded["ditr_root"])

    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.utils.env import set_seed

    heads_map = {}
    head_records = {}
    fingerprints = {}
    for kind in ("p", "v"):
        state = checkpoint.load_best(
            student_out / kind / "model" / "model_best.pth",
            expected_treatment=f"{args.student}-{kind}")
        head = heads.build_head()
        head.load_state_dict({key.removeprefix("module."): value
                              for key, value in state["state_dict"].items()}, strict=True)
        heads_map[kind] = head
        head_records[kind] = {"checkpoint": str(student_out / kind / "model" / "model_best.pth"),
                              "epoch": state.get("epoch"),
                              "validation": state.get("validation"),
                              "parameters": heads.head_parameters(head)}
        initial_path = student_out / kind / "initial_parameters.json"
        if not initial_path.is_file():
            raise SystemExit(f"缺少 {initial_path}：无法核对 §6.3 的配对初始化（P/V 同初始参数）")
        recorded = json.loads(initial_path.read_text(encoding="utf-8"))
        if recorded.get("treatment") != f"{args.student}-{kind}":
            raise SystemExit(f"{initial_path} 记录的组别是 {recorded.get('treatment')}，"
                             f"与 {args.student}-{kind} 不一致")
        fingerprints[kind] = recorded.get("fingerprint")
        head_records[kind]["initial_fingerprint"] = recorded.get("fingerprint")
        head_records[kind]["initial_seed"] = recorded.get("seed")
    if fingerprints["p"] != fingerprints["v"]:
        raise SystemExit("配对初始化不成立：P/V 两头的初始参数指纹不同"
                         f"（{fingerprints['p']} vs {fingerprints['v']}）。"
                         "§6.3 要求每个学生的 P/V 独立训练但配对初始化，不能把未配对的四行混表。")
    pca_state = pca.load(pca_path, dims=int(protocol["pca"]["dims"]))

    cfg = pipeline.build_config(loaded, protocol, evaluate=True)
    cfg.save_path = str(output)
    pipeline.configure_front_data(cfg.data.test, protocol["projection"], test_mode=True)
    cfg.data.test.test_cfg.aug_transform = [[]]
    cfg = default_setup(cfg)
    set_seed(int(protocol["evaluation"]["seed"]))
    cfg.dump(str(output / "eval_config.py"))

    dataset = build_dataset(cfg.data.test)
    frames = len(dataset)
    expected = protocol.get("validation_frames")
    if expected and frames != expected and not args.allow_subset:
        raise SystemExit(f"验证集帧数 {frames} 与协议登记值 {expected} 不一致"
                         "（确需子集请加 --allow-subset）")
    reader = pipeline.FrontFrameReader(dataset, loaded["data_root"],
                                       camera=protocol["camera"], condition="clean")
    dataset.get_data = reader

    api = frozen.api_module()
    from pointcept.models import build_model

    model = build_model(cfg.model)
    image_parameters = sum(parameter.numel()
                           for name, parameter in model.named_parameters()
                           if frozen.is_image_parameter(name))
    if image_parameters == 0:
        raise SystemExit("模型没有冻结图像编码器参数，V 头无法取块向量")
    installed = frozen.load_point_state(model, weight,
                                        sha256=protocol["students"][args.student]
                                        .get("weight_sha256"))
    frozen.install_point_path(model, api)
    frozen.freeze(model)
    installed["image_encoder_parameters"] = image_parameters
    installed["image_encoder_probe"] = frozen.image_encoder_probe(model)
    device = torch.device("cuda")
    model.to(device)
    for head in heads_map.values():
        head.to(device).eval()

    conditions = args.conditions or list(protocol["conditions"])
    allowed = set(protocol["conditions"]) | set(protocol.get("optional_conditions", []))
    reports = {}
    for condition in conditions:
        if condition not in allowed:
            raise SystemExit(f"未知条件：{condition}（协议允许 {sorted(allowed)}）")
        # blur 只改图像；block_permute 在视觉特征上做（reader 仍取 clean）；
        # yaw_m3 / yaw_p3 只改标定（图像 clean，投影按扰动外参重算）
        reader.set_condition("blur" if condition == "blur" else condition
                             if condition.startswith("yaw_") else "clean")
        set_seed(int(protocol["evaluation"]["seed"]))
        report = condition_report(model, api, heads_map, dataset, pca_state, protocol,
                                  condition, device)
        reports[condition] = report
        (output / f"summary_{condition}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"[{args.student}/{condition}] frames={report['frames']} "
              f"mIoU O={report['variants']['o']['all']['miou_pct']:.2f} "
              f"P={report['variants']['p']['all']['miou_pct']:.2f} "
              f"V={report['variants']['v']['all']['miou_pct']:.2f} "
              f"V-P={report['delta_p_to_v']['all']:+.3f}", flush=True)

    summary = {"student": args.student, "weight": str(weight), "installed": installed,
               "frames": frames, "heads": head_records, "pca": pca.summary(pca_state),
               "paired_initialization": fingerprints["p"] == fingerprints["v"],
               "conditions": reports, "protocol": protocol,
               "point_level": "fragment average probability -> log baseline -> origin "
                              "aggregation -> unified mask correction",
               "reading_order": ["p_minus_o", "v_minus_p (主比较)", "v_minus_o",
                                 "(v_minus_p)_T3 - (v_minus_p)_T0（T3 未就绪时写待）"]}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                         encoding="utf-8")
    print(f"评测完成：{output}", flush=True)


if __name__ == "__main__":
    main()
