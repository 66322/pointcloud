"""冻结学生修正头 —— 六路 FSC 包链真实评测入口：O / O+P / O+V / O+P+V × 多条件。

口径（六路 FSC 包链；原单路 §6.3 口径的扩展）：

1. 逐 ``fragment_list`` 前向冻结学生（纯点路径，fp32）→ 片段内平均概率/特征累加；
2. ``merge_origin`` **只**把代表点的平均概率与 h 沿 ``inverse`` 回填原始点；原始点**自己的**
   mask / uv / depth / coord / 局部质量统计由数据侧 ``LabFrontMask`` 快照单独保存并直接使用；
3. 基准分数 O = ``log(平均概率)``（同一 T0 点路径，argmax 与原预测一致，关闭修正恢复同一基准）；
4. 修正统一在原始点自己的合法视角掩码上做一次：``z + m × δ``；O+P 加 ``δ_P``，O+V 加
   ``g ⊙ δ_V``，O+P+V 加 ``δ_P + g ⊙ δ_V``；质量系数 g 在 head 输出 delta 之后调制，
   P 不受图像质量影响；
5. 条件：clean、六个单相机（only_*）、zero_cam（物理 0-Cam）、blur、dark、exposure、
   yaw_m1/p1/m3/p3，可选 block_permute；0-Cam 不读任何图像，不调用图像编码器，不依赖图像文件、
   DINO cache 或 PCA 文件；
6. 输出：O/OP/OV/OPV 全场/锥内/锥外/raw6 front·other·outside 指标、可修正点数与覆盖率分解、
   改对/改错/净改对、逐场景 16×16 混淆矩阵、图像读取次数与图像编码调用次数；
7. 评测前核对同一学生的 P/V 两份 ``initial_parameters.json`` 配对初始化指纹。

用法（服务器；每个学生一条命令）：

    python experiments/fusion/frozen_student_correction/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/fusion/frozen_student_correction/configs/correction_50ep.json \\
        --student t0 --student-out runs/fsc_t0 --pca runs/fsc_pca/dino_pca_1024_64.npz \\
        --gpu 0 --out runs/fsc_t0/eval
"""
import argparse
import copy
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
VARIANT_ORDER = ("o", "op", "ov", "opv")
GROUP_ORDER = ("all", "inside", "outside", "raw6_front", "raw6_other", "raw6_outside")
PAIR_ORDER = (("o", "op"), ("o", "ov"), ("o", "opv"), ("op", "opv"), ("ov", "opv"), ("op", "ov"))


def absolute_path(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


def allowed_conditions(protocol):
    """配置允许的条件集合：只允许 pipeline 定义的六路/单路/退化/yaw 条件，防止拼写静默跳过。"""
    import pipeline

    allowed = set(pipeline.ALLOWED_CONDITIONS)
    declared = list(protocol.get("conditions", [])) + list(protocol.get("optional_conditions", []))
    unknown = [name for name in declared if name not in allowed]
    if unknown:
        raise SystemExit(f"配置登记了未知条件 {unknown}（允许 {sorted(allowed)}）")
    return allowed


def check_labels(label):
    label = np.asarray(label)
    invalid = (label < -1) | ((label >= CLASSES) & (label != IGNORE))
    if invalid.any():
        values = sorted({int(value) for value in label[invalid]})
        raise ValueError(f"标签超出合法范围（0..{CLASSES - 1} / -1 / {IGNORE}）：{values[:8]}")
    return label


def valid_labels(label):
    label = np.asarray(label).reshape(-1)
    return (label >= 0) & (label < CLASSES)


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
    prediction = np.asarray(prediction).reshape(-1)
    label = np.asarray(label).reshape(-1)
    keep = valid_labels(label)
    if len(prediction) != len(label):
        raise ValueError(f"预测/标签点数不一致：{len(prediction)} vs {len(label)}")
    return np.bincount(CLASSES * label[keep] + prediction[keep],
                       minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)


def variant_names(heads_map):
    variants = ["o"]
    if heads_map.get("p") is not None:
        variants.append("op")
    if heads_map.get("v") is not None:
        variants.append("ov")
    if heads_map.get("p") is not None and heads_map.get("v") is not None:
        variants.append("opv")
    return tuple(variants)


# ---------------------------------------------------------------- 场景映射与逐场景混淆
def scene_mapping(data_list, frame_names, sample_to_scene):
    """lidar_token → scene_token：data_list 的 ``lidar_token → token`` 再经 sample.json。"""
    lidar_to_sample = {str(row["lidar_token"]): str(row["token"]) for row in data_list
                       if "lidar_token" in row and "token" in row}
    mapping = {}
    for name in frame_names:
        key = str(name)
        sample = lidar_to_sample.get(key)
        if sample is None:
            raise ValueError(f"data_list 里找不到该 lidar_token：{key}")
        scene = sample_to_scene.get(sample)
        if scene is None:
            raise ValueError(f"sample.json 里找不到 sample_token：{sample}")
        mapping[key] = str(scene)
    return mapping


def scene_layout(mapping, frame_names):
    """返回 (场景 token 排序表, 每帧的场景行号)，用于按 scene_token 累积 16×16 混淆矩阵。"""
    tokens = sorted({str(mapping[str(name)]) for name in frame_names})
    order = {token: index for index, token in enumerate(tokens)}
    rows = np.asarray([order[str(mapping[str(name)])] for name in frame_names], dtype=np.int64)
    return tokens, rows


def load_sample_to_scene(loaded):
    candidates = []
    if loaded.get("nuscenes_samples"):
        candidates.append(Path(loaded["nuscenes_samples"]))
    data_root = Path(loaded["data_root"])
    candidates += [data_root / "v1.0-trainval/sample.json", data_root / "raw/v1.0-trainval/sample.json"]
    for candidate in candidates:
        if candidate.is_file():
            samples = json.loads(candidate.read_text(encoding="utf-8"))
            return {str(row["token"]): str(row["scene_token"]) for row in samples}
    raise SystemExit("场景混淆矩阵需要 nuScenes sample.json：请在 paths 里给 nuscenes_samples，"
                     f"或放到 {candidates[-2]} / {candidates[-1]}")


def scene_layout_for_dataset(dataset, loaded):
    rows = list(dataset.data_list)
    names = [str(row.get("lidar_token", "")) for row in rows]
    mapping = scene_mapping(rows, names, load_sample_to_scene(loaded))
    return scene_layout(mapping, names)


class SceneConfusion:
    """按 scene_token 累积每个 variant 的 16×16 整数混淆矩阵。"""

    def __init__(self, scene_tokens, variants):
        self.tokens = [str(token) for token in scene_tokens]
        self.index = {token: row for row, token in enumerate(self.tokens)}
        self.variants = tuple(variants)
        self.matrices = {variant: np.zeros((len(self.tokens), CLASSES, CLASSES), dtype=np.int64)
                         for variant in self.variants}

    def update(self, variant, scene_token, prediction, label):
        row = self.index[str(scene_token)]
        self.matrices[variant][row] += confusion(prediction, label)

    def as_dict(self):
        return {variant: {token: self.matrices[variant][row].tolist()
                          for row, token in enumerate(self.tokens)}
                for variant in self.variants}

    def total(self, variant):
        return self.matrices[variant].sum(0)


# ---------------------------------------------------------------- 帧级前向与输出
def merge_origin_meta(reader_meta, origin_snapshot):
    """合并 reader 的 raw6/原点身份与 LabFrontMask 的原始点自身 lab_* 快照。"""
    if reader_meta is None:
        raise ValueError("缺少 reader.last_meta：确认 dataset.get_data 是 FrontFrameReader")
    if origin_snapshot is None:
        raise ValueError("缺少 LabFrontMask 原始点快照：确认 test transform 包含 LabFrontMask")
    meta = dict(reader_meta)
    for key in ("lab_uv", "lab_project_mask", "visible_mask", "lab_depth", "lab_quality",
                "active_cameras", "views"):
        if key in origin_snapshot:
            meta[key] = origin_snapshot[key]
    return meta


@torch.no_grad()
def frame_outputs(model, api, frame, device, *, heads_map, pca_state, protocol,
                  encoder_stats=None, origin_meta=None):
    """单帧：片段平均 → inverse 回填 probability/h → 原始点自身掩码上统一输出 O/OP/OV/OPV。"""
    import frozen
    import heads
    import quality

    from pointcept.datasets.utils import collate_fn

    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"测试帧缺少 fragment_list：{frame.get('name')}")
    sampled = len(frame["segment"])
    origin_count = len(frame["origin_segment"]) if "origin_segment" in frame else sampled
    feature_dims = int(getattr(model.seg_head, "in_features", 64))
    probabilities = torch.zeros((sampled, CLASSES), device=device)
    features = torch.zeros((sampled, feature_dims), device=device)
    counts = torch.zeros(sampled, device=device)
    image = None
    with torch.no_grad():
        for fragment in fragments:
            fragment = dict(fragment)
            local_uv = fragment.pop("lab_uv", None)
            fragment.pop("lab_project_mask", None)
            fragment.pop("lab_depth", None)
            fragment.pop("lab_quality", None)
            if "image" in fragment:
                if image is None:
                    image = fragment.pop("image")
                else:
                    fragment.pop("image")
            collated = collate_fn([fragment])
            data = {key: (value.to(device, non_blocking=True) if torch.is_tensor(value) else value)
                    for key, value in collated.items()}
            index = data["index"].long()
            output = model(data)
            probabilities.index_add_(0, index, output["z"].float().softmax(-1))
            features.index_add_(0, index, output["h"].float())
            counts.index_add_(0, index, torch.ones(len(index), device=device))
        if not bool(counts.gt(0).all()):
            raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
    probability = probabilities / counts[:, None]
    feature = features / counts[:, None]
    inverse = frame.get("inverse")
    if inverse is None:
        inverse = torch.arange(sampled, dtype=torch.long)
    else:
        inverse = torch.as_tensor(inverse, dtype=torch.long)
        if inverse.ndim != 1 or len(inverse) != origin_count:
            raise ValueError(f"原始点 inverse 映射非法：长度 {tuple(inverse.shape)} ≠ 原点数 {origin_count}")
        if int(inverse.min()) < 0 or int(inverse.max()) >= sampled:
            raise ValueError(f"原始点 inverse 映射越界：采样点 {sampled}")
    inverse_device = inverse.to(device)
    merged = heads.merge_origin(probability, feature, inverse_device)
    merged["probability"] = merged["probability"].to(device)
    merged["feature"] = merged["feature"].to(device)

    if origin_meta is None:
        raise ValueError("frame_outputs 需要原始点自身快照 origin_meta（不沿 inverse 复制代表点属性）")
    label_np = np.asarray(frame["origin_segment"] if "origin_segment" in frame
                          else frame["segment"]).reshape(-1)
    if len(label_np) != origin_count:
        raise ValueError(f"原始点标签点数 {len(label_np)} 与 origin 点数 {origin_count} 不一致")
    label = check_labels(label_np)
    origin_coord_np = np.asarray(origin_meta["origin_coord"], dtype=np.float32)
    origin_mask_np = np.asarray(origin_meta["lab_project_mask"], dtype=bool)
    origin_uv_np = np.asarray(origin_meta["lab_uv"], dtype=np.float32)
    origin_depth_np = np.asarray(origin_meta["lab_depth"], dtype=np.float32)
    if origin_mask_np.ndim == 1:
        origin_mask_np = origin_mask_np[:, None]
    if origin_uv_np.ndim == 2:
        origin_uv_np = origin_uv_np[:, None, :]
    if origin_depth_np.ndim == 1:
        origin_depth_np = origin_depth_np[:, None]
    if len(origin_coord_np) != origin_count or origin_mask_np.shape[0] != origin_count \
            or origin_uv_np.shape[0] != origin_count or origin_depth_np.shape[0] != origin_count:
        raise ValueError(f"原始点自身属性点数不一致：coord{len(origin_coord_np)} mask{origin_mask_np.shape} "
                         f"uv{origin_uv_np.shape} depth{origin_depth_np.shape} origin={origin_count}")
    if origin_mask_np.shape[1] != origin_uv_np.shape[1] or origin_mask_np.shape[1] != origin_depth_np.shape[1]:
        raise ValueError(f"原始点视角列数不一致：mask{origin_mask_np.shape} uv{origin_uv_np.shape} "
                         f"depth{origin_depth_np.shape}")
    views = int(origin_mask_np.shape[1])
    origin_mask = torch.as_tensor(origin_mask_np, dtype=torch.bool, device=device)
    origin_mask_any = origin_mask.any(-1)
    origin_uv = torch.as_tensor(origin_uv_np, dtype=torch.float32, device=device)
    origin_depth = torch.as_tensor(origin_depth_np, dtype=torch.float32, device=device)
    origin_coord = torch.as_tensor(origin_coord_np, dtype=torch.float32, device=device)
    baseline = heads.baseline_scores(merged["probability"])
    result_scores = {"o": baseline}
    index = origin_mask_any.nonzero(as_tuple=True)[0]
    feature_origin = merged["feature"]
    pointer_offsets = torch.as_tensor([origin_count], dtype=torch.long, device=device)

    delta_p = None
    if heads_map.get("p") is not None:
        if index.numel() > 0:
            context_p = heads.aux_p(feature_origin, origin_coord, pointer_offsets,
                                    radius=float(protocol["neighbor_radius_m"]),
                                    neighbors=int(protocol["max_neighbors"]))
            delta_p = heads_map["p"](feature_origin[index], context_p[index])
            result_scores["op"] = heads.apply_delta(baseline, delta_p, index, quality=None)
        else:
            # 0-Cam / 锥内全空：O+P 与 O 逐位相同
            result_scores["op"] = baseline.clone()

    delta_v = None
    g = None
    has_v = heads_map.get("v") is not None
    quality_cfg = protocol.get("quality") or {}
    quality_enabled = bool(quality_cfg.get("enabled", False))
    if has_v:
        if index.numel() > 0:
            if image is None:
                raise ValueError(f"条件 {protocol.get('_condition')!r} 下 V 头需要图像，但片段没有 image"
                                 "（0-Cam 必须走纯点 split 且掩码全空；有合法投影的条件必须有图）")
            if pca_state is None:
                raise ValueError("V 头需要训练集 PCA state；0-Cam 之外的条件不能用空 pca_state")
            images = frozen.image_batch(image, views=views).to(device=device, dtype=torch.float32)
            layers = tuple(int(value) for value in protocol["image"].get("layers", (24,)))
            front, patch = frozen.front_tokens(
                model, api, {"image": images},
                token_hw=tuple(int(value) for value in protocol["image"]["token_hw"]),
                token_dims=int(protocol["image"]["token_dims"]),
                layers=layers, stats=encoder_stats)
            if protocol.get("_condition") == "block_permute":
                front = permute_front_blocks(front, origin_uv.detach().cpu().numpy(),
                                             origin_mask.detach().cpu().numpy(),
                                             origin_depth.detach().cpu().numpy(), protocol)
            context_v = heads.aux_v(
                pca_state, front, origin_uv, origin_mask, pointer_offsets, patch=patch,
                token_hw=tuple(int(value) for value in protocol["image"]["token_hw"]),
                dims=int(protocol["pca"]["dims"]),
                sampling=str(protocol["image"].get("sampling", "floor")))
            delta_v = heads_map["v"](feature_origin[index], context_v[index])
            if quality_enabled:
                qnorm = protocol.get("_quality_norm")
                local_quality = origin_meta.get("lab_quality")
                if local_quality is None:
                    raise ValueError("quality.enabled=true 需要原始点局部质量统计 lab_quality"
                                     "（检查 reader.compute_quality 与 LabFrontMask 快照）")
                g = quality.coefficients(
                    local_quality, origin_mask, qnorm, enabled=True,
                    tail=float(quality_cfg.get("tail", quality.DEFAULT_TAIL)),
                    lam=float(quality_cfg.get("lambda", quality.DEFAULT_LAMBDA)),
                    eps=float(quality_cfg.get("eps", quality.DEFAULT_EPS)))
                if encoder_stats is not None:
                    encoder_stats["quality_mean"] = encoder_stats.get("quality_mean", 0.0) + \
                        float(g.mean())
                    encoder_stats["quality_frames"] = encoder_stats.get("quality_frames", 0) + 1
            result_scores["ov"] = heads.apply_delta(baseline, delta_v, index, quality=g)
        else:
            # 0-Cam / 锥内全空：物理跳过 front_tokens、PCA 与质量计算，V 与 O 逐位相同。
            result_scores["ov"] = baseline.clone()
    if "op" in result_scores and "ov" in result_scores:
        if index.numel() > 0:
            result_scores["opv"] = heads.apply_delta(result_scores["op"], delta_v, index, quality=g)
        else:
            result_scores["opv"] = baseline.clone()

    result = {"scores": {key: value.float().cpu().numpy() for key, value in result_scores.items()},
              "mask": origin_mask.cpu().numpy(), "mask_any": origin_mask_any.cpu().numpy(),
              "uv": origin_uv.cpu().numpy(), "depth": origin_depth.cpu().numpy(),
              "coord": origin_coord.cpu().numpy(), "label": label}
    if origin_meta.get("raw6_mask") is not None:
        result["raw6_mask"] = np.asarray(origin_meta["raw6_mask"], dtype=bool).copy()
    visible_mask = origin_meta.get("visible_mask", origin_meta.get("geometry_visible"))
    if visible_mask is not None:
        result["geometry_visible"] = np.asarray(visible_mask, dtype=bool).copy()
    result["quality"] = None if g is None else g.float().cpu().numpy()
    result["prediction"] = {key: value.argmax(-1) for key, value in result["scores"].items()}
    return result


# ---------------------------------------------------------------- 块置换（可选特征条件）
def permute_front_blocks(front, uv, mask, depth, protocol):
    """深度分档块置换（5 m 一档，循环移位一位；单块档保留原值），逐视角独立进行。

    支持旧单路 ``front [B,C,h,w]``（返回同形）与六路 ``front [B,V,C,h,w]``；每帧每视角的置换
    只用该视角自己的合法点/深度统计，不跨视角共享置换。
    """
    legacy = front.ndim == 4
    if legacy:
        front = front.unsqueeze(1)
        uv = np.asarray(uv).reshape(len(np.asarray(depth)), 1, 2) if np.asarray(uv).ndim == 2 else uv
        mask = np.asarray(mask).reshape(len(np.asarray(depth)), 1) if np.asarray(mask).ndim == 1 else mask
        depth = np.asarray(depth).reshape(len(np.asarray(depth)), 1) if np.asarray(depth).ndim == 1 else depth
    if front.ndim != 5:
        raise ValueError(f"front 应为 [B,V,C,h,w]，实际 {tuple(front.shape)}")
    patch = int(protocol["image"]["patch"])
    height, width = (int(value) for value in protocol["image"]["token_hw"])
    seed = int(protocol["evaluation"]["seed"])
    name = str(protocol.get("_frame_name", "frame"))
    bin_size = float(protocol["condition_parameters"]["block_permute"]["depth_bin_m"])
    mask = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth)
    uv = np.asarray(uv)
    output = front.clone()
    batch, views = int(front.shape[0]), int(front.shape[1])
    for frame_index in range(batch):
        for view in range(views):
            valid = mask[:, view].astype(bool) & np.isfinite(uv[:, view]).all(1) & np.isfinite(depth[:, view])
            if not bool(valid.any()):
                continue
            columns = np.clip((uv[valid, view, 0] / patch).astype(np.int64), 0, width - 1)
            rows = np.clip((uv[valid, view, 1] / patch).astype(np.int64), 0, height - 1)
            flat = rows * width + columns
            measured = depth[valid, view]
            blocks = np.unique(flat)
            medians = np.asarray([float(np.median(measured[flat == identifier])) for identifier in blocks])
            bins = np.floor(medians / bin_size).astype(np.int64)
            generator = np.random.default_rng(zlib.crc32(
                f"{name}:block_permute:{seed}:view{view}:frame{frame_index}".encode()))
            source = np.arange(len(blocks))
            for bin_index in np.unique(bins):
                positions = np.flatnonzero(bins == bin_index)
                if positions.size < 2:
                    continue
                shuffled = generator.permutation(positions)
                for order, position in enumerate(shuffled):
                    source[position] = shuffled[(order + 1) % len(shuffled)]
            tokens = front[frame_index, view].reshape(front.shape[2], -1)
            result = tokens.clone()
            targets = torch.as_tensor(blocks, dtype=torch.long, device=tokens.device)
            sources = torch.as_tensor(blocks[source], dtype=torch.long, device=tokens.device)
            result[:, targets] = tokens[:, sources]
            output[frame_index, view] = result.reshape(front.shape[2], height, width)
    return output[:, 0] if legacy else output


# ---------------------------------------------------------------- 训练期验证与条件评测
def validation_miou(model, api, head, head_kind, dataset, pca_state, protocol, device,
                    quality_norm=None, reader=None):
    """训练期验证：固定六路 clean、修正后预测、全场 mIoU（选最佳头的唯一依据，§10.2）。

    P 头验证 O+P（``op``）；V 头验证 O+V（``ov``，含质量系数）。原始点自身 mask/uv/depth/coord
    来自 reader 的 raw6/原点快照，不沿 inverse 复制代表点属性。
    """
    import pipeline
    import heads

    variant = "op" if head_kind == "p" else "ov"
    heads_map = {head_kind: head}
    reader = reader if reader is not None else getattr(dataset, "get_data", None)
    matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    correctable = outside = labelled = 0
    for index in range(len(dataset)):
        frame = dataset[index]
        origin_meta = merge_origin_meta(getattr(reader, "last_meta", None),
                                        pipeline.last_origin_snapshot())
        local = dict(protocol, _condition="clean", _frame_name=str(frame.get("name", index)),
                     _quality_norm=quality_norm)
        output = frame_outputs(model, api, frame, device, heads_map=heads_map,
                               pca_state=pca_state, protocol=local, origin_meta=origin_meta)
        statistics = heads.mask_statistics(output["mask"], output["label"])
        correctable += statistics["correctable_points"]
        outside += statistics["outside_points"]
        labelled += int(valid_labels(output["label"]).sum())
        matrix += confusion(output["prediction"][variant], output["label"])
    return {"frames": len(dataset), "correctable_points": correctable,
            "outside_points": outside, "labelled_points": labelled, **scores(matrix)}


def condition_report(model, api, heads_map, dataset, pca_state, protocol, condition, device, *,
                     reader, quality_norm=None, scene_tokens=None, scene_rows=None):
    """一个输入条件的一次完整评测：O/OP/OV/OPV 指标、raw6 三区、场景混淆与 I/O 计数。"""
    import pipeline
    import heads

    variants = variant_names(heads_map)
    matrices = {variant: {group: np.zeros((CLASSES, CLASSES), dtype=np.int64)
                          for group in GROUP_ORDER}
                for variant in variants}
    pairs = [(left, right) for left, right in PAIR_ORDER if left in variants and right in variants]
    counts = {f"{left}_to_{right}": {} for left, right in pairs}
    correctable = outside = labelled = 0
    raw6_counts = {name: {"points": 0, "labelled_points": 0} for name in ("front", "other", "outside")}
    raw6_counts["overlap"] = {"points": 0, "labelled_points": 0}
    raw6_any_labelled = condition_visible_labelled = depth_filtered = dropped = extra = 0
    encoder_stats = {"image_encoder_calls": 0, "encoded_images": 0}
    reader.image_reads = 0
    scene_tokens = list(scene_tokens or [])
    if scene_rows is None:
        scene_rows = np.zeros(len(dataset), dtype=np.int64)
    scene_confusion = SceneConfusion(scene_tokens if scene_tokens else ["_all"], variants)
    if not scene_tokens:
        scene_tokens = ["_all"]
    for index in range(len(dataset)):
        frame = dataset[index]
        origin_meta = merge_origin_meta(getattr(reader, "last_meta", None),
                                        pipeline.last_origin_snapshot())
        local = dict(protocol, _condition=condition,
                     _frame_name=str(frame.get("name", index)),
                     _quality_norm=quality_norm)
        output = frame_outputs(model, api, frame, device, heads_map=heads_map,
                               pca_state=pca_state, protocol=local, encoder_stats=encoder_stats,
                               origin_meta=origin_meta)
        label, mask = output["label"], output["mask"]
        mask_any = output["mask_any"]
        statistics = heads.mask_statistics(mask, label)
        correctable += statistics["correctable_points"]
        outside += statistics["outside_points"]
        valid = valid_labels(label)
        labelled += int(valid.sum())
        raw6 = output.get("raw6_mask")
        if raw6 is not None:
            raw6 = np.asarray(raw6, dtype=bool)
            if raw6.ndim == 1:
                raw6 = raw6[:, None]
            raw6_any = raw6.any(-1)
            if raw6.shape[1] == 6:
                front, other = raw6[:, 0], raw6_any & ~raw6[:, 0]
            else:
                front, other = raw6[:, 0], np.zeros(len(raw6), dtype=bool)
            if len(front) != len(label):
                raise ValueError(f"raw6_mask 点数 {len(front)} 与原始点标签 {len(label)} 不一致")
            groups = {"raw6_front": front, "raw6_other": other, "raw6_outside": ~raw6_any}
            raw6_counts["front"]["points"] += int(front.sum())
            raw6_counts["front"]["labelled_points"] += int((front & valid).sum())
            raw6_counts["other"]["points"] += int(other.sum())
            raw6_counts["other"]["labelled_points"] += int((other & valid).sum())
            raw6_counts["outside"]["points"] += int((~raw6_any).sum())
            raw6_counts["outside"]["labelled_points"] += int((~raw6_any & valid).sum())
            overlap = raw6.sum(-1) >= 2
            raw6_counts["overlap"]["points"] += int(overlap.sum())
            raw6_counts["overlap"]["labelled_points"] += int((overlap & valid).sum())
            raw6_any_labelled += int((raw6_any & valid).sum())
            visible = output.get("geometry_visible")
            visible_any = None if visible is None else np.asarray(visible, dtype=bool).reshape(len(label), -1).any(-1)
        else:
            groups = {}
            visible_any = None
        if visible_any is not None:
            condition_visible_labelled += int((visible_any & valid).sum())
            depth_filtered += int((visible_any & ~mask_any & valid).sum())
            dropped += int((raw6_any & ~visible_any & valid).sum()) if raw6 is not None else 0
            extra += int((visible_any & ~raw6_any & valid).sum()) if raw6 is not None else 0
        else:
            condition_visible_labelled += int((mask_any & valid).sum())
        for variant in variants:
            prediction = output["prediction"][variant]
            matrices[variant]["all"] += confusion(prediction, label)
            matrices[variant]["inside"] += confusion(prediction[mask_any], label[mask_any])
            matrices[variant]["outside"] += confusion(prediction[~mask_any], label[~mask_any])
            for group_name, region in groups.items():
                matrices[variant][group_name] += confusion(prediction[region], label[region])
            scene_confusion.update(variant, scene_tokens[int(scene_rows[index])], prediction, label)
        for left, right in pairs:
            measured = heads.correction_counts(output["prediction"][left],
                                               output["prediction"][right], label)
            bucket = counts[f"{left}_to_{right}"]
            for key, value in measured.items():
                bucket[key] = bucket.get(key, 0) + value
    report = {
        "condition": condition, "frames": len(dataset),
        "variants": {variant: {group: scores(matrices[variant][group]) for group in GROUP_ORDER}
                     for variant in variants},
        "changes": counts,
        "projection": {
            "correctable_points": correctable, "outside_points": outside,
            "labelled_points": labelled,
            "projection_coverage_pct": float(100.0 * correctable / max(labelled, 1)),
            "raw6_any_labelled_points": raw6_any_labelled,
            "raw6_coverage_pct": float(100.0 * raw6_any_labelled / max(labelled, 1)),
            "condition_visible_labelled_points": condition_visible_labelled,
            "condition_visible_coverage_pct": float(100.0 * condition_visible_labelled / max(labelled, 1)),
            "depth_filtered_points": depth_filtered,
            "dropped_by_camera_keep_or_geometry_points": dropped,
            "visible_outside_raw6_points": extra,
            "reconciliation_holds": bool(condition_visible_labelled == correctable + depth_filtered),
            "raw6_to_condition_holds": bool(raw6_any_labelled == correctable + depth_filtered + dropped - extra),
        },
        "raw6": {"regions": {"front": "raw6_mask[:, CAM_FRONT]", "other": "any(raw6_mask) & ~front",
                             "outside": "~any(raw6_mask)", "overlap": "sum(raw6_mask,axis=1)>=2 (独立标志)"},
                 "counts": raw6_counts},
        "io": {"image_reads": int(reader.image_reads),
               "image_encoder_calls": int(encoder_stats.get("image_encoder_calls", 0)),
               "encoded_images": int(encoder_stats.get("encoded_images", 0))},
        "scene_tokens": scene_tokens, "scenes": len(scene_tokens),
        "scene_confusion": scene_confusion.as_dict(),
    }
    if encoder_stats.get("quality_frames"):
        report["quality_mean"] = encoder_stats["quality_mean"] / encoder_stats["quality_frames"]
    for left, right in pairs:
        key = f"{left}_to_{right}"
        report[f"delta_{key}"] = {
            group: float(report["variants"][right][group]["miou_pct"]
                         - report["variants"][left][group]["miou_pct"])
            for group in GROUP_ORDER}
    return report


# ---------------------------------------------------------------- 入口
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--student", choices=("t0", "t3"), required=True)
    parser.add_argument("--student-out", required=True,
                        help="两个头的最佳权重目录：<student-out>/p/model/model_best.pth、.../v/...")
    parser.add_argument("--pca", help="PCA npz；默认取配置 pca.npz")
    parser.add_argument("--quality-norm", help="训练集质量归一化 json；默认取配置 quality.norm_file")
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="默认取配置 conditions")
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
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    import checkpoint
    import frozen
    import heads
    import paths as paths_module
    import pca
    import pipeline
    import quality
    import train

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    train.check_protocol(protocol)              # 与训练入口同一份 §6.3 协议常量断言
    allowed = allowed_conditions(protocol)
    conditions = list(args.conditions or protocol["conditions"])
    for condition in conditions:
        if condition not in allowed:
            raise SystemExit(f"未知条件：{condition}（协议允许 {sorted(allowed)}）")
    zero_only = all(condition in pipeline.ZERO_CAM_CONDITIONS for condition in conditions)
    needs_visual = not zero_only

    loaded = paths_module.load(args.paths, require_hf_cache=needs_visual)
    weight = paths_module.student_weight(loaded, args.student)
    protocol["_student"] = args.student
    # 所有用户路径都在 chdir 之前解析完
    student_out = absolute_path(args.student_out)
    pca_path = absolute_path(args.pca if args.pca else protocol["pca"]["npz"])
    quality_cfg = protocol.get("quality") or {}
    quality_enabled = bool(quality_cfg.get("enabled", False))
    quality_norm_path = None
    raw_quality = args.quality_norm or quality_cfg.get("norm_file")
    if raw_quality:
        quality_norm_path = absolute_path(raw_quality)
    for key in ("ditr_root", "data_root", "config"):
        loaded[key] = str(absolute_path(loaded[key]))
    if loaded.get("hf_cache") and Path(loaded["hf_cache"]).exists():
        os.environ.setdefault("HF_HOME", loaded["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, loaded["ditr_root"])
    os.chdir(loaded["ditr_root"])

    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.utils.env import set_seed

    # ---- 头权重：普通评测要求 P/V 两头齐全；只评 0-Cam 时允许只加载现有头（甚至可以只报 O）
    heads_map, head_records, fingerprints = {}, {}, {}
    for kind in ("p", "v"):
        weight_path = student_out / kind / "model" / "model_best.pth"
        if not weight_path.is_file():
            if zero_only:
                continue
            raise SystemExit(f"找不到头权重：{weight_path}（同时支持 O/P/V/OPV 需要 p 与 v 两头）")
        state = checkpoint.load_best(weight_path, expected_treatment=f"{args.student}-{kind}")
        head = heads.build_head()
        head.load_state_dict({key.removeprefix("module."): value
                              for key, value in state["state_dict"].items()}, strict=True)
        heads_map[kind] = head
        head_records[kind] = {"checkpoint": str(weight_path), "epoch": state.get("epoch"),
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
    if not heads_map and not zero_only:
        raise SystemExit("没有任何可用的修正头权重")
    paired_initialization = None
    if "p" in fingerprints and "v" in fingerprints:
        if fingerprints["p"] != fingerprints["v"]:
            raise SystemExit("配对初始化不成立：P/V 两头的初始参数指纹不同"
                             f"（{fingerprints['p']} vs {fingerprints['v']}）。"
                             "§6.3 要求每个学生的 P/V 独立训练但配对初始化，不能把未配对的四行混表。")
        paired_initialization = True

    # ---- PCA / 质量归一化：只在真正需要 V 头且存在有图条件时加载；0-Cam 完全不读
    pca_state = None
    if "v" in heads_map and needs_visual:
        contract = pca.contract_from_protocol(protocol)
        pca_state = pca.load(pca_path, dims=int(protocol["pca"]["dims"]), contract=contract)
    quality_norm = None
    if "v" in heads_map and needs_visual and quality_enabled:
        if quality_norm_path is None:
            raise SystemExit("质量调制已启用但未给 quality.norm_file / --quality-norm（先跑 train.py --fit-pca）")
        quality_norm = quality.load(quality_norm_path)

    # ---- 数据：有图条件用六路 split；0-Cam 用纯点 split（无 Image*、无 image* 键、不读图）
    cfg = pipeline.build_config(loaded, protocol, evaluate=True)
    cfg.save_path = str(output)
    cameras = pipeline.project_cameras(protocol)
    target = pipeline.target_hw(protocol)
    native = pipeline.native_hw(protocol)
    pipeline.configure_front_data(cfg.data.test, protocol["projection"], test_mode=True,
                                  cameras=cameras, target_hw_value=target)
    cfg.data.test.test_cfg.aug_transform = [[]]
    cfg = default_setup(cfg)
    set_seed(int(protocol["evaluation"]["seed"]))
    cfg.dump(str(output / "eval_config.py"))

    expected = protocol.get("validation_frames")
    quality_window = int(quality_cfg.get("window_px", quality.DEFAULT_WINDOW))
    saturation_level = int(quality_cfg.get("saturation_level", quality.DEFAULT_SATURATION_LEVEL))
    compute_quality = ("v" in heads_map) and quality_enabled
    dataset_image = reader_image = None
    dataset_zero = reader_zero = None
    if any(condition not in pipeline.ZERO_CAM_CONDITIONS for condition in conditions):
        dataset_image = build_dataset(cfg.data.test)
        frames = len(dataset_image)
        if expected and frames != expected and not args.allow_subset:
            raise SystemExit(f"验证集帧数 {frames} 与协议登记值 {expected} 不一致"
                             "（确需子集请加 --allow-subset）")
        reader_image = pipeline.FrontFrameReader(
            dataset_image, loaded["data_root"], cameras=cameras, condition="clean",
            target_hw=target, native_hw=native, quality_window=quality_window,
            quality_saturation_level=saturation_level, compute_quality=compute_quality)
        dataset_image.get_data = reader_image
    if any(condition in pipeline.ZERO_CAM_CONDITIONS for condition in conditions):
        point_split = copy.deepcopy(cfg.data.test)
        pipeline.configure_point_data(point_split, protocol["projection"], test_mode=True,
                                      target_hw_value=target)
        dataset_zero = build_dataset(point_split)
        frames_zero = len(dataset_zero)
        if expected and frames_zero != expected and not args.allow_subset:
            raise SystemExit(f"0-Cam 验证集帧数 {frames_zero} 与协议登记值 {expected} 不一致")
        reader_zero = pipeline.FrontFrameReader(
            dataset_zero, loaded["data_root"], cameras=cameras, condition="zero_cam",
            target_hw=target, native_hw=native, quality_window=quality_window,
            quality_saturation_level=saturation_level, compute_quality=False)
        dataset_zero.get_data = reader_zero
    frames = len(dataset_image) if dataset_image is not None else len(dataset_zero)
    scene_tokens, scene_rows = scene_layout_for_dataset(
        dataset_image if dataset_image is not None else dataset_zero, loaded)

    # ---- 冻结学生：0-Cam-only 用占位图像编码器，不加载 DINO cache；其余用真实 DINOv2-L/14
    api = frozen.api_module()
    student, installed = frozen.build_student(
        cfg, api, weight,
        sha256=protocol["students"][args.student].get("weight_sha256"),
        expected_treatment="t3" if args.student == "t3" else None,
        feature_dims=int(protocol["feature_dims"]), classes=int(protocol["classes"]),
        with_image_encoder=needs_visual)
    device = torch.device("cuda")
    student.to(device)
    for head in heads_map.values():
        head.to(device).eval()

    reports = {}
    for condition in conditions:
        zero_condition = condition in pipeline.ZERO_CAM_CONDITIONS
        dataset = dataset_zero if zero_condition else dataset_image
        reader = reader_zero if zero_condition else reader_image
        reader.set_condition(condition)
        set_seed(int(protocol["evaluation"]["seed"]))
        report = condition_report(model=student, api=api, heads_map=heads_map, dataset=dataset,
                                  pca_state=pca_state, protocol=protocol, condition=condition,
                                  device=device, reader=reader, quality_norm=quality_norm,
                                  scene_tokens=scene_tokens, scene_rows=scene_rows)
        reports[condition] = report
        (output / f"summary_{condition}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        variant_text = " ".join(
            f"{name.upper()}={report['variants'][name]['all']['miou_pct']:.2f}"
            for name in variant_names(heads_map))
        print(f"[{args.student}/{condition}] frames={report['frames']} {variant_text} "
              f"raw6_outside={report['raw6']['counts']['outside']['labelled_points']} "
              f"image_reads={report['io']['image_reads']} "
              f"encoder_calls={report['io']['image_encoder_calls']}", flush=True)

    summary = {"student": args.student, "weight": str(weight), "installed": installed,
               "frames": frames, "heads": head_records,
               "pca": None if pca_state is None else pca.summary(pca_state),
               "quality": {"enabled": quality_enabled,
                           "normalization": None if quality_norm is None else quality.summary(quality_norm)},
               "paired_initialization": paired_initialization,
               "conditions": reports, "protocol": protocol,
               "variants": list(variant_names(heads_map)),
               "variant_definitions": {
                   "o": "log(mean(softmax)) baseline from the same frozen T0 point path",
                   "op": "o + mask * delta_P (point context only, no image quality)",
                   "ov": "o + mask * g * delta_V (g modulates after head delta)",
                   "opv": "o + mask * delta_P + mask * g * delta_V"},
               "zero_cam": {"physical_skip": True,
                            "note": "0-Cam 不读图像、不调图像编码器、不加载 PCA/DINO cache；掩码全空，V=O 逐位相同"},
               "raw6": {"columns": list(pipeline.CAMERA_ORDER),
                        "front": "raw6_mask[:, CAM_FRONT] (clean six-view raw visibility)",
                        "other": "any(raw6_mask) & ~front", "outside": "~any(raw6_mask)",
                        "overlap": "sum(raw6_mask, axis=1) >= 2 (独立标志，不参与互斥分区)"},
               "point_level": "fragment average probability/feature -> inverse backfill only for probability/h -> "
                              "original point's own mask/uv/depth/coord -> unified correction (quality after delta)",
               "reading_order": ["p_minus_o (O+P - O)", "v_minus_p (O+V - O+P)",
                                 "v_minus_o (O+V - O)", "opv_minus_o", "(v_minus_p)_T3 - (v_minus_p)_T0（T3 未就绪时写待）"]}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                         encoding="utf-8")
    print(f"评测完成：{output}", flush=True)


if __name__ == "__main__":
    main()
