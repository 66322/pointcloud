"""纯点学生前向 + §7 的关系损失（T1/T2/T3 共用**逐点相同**的候选集合）。

学生（p0/T1/T2/T3 共用）
    完整 PTv3 原生点学生，只跑点路径：`Point -> serialization -> sparsify -> embedding ->
    enc -> dec -> seg_head`。训练态取 `dec` 输出的 **64 维**解码特征做关系损失，
    主损失是上游 `model.criteria`（CE + Lovász，各 1）。

点对索引如何抗 Mix3D
    数据集侧只存**帧内原始点号**（`lab_raw_index`）与块号，不存「采样后行号」。
    训练侧从 `offset` 推出每个点所属的帧槽位 `slot`（Mix3D 拼接后同一帧的两个副本
    只是槽位不同），用 64 位键 `slot * 2**32 + raw_index` 建 `torch.searchsorted` 映射，
    把候选的原始点号还原成批内行号后再 gather 学生特征。因此拼接、重排、两个副本
    重复出现都不会把不同帧的点配到一起。

损失（§7「构造 / 损失」）
    学生余弦 `cos(h_anchor, h_candidate)`；目标 T1 = 同类 1 / 异类 0，T2 = 置换后块特征的
    余弦，T3 = 原位置块特征的余弦。两侧温度都 0.1；`q` 不回传梯度；先按锚点算
    `KL(q||p)`，同块锚点取均值，再对所有有效（帧, 块）取平均；空集合关系项取零；
    总损失 `CE + Lovász + 0.1 × 关系损失`。

三组候选集合逐点相同
    `relation_pairs` 是**唯一**的点对来源：锚点与候选都要求「可见 + 块号有效 + 标签有效 +
    所在 5 m 深度档至少两块」，T1/T2/T3 只改「用哪个块号查目标」（T2 用置换后块号），
    不增删任何点对。块号无效直接报错，不靠 `clamp` 兜底。
"""
import importlib
import sys
from types import MethodType

import torch
from torch.nn import functional as F

METHODS = ("t1", "t2", "t3")
EVAL_METHODS = ("p0",) + METHODS      # p0 复用历史自训权重，前向与其它组相同（纯点、无教师）
CLASSES = 16
FEATURE_DIMS = 64
SLOT_SHIFT = 32
SLOT_SCALE = 1 << SLOT_SHIFT
NEGATIVE_FILL = -1e9           # 掩码位置的有限大负数：exp 后严格为 0，避免 0 * -inf = NaN
TEACHER_CHUNK = 2048           # 教师余弦分块，避免 [A,8,1024] 一次性占满显存
PAYLOAD_KEYS = ("coord", "grid_coord", "feat", "offset")


# --- 索引 ---------------------------------------------------------------------
def frame_slots(offset, count):
    """每个点所属的帧槽位（offset 是每帧点数前缀和，Mix3D 后长度 = 槽位数）。"""
    offset = offset.long().reshape(-1)
    sizes = torch.diff(offset, prepend=offset.new_zeros(1))
    return torch.repeat_interleave(torch.arange(len(offset), device=offset.device),
                                   sizes, output_size=count)


def point_keys(slots, raw_index):
    """64 位键：帧槽位在高位、帧内原始点号在低位。"""
    return slots.long() * SLOT_SCALE + raw_index.long()


def map_rows(query_keys, keys):
    """`torch.searchsorted`：键 → 批内行号，并返回是否真的命中。"""
    order = torch.argsort(keys)
    sorted_keys = keys[order]
    position = torch.searchsorted(sorted_keys, query_keys)
    clipped = position.clamp(max=len(sorted_keys) - 1)
    found = (position < len(sorted_keys)) & (sorted_keys[clipped] == query_keys)
    return order[clipped], found


# --- 点路径 -------------------------------------------------------------------
def backbone_of(model):
    return getattr(model, "backbone", model)


def resolve_point_class(backbone):
    """`Point` 类优先从 backbone 所在模块取，再按已知模块名回退。"""
    module = sys.modules.get(type(backbone).__module__)
    point_type = getattr(module, "Point", None) if module else None
    if point_type is not None:
        return point_type
    for name in ("pointcept.models.point_transformer_v3.point_transformer_v3",
                 "pointcept.models.point_transformer_v3.point_transformer_v3m1_base",
                 "pointcept.models.point_transformer_v3.point_transformer_v3m1_image"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        point_type = getattr(module, "Point", None)
        if point_type is not None:
            return point_type
    raise RuntimeError(f"在 {type(backbone).__module__} 及已知 PTv3 模块里都找不到 Point 类")


def point_features(model, data):
    """跑纯点点骨干，返回最后 64 维解码特征（训练与评测同一条路径）。"""
    missing = [key for key in PAYLOAD_KEYS if key not in data]
    if missing:
        raise RuntimeError(f"批内缺少点骨干输入键 {missing}；请核对上游 Collect.feat_keys / "
                           "GridSample.return_grid_coord 是否与 base 配置一致")
    backbone = backbone_of(model)
    point = resolve_point_class(backbone)({key: data[key] for key in PAYLOAD_KEYS})
    point.serialization(order=backbone.order, shuffle_orders=backbone.shuffle_orders)
    point.sparsify()
    point = backbone.enc(backbone.embedding(point))
    if getattr(backbone, "cls_mode", False):
        raise RuntimeError("本实验要求分割式 PTv3（cls_mode=False）")
    point = backbone.dec(point)
    return point.feat


def main_loss(model, logits, targets):
    """上游 criteria（CE + Lovász）。缺失即报错，不悄悄换成自建组合损失。"""
    targets = targets.reshape(-1)
    criteria = getattr(model, "criteria", None)
    if criteria is None:
        raise RuntimeError("模型没有 criteria：请核对 PTv3 base 配置的 criterion/criteria 字段，"
                           "或在 setup.build_criteria 里显式注入（README 待核对项）")
    if not bool((targets >= 0).any()):
        return logits.float().sum() * 0
    return criteria(logits, targets)


def segment_forward(model, data):
    """评测/验证路径：只有原生点网络，不加载教师、不读图像。"""
    feature = point_features(model, data)
    logits = model.seg_head(feature)
    output = {"seg_logits": logits}
    if model.training and "segment" in data:
        output["loss"] = main_loss(model, logits, data["segment"])
    return output


def install(model, method):
    """把评测前向装到真实模型上；训练用 `training_output` 显式调用。"""
    if method not in EVAL_METHODS:
        raise ValueError(f"未知组别：{method}（可选 {EVAL_METHODS}）")
    model.forward = MethodType(segment_forward, model)
    model.lab_treatment = method
    return model


# --- 点对（三组共用） ---------------------------------------------------------
def relation_pairs(data, *, method, max_blocks, min_blocks):
    """锚点 → 候选块的**点对**（T1/T2/T3 逐点相同；method 只决定查目标用的块号）。

    返回 dict：`slots` 每点槽位、`block_ids` 逐点目标块号（T2 为置换后）、`anchor_rows`
    有效锚点行号、`rows` 候选行号、`valid` 候选有效掩码、`counts` 每锚点候选数、`stats`。
    """
    raw = data["lab_raw_index"].long().reshape(-1)
    offset = data["offset"].long().reshape(-1)
    slots = frame_slots(offset, len(raw))
    cand_index = data["lab_cand_index"].long()
    cand_valid = data["lab_cand_valid"].bool()
    width = int(max_blocks)
    if cand_index.dim() != 2 or int(cand_index.shape[1]) != width:
        raise RuntimeError(f"候选张量形状 {tuple(cand_index.shape)} 与 max_blocks={width} 不一致")
    block_ids = _target_blocks(data, method)
    anchor_rows = cand_valid.any(-1).nonzero(as_tuple=False).flatten()
    stats = {"points": int(len(raw)), "requested": 0, "resolved": 0, "anchors": 0}
    if not len(anchor_rows):
        empty = cand_index.new_zeros((0, width))
        return {"slots": slots, "block_ids": block_ids, "anchor_rows": anchor_rows,
                "rows": empty, "valid": cand_valid.new_zeros((0, width)),
                "counts": empty.new_zeros(0), "stats": stats}

    keys = point_keys(slots, raw)
    query = point_keys(slots[anchor_rows].unsqueeze(1).expand(-1, width),
                       cand_index[anchor_rows])
    rows, found = map_rows(query, keys)
    requested = cand_valid[anchor_rows]
    usable = requested & found
    stats["requested"] = int(requested.sum())
    stats["resolved"] = int(usable.sum())
    if bool((block_ids[anchor_rows] < 0).any()):
        raise RuntimeError("锚点缺少有效块号：pairs.build 与模型的可用集合不一致")
    if stats["resolved"] and bool((block_ids[rows][usable] < 0).any()):
        raise RuntimeError("候选点缺少有效块号（T2 置换块号 -1）：pairs.build 与模型的"
                           "可用集合不一致，三组候选集合会不同")
    counts = usable.sum(-1)
    keep = counts >= int(min_blocks)
    anchor_rows, rows, usable, counts = (anchor_rows[keep], rows[keep], usable[keep],
                                         counts[keep])
    stats["anchors"] = int(len(anchor_rows))
    return {"slots": slots, "block_ids": block_ids, "anchor_rows": anchor_rows,
            "rows": rows, "valid": usable, "counts": counts, "stats": stats}


# --- 关系损失 -----------------------------------------------------------------
def relation_loss(feature, data, *, method, blocks, temperature, min_blocks=2,
                  max_blocks=None, blocks_per_frame=None, classes=CLASSES):
    """§7「损失」。返回 `{loss, anchors, pairs, anchor_ratio, eligible_ratio,
    candidates_mean, mapping_coverage, target_entropy, class_exposure,
    anchor_class_exposure}`。"""
    if int(feature.shape[-1]) != FEATURE_DIMS:
        raise RuntimeError(f"解码特征维数 {int(feature.shape[-1])} != 协议要求的 "
                           f"{FEATURE_DIMS} 维；请核对 PTv3 base 的 dec_channels")
    if blocks_per_frame is None:
        raise RuntimeError("relation_loss 需要 blocks_per_frame（教师每帧块数 = 1296），"
                           "用于把「同块锚点」聚成一组")
    device = feature.device
    width = int(max_blocks if max_blocks is not None
                else data["lab_cand_index"].shape[1])
    pairs = relation_pairs(data, method=method, max_blocks=width, min_blocks=min_blocks)
    stats = _relation_stats(data, pairs, classes)
    zero = feature.sum() * 0
    anchor_rows = pairs["anchor_rows"]
    if not len(anchor_rows):
        return {"loss": zero, **stats}

    rows, valid, slots, block_ids = (pairs["rows"], pairs["valid"], pairs["slots"],
                                     pairs["block_ids"])
    student = F.normalize(feature.float(), dim=-1)
    student_cosine = (student[anchor_rows].unsqueeze(1) * student[rows]).sum(-1)

    labels = data.get("segment")
    if method == "t1":
        if labels is None:
            raise RuntimeError("T1 需要 segment 标签（同类 1 / 异类 0）")
        labels = labels.reshape(-1).long()
        target = (labels[anchor_rows].unsqueeze(1) == labels[rows]).float()
    else:
        if blocks is None:
            raise RuntimeError(f"{method} 需要冻结教师块向量")
        target = _teacher_cosine(blocks, slots, block_ids, anchor_rows, rows, valid)
    target = target.detach()

    p_logits = student_cosine.masked_fill(~valid, NEGATIVE_FILL) / float(temperature)
    q_logits = target.float().masked_fill(~valid, NEGATIVE_FILL) / float(temperature)
    log_p = F.log_softmax(p_logits, dim=-1)
    log_q = F.log_softmax(q_logits, dim=-1)
    probability = log_q.exp()
    per_anchor = (probability * (log_q - log_p)).sum(-1)
    stats["target_entropy"] = float(-(probability * log_q).sum(-1).mean())
    del p_logits, q_logits, log_p

    group = slots[anchor_rows] * int(blocks_per_frame) + block_ids[anchor_rows]
    unique, inverse = torch.unique(group, return_inverse=True)
    totals = torch.zeros(len(unique), device=device, dtype=per_anchor.dtype)
    totals = totals.index_add_(0, inverse, per_anchor)
    counts_group = torch.bincount(inverse, minlength=len(unique)).to(per_anchor.dtype)
    return {"loss": (totals / counts_group).mean(), **stats}


def _relation_stats(data, pairs, classes):
    """锚点/候选统计与每类曝光（逐轮记录用，只进回执）。"""
    raw = data["lab_raw_index"].reshape(-1)
    visible = data["lab_visible"].bool()
    usable = data["lab_block_t2"].long() >= 0          # 所在 5 m 档至少两块（三组共同条件）
    eligible = int((visible & usable).sum())
    anchors = int(len(pairs["anchor_rows"]))
    labels = data.get("segment")
    requested, resolved = pairs["stats"]["requested"], pairs["stats"]["resolved"]
    return {
        "anchors": anchors,
        "pairs": int(pairs["valid"].sum()),
        "anchor_ratio": (anchors / eligible) if eligible else 0.0,
        "eligible_ratio": (eligible / len(raw)) if len(raw) else 0.0,
        "candidates_mean": float(pairs["counts"].float().mean()) if anchors else 0.0,
        "mapping_coverage": (resolved / requested) if requested else 1.0,
        "target_entropy": 0.0,
        "class_exposure": _class_counts(labels, classes),
        "anchor_class_exposure": _class_counts(
            None if labels is None else labels.reshape(-1)[pairs["anchor_rows"]], classes),
    }


def _class_counts(labels, classes):
    """每类曝光计数（长度 = classes 的 list of int）。"""
    classes = int(classes)
    if labels is None:
        return [0] * classes
    labels = labels.reshape(-1).long()
    keep = (labels >= 0) & (labels < classes)
    if not bool(keep.any()):
        return [0] * classes
    return torch.bincount(labels[keep], minlength=classes)[:classes].tolist()


def _target_blocks(data, method):
    """T2 用置换后块号，T1/T3 用原位置块号（都来自逐点字段）。"""
    key = "lab_block_t2" if method == "t2" else "lab_block"
    if key not in data:
        raise RuntimeError(f"批内缺少 {key}；请核对 keys.py 是否把它登记进 Collect")
    return data[key].long()


def _teacher_cosine(blocks, slots, block_ids, anchor_rows, rows, valid):
    """锚点块向量与候选块向量的余弦；教师已逐块 L2 归一化，所以就是点积。"""
    channels = blocks.shape[-1]
    tokens = blocks.shape[1]
    flat = blocks.reshape(-1, channels)
    slot_anchor = slots[anchor_rows]
    block_anchor = block_ids[anchor_rows]
    slot_candidate = slots[rows]
    # 无效候选位的块号任意（会被 valid 掩掉），clamp 只为索引安全；有效位的块号在
    # relation_pairs 里已断言 >= 0，不靠 clamp 兜底。
    block_candidate = block_ids[rows].clamp(min=0)
    output = torch.zeros(valid.shape, dtype=torch.float32, device=blocks.device)
    for start in range(0, len(anchor_rows), TEACHER_CHUNK):
        stop = min(start + TEACHER_CHUNK, len(anchor_rows))
        left = flat[slot_anchor[start:stop] * tokens + block_anchor[start:stop]]
        index = (slot_candidate[start:stop] * tokens
                 + block_candidate[start:stop]).reshape(-1)
        right = flat.index_select(0, index).reshape(stop - start, -1, channels)
        output[start:stop] = (left.unsqueeze(1) * right).sum(-1)
    return output


# --- 训练入口 -----------------------------------------------------------------
def training_output(model, data, *, teacher, method, loss, front_slot, blocks_per_frame,
                    classes=CLASSES, min_blocks=2):
    """一次训练前向：主损失 + 已加权关系损失，返回可记录的分解量。"""
    if "segment" not in data:
        raise RuntimeError("批内没有 segment：训练态必须有标签")
    feature = point_features(model, data)
    logits = model.seg_head(feature)
    base = main_loss(model, logits, data["segment"])
    blocks = None
    if method in ("t2", "t3"):
        if teacher is None:
            raise RuntimeError(f"{method} 需要冻结教师")
        if "image" not in data:
            raise RuntimeError("批内没有 image：T2/T3 需要数据侧图像链路（paths.config 用图像配置）")
        blocks = teacher(data["image"], front_slot)
        if len(blocks) != len(data["offset"]):
            raise RuntimeError(
                f"教师图像槽位数 {len(blocks)} 与 offset 槽位数 {len(data['offset'])} 不一致："
                "Mix3D 拼接时 image 必须与点数据同步拼接（README 待核对项 B）")
    relation = relation_loss(feature, data, method=method, blocks=blocks,
                             temperature=loss["temperature"], min_blocks=min_blocks,
                             max_blocks=int(data["lab_cand_index"].shape[1]),
                             blocks_per_frame=blocks_per_frame, classes=classes)
    weighted = float(loss["relation"]) * relation["loss"]
    total = base + weighted
    if not bool(torch.isfinite(total.detach())):
        raise RuntimeError("训练损失非有限（主损失或关系损失）")
    result = {"loss": total, "seg_logits": logits, "main_loss": base,
              "relation_loss": relation["loss"], "relation_weighted": weighted}
    result.update({key: relation[key] for key in
                   ("anchors", "pairs", "anchor_ratio", "eligible_ratio", "candidates_mean",
                    "mapping_coverage", "target_entropy")})
    result["class_exposure"] = relation["class_exposure"]
    result["anchor_class_exposure"] = relation["anchor_class_exposure"]
    return result


def criteria_from_config(model, candidates):
    """上游模型没带 criteria 时，从配置里的 criterion/criteria 字段构建（README 待核对项）。"""
    criteria = getattr(model, "criteria", None)
    if criteria is not None:
        return criteria, "model.criteria"
    for source, name in candidates:
        value = source.get("criterion") or source.get("criteria") if source else None
        if not value:
            continue
        from pointcept.utils.criteria import build_criteria
        return build_criteria(value), name
    raise RuntimeError("模型与配置都没有 criteria/criterion：无法得到 CE + Lovász 主损失")
