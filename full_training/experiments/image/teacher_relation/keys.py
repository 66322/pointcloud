"""集中登记逐点 `lab_` 字段：只改上游变换的 `keys`，不重写任何变换。

三类字段的生命周期不同，**不要混在一个 keys 元组里**：

| 字段 | 何时产生 | 进哪一层 keys | 含义 |
|---|---|---|---|
| `lab_raw_index` / `lab_block` / `lab_visible` / `lab_depth` / `lab_origin_xyz` | `reader.FrameReader.get_data`（三维增强之前） | `GridSample` + `Collect` | 帧内原始点号、原位置图像块号、可见性、前视深度、**未增强**原始三维坐标 |
| `lab_block_t2` / `lab_cand_index` / `lab_cand_valid` | `pipeline.PairedDataset`（网格采样之后、Mix3D 之前） | 仅 `Collect` | T2 置换后的块号、锚点候选的**原始点号** |

`lab_cand_*` 在 `GridSample` 时还不存在，所以只登记到 `Collect`：这样
`GridSample` 的 keys 永远是「此刻已存在的键」，不会因为键缺失而成败未定。
`ToTensor` 是否把 `lab_` 数组转成张量由上游决定，`pipeline` 在变换之后统一兜底转换。
"""
IMAGE_PREFIX = "image"

RAW_POINT_KEYS = ("lab_raw_index", "lab_block", "lab_visible", "lab_depth",
                  "lab_origin_xyz")
PAIR_POINT_KEYS = ("lab_block_t2", "lab_cand_index", "lab_cand_valid")
POINT_KEYS = RAW_POINT_KEYS + PAIR_POINT_KEYS

_DESCRIPTIONS = {
    "lab_raw_index": "帧内原始点号（int32）",
    "lab_block": "原位置前视图像块号 v*48+u，-1=不可用（int32）",
    "lab_visible": "通过深度/图内/遮挡筛选的前视可见点（bool）",
    "lab_depth": "前视深度 z（float32，原始标定、未增强坐标）",
    "lab_origin_xyz": "未做三维增强的原始坐标（float32, N×3，用于 2 m 点对）",
    "lab_block_t2": "T2 置换后的块号（int32，-1=该块所在深度档只有一块）",
    "lab_cand_index": "锚点候选块最近点的原始点号（int32, N×8）",
    "lab_cand_valid": "候选位是否有效（bool, N×8）",
}


def describe():
    return {key: _DESCRIPTIONS[key] for key in POINT_KEYS}


def _extend(step, keys):
    """把一个变换的 keys 扩展为 keys + 新键（保序去重）。"""
    existing = tuple(step.get("keys", ()))
    step["keys"] = tuple(dict.fromkeys((*existing, *keys)))


def register(split, *, pairing=True):
    """把 `lab_` 键登记进该 split 的 `GridSample` / `Collect`（train 变换链）。"""
    raw = tuple(RAW_POINT_KEYS)
    pairs = tuple(PAIR_POINT_KEYS) if pairing else ()
    hits = {"GridSample": 0, "Collect": 0}
    for step in split["transform"]:
        if step["type"] == "GridSample":
            _extend(step, raw)
            hits["GridSample"] += 1
        elif step["type"] == "Collect":
            _extend(step, raw + pairs)
            hits["Collect"] += 1
    if not hits["GridSample"] or not hits["Collect"]:
        raise ValueError(f"train 变换链缺少 GridSample/Collect：{hits}")
    return hits


def retain_images(split, *, required):
    """核对图像链路仍在：数据必须来自 DITR 图像配置（教师要用 image/image_coord）。

    `required=True`（T2/T3）时图像变换与 image 键缺一即报错；T1 只警告语义的核对交给调用方。
    """
    image_transforms = [step["type"] for step in split["transform"]
                        if step["type"].startswith("Image")]
    collect = [step for step in split["transform"] if step["type"] == "Collect"]
    collected = tuple(collect[0]["keys"]) if collect else ()
    images = tuple(key for key in collected if key.startswith(IMAGE_PREFIX))
    if required and not image_transforms:
        raise ValueError("数据配置里没有 Image* 变换：请把 paths.config 指向 DITR **图像**配置")
    if required and not images:
        raise ValueError(f"Collect 没有收集 image* 键（现有 {collected}）：教师拿不到图像")
    return {"image_transforms": image_transforms, "collected_image_keys": images}


def audit(split):
    """首步核对用：登记后的变换链摘要（写进 first_step.json）。"""
    rows = []
    for step in split["transform"]:
        keys = tuple(step.get("keys", ()))
        rows.append({"type": step["type"], "keys": [key for key in keys
                                                   if key.startswith("lab_")],
                     "all_keys": list(keys)})
    return rows
