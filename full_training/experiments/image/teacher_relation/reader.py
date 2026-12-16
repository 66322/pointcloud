"""数据侧投影：把**未做三维增强**的原始点投回前视图像，得到逐点 `lab_` 字段。

为什么必须在三维增强之前做（§7「构造」第 1–2 步）
    上游训练变换先旋转/缩放/翻转/抖动点云，再做 5 cm 网格采样；一旦点被移动，投到
    原图上就是错的位置。本文件包装 `dataset.get_data`（在 `transform` 之前被调用），
    用原始 `coord` + `info["cams"]` 的原标定算 z/像素/块号，然后把逐点字段挂在同一个
    数据字典上，由 `keys.register` 交给 `GridSample` 按采样索引同步保留，从而做到
    「点怎么被采样/混合，字段就怎么跟」。

第 2 步（筛选监督点）
    正深度、有限、在图内 → 以目标分辨率 3×3 像素的最小原始深度为参考，
    候选深度超出最近值 `0.30 m + 0.01 × z` 就按遮挡剔除（近似，按距离报丢弃率）。
    没有相机或没有合格点时只把 `lab_visible` 置 False，主损失照常。

坐标与口径
    前视投影复用 `pointcloud_lab.proposal_data.camera_geometry`（`clean` 条件、单相机），
    原点号 = `np.arange(len(coord))`（帧内点号，不做任何重排）。
"""
import numpy as np

from pointcloud_lab.proposal_data import camera_geometry

TARGET_HW = (378, 672)
GRID = (27, 48)
PATCH = 14
DISTANCE_EDGES = (0.0, 20.0, 40.0, np.inf)
DISTANCE_NAMES = ("0-20", "20-40", "40+")


def check_grid(protocol):
    """目标分辨率必须能被 patch 整除，且与协议登记的 27×48 一致。"""
    height, width = protocol["teacher"]["input_hw"]
    rows, columns = protocol["teacher"]["grid"]
    patch = protocol["teacher"]["patch"]
    if (height, width) != TARGET_HW or (rows, columns) != GRID:
        raise SystemExit(f"协议登记 (H,W)=({height},{width}) 网格={rows}x{columns} "
                         f"与本文件常量 {TARGET_HW}/{GRID} 不一致")
    if height % rows or width % columns or height // rows != patch or width // columns != patch:
        raise SystemExit(f"网格与 patch 不自洽：{height}x{width}, {rows}x{columns}, patch={patch}")


def camera_slot(data_list, camera):
    """CAM_FRONT 在相机列表里的固定下标（用于从批内 image 张量取第 0 路）。"""
    order = None
    for item in data_list:
        current = tuple(item["cams"].keys())
        if order is None:
            order = current
            continue
        if current != order:
            raise SystemExit(f"相机顺序在数据索引内不一致：{order} vs {current}")
    if order is None:
        raise SystemExit("数据索引为空")
    if camera not in order:
        raise SystemExit(f"数据索引没有相机 {camera}（现有 {order}）")
    return order.index(camera)


def block_ids(uv, grid=GRID, patch=PATCH):
    """目标分辨率像素 → 图像块号 v*columns+u；越界记 -1。"""
    columns = grid[1]
    column = np.floor(uv[:, 0] / patch).astype(np.int64)
    row = np.floor(uv[:, 1] / patch).astype(np.int64)
    inside = (column >= 0) & (column < grid[1]) & (row >= 0) & (row < grid[0])
    block = np.where(inside, row * columns + column, -1).astype(np.int64)
    return block, inside


def min_depth_image(uv, depth, hw):
    """目标分辨率下每像素的最小原始深度（3×3 窗口的输入）。"""
    height, width = hw
    column = np.clip(np.floor(uv[:, 0]).astype(np.int64), 0, width - 1)
    row = np.clip(np.floor(uv[:, 1]).astype(np.int64), 0, height - 1)
    flat = row * width + column
    order = np.argsort(flat, kind="stable")
    flat, depth = flat[order], depth[order]
    image = np.full(height * width, np.inf, dtype=np.float64)
    if len(flat):
        starts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
        image[flat[starts]] = np.minimum.reduceat(depth, starts)
    return image.reshape(height, width)


def occlusion_keep(uv, depth, hw, *, window=3, base=0.30, slope=0.01):
    """遮挡近似：与本像素 3×3 窗口内最小原始深度的差超过 `base + slope*z` 就剔除。"""
    from scipy.ndimage import minimum_filter

    height, width = hw
    image = min_depth_image(uv, depth, hw)
    nearest = minimum_filter(image, size=int(window), mode="constant", cval=np.inf)
    column = np.clip(np.floor(uv[:, 0]).astype(np.int64), 0, width - 1)
    row = np.clip(np.floor(uv[:, 1]).astype(np.int64), 0, height - 1)
    reference = nearest[row, column]
    return depth <= reference + base + slope * depth


def front_geometry(xyz, calibration, native_hw, protocol):
    """未增强坐标 + 原标定 → 前视深度 z、目标分辨率像素、块号、可见性。"""
    geometry = camera_geometry(np.asarray(xyz, dtype=np.float64),
                               {protocol["teacher"]["camera"]: calibration},
                               (int(native_hw[0]), int(native_hw[1])), "clean")
    height, width = protocol["teacher"]["input_hw"]
    scale = np.array([width / float(native_hw[1]), height / float(native_hw[0])],
                     dtype=np.float64)
    uv = np.asarray(geometry["image_coord"][:, 0], dtype=np.float64) * scale
    depth = np.asarray(geometry["lab_depth"][:, 0], dtype=np.float64)
    in_image = np.asarray(geometry["image_mask"][:, 0], dtype=bool)
    in_frustum = in_image & np.isfinite(depth) & (depth > 0)
    block, inside = block_ids(uv, tuple(protocol["teacher"]["grid"]),
                              int(protocol["teacher"]["patch"]))
    pairing = protocol["pairing"]
    filtered = np.zeros(len(depth), dtype=bool)
    if in_frustum.any():
        keep = np.zeros(len(depth), dtype=bool)
        keep[in_frustum] = occlusion_keep(
            uv[in_frustum], depth[in_frustum], (height, width),
            window=int(pairing["pixel_window"]), base=float(pairing["occlusion_tol_base_m"]),
            slope=float(pairing["occlusion_tol_slope"]))
        filtered = keep & inside
    return {"uv": uv.astype(np.float32), "depth": depth.astype(np.float32),
            "in_frustum": in_frustum, "block": block, "visible": filtered,
            "inside": inside}


class DiscardCounters:
    """跨 worker 共享的丢弃计数（按距离分档），只用于回执。"""

    FIELDS = ("frames", "frames_without_camera", "raw_points",
              *(f"{name}_{kind}" for name in DISTANCE_NAMES
                for kind in ("total", "in_frustum", "kept")))

    def __init__(self, context):
        self.array = context.Array("q", len(self.FIELDS))
        self._index = {name: position for position, name in enumerate(self.FIELDS)}

    def add(self, **values):
        with self.array.get_lock():
            for name, value in values.items():
                self.array[self._index[name]] += int(value)

    def read(self):
        values = dict(zip(self.FIELDS, list(self.array)))
        report = {name: int(values[name]) for name in self.FIELDS}
        report["by_distance"] = {}
        for name in DISTANCE_NAMES:
            total = report.pop(f"{name}_total")
            in_frustum = report.pop(f"{name}_in_frustum")
            kept = report.pop(f"{name}_kept")
            report["by_distance"][name] = {
                "points": total, "in_frustum": in_frustum, "kept_after_depth_filter": kept,
                "in_frustum_rate_pct": (100.0 * in_frustum / total) if total else None,
                "kept_rate_pct": (100.0 * kept / total) if total else None,
                "occlusion_drop_rate_pct": (100.0 * (in_frustum - kept) / in_frustum)
                if in_frustum else None,
            }
        return report


class FrameReader:
    """包装 `dataset.get_data`：原始点 → 前视几何 → 逐点 `lab_` 字段。"""

    def __init__(self, protocol, counters=None):
        check_grid(protocol)
        self.protocol = protocol
        self.counters = counters
        self.dataset = None
        self.data_list = None
        self.original = None
        self.without_camera = 0

    def install(self, dataset):
        self.dataset = dataset
        self.data_list = dataset.data_list
        self.original = dataset.get_data
        dataset.get_data = self.get_data
        return dataset

    def native_hw(self, raw):
        image = raw.get("image")
        if isinstance(image, np.ndarray) and image.ndim == 4:
            return int(image.shape[1]), int(image.shape[2])
        native = self.protocol.get("image_native_hw")
        if native:
            return int(native[0]), int(native[1])
        raise ValueError("原始数据没有 image 且协议未登记 image_native_hw，无法确定原图尺寸")

    def get_data(self, index):
        raw = self.original(index)
        info = self.data_list[index % len(self.data_list)]
        camera = self.protocol["teacher"]["camera"]
        cams = info.get("cams") or {}
        xyz = np.asarray(raw["coord"])
        count = len(xyz)
        device_fields = {
            "lab_raw_index": np.arange(count, dtype=np.int32),
            "lab_block": np.full(count, -1, dtype=np.int32),
            "lab_visible": np.zeros(count, dtype=bool),
            "lab_depth": np.full(count, np.nan, dtype=np.float32),
            "lab_origin_xyz": np.asarray(xyz, dtype=np.float32).reshape(count, 3),
        }
        if camera in cams:
            geometry = front_geometry(xyz, cams[camera], self.native_hw(raw), self.protocol)
            device_fields["lab_block"] = geometry["block"].astype(np.int32)
            device_fields["lab_visible"] = geometry["visible"].astype(bool)
            device_fields["lab_depth"] = np.where(np.isfinite(geometry["depth"]),
                                                  geometry["depth"], np.nan).astype(np.float32)
            self._count(device_fields["lab_origin_xyz"], geometry["in_frustum"],
                        geometry["visible"])
        else:
            # 没有相机：主损失照常，只是这一帧没有关系监督（§7「构造」）。
            self.without_camera += 1
            if self.counters is not None:
                self.counters.add(frames=1, frames_without_camera=1, raw_points=count)
        raw.update(device_fields)
        return raw

    def _count(self, xyz, in_frustum, visible):
        if self.counters is None:
            return
        self.counters.add(frames=1, raw_points=len(xyz))
        radius = np.linalg.norm(np.asarray(xyz, dtype=np.float64), axis=1)
        # side="right"：恰好 20 / 40 m 归入更高一档，与评测分层 <20 / [20,40) / >=40 一致。
        buckets = np.clip(np.searchsorted(np.asarray(DISTANCE_EDGES[1:-1]), radius, side="right"),
                          0, len(DISTANCE_NAMES) - 1)
        for position, name in enumerate(DISTANCE_NAMES):
            mask = buckets == position
            self.counters.add(**{
                f"{name}_total": int(mask.sum()),
                f"{name}_in_frustum": int((mask & in_frustum).sum()),
                f"{name}_kept": int((mask & visible).sum()),
            })


def partition(xyz, calibration, native_hw, protocol):
    """评测分区：固定前视可达 / 锥外（只看几何视锥，不做遮挡近似）。"""
    geometry = front_geometry(xyz, calibration, native_hw, protocol)
    return {"front_in_frustum": geometry["in_frustum"],
            "front_visible_filtered": geometry["visible"]}
