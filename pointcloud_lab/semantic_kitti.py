"""Read native SemanticKITTI scans, labels, rectified image_2 and timestamps."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import project
from .sensor_profile import SEMANTICKITTI

SPLITS = {"train": (0, 1, 2, 3, 4, 5, 6, 7, 9, 10), "val": (8,), "test": tuple(range(11, 22))}
CLASSES = ("car", "bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist",
           "motorcyclist", "road", "parking", "sidewalk", "other-ground", "building", "fence",
           "vegetation", "trunk", "terrain", "pole", "traffic-sign")
RAW_IDS = np.array((10, 11, 15, 18, 20, 30, 31, 32, 40, 44, 48, 49, 50, 51, 70, 71, 72, 80, 81), dtype="<u4")
ALIASES = {0: -1, 1: -1, 13: 4, 16: 4, 52: -1, 60: 8, 99: -1, 252: 0, 253: 6, 254: 5,
           255: 7, 256: 4, 257: 4, 258: 3, 259: 4}
LEARNING_MAP = {**{int(raw): index for index, raw in enumerate(RAW_IDS)}, **ALIASES}
TABLE = np.full(1 << 16, -2, dtype=np.int32)
for _raw, _train in LEARNING_MAP.items():
    TABLE[_raw] = _train


def sequences(root):
    root = Path(root).resolve()
    for candidate in (root / "dataset/sequences", root / "sequences", root):
        if candidate.is_dir() and any(p.is_dir() and len(p.name) == 2 and p.name.isascii() and p.name.isdecimal()
                                      for p in candidate.iterdir()):
            return candidate
    raise FileNotFoundError(f"No SemanticKITTI sequence directories under {root}")


@dataclass(frozen=True)
class Scan:
    lidar: Path

    @property
    def name(self):
        return f"{self.lidar.parents[1].name}_{self.lidar.stem}"

    def image(self, color_root=None):
        sequence = self.lidar.parents[1]
        folder = sequence if color_root is None else color_root / sequence.name
        return folder / "image_2" / (self.lidar.stem + ".png")


def scans(root, split):
    folder = sequences(root)
    result = []
    for sequence in SPLITS[split]:
        directory = folder / f"{sequence:02d}" / "velodyne"
        frames = sorted(directory.glob("*.bin"))
        if not frames:
            raise FileNotFoundError(f"Empty SemanticKITTI sequence: {directory}")
        if any(len(p.stem) != 6 or not p.stem.isascii() or not p.stem.isdecimal() for p in frames):
            raise ValueError(f"Unexpected scan names in {directory}")
        result.extend(Scan(path) for path in frames)
    return result


def labels(scan, length):
    path = scan.lidar.parents[1] / "labels" / (scan.lidar.stem + ".label")
    raw = np.fromfile(path, dtype="<u4") & 0xffff
    target = TABLE[raw]
    if target.shape != (length,) or np.any(target < -1):
        raise ValueError(f"{scan.name}: labels do not match the original points or contain unknown IDs")
    return target


@lru_cache(maxsize=22)
def calibration(path):
    rows = {}
    for line in path.read_text(encoding="ascii").splitlines():
        key, _, values = line.partition(":")
        if key in {"P2", "Tr"}:
            rows[key] = np.asarray(values.split(), dtype=np.float64).reshape(3, 4)
    if set(rows) != {"P2", "Tr"}:
        raise ValueError(f"{path}: expected P2 and Tr calibration")
    proj, velo = rows["P2"], rows["Tr"]
    k, rotation = proj[:, :3], velo[:, :3]
    offset = velo[:, 3] + np.linalg.solve(k, proj[:, 3])
    return {"camera_intrinsics": k, "sensor2lidar_rotation": rotation.T,
            "sensor2lidar_translation": -np.linalg.solve(rotation, offset)}


@lru_cache(maxsize=22)
def sequence_times(path):
    times = np.loadtxt(path, dtype=np.float64, ndmin=1)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f"{path}: expected strictly increasing frame times")
    return times


def read_frame(scan, *, color_root=None, with_images=True, image_off=False, labelled=True):
    points = SEMANTICKITTI.read_points(scan.lidar)
    target = labels(scan, len(points)) if labelled else np.full(len(points), -1, dtype=np.int32)
    frame = {"name": scan.name, "coord": points[:, :3], "strength": points[:, 3:4], "segment": target}
    if with_images:
        cam = calibration(scan.lidar.parents[1] / "calib.txt")
        with Image.open(scan.image(color_root)) as image:
            uv, visible = project(frame["coord"], cam, image.size[::-1])
            frame["image"] = np.asarray(image.convert("RGB"))[None]
        frame["image_coord"] = np.where(visible[:, None], uv, 0).astype(np.float32)[:, None]
        frame["image_mask"] = (visible & (not image_off))[:, None]
    return frame


def register_dataset():
    from pointcept.datasets.builder import DATASETS
    from pointcept.datasets.semantic_kitti import SemanticKITTIDataset

    if SemanticKITTIDataset.get_learning_map(-1) != LEARNING_MAP:
        raise ValueError("Pinned upstream SemanticKITTI label mapping changed")

    @DATASETS.register_module()
    class LabSemanticKITTIDataset(SemanticKITTIDataset):
        def __init__(self, color_root=None, image_off=False, limit=None, **kwargs):
            self.color_root = sequences(color_root) if color_root else None
            self.image_off, self.limit = image_off, limit
            super().__init__(**kwargs)

        def get_data_list(self):
            return scans(self.data_root, self.split)[:self.limit]

        def get_data_name(self, idx):
            return self.data_list[idx % len(self.data_list)].name

        def get_data(self, idx):
            return read_frame(self.data_list[idx % len(self.data_list)], color_root=self.color_root,
                              with_images=self.with_images, image_off=self.image_off,
                              labelled=self.split != "test")
