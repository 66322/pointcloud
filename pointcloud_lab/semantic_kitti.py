"""Read native SemanticKITTI scans, labels, rectified image_2 and timestamps."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .camera_layout import camera_asset
from .geometry import project
from .sensor_profile import SEMANTICKITTI

SPLITS = {"train": (0, 1, 2, 3, 4, 5, 6, 7, 9, 10), "val": (8,), "test": tuple(range(11, 22))}
SPLIT_FRAMES = {"train": 19130, "val": 4071, "test": 20351}
LABELLED_SEQUENCE_FRAMES = (4541, 1101, 4661, 801, 271, 2761, 1101, 1101, 4071, 1591, 1201)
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
        root = sequence.parent if color_root is None else color_root
        return camera_asset(root, Path(sequence.name) / "image_2" / (self.lidar.stem + ".png"))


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
    if set(rows) != {"P2", "Tr"} or not all(np.isfinite(matrix).all() for matrix in rows.values()):
        raise ValueError(f"{path}: expected finite P2 and Tr calibration")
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


def layout_inventory(root, color_root=None, splits=("train", "val", "test"), *, require_rgb=True):
    """Check official stems and file sizes without reading any scans or decoding images."""
    result = {}
    for split in splits:
        sequences_report = {}
        for sequence in SPLITS[split]:
            name = f"{sequence:02d}"
            base = root / name
            color = (color_root / name) if color_root is not None else base
            issues, examples = {}, []

            def issue(key, number=1, example=None):
                issues[key] = issues.get(key, 0) + number
                if example is not None and len(examples) < 8:
                    examples.append({"issue": key, "frame": example})

            sources = [(base / "calib.txt", calibration)] if require_rgb else []
            times_path = base / "times.txt"
            if not times_path.is_file():
                times_path = color / "times.txt"
            sources.append((times_path, sequence_times))
            frames = None
            for path, read in sources:
                try:
                    value = read(path)
                    if read is sequence_times:
                        frames = len(value)
                except (OSError, ValueError, np.linalg.LinAlgError):
                    issue("missing_or_invalid_" + path.name)
            expected = LABELLED_SEQUENCE_FRAMES[sequence] if sequence <= 10 else frames
            if expected is not None and frames != expected:
                issue("timestamp_count_mismatch")
            scans_by_name = {path.stem: path for path in (base / "velodyne").glob("*.bin") if path.is_file()}
            labels_by_name = {path.stem: path for path in (base / "labels").glob("*.label") if path.is_file()}
            images_by_name = ({path.stem: path for path in (color / "image_2").glob("*.png") if path.is_file()}
                              if require_rgb else {})
            names = {f"{i:06d}" for i in range(expected)} if expected is not None else set()
            wanted = {"scan": scans_by_name}
            if sequence <= 10:
                wanted["label"] = labels_by_name
            if require_rgb:
                wanted["image"] = images_by_name
            for modality, entries in wanted.items():
                for key, diff in (("missing", names - entries.keys()), ("unexpected", entries.keys() - names)):
                    if diff:
                        issue(f"{key}_{modality}", len(diff), min(diff))
            for stem in names & scans_by_name.keys():
                bytes_scan = scans_by_name[stem].stat().st_size
                if bytes_scan == 0 or bytes_scan % 16:
                    issue("invalid_scan_size", example=stem)
                if sequence <= 10 and stem in labels_by_name and labels_by_name[stem].stat().st_size * 4 != bytes_scan:
                    issue("label_point_count_mismatch", example=stem)
                if require_rgb and stem in images_by_name and images_by_name[stem].stat().st_size == 0:
                    issue("empty_image", example=stem)
            sequences_report[name] = {"times": frames, "expected_frames": expected,
                                      "scans": len(scans_by_name), "labels": len(labels_by_name),
                                      "left_images": len(images_by_name) if require_rgb else None,
                                      "issues": issues, "examples": examples}
        observed = sum(seq["times"] or 0 for seq in sequences_report.values())
        result[split] = {"expected_frames": SPLIT_FRAMES[split], "observed_timestamps": observed,
                         "ready": observed == SPLIT_FRAMES[split] and all(not seq["issues"] for seq in sequences_report.values()),
                         "sequences": sequences_report}
    return {"ready": all(item["ready"] for item in result.values()), "requires_left_rgb": require_rgb,
            "splits": result}


def read_frame(scan, *, color_root=None, with_images=True, image_off=False, labelled=True):
    points = SEMANTICKITTI.read_points(scan.lidar)
    target = labels(scan, len(points)) if labelled else np.full(len(points), -1, dtype=np.int32)
    frame = {"name": scan.name, "coord": points[:, :3], "strength": points[:, 3:4], "segment": target}
    if with_images:
        calibration_path = scan.lidar.parents[1] / "calib.txt"
        cam = calibration(calibration_path)
        front = SEMANTICKITTI.front
        with Image.open(scan.image(color_root)) as image:
            layout = SEMANTICKITTI.camera_layout.frame(sizes_hw={front: image.size[::-1]},
                                                       calibration_refs={front: calibration_path},
                                                       available=() if image_off else (front,))
            uv, visible = project(frame["coord"], cam, layout.sizes_hw[layout.front_index])
            frame["image"] = np.asarray(image.convert("RGB"))[None]
        frame["image_coord"] = np.where(visible[:, None], uv, 0).astype(np.float32)[:, None]
        frame["image_mask"] = visible[:, None] & np.asarray(layout.available)
        frame["cam_valid_mask"] = np.asarray(layout.available)[None]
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
