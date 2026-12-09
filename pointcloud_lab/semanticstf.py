"""Read the rectified left-camera SemanticSTF distribution in original point order."""
import csv
from pathlib import Path

import numpy as np

from .common import read_json
from .camera_layout import camera_asset
from .geometry import project
from .proposal_data import prepare_frame
from .sensor_profile import SEMANTICSTF

# Raw SemanticSTF -> pinned nuScenes train ID. All other GT is excluded.
COMMON = {1: 3, 2: 1, 3: 5, 4: 9, 6: 6, 9: 10, 11: 12, 15: 15, 17: 13}
WEATHER = ("snow", "rain", "light_fog", "dense_fog")
SPLITS = {"train": 1326, "val": 250, "test": 500}
NATIVE_CLASSES = ("car", "bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist",
                  "motorcyclist", "road", "parking", "sidewalk", "other-ground", "building", "fence",
                  "vegetation", "trunk", "terrain", "pole", "traffic-sign")


def manifest(root, split="val"):
    if split not in SPLITS:
        raise ValueError(f"Unsupported SemanticSTF split: {split}")
    with (Path(root) / split / (split + ".txt")).open(encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    result = {}
    for name, weather in rows:
        if name in result or not name or Path(name).name != name or "/" in name or "\\" in name or weather not in WEATHER:
            raise ValueError(f"Invalid or duplicate SemanticSTF entry: {name}, {weather}")
        result[name] = weather
    return result


def validation_tokens(root):
    root = Path(root)
    if not root.is_absolute():
        raise ValueError("SemanticSTF requires an absolute semanticstf_root")
    names = manifest(root)
    if len(names) != SPLITS["val"] or set(names.values()) != set(WEATHER):
        raise ValueError("Expected 250 SemanticSTF validation frames spanning four official weather labels")
    return list(names)


def calibration(root):
    from scipy.spatial.transform import Rotation
    folder = Path(root) / "calib"
    intr = read_json(folder / "calib_cam_stereo_left.json")
    transforms = {row["child_frame_id"]: row for row in read_json(folder / "calib_tf_tree_full.json")}

    def to_body(frame):
        row = transforms[frame]
        if row["header"]["frame_id"] != "body":
            raise ValueError("Expected camera and lidar calibrations in the vehicle body frame")
        pose = row["transform"]
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat([pose["rotation"][k] for k in "xyzw"]).as_matrix()
        matrix[:3, 3] = [pose["translation"][k] for k in "xyz"]
        return matrix

    rect = np.eye(4)
    rect[:3, :3] = np.array(intr["R"]).reshape(3, 3)
    projection = np.array(intr["P"]).reshape(3, 4)
    if np.any(projection[:, 3]):
        raise ValueError("Expected rectified left camera without stereo baseline in P")
    lidar_to_rect = rect @ np.linalg.solve(to_body("cam_stereo_left_optical"), to_body("lidar_hdl64_s3_roof"))
    rect_to_lidar = np.linalg.inv(lidar_to_rect)
    return {"CAM_FRONT": {"sensor2lidar_rotation": lidar_to_rect[:3, :3].T,
                          "sensor2lidar_translation": rect_to_lidar[:3, 3],
                          "camera_intrinsics": projection[:, :3]}}, (intr["height"], intr["width"])


def raw_labels(root, name, split="val"):
    if split not in SPLITS:
        raise ValueError(f"Unsupported SemanticSTF split: {split}")
    raw = np.fromfile(camera_asset(Path(root) / split / "labels", name + ".label"), dtype="<u4") & 0xffff
    if raw.size and raw.max() > 20:
        raise ValueError("SemanticSTF label outside the supplied 0–20 dictionary")
    return raw


def train_labels(raw, label_space):
    if label_space == "native19":
        return np.where((raw > 0) & (raw < 20), raw.astype(np.int64) - 1, -1)
    if label_space != "common9":
        raise ValueError(f"Unsupported SemanticSTF label space: {label_space}")
    table = np.full(21, -1, dtype=np.int64)
    for src, dst in COMMON.items():
        table[src] = dst
    return table[raw]


def labels(root, name):
    return train_labels(raw_labels(root, name), "common9")


def raw_scan(root, name, split="val"):
    if split not in SPLITS:
        raise ValueError(f"Unsupported SemanticSTF split: {split}")
    points = SEMANTICSTF.read_points(camera_asset(Path(root) / split / "velodyne", name + ".bin"))
    raw = raw_labels(root, name, split)
    if len(points) != len(raw) or not len(points):
        raise ValueError(f"{name}: SemanticSTF point/label length mismatch or empty frame")
    return points, raw


def frame_geometry(root, name, cameras, hw):
    from PIL import Image

    points, raw = raw_scan(root, name)
    with Image.open(camera_asset(Path(root) / "val/images", name + ".png")) as image:
        if image.size[::-1] != hw:
            raise ValueError(f"{name}: image dimensions differ from rectified calibration")
    _, visible = project(points[:, :3], cameras[SEMANTICSTF.front], hw)
    return points[:, :3], raw, visible


def read_frame(root, name, cameras, hw, *, label_space="common9", with_images=True, split="val", intrinsics=False,
               point_range=False):
    from PIL import Image
    folder = Path(root) / split
    points, raw = raw_scan(root, name, split)
    frame = {"name": name, "coord": points[:, :3], "strength": points[:, 3:4] / 255.,
             "segment": train_labels(raw, label_space)}
    if not with_images:
        return frame
    front = SEMANTICSTF.front
    layout = SEMANTICSTF.camera_layout.frame(order=cameras, sizes_hw={front: hw})
    with Image.open(camera_asset(folder / "images", name + ".png")) as im:
        if im.size[::-1] != layout.sizes_hw[layout.front_index]:
            raise ValueError("Image dimensions differ from the left-camera calibration")
        frame["image"] = np.asarray(im.convert("RGB"))[None]
    result = prepare_frame(frame, cameras, "clean", intrinsics=intrinsics, point_range=point_range)
    result["cam_valid_mask"] = np.asarray(layout.available)[None]
    return result


def heading_alignment(stf_front, source_front):
    def angle(camera):
        axis = np.asarray(camera["sensor2lidar_rotation"])[:2, 2]
        return np.arctan2(axis[1], axis[0])
    delta = angle(source_front) - angle(stf_front)
    c, s = np.cos(delta), np.sin(delta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def build_dataset(config, root, tokens, source_front=None, *, label_space="common9",
                  split="val", with_images=True, test_mode=True, intrinsics=False, point_range=False):
    from pointcept.datasets.defaults import DefaultDataset
    names = manifest(root, split)
    if tokens is None:
        if len(names) != SPLITS[split]:
            raise ValueError(f"Expected full official SemanticSTF {split} manifest")
        tokens = list(names)
    if not tokens or len(set(tokens)) != len(tokens) or any(name not in names for name in tokens):
        raise ValueError(f"Requested frames must be unique members of SemanticSTF {split}")
    if label_space not in {"native19", "common9"} or (label_space == "common9" and source_front is None):
        raise ValueError("SemanticSTF transfer requires its explicit source-camera heading")
    cameras, hw = calibration(root) if with_images or source_front is not None else ({}, None)
    align = heading_alignment(cameras[SEMANTICSTF.front], source_front) if source_front is not None else None

    class LeftCameraDataset(DefaultDataset):
        def get_data_list(self):
            return list(tokens)

        def get_data(self, idx):
            frame = read_frame(root, self.data_list[idx % len(self.data_list)], cameras, hw,
                               label_space=label_space, with_images=with_images, split=split, intrinsics=intrinsics, point_range=point_range)
            # Perform projection in the native calibrated frame before rotating the PTv3 inputs.
            if align is not None:
                frame["coord"] = frame["coord"] @ align.T
            return frame

        def get_data_name(self, idx):
            return self.data_list[idx % len(self.data_list)]

    return LeftCameraDataset(split=split, data_root=str(root), test_mode=test_mode,
                             transform=config.transform, test_cfg=config.test_cfg if test_mode else None,
                             ignore_index=-1)


def main():
    import argparse
    import json

    from .proposal_metrics import semanticstf_metrics, semanticstf_predictions

    parser = argparse.ArgumentParser(description="Score an existing SemanticSTF original-point validation export")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--label-space", choices=("native19", "common9"), required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    args = parser.parse_args()
    tokens = validation_tokens(args.root)
    provenance = read_json(args.provenance)
    if (provenance.get("dataset") != "SemanticSTF" or provenance.get("split") != "val"
            or provenance.get("label_space") != args.label_space or provenance.get("point_order") != "raw_scan"
            or provenance.get("frames") != tokens or type(provenance.get("test_aug_count")) is not int
            or provenance["test_aug_count"] < 1 or not provenance.get("model_id")):
        raise ValueError("Prediction provenance must match the official ordered validation split, labels and point order")
    result = semanticstf_metrics(args.root, tokens, semanticstf_predictions(args.predictions, tokens), args.label_space,
                                 source="existing original-point predictions")
    result.update(model_id=provenance["model_id"], test_aug_count=provenance["test_aug_count"])
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
