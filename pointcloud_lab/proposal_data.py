"""Physical projection errors, named view loss and paired raw-frame corruptions."""
from functools import partial
import zlib

import numpy as np

from .eval_conditions import ALIGN, CONDITIONS, MISSING, QUALITY, RING, SE3_CONDITIONS
from .sensor_profile import NUSCENES

POINT_KEYS = ("lab_depth", "lab_primary")
FRAME_KEYS = ("lab_keep", "lab_pose", "lab_depth_ok")
CALIBRATION_POINT_KEYS = ("lab_camera_xyz",)
CALIBRATION_FRAME_KEYS = ("lab_camera_intrinsics", "lab_calib_target")


def configure_fields(split, calibration=False, *, intrinsics=False, point_range=False):
    """Carry point metadata through *both* upstream voxel samplers, frame data through Collect."""
    if calibration or intrinsics:
        from pointcept.datasets.transform import TRANSFORMS

        if "LabCameraAffine" not in TRANSFORMS.module_dict:
            TRANSFORMS.register_module(name="LabCameraAffine", module=CalibratedImageTransform)
        for step in split["transform"]:
            if step["type"] in {"ImageResize", "ImageRandomHorizontalFlip"}:
                step.update(original_type=step["type"], type="LabCameraAffine")
            elif step["type"].startswith("Image") and step["type"] not in {
                    "ImageColorJitter", "ImageNormalize", "LabCameraAffine"}:
                raise ValueError(f"Untracked camera geometry transform: {step['type']}")
    transforms = list(split["transform"])
    if split.get("test_mode"):
        test = split["test_cfg"]
        transforms += [test["voxelize"], *test["post_transform"]]
    for step in transforms:
        if step["type"] in {"GridSample", "Collect"}:
            points = POINT_KEYS + (CALIBRATION_POINT_KEYS if calibration else ())
            if point_range:
                points += ("lab_sensor_coord",)
            frames = FRAME_KEYS + (CALIBRATION_FRAME_KEYS if calibration else
                                   ("lab_camera_intrinsics",) if intrinsics else ())
            extra = points + (frames if step["type"] == "Collect" else ())
            step["keys"] = tuple(dict.fromkeys((*step["keys"], *extra)))


class CalibratedImageTransform:
    def __init__(self, original_type, **kwargs):
        from pointcept.datasets.transform import TRANSFORMS

        self.transform = TRANSFORMS.get(original_type)(**kwargs).transform

    def __call__(self, data):
        _, height, width, _ = data["image"].shape
        basis = np.array([[0., 0.], [width - 1., 0.], [0., height - 1.]], dtype=np.float32)
        images = []
        for camera, image in enumerate(data["image"]):
            current = data["image_mask"][:, camera]
            coords = np.concatenate((basis, data["image_coord"][current, camera]), axis=0)
            changed = self.transform(image=image, keypoints=coords)
            images.append(changed["image"])
            updated = np.asarray(changed["keypoints"], dtype=np.float32)
            origin, right, lower = updated[:3, :2]
            matrix = np.eye(3, dtype=np.float32)
            matrix[:2, :] = np.column_stack(((right - origin) / (width - 1),
                                            (lower - origin) / (height - 1), origin))
            intrinsic = data["lab_camera_intrinsics"][0, camera]
            data["lab_camera_intrinsics"][0, camera] = matrix @ intrinsic
            data["image_coord"][current, camera] = updated[3:, :2]
        data["image"] = np.stack(images)
        _, height, width, _ = data["image"].shape
        xy = data["image_coord"]
        data["image_mask"] &= ((xy[..., 0] >= 0) & (xy[..., 0] < width)
                               & (xy[..., 1] >= 0) & (xy[..., 1] < height))
        return data


def training_condition(distribution="mixed"):
    # PairedDataset seeds NumPy by (seed, epoch, row) in each worker.
    u = np.random.rand()
    if distribution == "se3_calibration":
        return ("clean" if u < .3 else "se3_train"), None
    if u < .5:
        return "clean", None
    if distribution == "alignment":
        return ("yaw_m3" if u < .75 else "yaw_p3"), None
    if u < .65:
        return np.random.choice(list(ALIGN)), None
    if u < .8:
        return np.random.choice(QUALITY), None
    k = np.random.randint(6)
    return "random_missing", tuple(np.random.choice(RING, k, replace=False))


def retained_indices(xyz, name, condition):
    if condition not in {"sparse", "dark_sparse"}:
        return slice(None)
    # Use the identical draw in the sparse and joint conditions, independent of training seed.
    rng = np.random.default_rng(zlib.crc32(name.encode("utf-8")))
    azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
    sector = (np.abs(azimuth) < np.pi / 3) & (np.linalg.norm(xyz, axis=1) >= 20.)
    keep = ~sector | (rng.random(len(xyz)) < .25)
    if len(keep) and not keep.any():
        keep[0] = True
    return np.flatnonzero(keep)


def corrupt_image(images, condition):
    if condition not in {"dark", "dark_sparse", "blur"}:
        return images
    import cv2
    result = images.copy()
    _, h, w, _ = result.shape
    for image in result:
        region = image[h // 4:3 * h // 4, w // 4:3 * w // 4]
        if condition == "blur":
            region[:] = cv2.GaussianBlur(region, (31, 31), 8)
        else:
            region[:] = (region.astype(np.float32) * .2).astype(region.dtype)
    return result


def camera_geometry(xyz, cameras, hw, condition, keep_names=None, *, calibration=False, intrinsics=False, neighbors=None):
    names = tuple(cameras)
    sizes = np.broadcast_to(np.asarray(hw), (len(names), 2))
    if np.any(sizes <= 0):
        raise ValueError("Expected positive image dimensions for every camera")
    if neighbors is None:
        neighbors = NUSCENES.neighbors if set(names) <= set(RING) else ()
    edges = {frozenset(pair) for pair in neighbors}
    yaw = np.deg2rad(ALIGN.get(condition, 0.))
    cs, sn = np.cos(yaw), np.sin(yaw)
    yaw_rotation = np.array([[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]])
    error_trans = np.array([.20 if condition == "tx_020" else 0., 0., 0.])
    uvs, depths, masks, axes, centers = [], [], [], [], []
    vectors, matrices, targets = [], [], []
    new_condition = condition in SE3_CONDITIONS or condition == "se3_train"
    if new_condition:
        from scipy.spatial.transform import Rotation
    for cam, (h, w) in zip(cameras.values(), sizes):
        rotation = np.asarray(cam["sensor2lidar_rotation"], dtype=np.float64)
        center = np.asarray(cam["sensor2lidar_translation"], dtype=np.float64)
        error_rot, translation = yaw_rotation, error_trans
        angle = np.array([0., yaw, 0.])
        if new_condition:
            values = (np.random.uniform(-1., 1., 6) * [3., 3., 3., .2, .2, .2]
                      if condition == "se3_train" else np.asarray(SE3_CONDITIONS[condition]))
            angle, translation = np.deg2rad(values[:3]), values[3:]
            error_rot = Rotation.from_rotvec(angle).as_matrix()
        q = ((xyz - center) @ rotation) @ error_rot.T + translation
        z = q[:, 2]
        intrinsic = np.asarray(cam["camera_intrinsics"])
        uvw = q @ intrinsic.T
        uv = np.divide(uvw[:, :2], uvw[:, 2:], out=np.zeros_like(uvw[:, :2]),
                       where=np.abs(uvw[:, 2:]) > 1e-8)
        uv = uv.astype(np.float32)
        valid = ((z > 1e-8) & np.isfinite(uv).all(1) & (uv[:, 0] >= 0)
                 & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h))
        uvs.append(uv)
        masks.append(valid)
        depths.append(z.astype(np.float32))
        axes.append(np.arctan2(rotation[1, 2], rotation[0, 2]))
        centers.append(center)
        if calibration or intrinsics:
            matrices.append(intrinsic.astype(np.float32))
        if calibration:
            vectors.append(q.astype(np.float32))
            targets.append(np.concatenate((-angle, -translation @ error_rot)).astype(np.float32))
    uv = np.stack(uvs, axis=1) if names else np.empty((len(xyz), 0, 2), np.float32)
    mask = np.stack(masks, axis=1) if names else np.empty((len(xyz), 0), bool)
    radius = np.square((uv + .5) / sizes[:, ::-1] - .5).sum(-1)
    primary = np.where(mask, radius, np.inf).argmin(1) if names else np.full(len(xyz), -1)
    allowed = MISSING.get(condition, names) if keep_names is None else keep_names
    keep = np.asarray([n in allowed for n in names], dtype=bool)
    pose = np.zeros((len(names), len(names), 4), dtype=np.float32)
    for i, src in enumerate(names):
        for j, dst in enumerate(names):
            adjacent = frozenset((src, dst)) in edges
            angle = axes[j] - axes[i]
            pose[i, j] = adjacent, np.sin(angle), np.cos(angle), np.linalg.norm(centers[j] - centers[i])
    output = dict(image_coord=uv, image_mask=mask, lab_depth=(np.stack(depths, axis=1) if names else uv[..., 0]),
                  lab_primary=primary, lab_keep=keep[None], lab_pose=pose[None])
    if calibration or intrinsics:
        output["lab_camera_intrinsics"] = np.asarray(matrices, dtype=np.float32).reshape(1, len(names), 3, 3)
    if calibration:
        output.update(lab_camera_xyz=(np.stack(vectors, axis=1) if names else np.empty((len(xyz), 0, 3), np.float32)),
                      lab_calib_target=np.asarray(targets, dtype=np.float32).reshape(1, -1, 6))
    return output


def prepare_frame(raw, cameras, condition, keep_names=None, *, calibration=False, intrinsics=False, neighbors=None,
                  output_hw=None, point_range=False):
    selected = retained_indices(raw["coord"], str(raw["name"]), condition)
    frame = {k: raw[k][selected] for k in ("coord", "strength", "segment")}
    frame["name"] = raw["name"]
    if point_range:
        frame["lab_sensor_coord"] = frame["coord"].copy()
    images = raw["image"]
    if len(images) != len(cameras):
        raise ValueError("RGB input and calibration must have the same camera order and count")
    if output_hw is None:
        if not isinstance(images, np.ndarray) or images.ndim != 4:
            raise ValueError("Per-camera native sizes require an explicit network input size")
        geometry = camera_geometry(frame["coord"], cameras, images.shape[1:3], condition, keep_names,
                                   calibration=calibration, intrinsics=intrinsics, neighbors=neighbors)
    else:
        from PIL import Image

        h, w = output_hw
        if min(h, w) <= 0:
            raise ValueError("Expected positive network image dimensions")
        sizes = np.asarray([img.shape[:2] for img in images]).reshape(-1, 2)
        geometry = camera_geometry(frame["coord"], cameras, sizes, condition, keep_names,
                                   calibration=calibration, intrinsics=intrinsics, neighbors=neighbors)
        scale = np.asarray([w, h], dtype=np.float32) / sizes[:, ::-1]
        geometry["image_coord"] = (geometry["image_coord"] * scale).astype(np.float32)
        if calibration or intrinsics:
            geometry["lab_camera_intrinsics"][0, :, :2, :] *= scale[..., None]
        images = (np.stack([np.asarray(Image.fromarray(img).resize((w, h), Image.Resampling.BILINEAR))
                            for img in images]) if cameras else np.empty((0, h, w, 3), dtype=np.uint8))
    frame["image"] = corrupt_image(images, condition)
    frame.update(geometry)
    frame["lab_depth_ok"] = np.array([condition not in ALIGN and condition not in SE3_CONDITIONS
                                     and condition != "se3_train"], dtype=bool)
    return frame


class ProposalReader:
    """Keep upstream raw reads/cache usable with spawn and ordered eval prefetch."""
    def __init__(self, dataset, condition, cached=None, training_distribution="mixed", *, calibration=False,
                 intrinsics=False, point_range=False):
        self.dataset = dataset
        self.reader = cached if cached is not None else partial(type(dataset).get_data, dataset)
        self.condition = condition
        self.training_distribution = training_distribution
        self.calibration = calibration
        self.intrinsics = intrinsics
        self.point_range = point_range

    def __call__(self, index):
        raw = self.reader(index)
        info = self.dataset.data_list[index % len(self.dataset.data_list)]
        condition, keep = (training_condition(self.training_distribution) if self.condition == "train"
                           else (self.condition, None))
        return prepare_frame(raw, info["cams"], condition, keep, calibration=self.calibration,
                             intrinsics=self.intrinsics, point_range=self.point_range)


def route_groups(geometry):
    mask = geometry["image_mask"] & geometry["lab_keep"]
    if not mask.shape[1]:
        empty = np.zeros(len(mask), dtype=bool)
        return {"primary": empty, "neighbor_only": empty, "fallback": ~empty,
                "other_current_only": empty, "no_current_view": ~empty}
    primary = geometry["lab_primary"]
    direct = mask[np.arange(len(mask)), primary]
    adjacent = geometry["lab_pose"][0, primary, :, 0].astype(bool)
    neighbor = ~direct & (mask & adjacent).any(1)
    fallback = ~(direct | neighbor)
    any_current = mask.any(axis=1)
    # Preserve the historical restricted router group and expose its two distinct cases.
    return {"primary": direct, "neighbor_only": neighbor, "fallback": fallback,
            "other_current_only": fallback & any_current, "no_current_view": ~any_current}
