"""Frame-local V3 input policies, applied before augmentation and Mix3D."""
import functools
import multiprocessing as mp

import numpy as np

from .conditions.point_conditions import CameraDropoutPolicy
from .masks import CAMERA_ORDER, camera_permutation
from .condition_data import condition_names


def _raw_reader(dataset):
    reader = dataset.get_data
    if getattr(reader, "__self__", None) is dataset:
        return functools.partial(reader.__func__, dataset)
    return reader


class TrainingCameraReader:
    def __init__(self, dataset, protocol, *, training):
        self.dataset = dataset
        self.reader = _raw_reader(dataset)
        self.training = bool(training)
        v3 = protocol["v3"]
        self.front = v3["train_view"] == "only_front"
        self.dropout = CameraDropoutPolicy("F07a" in condition_names(protocol), seed=v3["seed"])
        # Persistent spawned workers must see the same epoch as the sampler.
        self.epoch = mp.get_context("spawn").Value("q", 0) if self.training and self.dropout.enabled else None

    def set_epoch(self, epoch):
        if self.epoch is not None:
            self.epoch.value = int(epoch)

    def __call__(self, index):
        frame = self.reader(index)
        meta = self.dataset.data_list[index % len(self.dataset.data_list)]
        names = tuple(meta["cams"])
        camera_permutation(names)
        allowed = [not self.front or name == "CAM_FRONT" for name in CAMERA_ORDER]
        key = (meta.get("token"), meta.get("lidar_token", frame.get("name")))
        keep = self.dropout.keep_mask(self.epoch.value if self.epoch is not None else 0, [key],
                                      training=self.training, allowed_views=allowed)[0].numpy()
        keep = np.array([keep[CAMERA_ORDER.index(name)] for name in names], dtype=bool)
        # Retain tensor slots for upstream, but unused cameras provide neither pixels nor point writes.
        image = blank_camera_pixels(frame["image"], keep)
        mask = np.asarray(frame["image_mask"], dtype=bool)
        if mask.ndim != 2 or mask.shape[1] != len(keep):
            raise ValueError("Point image_mask must align with the six named camera slots")
        return dict(frame, image=image, image_mask=mask & keep[None, :])


def blank_camera_pixels(image, keep):
    """Zero pixels for disabled cameras without changing retained-camera pixels or slots."""
    image = np.asarray(image)
    keep = np.asarray(keep, dtype=bool)
    if keep.shape != (len(CAMERA_ORDER),) or image.ndim != 4 or image.shape[0] != len(keep):
        raise ValueError("Image tensor and keep vector must align with six camera slots")
    if keep.all():
        return image
    image = image.copy()
    image[~keep] = 0
    return image


def configure_dataset(dataset, protocol, *, training):
    v3 = protocol.get("v3") or {}
    if v3.get("enabled") and (v3.get("train_view") == "only_front" or "F07a" in condition_names(protocol)):
        dataset.get_data = TrainingCameraReader(dataset, protocol, training=training)
    if v3.get("enabled"):
        from .condition_data import prepare_dataset

        prepare_dataset(dataset, protocol)
    return dataset


def configure_evaluation_dataset(dataset, protocol, condition, *, pipeline, tta=1):
    """Apply the permanent-front contract and the same pixel policy to formal evaluation."""
    v3 = protocol.get("v3") or {}
    front = bool(v3.get("enabled") and v3.get("train_view") == "only_front")
    if front and (condition not in {"only_front", "none"} or (int(tta) == 10 and condition != "only_front")):
        raise ValueError("Permanent front evaluation allows only_front/none; TTA10 is only_front")
    blank = front or bool(v3.get("enabled") and "F07a" in condition_names(protocol))
    dataset = pipeline.condition_dataset(dataset, condition, blank_images=blank)
    if v3.get("enabled"):
        from .condition_data import prepare_dataset

        prepare_dataset(dataset, protocol, evaluation=True)
    return dataset


def set_epoch(dataset, epoch):
    reader = dataset.get_data
    if hasattr(reader, "set_epoch"):
        reader.set_epoch(epoch)
