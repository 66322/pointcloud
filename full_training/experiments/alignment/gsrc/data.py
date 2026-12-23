"""GSRC data / metadata / prefetch layer (CPU only, upstream-wired).

This module is the single data entry point shared by GSRC ``train``, ``evaluate`` and the
zero-training probe.  It does **not** reimplement the DITR dataset or its augmentations:
it wraps an upstream-built ``NuScenesDataset`` (``build_dataset(cfg.data.train|val|test)``)
in place, keeps the upstream transform objects, order and RNG draws, and only adds

1. :class:`GsrsFrameReader` -- replaces ``dataset.get_data``.  It returns the upstream raw
   dict, optionally with a geometry/pixel stress or per-camera J perturbation applied in
   raw/native pixel space (only ``image_coord`` / ``image_mask`` are rewritten), applies
   the camera condition (``clean`` / ``only_front`` / ``none``) as a keep mask, and attaches
   the private raw extras consumed by the custom depth transform.  For ``test_mode`` it
   also snapshots ``frame["gsrc_meta"]`` (see :meth:`GsrsFrameReader.snapshot`).
2. :class:`GsrsDepthTransform` -- inserted immediately before the first upstream
   ``GridSample`` in ``dataset.transform.transforms``.  It detects each camera's horizontal
   flip from the transformed ``image_coord`` (``ImageResize`` x' = x*W'/W, then
   ``ImageRandomHorizontalFlip`` x' = (W-1)-x), builds per-camera top-2 independent depth
   maps at 378x672 from **all** raw returns (``geometry.build_top2_depth``) and the network
   intrinsics (``geometry.network_intrinsics``), and attaches ``gsrc_cam_z`` /
   ``gsrc_original_id`` (per point) and ``gsrc_intrinsics`` / ``gsrc_depth_min`` /
   ``gsrc_depth_src`` (leading batch dim 1).  The upstream ``GridSample`` then subsets the
   per-point GSRC keys together with ``image_coord`` / ``image_mask``.
3. :func:`make_raw_prefetch` -- reuses ``pointcloud_lab.data_pipeline.OrderedRawReader`` so
   only the *upstream raw* ``get_data`` runs in I/O threads (rank-stride and resume index
   lists are supported through an explicit global-index order).
4. :func:`iter_prepared` -- ordered iterator over frames with optional CPU prefetch through
   ``pointcloud_lab.data_pipeline.OrderedFramePrefetch`` (single producer; first item
   synchronous).  It never consumes the global Torch RNG.

Upstream facts this file is wired against (``ditr_repo/pointcept/datasets``)
---------------------------------------------------------------------------
* ``NuScenesDataset.get_data``: ``points_cam = coord @ inv(cam2points)[:3,:3].T +
  inv(cam2points)[:3,3]`` (reproduced by ``geometry.upstream_camera_xyz``), mask = positive
  depth & inside the **native** image, ``image_coord`` is native-resolution ``(N, CAM, 2)``
  in the raw ``data_list[i]["cams"]`` column order, ``image`` is ``(CAM, H, W, 3)``.
* ``_ImageTransform`` (``ImageResize`` / ``ImageRandomHorizontalFlip``): albumentations
  keypoints are applied per camera, only where ``image_mask`` is true, and the mask is
  re-bounded afterwards.  ``ImageRandomHorizontalFlip(p=0.5)`` flips **each camera
  independently**; the horizontal flip mirrors keypoints as ``x' = (W-1) - x``.
* Train/val transform order (``configs/nuscenes/semseg-pt-v3m1-0-image.py``):
  ``ImageResize -> ... -> ImageRandomHorizontalFlip -> ... -> point augs -> GridSample
  (mode="train") -> ToTensor -> Collect``.  Test: ``ImageResize -> Copy -> GridSample
  (mode="train", grid 0.025, return_inverse=True)`` in ``dataset.transform``, then per-TTA
  ``aug_transform``, ``test_voxelize`` (``GridSample mode="test"``), ``post_transform``
  (``ImageNormalize -> ToTensor -> Collect``).
* ``Collect`` only copies the keys listed in ``keys``; ``GridSample`` only subsets the keys
  listed in its ``keys``.  This module therefore appends ``gsrc_cam_z`` and
  ``gsrc_original_id`` to every ``GridSample.keys`` it owns and all five
  ``GSRC_BATCH_KEYS`` to every ``Collect.keys`` (train/val ``Collect`` and the eval
  ``post_transform`` ``Collect``).  The depth / intrinsics tensors already carry their
  leading batch dim and are intentionally **not** GridSample keys (they are passed through
  by reference and later converted by ``ToTensor``).

Coordinate conventions
----------------------
* Points: raw upstream lidar/ego XYZ exactly as returned by ``get_data`` (``coord`` is
  untouched by GSRC; stress/J never moves a point).  ``strength`` is split out upstream.
* ``gsrc_cam_z[:, cam]``: camera-frame optical z of the raw return under the actual
  geometry (clean, stressed, or J-perturbed for that camera).  Raw camera column order.
* ``image_coord`` / ``gsrc_intrinsics``: model pixels at 378x672 after ``ImageResize`` and
  the per-camera flip; intrinsics mirror ``cx = (672 - 1) - cx`` for flipped cameras.
* ``gsrc_depth_min/src[..., 0/1]``: top-1 / top-2 depth per 378x672 pixel from distinct raw
  returns (including unlabelled ones) whose **transformed** ``image_coord`` is inside the
  pixel and whose transformed ``image_mask`` is true (i.e. after condition keep).  Missing
  pixels are ``inf`` (min) / ``-1`` (src).
* ``gsrc_original_id``: row index into the raw, unvoxelized upstream return array
  (``np.arange(N_raw)`` for every raw return, labelled or not).

Deliberate non-goals / limits
-----------------------------
* No edit of upstream files and no import of ``pointcept`` / ``torch`` / ``albumentations``
  at module import time: only NumPy, the stdlib, ``geometry`` and ``protocol`` are needed;
  ``pointcloud_lab.data_pipeline`` is imported lazily.  Torch tensors appear only because
  the upstream ``ToTensor`` turns the attached NumPy arrays into tensors.
* Supported upstream image transforms before the first ``GridSample``: ``ImageResize``
  (to 378x672) and optionally ``ImageRandomHorizontalFlip``.  Any other image transform
  after the first ``GridSample`` / inside TTA ``aug_transform`` pipelines, or a non-None
  ``test_cfg.crop``, raises ``NotImplementedError`` instead of silently misaligning.
* Test-time TTA pipelines must be point-only (``RandomScale`` / ``RandomFlip``), as in
  the DITR protocol.  ``deepcopy`` in ``prepare_test_data`` copies the depth tensors per
  TTA pipeline; ``GSRC_TTA = 1`` keeps that cost at one copy per frame.
* ``GsrsFrameReader`` keeps V3-compatible last-frame attributes (``original``, ``raw6``,
  ``origin_legal_views`` ...) for direct inspection, but **prefetched consumers must use
  ``item["meta"]`` / ``frame["gsrc_meta"]``**: those are per-frame snapshots and are not
  overwritten when the single producer moves on to the next frame.
"""
from __future__ import annotations

import copy
import functools
import inspect
import sys
import time
from collections.abc import Mapping

import numpy as np

from . import geometry as G
from .protocol import (CAMERA_ORDER, CONDITION_SPECS, FRONT_CAMERA, IMAGE_H, IMAGE_W,
                       REPO_ROOT, ROOT, VIEWS)

__all__ = [
    "GSRC_BATCH_KEYS", "GSRC_POINT_KEYS", "EpochBox", "Jitter", "make_jitter",
    "make_raw_prefetch", "configure_dataset", "iter_prepared", "gsrc_keys_present",
    "camera_pose", "normalize_stress",
    "depth_buffer_bytes_per_frame", "estimate_train_prefetch_host_bytes",
    "GsrsDatasetView", "GsrsFrameReader", "GsrsDepthTransform",
]

#: Keys that end up in every train/val sample and every eval fragment (after ToTensor).
GSRC_BATCH_KEYS = ("gsrc_cam_z", "gsrc_original_id", "gsrc_intrinsics",
                   "gsrc_depth_min", "gsrc_depth_src")
#: Per-point keys that upstream ``GridSample`` may subset together with image_coord/mask.
GSRC_POINT_KEYS = ("gsrc_cam_z", "gsrc_original_id")
#: Private key used by the reader to hand raw extras to the depth transform.
GSRC_RAW_KEY = "_gsrc_raw"

CAMERA_CONDITIONS = ("clean", "only_front", "none")
NETWORK_HW = (int(IMAGE_H), int(IMAGE_W))
_MISSING = object()
_FLIP_TOL_PX = 0.05          # max |transformed uv - Resize[/Flip](raw native uv)|
_UNSET = object()


def depth_buffer_bytes_per_frame(*, views=VIEWS, height=IMAGE_H, width=IMAGE_W):
    """Bytes of the per-frame gsrc_depth_min (fp32) + gsrc_depth_src (int64) tensors."""
    return int(views) * 2 * int(height) * int(width) * (4 + 8)


def estimate_train_prefetch_host_bytes(*, workers=16, prefetch_factor=2, batch_size=12):
    """Worst-case host memory for depth tensors held in worker prefetch queues.

    Each worker may hold ``prefetch_factor`` batches of ``batch_size`` frames.  This
    estimate covers only the depth map tensors (not images/points/collate copies) and
    is intended as a preflight warning; measure real RAM before trusting deep prefetch.
    """
    workers, prefetch_factor, batch_size = int(workers), int(prefetch_factor), int(batch_size)
    if workers <= 0:
        return 0
    return workers * max(1, prefetch_factor) * batch_size * depth_buffer_bytes_per_frame()


# =========================================================================== small helpers
def _copy_stress(stress):
    if stress is None:
        return None
    return {key: stress[key] for key in stress}


def normalize_stress(stress):
    """Return the canonical non-zero stress dict, or ``None`` for the exact clean path.

    ``None``, ``{"kind": "clean"}`` (what ``geometry.j_perturbation`` returns for the 50%
    clean J draws), zero yaw, zero translation and zero pixel shift all normalise to
    ``None`` so the clean path stays bitwise identical to upstream.
    """
    if stress is None:
        return None
    if not isinstance(stress, Mapping):
        raise TypeError(f"GSRC stress must be a mapping or None, got {type(stress).__name__}")
    kind = stress.get("kind")
    if kind in (None, "", "clean", "none", "identity"):
        return None
    if kind == "yaw":
        degrees = float(stress.get("degrees", 0.0))
        if not np.isfinite(degrees):
            raise ValueError(f"yaw stress degrees must be finite, got {degrees!r}")
        if degrees == 0.0:
            return None
        return {"kind": "yaw", "degrees": degrees}
    if kind == "translation":
        dx = float(stress.get("camera_x_m", 0.0))
        if not np.isfinite(dx):
            raise ValueError(f"translation stress camera_x_m must be finite, got {dx!r}")
        if dx == 0.0:
            return None
        return {"kind": "translation", "camera_x_m": dx}
    if kind == "pixel_shift":
        du = float(stress.get("du", 0.0))
        dv = float(stress.get("dv", 0.0))
        if not (np.isfinite(du) and np.isfinite(dv)):
            raise ValueError(f"pixel shift must be finite, got du={du!r} dv={dv!r}")
        if du == 0.0 and dv == 0.0:
            return None
        return {"kind": "pixel_shift", "du": du, "dv": dv}
    raise ValueError(f"unsupported GSRC stress kind: {stress!r}")


def _resolve_condition(condition, stress):
    """``condition`` -> (condition name, camera_condition, effective normalised stress)."""
    name = str(condition)
    if name not in CONDITION_SPECS:
        raise ValueError(f"unknown GSRC condition {condition!r}; expected one of "
                         f"{tuple(CONDITION_SPECS)}")
    spec = CONDITION_SPECS[name]
    camera_condition = str(spec["camera_condition"])
    if camera_condition not in CAMERA_CONDITIONS:
        raise ValueError(f"unsupported camera condition {camera_condition!r}")
    base = spec["stress"] if stress is None else stress
    return name, camera_condition, normalize_stress(base)


def _keep_masks(camera_condition, names):
    """Raw-order and canonical CAMERA_ORDER keep masks for a camera condition."""
    if camera_condition == "clean":
        chosen = set(CAMERA_ORDER)
    elif camera_condition == "only_front":
        chosen = {FRONT_CAMERA}
    elif camera_condition == "none":
        chosen = set()
    else:  # pragma: no cover - validated earlier
        raise ValueError(f"unsupported camera condition {camera_condition!r}")
    if camera_condition == "only_front" and FRONT_CAMERA not in names:
        raise ValueError(f"condition only_front requires {FRONT_CAMERA}, frame cams = {names}")
    keep_raw = np.array([name in chosen for name in names], dtype=bool)
    keep_canon = np.array([name in chosen for name in CAMERA_ORDER], dtype=bool)
    return keep_raw, keep_canon


class EpochBox:
    """Tiny picklable epoch holder (``.value``) for J training.

    With spawn DataLoader workers the box is snapshotted when a worker starts; with
    ``persistent_workers=True`` the workers keep the epoch they were spawned with, so either
    rebuild the loader per epoch or run J training with ``workers=0`` /
    :func:`iter_prepared` (the single producer reads ``.value`` every frame).
    """

    def __init__(self, value=0):
        self.value = int(value)

    def get(self):
        return int(self.value)

    def set(self, value):
        self.value = int(value)

    def __int__(self):
        return int(self.value)

    def __repr__(self):
        return f"EpochBox(value={self.value})"


def _epoch_of(epoch_box):
    if epoch_box is None:
        return 0
    if isinstance(epoch_box, (int, np.integer)):
        return int(epoch_box)
    if hasattr(epoch_box, "value"):
        return int(epoch_box.value)
    getter = getattr(epoch_box, "get", None)
    if callable(getter):
        try:
            return int(getter())
        except TypeError:
            pass
    if callable(epoch_box):
        return int(epoch_box())
    if isinstance(epoch_box, Mapping):
        for key in ("value", "epoch"):
            if key in epoch_box:
                return int(epoch_box[key])
    if isinstance(epoch_box, (list, tuple)) and epoch_box:
        return int(epoch_box[0])
    raise TypeError(f"cannot read an epoch from epoch_box={epoch_box!r}")


class Jitter:
    """Picklable J perturbation callable for B0-J / D5-J.

    ``(index, frame_key, camera_name, epoch) -> stress`` via
    ``geometry.j_perturbation(seed, epoch, frame_key, camera_name)``.  ``frame_key`` is the
    raw frame name (lidar token); ``index`` is accepted for API symmetry but not used, so
    the perturbation depends only on (seed, epoch, frame identity, camera) and B0-J / D5-J
    draw identical perturbations for the same seed.
    """

    def __init__(self, seed):
        self.seed = int(seed)

    def __call__(self, index, frame_key, camera_name, epoch):
        return G.j_perturbation(self.seed, int(epoch), frame_key, str(camera_name))

    def stress(self, index, frame_key, camera_name, epoch):
        return self(index, frame_key, camera_name, epoch)

    def __repr__(self):
        return f"Jitter(seed={self.seed})"


def make_jitter(seed):
    """Return a picklable J callable for ``configure_dataset(..., jitter=make_jitter(seed))``."""
    return Jitter(seed)


def _resolve_jitter(jitter):
    if jitter is None:
        return None
    if callable(jitter):
        return jitter
    for attr in ("stress", "get_stress", "perturbation", "get"):
        candidate = getattr(jitter, attr, None)
        if callable(candidate):
            return candidate
    raise TypeError("jitter must be callable (index, frame_key, camera_name, epoch) or an "
                    "object exposing .stress(...)")


def camera_pose(view_or_dataset, index, raw=None):
    """Public per-camera calibration helper (raw camera column order, native pixels).

    The upstream ``NuScenesDataset.get_data`` dict contains only ``coord/strength/
    segment/name/image/image_coord/image_mask``; camera calibration lives in
    ``dataset.data_list[index % len]["cams"]`` keyed by camera name.  This helper returns
    it in the exact raw column order used by ``image_coord`` / ``gsrc_cam_z`` /
    ``gsrc_intrinsics`` / ``clean_uv`` / ``clean_intrinsics``::

        {"camera_names": (name_0, ..., name_5),          # raw order
         "intrinsics": (6,3,3) float64 K_native,         # cam["camera_intrinsics"]
         "rotation":   (6,3,3) float64 R,                # sensor2lidar_rotation: x_ego = R @ x_cam + t
         "translation":(6,3)   float64 t,                # sensor2lidar_translation (camera centre)
         "native_hw": (H0, W0) or None}                  # only if ``raw`` (raw get_data dict) is given

    ``geometry.perturb_project(points, R, t, K, hw, stress)`` with ``points`` =
    ``meta["origin_coord"]`` (raw lidar/ego XYZ), ``R``/``t`` from here for camera ``cam``
    (or ``geometry.perturb_camera_xyz`` + ``geometry.project_camera_xyz``) is the same
    affine camera used by the reader; ``hw`` may be ``(H0, W0)`` with native ``K`` followed
    by ``geometry.resize_uv(..., native_hw)``, or ``(378, 672)`` with the network matrix
    ``[[fx,0,cx],[0,fy,cy],[0,0,1]]`` built from ``meta["clean_intrinsics"][cam]`` (float32,
    unflipped).  ``stress=None`` / zero reproduces the clean projection up to float64
    rounding (the native UV is the upstream ``points2image`` result verbatim; see module
    docstring).
    """
    dataset = view_or_dataset
    if isinstance(view_or_dataset, GsrsDatasetView):
        dataset = view_or_dataset.dataset
    elif not hasattr(view_or_dataset, "data_list") and hasattr(view_or_dataset, "_dataset"):
        dataset = view_or_dataset._dataset
    names, intrinsics, rotations, translations = _camera_meta(dataset, int(index))
    out = {
        "camera_names": tuple(names),
        "intrinsics": intrinsics,
        "rotation": rotations,
        "translation": translations,
        "native_hw": None,
    }
    if raw is not None:
        out["native_hw"] = _native_hw(raw["image"])
    return out


# =========================================================================== path / pipeline import
def _ensure_paths():
    """Append full_training and repo root to sys.path if missing (never shadow earlier entries)."""
    for path in (str(REPO_ROOT), str(ROOT)):
        if path not in sys.path:
            sys.path.append(path)


def _pipeline_classes():
    _ensure_paths()
    try:
        from pointcloud_lab.data_pipeline import OrderedFramePrefetch, OrderedRawReader
    except Exception as error:  # pragma: no cover - environment problem
        raise ImportError("GSRC prefetch needs pointcloud_lab.data_pipeline from the repo "
                          f"root {REPO_ROOT}: {error}") from error
    return OrderedRawReader, OrderedFramePrefetch


# =========================================================================== raw prefetch
class _RawPrefetch:
    """Handle returned by :func:`make_raw_prefetch` (``.fetch`` / ``.close`` / ``__call__``)."""

    def __init__(self, raw_get_data, global_indices, workers):
        self.raw_get_data = raw_get_data
        self.global_indices = [int(index) for index in global_indices]
        self.workers = int(workers)
        self._closed = False
        self._next = 0
        self._reader = None
        self._read_local = None
        if self.workers > 0 and self.global_indices:
            OrderedRawReader, _ = _pipeline_classes()
            indices = self.global_indices
            getter = self.raw_get_data
            self._read_local = lambda local: getter(indices[local])  # noqa: E731
            self._reader = OrderedRawReader(self._read_local, len(indices), self.workers)

    @property
    def closed(self):
        return self._closed

    def fetch(self, global_index):
        """Return the upstream raw dict for ``global_index`` (sequential in global_indices)."""
        if self._closed:
            raise RuntimeError("raw prefetch is closed")
        index = int(global_index)
        if self._reader is None:
            # workers <= 0: synchronous passthrough (still a valid .fetch/.close handle).
            return self.raw_get_data(index)
        ordinal = self._next
        if ordinal >= len(self.global_indices) or self.global_indices[ordinal] != index:
            expected = (self.global_indices[ordinal] if ordinal < len(self.global_indices)
                        else "<end>")
            raise ValueError("raw prefetch fetch() must be called in the order of "
                             f"global_indices: ordinal {ordinal} expects {expected}, got {index}")
        self._next += 1
        return self._reader(ordinal)

    def __call__(self, global_index):
        return self.fetch(global_index)

    def close(self):
        if self._closed:
            return
        self._closed = True
        reader, self._reader = self._reader, None
        if reader is not None:
            reader.close()


def make_raw_prefetch(raw_get_data, global_indices, workers=2):
    """Parallel raw ``get_data`` prefetch over an explicit list of global indices.

    Parameters
    ----------
    raw_get_data : callable(global_index) -> raw dict
        The **original upstream** ``get_data`` (upstream raw read + clean native projection
        only).  Capture ``dataset.get_data`` before :func:`configure_dataset`, or use
        ``view.get_data.raw_get_data`` / ``view.raw_get_data`` afterwards.  Passing an
        already wrapped ``GsrsFrameReader`` is rejected (it would recurse).
    global_indices : sequence of int
        Global dataset indices in the exact order ``.fetch`` will be called: a rank-stride
        list (``range(rank, total, world_size)``), a resume slice (``indices[resume:]``) or
        any other ordered subset.  Local ordinals ``0..len-1`` are mapped to these globals
        and handed to ``OrderedRawReader``; nothing is reordered or de-duplicated silently.
    workers : int
        Number of raw I/O threads (``OrderedRawReader`` requires >= 1).  ``workers <= 0``
        returns a synchronous passthrough handle with the same ``.fetch`` / ``.close`` API.

    Only the upstream raw ``get_data`` runs in the ``raw-io*`` threads; stress projections,
    metadata, top-2 depth maps and all upstream transforms run in the caller/producer
    thread that calls ``.fetch`` / ``view[index]``.
    """
    if isinstance(raw_get_data, GsrsFrameReader) or isinstance(
            getattr(raw_get_data, "__self__", None), GsrsFrameReader):
        raise ValueError("raw_get_data is already a GsrsFrameReader; pass the original "
                         "upstream get_data (view.get_data.raw_get_data) instead")
    if not callable(raw_get_data):
        raise TypeError("raw_get_data must be callable")
    return _RawPrefetch(raw_get_data, global_indices, workers)


def _fetch_raw(source, index):
    fetch = getattr(source, "fetch", None)
    if callable(fetch):
        return fetch(index)
    return source(index)


# =========================================================================== reader
def _spawn_safe_reader(dataset, reader):
    """Keep the original raw get_data callable usable after replacing ``dataset.get_data``."""
    if getattr(reader, "__self__", None) is dataset and hasattr(reader, "__func__"):
        return functools.partial(reader.__func__, dataset)
    return reader


def _native_hw(image):
    shape = getattr(image, "shape", None)
    if shape is None or len(shape) not in (3, 4):
        raise ValueError(f"raw image must be (CAM,H,W,3) or (CAM,C,H,W), got shape {shape}")
    if len(shape) == 4 and shape[-1] == 3:
        return int(shape[-3]), int(shape[-2])
    if len(shape) == 4 and shape[1] in (1, 3):
        return int(shape[-2]), int(shape[-1])
    raise ValueError(f"cannot infer native H,W from raw image shape {tuple(shape)}")


def _camera_meta(dataset, index):
    """Return ``(names, cams, meta)`` for a frame: names in the raw data_list column order."""
    data_list = getattr(dataset, "data_list", None)
    if not data_list:
        raise ValueError("upstream dataset has no data_list; cannot read camera calibration")
    meta = data_list[int(index) % len(data_list)]
    cams = meta.get("cams") if isinstance(meta, Mapping) else None
    if cams is None:
        raise ValueError(f"data_list[{int(index) % len(data_list)}] has no 'cams' metadata")
    if isinstance(cams, Mapping):
        names = tuple(str(name) for name in cams.keys())
        lookup = {name: cams[name] for name in names}
    else:
        names = tuple(str(cam.get("camera_name", cam.get("name"))) for cam in cams)
        lookup = {name: cam for name, cam in zip(names, cams)}
    if len(names) != VIEWS or len(set(names)) != VIEWS or set(names) != set(CAMERA_ORDER):
        raise ValueError("raw camera columns must be the six named nuScenes cameras, got "
                         f"{names}; expected a permutation of {CAMERA_ORDER}")
    intrinsics, rotations, translations = [], [], []
    for name in names:
        cam = lookup[name]
        k = np.asarray(cam["camera_intrinsics"], dtype=np.float64)
        rotation = np.asarray(cam["sensor2lidar_rotation"], dtype=np.float64)
        translation = np.asarray(cam["sensor2lidar_translation"], dtype=np.float64).reshape(-1)
        if k.shape != (3, 3) or rotation.shape != (3, 3) or translation.shape != (3,):
            raise ValueError(f"camera {name} calibration shapes invalid: K={k.shape} "
                             f"R={rotation.shape} t={translation.shape}")
        intrinsics.append(k)
        rotations.append(rotation)
        translations.append(translation)
    return names, np.stack(intrinsics, axis=0), np.stack(rotations, axis=0), np.stack(translations, axis=0)


def _detect_horizontal_flip(raw_native_uv, transformed_uv, transformed_mask, native_hw,
                            network_hw, camera_name):
    """Detect Resize / Resize+HorizontalFlip per camera from raw native UV vs transformed UV.

    Mirrors albumentations 1.4.21 keypoint math used by upstream ``_ImageTransform``:
    Resize ``(u',v') = (u*W'/W, v*H'/H)``, HorizontalFlip ``u' = (W'-1) - u``.  A camera
    with no visible transformed point cannot be inferred from coordinates and is reported
    as unflipped (its depth map is empty and no point can select it as a used view).
    """
    mask = np.asarray(transformed_mask, dtype=bool)
    if not mask.any():
        return False
    native_h, native_w = float(native_hw[0]), float(native_hw[1])
    net_h, net_w = float(network_hw[0]), float(network_hw[1])
    raw = np.asarray(raw_native_uv, dtype=np.float64)
    scale = np.array([net_w / native_w, net_h / native_h], dtype=np.float64)
    base = raw * scale
    transformed = np.asarray(transformed_uv, dtype=np.float64)
    t = transformed[mask]
    b = base[mask]
    finite = np.isfinite(t).all(axis=1) & np.isfinite(b).all(axis=1)
    if not finite.any():
        return False
    t, b = t[finite], b[finite]
    flipped = b.copy()
    flipped[:, 0] = (net_w - 1.0) - b[:, 0]
    err_normal = float(np.max(np.abs(t - b)))
    err_flipped = float(np.max(np.abs(t - flipped)))
    if min(err_normal, err_flipped) > _FLIP_TOL_PX:
        raise ValueError(
            f"GSRC cannot reconcile transformed image_coord for camera {camera_name}: "
            f"max error vs Resize-only = {err_normal:.4g}px, vs Resize+HorizontalFlip = "
            f"{err_flipped:.4g}px (tolerance {_FLIP_TOL_PX}px).  Supported upstream image "
            "transforms before the depth transform are ImageResize(378,672) and optionally "
            "ImageRandomHorizontalFlip.")
    return bool(err_flipped < err_normal)


class GsrsFrameReader:
    """Replacement for ``dataset.get_data`` carrying GSRC stress/condition/metadata.

    The call returns the upstream raw dict (``coord``, ``strength``, ``segment``, ``name``,
    ``image`` untouched) with ``image_coord`` / ``image_mask`` rewritten only when a
    non-zero stress / J perturbation is active and the condition keep mask applied to
    ``image_mask``.  Raw extras for the depth transform are attached under
    ``GSRC_RAW_KEY`` and popped by :class:`GsrsDepthTransform`.

    Attributes after each call mirror the V3 ``NamedCameraReader`` for direct inspection:
    ``original`` ``(coord copy, conditioned/stressed mask.any(-1), labels copy)``,
    ``camera_names`` (raw order), ``raw6`` / ``clean_raw6`` (canonical clean raw mask),
    ``origin_available``, ``origin_legal_views`` (canonical), ``origin_coord``,
    ``origin_labels``, ``origin_index``, ``origin_identity``, ``origin_meta``.
    Under prefetch these are overwritten by the next frame; use :meth:`snapshot` (test) or
    ``frame["gsrc_meta"]`` instead.
    """

    def __init__(self, dataset, original_get_data, *, condition="clean",
                 camera_condition="clean", stress=None, jitter=None, epoch_box=None,
                 raw_fetch=None, want_meta=False):
        self.dataset = dataset
        self.raw_get_data = _spawn_safe_reader(dataset, original_get_data)
        self.condition = str(condition)
        self.camera_condition = str(camera_condition)
        self.stress = _copy_stress(stress)
        # Accept a callable (index, frame_key, camera_name, epoch) or an object exposing
        # .stress(...) / .get_stress(...) / .perturbation(...) / .get(...).
        self.jitter = _resolve_jitter(jitter)
        self.epoch_box = epoch_box
        self.raw_fetch = raw_fetch
        self.want_meta = bool(want_meta)
        self._last_meta = None
        self._last_index = None
        self._last_stresses = None
        self.original = None
        self.raw6 = None
        self.clean_raw6 = None
        self.camera_names = None
        self.origin_available = None
        self.origin_legal_views = None
        self.origin_legal_bounds_checked = None
        self.origin_coord = None
        self.origin_labels = None
        self.origin_index = None
        self.origin_identity = None
        self.origin_meta = None

    # -- pickling: the thread-pool raw prefetch handle only lives in its owning process.
    def __getstate__(self):
        state = self.__dict__.copy()
        state["raw_fetch"] = None
        state["_last_meta"] = None
        for name in ("original", "raw6", "clean_raw6", "camera_names", "origin_available",
                     "origin_legal_views", "origin_coord", "origin_labels", "origin_index",
                     "origin_identity", "origin_meta", "_last_index", "_last_stresses"):
            state[name] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def _fetch(self, index):
        if self.raw_fetch is not None:
            return _fetch_raw(self.raw_fetch, index)
        return self.raw_get_data(index)

    def snapshot(self):
        """Shallow-copied per-frame ``gsrc_meta`` dict (arrays are never mutated in place)."""
        if self._last_meta is None:
            raise RuntimeError("no gsrc_meta snapshot is available for this frame (metadata "
                               "is only built for test_mode datasets)")
        return dict(self._last_meta)

    # ------------------------------------------------------------------ main call
    def __call__(self, index):
        index = int(index)
        raw = self._fetch(index)
        if not isinstance(raw, Mapping):
            raise TypeError(f"raw get_data({index}) returned {type(raw).__name__}, expected dict")
        for key in ("coord", "segment", "image_coord", "image_mask", "image"):
            if key not in raw:
                raise KeyError(f"raw frame {index} is missing upstream key {key!r} "
                               "(was with_images=True set?)")
        coord = np.asarray(raw["coord"])
        if coord.ndim != 2 or coord.shape[1] != 3:
            raise ValueError(f"raw coord must be (N,3), got {coord.shape}")
        n_raw = int(coord.shape[0])
        n_cam = VIEWS
        segment = np.asarray(raw["segment"]).reshape(-1)
        if len(segment) != n_raw:
            raise ValueError(f"raw segment length {len(segment)} != raw points {n_raw}")
        raw_mask = np.asarray(raw["image_mask"], dtype=bool)
        raw_ic = np.asarray(raw["image_coord"])
        if raw_mask.shape != (n_raw, n_cam) or raw_ic.shape != (n_raw, n_cam, 2):
            raise ValueError(f"raw image_mask {raw_mask.shape} / image_coord {raw_ic.shape} "
                             f"disagree with N_raw={n_raw}, cameras={n_cam}")
        native_hw = _native_hw(raw["image"])
        names, intrinsics, rotations, translations = _camera_meta(self.dataset, index)
        perm = [names.index(name) for name in CAMERA_ORDER]
        keep_raw, keep_canon = _keep_masks(self.camera_condition, names)
        frame_key = raw.get("name")
        if frame_key is None:
            try:
                frame_key = self.dataset.get_data_name(index)
            except Exception:  # pragma: no cover - synthetic datasets without names
                frame_key = f"frame_{index}"
        frame_key = str(frame_key)
        epoch = _epoch_of(self.epoch_box)
        jitter = self.jitter

        # ---- clean geometry: upstream camera xyz, raw UV/mask verbatim, resized clean UV
        original_id = np.arange(n_raw, dtype=np.int64)
        clean_z = np.empty((n_raw, n_cam), dtype=np.float32)
        clean_uv_net = np.empty((n_raw, n_cam, 2), dtype=np.float64)
        clean_valid_native = np.empty((n_raw, n_cam), dtype=bool)
        for cam in range(n_cam):
            xyz = G.upstream_camera_xyz(coord, rotations[cam], translations[cam])
            clean_z[:, cam] = xyz[:, 2].astype(np.float32)
            clean_uv_net[:, cam, :] = G.resize_uv(raw_ic[:, cam, :], native_hw, NETWORK_HW)
            uv = raw_ic[:, cam, :]
            clean_valid_native[:, cam] = (
                np.isfinite(uv).all(axis=1)
                & (uv[:, 0] >= 0.0) & (uv[:, 0] < float(native_hw[1]))
                & (uv[:, 1] >= 0.0) & (uv[:, 1] < float(native_hw[0])))
        raw6 = np.ascontiguousarray(raw_mask[:, perm])
        clean_uv_native = raw_ic.astype(np.float64, copy=True)

        # ---- effective geometry: per-camera stress (base stress or J jitter)
        eff_uv_native = clean_uv_native.copy()
        eff_z = clean_z.copy()
        eff_mask = raw_mask.copy()          # stressed validity, before condition keep
        valid_proj = clean_valid_native.copy()
        per_cam_stress = []
        delta_shift = np.array([native_hw[1] / float(IMAGE_W), native_hw[0] / float(IMAGE_H)],
                               dtype=np.float64)
        for cam, cam_name in enumerate(names):
            if jitter is not None:
                cam_stress = normalize_stress(jitter(index, frame_key, cam_name, epoch))
            else:
                cam_stress = self.stress
            per_cam_stress.append(cam_stress)
            if cam_stress is None:
                continue                      # clean camera: upstream UV/mask verbatim
            kind = cam_stress["kind"]
            if kind in ("yaw", "translation"):
                projected = G.perturb_project(coord, rotations[cam], translations[cam],
                                              intrinsics[cam], native_hw, cam_stress)
                eff_uv_native[:, cam, :] = projected["uv"]
                eff_z[:, cam] = projected["z"].astype(np.float32)
                eff_mask[:, cam] = projected["valid"]
                valid_proj[:, cam] = projected["valid"]
            elif kind == "pixel_shift":
                # Shift in native pixels so the model-pixel shift is exactly (du, dv).
                shift = np.array([cam_stress["du"] * delta_shift[0],
                                  cam_stress["dv"] * delta_shift[1]], dtype=np.float64)
                uv = raw_ic[:, cam, :].astype(np.float64, copy=True) + shift
                z = clean_z[:, cam].astype(np.float64)
                finite = np.isfinite(uv).all(axis=1)
                inside = ((uv[:, 0] >= 0.0) & (uv[:, 0] < float(native_hw[1]))
                          & (uv[:, 1] >= 0.0) & (uv[:, 1] < float(native_hw[0])))
                valid = finite & inside & (z > G.EPS)
                eff_uv_native[:, cam, :] = uv
                eff_mask[:, cam] = valid
                valid_proj[:, cam] = valid
            else:  # pragma: no cover - normalize_stress validated the kind
                raise ValueError(f"unsupported GSRC stress kind {kind!r}")

        any_stress = any(item is not None for item in per_cam_stress)
        out_mask = eff_mask & keep_raw[None, :]
        if any_stress:
            # Mixed dtype: start from the upstream array copy and rewrite only stressed cams.
            out_ic = raw_ic.copy()
            for cam, cam_stress in enumerate(per_cam_stress):
                if cam_stress is not None:
                    out_ic[:, cam, :] = eff_uv_native[:, cam, :]
        else:
            out_ic = raw["image_coord"]      # verbatim upstream object
        out_mask = np.ascontiguousarray(out_mask, dtype=bool)
        if self.camera_condition == "clean" and not any_stress:
            out_mask = raw["image_mask"]     # verbatim upstream object

        frame = dict(raw)
        frame["image_coord"] = out_ic
        frame["image_mask"] = out_mask

        # ---- metadata core (always; cheap) and V3-compatible reader attributes
        coord_copy = np.array(coord, copy=True)
        labels_copy = np.array(segment, copy=True)
        original = (coord_copy, np.asarray(out_mask.any(axis=-1), dtype=bool), labels_copy)
        origin_coord = np.array(coord, copy=True)
        origin_labels = np.array(segment, copy=True)
        origin_index = np.arange(n_raw, dtype=np.int64)
        valid_canon = valid_proj[:, perm]
        available = raw6 & keep_canon[None, :]
        legal = available & valid_canon
        identity = {
            "dataset_index": int(index % len(self.dataset.data_list)),
            "frame_name": frame_key,
            "n_origin": int(n_raw),
            "camera_names": tuple(names),
            "condition": self.condition,
            "camera_condition": self.camera_condition,
            "stress": _copy_stress(self.stress),
            "epoch": int(epoch),
            "jitter": bool(jitter is not None),
            "jitter_stress": (None if jitter is None
                              else tuple(_copy_stress(s) for s in per_cam_stress)),
        }
        core = {
            "condition": self.condition,
            "stress": _copy_stress(self.stress),
            "camera_names": tuple(names),
            "original": original,
            "raw6": raw6,
            "clean_raw6": raw6.copy(),
            "origin_legal_views": legal,
            "origin_available": available,
            "origin_coord": origin_coord,
            "origin_labels": origin_labels,
            "origin_index": origin_index,
            "origin_identity": identity,
        }
        meta = core
        if self.want_meta:
            depth_min = np.empty((1, n_cam, 2, NETWORK_HW[0], NETWORK_HW[1]), dtype=np.float32)
            depth_src = np.empty((1, n_cam, 2, NETWORK_HW[0], NETWORK_HW[1]), dtype=np.int64)
            for cam in range(n_cam):
                top2 = G.build_top2_depth(clean_z[:, cam], clean_uv_net[:, cam, :],
                                          raw_mask[:, cam], height=NETWORK_HW[0],
                                          width=NETWORK_HW[1], original_id=original_id)
                depth_min[0, cam, 0] = top2["min1"]
                depth_min[0, cam, 1] = top2["min2"]
                depth_src[0, cam, 0] = top2["src1"]
                depth_src[0, cam, 1] = top2["src2"]
            clean_intrinsics = np.stack(
                [G.network_intrinsics(intrinsics[cam], native_hw, NETWORK_HW, flip=False)
                 for cam in range(n_cam)], axis=0).astype(np.float32)
            meta = dict(core)
            meta.update({
                "clean_depth_min": depth_min,
                "clean_depth_src": depth_src,
                "clean_cam_z": clean_z,
                "clean_uv": clean_uv_net,
                "clean_intrinsics": clean_intrinsics,
            })

        # ---- raw extras for GsrsDepthTransform (native effective UV, z, calibration)
        frame[GSRC_RAW_KEY] = {
            "image_coord": eff_uv_native,            # (N,C,2) float64 effective native, raw order
            "image_mask": out_mask,                  # (N,C) bool after stress/keep, raw order
            "pre_condition_mask": eff_mask,          # (N,C) bool before keep, raw order
            "native_hw": native_hw,
            "cam_z": eff_z,                          # (N,C) float32 actual geometry, raw order
            "original_id": original_id,
            "intrinsics_native": intrinsics,         # (C,3,3) float64 raw order
            "extrinsics_rotation": rotations,        # (C,3,3) camera->ego R
            "extrinsics_translation": translations,  # (C,3) camera centre in ego
            "camera_names": tuple(names),
            "keep": keep_raw,
            "clean_mask_raw_order": raw_mask,
            "n_raw": n_raw,
        }

        # ---- publish reader state (overwritten by the next frame; not for prefetch consumers)
        self.condition = self.condition
        self.camera_names = tuple(names)
        self.original = original
        self.raw6 = raw6
        self.clean_raw6 = core["clean_raw6"]
        self.origin_available = available
        self.origin_legal_views = legal
        self.origin_legal_bounds_checked = True
        self.origin_coord = origin_coord
        self.origin_labels = origin_labels
        self.origin_index = origin_index
        self.origin_identity = identity
        self.origin_meta = {key: value for key, value in dict(self.dataset.data_list[
            int(index) % len(self.dataset.data_list)]).items() if key != "cams"}
        self._last_index = index
        self._last_stresses = tuple(_copy_stress(s) for s in per_cam_stress)
        self._last_meta = meta if self.want_meta else None
        return frame


# =========================================================================== depth transform
class GsrsDepthTransform:
    """Depth / intrinsics transform inserted immediately before the first ``GridSample``.

    Pure function of the dict at that point: detects each camera's horizontal flip from
    the transformed ``image_coord``, builds the top-2 depth maps from all raw returns and
    the network intrinsics, attaches the five ``GSRC_BATCH_KEYS`` and pops the private raw
    extras.  Draws no RNG and changes no upstream key other than adding the GSRC keys.
    """

    def __init__(self, condition="clean", stress=None):
        self.condition = str(condition)
        self.stress = _copy_stress(stress)

    def __repr__(self):
        return f"GsrsDepthTransform(condition={self.condition!r}, stress={self.stress!r})"

    def __call__(self, data_dict):
        extras = data_dict.pop(GSRC_RAW_KEY, None)
        if extras is None:
            raise KeyError("GSRC raw extras are missing: the frame was not produced by a "
                           "GsrsFrameReader (was dataset.get_data replaced after configure?)")
        transformed = np.asarray(data_dict["image_coord"])
        transformed_mask = np.asarray(data_dict["image_mask"], dtype=bool)
        original_id = np.asarray(extras["original_id"], dtype=np.int64)
        n_raw = int(extras["n_raw"])
        n_cam = VIEWS
        n_t = int(transformed.shape[0]) if transformed.ndim else 0
        if n_t != n_raw:
            raise ValueError(
                "GSRC depth transform requires upstream transforms before the first "
                f"GridSample to preserve raw point rows: got {n_t} rows, expected {n_raw}.  "
                "A point-dropping transform (e.g. RandomDropout) runs before GridSample; "
                "disable it for GSRC or keep it after the first GridSample.")
        if transformed.shape != (n_raw, n_cam, 2) or transformed_mask.shape != (n_raw, n_cam):
            raise ValueError(f"transformed image_coord {transformed.shape} / image_mask "
                             f"{transformed_mask.shape} disagree with N_raw={n_raw}, cameras={n_cam}")
        cam_z = np.asarray(extras["cam_z"], dtype=np.float32)
        if cam_z.shape != (n_raw, n_cam):
            raise ValueError(f"raw camera z shape {cam_z.shape} != {(n_raw, n_cam)}")
        native_hw = tuple(int(v) for v in extras["native_hw"])
        native_uv = np.asarray(extras["image_coord"], dtype=np.float64)
        names = tuple(extras["camera_names"])
        intrinsics_native = np.asarray(extras["intrinsics_native"], dtype=np.float64)
        net_h, net_w = NETWORK_HW
        depth_min = np.empty((1, n_cam, 2, net_h, net_w), dtype=np.float32)
        depth_src = np.empty((1, n_cam, 2, net_h, net_w), dtype=np.int64)
        out_intrinsics = np.empty((1, n_cam, 4), dtype=np.float32)
        for cam in range(n_cam):
            uv = transformed[:, cam, :].astype(np.float64, copy=False)
            valid = transformed_mask[:, cam]
            flip = _detect_horizontal_flip(native_uv[:, cam, :], uv, valid, native_hw,
                                           NETWORK_HW, names[cam])
            top2 = G.build_top2_depth(cam_z[:, cam], uv, valid, height=net_h, width=net_w,
                                      original_id=original_id)
            depth_min[0, cam, 0] = top2["min1"]
            depth_min[0, cam, 1] = top2["min2"]
            depth_src[0, cam, 0] = top2["src1"]
            depth_src[0, cam, 1] = top2["src2"]
            out_intrinsics[0, cam] = G.network_intrinsics(intrinsics_native[cam], native_hw,
                                                          NETWORK_HW, flip=flip)
        data_dict["gsrc_cam_z"] = cam_z
        data_dict["gsrc_original_id"] = original_id
        data_dict["gsrc_intrinsics"] = out_intrinsics
        data_dict["gsrc_depth_min"] = depth_min
        data_dict["gsrc_depth_src"] = depth_src
        return data_dict


# =========================================================================== transform wiring
def _is_named(transform, name):
    return any(cls.__name__ == name for cls in type(transform).__mro__)


def _pipeline_list(obj):
    """Transforms of an upstream ``Compose`` / list / single transform as a list."""
    if obj is None:
        return []
    transforms = getattr(obj, "transforms", None)
    if isinstance(transforms, (list, tuple)):
        return list(transforms)
    if isinstance(obj, (list, tuple)):
        return list(obj)
    return [obj]


def _append_missing(keys, extra):
    is_string = isinstance(keys, str)
    was_tuple = isinstance(keys, tuple)
    base = [keys] if is_string else list(keys)
    for key in extra:
        if key not in base:
            base.append(key)
    return tuple(base) if was_tuple else base


def _wire_transform_keys(transform):
    """Add GSRC keys to upstream GridSample / Collect objects (mutates the objects in place)."""
    if _is_named(transform, "GridSample"):
        transform.keys = _append_missing(transform.keys, GSRC_POINT_KEYS)
    elif _is_named(transform, "Collect"):
        transform.keys = _append_missing(transform.keys, GSRC_BATCH_KEYS)


def _main_transform_list(dataset):
    transform = getattr(dataset, "transform", None)
    if transform is None:
        raise ValueError("upstream dataset has no .transform Compose")
    transforms = getattr(transform, "transforms", None)
    if isinstance(transforms, list):
        return transforms
    if isinstance(transform, list):
        return transform
    raise TypeError("upstream dataset.transform must be a Compose with a mutable .transforms "
                    "list (or a list) so the GSRC depth transform can be inserted")


def configure_dataset(dataset, *, condition="clean", stress=None, jitter=None,
                      epoch_box=None, raw_fetch=None):
    """Wrap an upstream-built dataset in place and return a :class:`GsrsDatasetView`.

    Parameters
    ----------
    dataset : upstream ``NuScenesDataset`` (train / val / test, built by ``build_dataset``)
        Must have ``.transform`` (Compose) with at least one upstream ``GridSample``; for
        ``test_mode`` also ``.test_voxelize`` (GridSample), ``.post_transform`` (Compose)
        and ``.aug_transform`` (list of point-only pipelines).  The object is mutated in
        place: ``dataset.get_data`` becomes :class:`GsrsFrameReader`, the depth transform
        is inserted immediately before the first ``GridSample`` in
        ``dataset.transform.transforms``, and the GSRC keys are appended to the upstream
        ``GridSample.keys`` / ``Collect.keys``.  Upstream transform order and RNG draws
        are unchanged.
    condition : str
        Any key of ``protocol.CONDITION_SPECS``.  ``clean`` / ``only_front`` / ``none``
        select the camera condition; stress condition names (``yaw_p3``, ``trans_p020``,
        ``pixel_u_p7`` ...) additionally derive their stress from the spec.  The string is
        recorded as ``meta["condition"]`` / the default test token suffix.
    stress : mapping or None
        Explicit stress override: ``{"kind": "yaw", "degrees": deg}``,
        ``{"kind": "translation", "camera_x_m": dx}`` (``+`` shifts the image right, the
        historical ``tx_020`` direction) or ``{"kind": "pixel_shift", "du": du, "dv": dv}``
        in 378x672 model pixels (``+du`` -> larger model u, ``+dv`` -> larger v).  ``None``
        uses ``CONDITION_SPECS[condition]["stress"]``.  Zero / ``{"kind": "clean"}``
        normalises to the exact clean path.
    jitter : callable ``(index, frame_key, camera_name, epoch) -> stress`` or object
        Per-camera independent J perturbation.  When given it **replaces** the base stress
        for every camera (each camera's returned stress is normalised; clean draws keep
        the upstream clean projection bitwise).  ``frame_key`` is the raw frame name
        (lidar token).  Use :func:`make_jitter` / :class:`Jitter` (picklable) for
        ``geometry.j_perturbation(seed, epoch, frame_key, camera_name)``.  For spawn
        DataLoader workers the jitter must be picklable (no lambdas / closures).
    epoch_box : optional
        Epoch source for jitter (``.value``, ``.get()``, callable, int or mapping);
        default 0.  Use :class:`EpochBox` (picklable) or a plain int; in a single
        producer (:func:`iter_prepared`) it is read on every frame.
    raw_fetch : optional
        Object with ``.fetch(index)`` / callable from :func:`make_raw_prefetch` (or any
        callable ``index -> raw dict``) replacing the original raw ``get_data`` in the
        producing process.  Raw I/O runs in its threads; transforms stay in the producer.
        Dropped when the view is pickled for spawn workers (they read directly).
    """
    if isinstance(dataset, GsrsDatasetView):
        raise ValueError("configure_dataset expects the upstream dataset, not a GsrsDatasetView")
    if isinstance(getattr(dataset, "get_data", None), GsrsFrameReader):
        raise ValueError("dataset is already configured for GSRC (dataset.get_data is a "
                         "GsrsFrameReader); rebuild the upstream dataset instead of wrapping twice")
    condition_name, camera_condition, effective_stress = _resolve_condition(condition, stress)
    jitter_fn = _resolve_jitter(jitter)
    test_mode = bool(getattr(dataset, "test_mode", False))
    main = _main_transform_list(dataset)
    if any(isinstance(transform, GsrsDepthTransform) for transform in main):
        raise ValueError("dataset.transform already contains a GsrsDepthTransform")
    grid_positions = [i for i, transform in enumerate(main) if _is_named(transform, "GridSample")]
    if not grid_positions:
        raise ValueError("GSRC requires at least one upstream GridSample in "
                         "dataset.transform.transforms")
    first_grid = grid_positions[0]
    for transform in main[first_grid + 1:]:
        if type(transform).__name__.startswith("Image"):
            raise NotImplementedError(
                f"GSRC does not support upstream image transform {type(transform).__name__} "
                "after the first GridSample (the depth maps are built at that GridSample)")
    original_get_data = dataset.get_data
    if not callable(original_get_data):
        raise TypeError("dataset.get_data must be callable")
    if test_mode:
        if getattr(dataset, "test_crop", None) is not None:
            raise NotImplementedError("GSRC test pipeline requires test_cfg.crop=None: the "
                                      "upstream crop would not subset gsrc_cam_z / gsrc_original_id")
        voxelize = getattr(dataset, "test_voxelize", None)
        if voxelize is not None and not any(_is_named(t, "GridSample")
                                            for t in _pipeline_list(voxelize)):
            raise NotImplementedError("GSRC test pipeline requires test_cfg.voxelize to be an "
                                      "upstream GridSample (or None)")
        post = _pipeline_list(getattr(dataset, "post_transform", None))
        if not any(_is_named(t, "Collect") for t in post):
            raise ValueError("GSRC test pipeline requires an upstream Collect in post_transform")
        augmentations = getattr(dataset, "aug_transform", None) or []
        for pipeline in augmentations:
            for transform in _pipeline_list(pipeline):
                if type(transform).__name__.startswith("Image"):
                    raise NotImplementedError(
                        "GSRC supports point-only TTA aug pipelines (RandomScale / RandomFlip); "
                        f"found {type(transform).__name__} in test_cfg.aug_transform")

    reader = GsrsFrameReader(dataset, original_get_data, condition=condition_name,
                             camera_condition=camera_condition, stress=effective_stress,
                             jitter=jitter_fn, epoch_box=epoch_box, raw_fetch=raw_fetch,
                             want_meta=test_mode)
    depth_transform = GsrsDepthTransform(condition=condition_name, stress=effective_stress)
    main.insert(first_grid, depth_transform)
    for transform in main:
        _wire_transform_keys(transform)
    if test_mode:
        voxelize = getattr(dataset, "test_voxelize", None)
        for transform in _pipeline_list(voxelize):
            _wire_transform_keys(transform)
        for pipeline in (getattr(dataset, "aug_transform", None) or []):
            for transform in _pipeline_list(pipeline):
                _wire_transform_keys(transform)
        for transform in _pipeline_list(getattr(dataset, "post_transform", None)):
            _wire_transform_keys(transform)
    dataset.get_data = reader
    return GsrsDatasetView(dataset, reader, condition=condition_name,
                           camera_condition=camera_condition, stress=effective_stress,
                           jitter=jitter_fn, epoch_box=epoch_box, test_mode=test_mode)


# =========================================================================== dataset view
class GsrsDatasetView:
    """Proxy around an upstream dataset configured by :func:`configure_dataset`.

    * ``__len__`` / ``__getitem__`` / ``__getattr__`` proxy the upstream dataset.
    * ``test_mode`` (eval): ``view[index]`` returns the upstream ``prepare_test_data`` dict
      with the top-level ``frame["gsrc_meta"]`` snapshot attached.
    * train / val: ``view[index]`` returns the upstream tensor sample (dict of tensors).
    * Picklable for spawn DataLoader workers: the upstream dataset, reader, depth transform,
      jitter and epoch box travel with the view.  ``raw_fetch`` is process-local and is
      dropped from the pickled reader state (spawn workers read raw frames directly).
    """

    def __init__(self, dataset, reader, *, condition, camera_condition, stress, jitter,
                 epoch_box, test_mode):
        self._dataset = dataset
        self._reader = reader
        self._condition = str(condition)
        self._camera_condition = str(camera_condition)
        self._stress = _copy_stress(stress)
        self._jitter = jitter
        self._epoch_box = epoch_box
        self._test_mode = bool(test_mode)

    # -- explicit metadata (kept out of __getattr__ so pickling never depends on _dataset)
    @property
    def dataset(self):
        return self._dataset

    @property
    def condition(self):
        return self._condition

    @property
    def camera_condition(self):
        return self._camera_condition

    @property
    def stress(self):
        return _copy_stress(self._stress)

    @property
    def epoch_box(self):
        return self._epoch_box

    @property
    def jitter(self):
        return self._jitter

    @property
    def raw_get_data(self):
        return self._reader.raw_get_data

    @property
    def reader(self):
        return self._reader

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        dataset = self.__dict__.get("_dataset")
        if dataset is None:
            raise AttributeError(name)
        return getattr(dataset, name)

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index):
        if self._test_mode:
            frame = self._dataset[index]
            meta = self._reader.snapshot()
            if not isinstance(frame, Mapping):
                raise TypeError(f"test-mode dataset returned {type(frame).__name__}, expected "
                                "the upstream result dict with fragment_list")
            frame["gsrc_meta"] = meta
            return frame
        return self._dataset[index]

    def __repr__(self):
        return (f"GsrsDatasetView(condition={self._condition!r}, "
                f"camera_condition={self._camera_condition!r}, stress={self._stress!r}, "
                f"test_mode={self._test_mode}, len={len(self)})")


# =========================================================================== prepared iteration
class _FrameSource:
    """Lazy index -> frame source handed to ``OrderedFramePrefetch`` (one producer thread)."""

    def __init__(self, view, indices):
        self.view = view
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        view = self.view
        for ordinal, index in enumerate(self.indices):
            yield ordinal, int(index), view[index]


def _reader_of(view):
    if isinstance(view, GsrsDatasetView):
        return view._reader
    reader = getattr(view, "get_data", None)
    if isinstance(reader, GsrsFrameReader):
        return reader
    return None


def _call_token_fn(token_fn, index, frame):
    if not callable(token_fn):
        raise TypeError("token_fn must be callable")
    try:
        signature = inspect.signature(token_fn)
    except (TypeError, ValueError):
        return token_fn(index)
    positional = [p for p in signature.parameters.values()
                  if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    accepts_var = any(p.kind == inspect.Parameter.VAR_POSITIONAL
                      for p in signature.parameters.values())
    if accepts_var or len(positional) >= 2:
        return token_fn(index, frame)
    if len(positional) == 0:
        return token_fn()
    return token_fn(index)


def _make_token(view, index, frame, meta, token_fn):
    if token_fn is not None:
        return _call_token_fn(token_fn, index, frame)
    name = frame.get("name") if isinstance(frame, Mapping) else None
    if name is None:
        try:
            name = view.get_data_name(index)
        except Exception:
            name = None
    name = str(name) if name is not None else f"frame_{index}"
    condition = getattr(view, "condition", None)
    if condition is None and meta is not None:
        condition = meta.get("condition")
    if bool(getattr(view, "test_mode", False)) and condition is not None:
        return f"{name}|{condition}"
    return name


def iter_prepared(view, indices, *, prefetch_depth=0, raw_prefetch=None, token_fn=None):
    """Iterate ``view[index]`` over ``indices`` in exact order with optional CPU prefetch.

    Yields one dict per frame::

        {"index": global_index, "ordinal": local_ordinal, "token": token,
         "frame": ready frame / tensor sample, "meta": gsrc_meta or None,
         "data_wait_s": consumer blocking seconds}

    * ``indices``: ordered global indices (rank-stride list, resume slice, arbitrary order).
      ``ordinal`` is the local position in this list.
    * ``prefetch_depth == 0``: purely serial, identical to calling ``view[index]`` in a loop
      (plus token / wait bookkeeping).  Python / NumPy RNG draws are exactly the serial ones.
    * ``prefetch_depth > 0``: reuses ``pointcloud_lab.data_pipeline.OrderedFramePrefetch``
      with **one** CPU producer thread.  The first item is produced synchronously on the
      consumer thread (so lazy compilation / model warmup is not overlapped), then the
      producer runs the upstream transforms for later frames in the same order a serial
      loop would, which keeps the Python ``random`` / ``numpy.random`` draw sequence
      identical to serial.  The consumer must not draw Python / NumPy RNG concurrently;
      the global **Torch** RNG is never touched here (frames are not Torch tensors until
      the consumer moves them to the device).
    * ``raw_prefetch``: handle from :func:`make_raw_prefetch` (or any callable); it is bound
      to the view's reader for the duration of the iteration (overriding any raw_fetch
      given to :func:`configure_dataset`) and ``.close()`` is called when the iterator is
      exhausted, closed early, errors, or is garbage collected.  The previously bound
      raw_fetch is restored.  ``raw_prefetch=None`` leaves a reader-bound raw_fetch alone.
    * ``token``: test frames -> ``"<lidar_token>|<condition>"`` (``frame["name"]`` /
      ``get_data_name``); val/train -> ``view.get_data_name(index)``.  ``token_fn``
      overrides: called as ``token_fn(index, frame)`` when it accepts two positional
      arguments, otherwise ``token_fn(index)``.
    * ``frame``: for test_mode the upstream ``prepare_test_data`` result dict (with
      ``gsrc_meta`` and ``fragment_list``); for val/train the tensor sample.  One item per
      frame, never per fragment.
    * ``meta``: ``frame["gsrc_meta"]`` for test frames, ``None`` for val/train.
    * ``data_wait_s``: wall time the consumer blocked inside ``next()`` for this item
      (includes the synchronous first frame and queue-empty stalls).  With depth 0 it is
      the full frame production time.  Token computation and consumer work are excluded.

    ``TimedFrameLoader`` is intentionally not used: it wraps a ``DataLoader`` and caches a
    per-frame image model hook, while GSRC evaluation consumes frame dicts directly and
    needs per-item tokens/meta/raw-prefetch ownership; the same blocking-wait measurement
    is done inline above.
    """
    depth = int(prefetch_depth)
    if depth < 0:
        raise ValueError(f"prefetch_depth must be nonnegative, got {prefetch_depth!r}")
    index_list = [int(index) for index in indices]
    _, OrderedFramePrefetch = _pipeline_classes()
    reader = _reader_of(view)
    if raw_prefetch is not None and reader is None:
        raise TypeError("raw_prefetch requires a view configured by configure_dataset "
                        "(got a view without a GsrsFrameReader)")
    saved_raw_fetch = _UNSET
    if raw_prefetch is not None:
        saved_raw_fetch = reader.raw_fetch
        reader.raw_fetch = raw_prefetch
    state = {"closed": False}

    def cleanup():
        if state["closed"]:
            return
        state["closed"] = True
        if saved_raw_fetch is not _UNSET and reader is not None:
            reader.raw_fetch = saved_raw_fetch
        if raw_prefetch is not None:
            closer = getattr(raw_prefetch, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:  # cleanup must not mask the iteration outcome
                    pass

    source = _FrameSource(view, index_list)
    prefetch = OrderedFramePrefetch(source, depth=depth, on_close=cleanup)
    iterator = iter(prefetch)
    try:
        while True:
            started = time.perf_counter()
            try:
                ordinal, index, frame = next(iterator)
            except StopIteration:
                break
            wait = time.perf_counter() - started
            meta = frame.get("gsrc_meta") if isinstance(frame, Mapping) else None
            token = _make_token(view, index, frame, meta, token_fn)
            yield {
                "index": int(index),
                "ordinal": int(ordinal),
                "token": token,
                "frame": frame,
                "meta": meta,
                "data_wait_s": float(max(0.0, wait)),
            }
    finally:
        closer = getattr(iterator, "close", None)
        if callable(closer):
            closer()
        cleanup()


# =========================================================================== helper
def gsrc_keys_present(sample):
    """True when a train/val sample (or eval fragment) carries all ``GSRC_BATCH_KEYS``.

    For a test-mode frame dict (``fragment_list``) returns True only when every fragment
    carries all five keys.  Never raises on non-mapping input.
    """
    if sample is None:
        return False
    try:
        if all(key in sample for key in GSRC_BATCH_KEYS):
            return True
    except TypeError:
        return False
    fragments = sample.get("fragment_list") if hasattr(sample, "get") else None
    if fragments:
        try:
            return all(all(key in fragment for key in GSRC_BATCH_KEYS)
                       for fragment in fragments)
        except TypeError:
            return False
    return False
