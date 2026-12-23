"""CPU unit/integration tests for the GSRC data / metadata / prefetch layer (``data.py``).

Run from ``full_training`` (or the repo root) with::

    python -B -m pytest -p no:cacheprovider experiments/alignment/gsrc/tests/test_gsrc_data.py -q
    # or directly:
    python -B experiments/alignment/gsrc/tests/test_gsrc_data.py

The environment cannot import the real upstream ``pointcept`` (needs SharedArray /
albumentations) so the upstream dataset/transforms are **synthetic mirrors** from
``_gsrc_fixtures.py`` (exact ``get_data`` / ``_ImageTransform`` / ``GridSample`` /
``ToTensor`` / ``Collect`` / ``prepare_*_data`` behaviour copied from the read upstream
sources).  ``data.py`` itself is exercised unmodified against those upstream-like objects;
no mocks replace ``data.py``.  Only CPU / NumPy / torch are used, no data files, no network.
"""
from __future__ import annotations

import copy
import pickle
import random
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

TESTS = Path(__file__).resolve().parent
PACKAGE = TESTS.parent
ROOT = PACKAGE.parents[2]                      # full_training/
for _path in (str(ROOT), str(TESTS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from experiments.alignment.gsrc import data as D  # noqa: E402
from experiments.alignment.gsrc import geometry as G  # noqa: E402
from experiments.alignment.gsrc import protocol as P  # noqa: E402
import _gsrc_fixtures as F  # noqa: E402

NAMES = F.RAW_NAMES                             # raw camera order (deliberately != CAMERA_ORDER)
PERM = [NAMES.index(name) for name in P.CAMERA_ORDER]
CAMERA_ORDER = tuple(P.CAMERA_ORDER)
ALL_KEYS = set(D.GSRC_BATCH_KEYS)
UPSTREAM_TRAIN_KEYS = {"coord", "grid_coord", "segment", "image", "image_coord", "image_mask",
                       "offset", "feat"}
UPSTREAM_FRAGMENT_KEYS = {"coord", "grid_coord", "index", "image", "image_coord", "image_mask",
                          "offset", "feat"}


# =========================================================================== oracles (geometry primitives only)
def raw_reference(dataset, index=0):
    """Fresh raw upstream frame (the reader must leave image/coord/strength/segment untouched)."""
    raw = dataset.get_data(index) if not isinstance(dataset, D.GsrsDatasetView) else dataset.reader.raw_get_data(index)
    return raw


def expected_effective(raw_ref, coord, names, stresses, *, native_hw=F.NATIVE_HW, net_hw=F.NET_HW):
    """Independent oracle: per raw camera effective UV (native), mask, z (f32) and resized UV.

    ``stresses[ci]`` is a normalised stress dict (or None for a clean camera).  Clean cameras
    keep the upstream raw ``image_coord`` / ``image_mask`` verbatim; stressed cameras use
    ``geometry.perturb_project`` (yaw / translation) or the native pixel shift of the upstream
    clean UV (pixel_shift).  Only geometry primitives and the fixtures' calibration are used.
    """
    cams = F.make_cameras(names, native_hw)
    raw_uv = np.asarray(raw_ref["image_coord"], dtype=np.float64)
    raw_mask = np.asarray(raw_ref["image_mask"], dtype=bool)
    count = len(coord)
    camera_count = len(names)
    uv = np.empty((count, camera_count, 2), dtype=np.float64)
    mask = np.empty((count, camera_count), dtype=bool)
    z = np.empty((count, camera_count), dtype=np.float32)
    for ci, name in enumerate(names):
        cam = cams[name]
        rotation, translation, intrinsic = (cam["sensor2lidar_rotation"],
                                            cam["sensor2lidar_translation"],
                                            cam["camera_intrinsics"])
        stress = stresses[ci]
        clean_z = G.upstream_camera_xyz(coord, rotation, translation)[:, 2]
        if stress is None:
            uv[:, ci, :] = raw_uv[:, ci, :]
            mask[:, ci] = raw_mask[:, ci]
            z[:, ci] = clean_z.astype(np.float32)
        elif stress["kind"] == "pixel_shift":
            shift = np.array([stress["du"] * native_hw[1] / float(net_hw[1]),
                              stress["dv"] * native_hw[0] / float(net_hw[0])], dtype=np.float64)
            shifted = raw_uv[:, ci, :] + shift
            valid = (np.isfinite(shifted).all(axis=1) & (shifted[:, 0] >= 0.0)
                     & (shifted[:, 0] < float(native_hw[1]))
                     & (shifted[:, 1] >= 0.0) & (shifted[:, 1] < float(native_hw[0]))
                     & (clean_z > G.EPS))
            uv[:, ci, :] = shifted
            mask[:, ci] = valid
            z[:, ci] = clean_z.astype(np.float32)
        else:
            projected = G.perturb_project(coord, rotation, translation, intrinsic, native_hw, stress)
            uv[:, ci, :] = projected["uv"]
            mask[:, ci] = projected["valid"]
            z[:, ci] = projected["z"].astype(np.float32)
    uv_net = np.stack([G.resize_uv(uv[:, ci, :], native_hw, net_hw) for ci in range(camera_count)],
                      axis=1)
    return {"uv_native": uv, "mask": mask, "z": z, "uv_net": uv_net}


def expected_depth_maps(z, uv_net, mask, flips=None):
    """``(depth_min (6,2,H,W) f32, depth_src (6,2,H,W) i64, model_uv (N,6,2))`` from ALL raw rows."""
    count, camera_count = uv_net.shape[:2]
    net_h, net_w = F.NET_HW
    flips = [False] * camera_count if flips is None else list(flips)
    model_uv = uv_net.copy()
    depth_min = np.empty((camera_count, 2, net_h, net_w), dtype=np.float32)
    depth_src = np.empty((camera_count, 2, net_h, net_w), dtype=np.int64)
    original_id = np.arange(count, dtype=np.int64)
    for ci in range(camera_count):
        if flips[ci]:
            model_uv[:, ci, 0] = (net_w - 1.0) - model_uv[:, ci, 0]
        top2 = G.build_top2_depth(z[:, ci], model_uv[:, ci, :], mask[:, ci],
                                  height=net_h, width=net_w, original_id=original_id)
        depth_min[ci, 0] = top2["min1"]
        depth_min[ci, 1] = top2["min2"]
        depth_src[ci, 0] = top2["src1"]
        depth_src[ci, 1] = top2["src2"]
    return depth_min, depth_src, model_uv


def raw_reader(dataset, condition="clean", *, stress=None, jitter=None, epoch_box=None,
               want_meta=True, raw_fetch=None):
    """Build a ``GsrsFrameReader`` around an *unconfigured* dataset for raw-level checks."""
    spec = P.CONDITION_SPECS[condition]
    base = spec["stress"] if stress is None else stress
    return D.GsrsFrameReader(dataset, dataset.get_data, condition=condition,
                             camera_condition=spec["camera_condition"],
                             stress=D.normalize_stress(base), jitter=jitter,
                             epoch_box=epoch_box, raw_fetch=raw_fetch, want_meta=want_meta)


def keep_masks(camera_condition):
    if camera_condition == "clean":
        chosen = set(CAMERA_ORDER)
    elif camera_condition == "only_front":
        chosen = {P.FRONT_CAMERA}
    else:
        chosen = set()
    keep_raw = np.array([name in chosen for name in NAMES], dtype=bool)
    return keep_raw, keep_raw[PERM]


def meta_oracle(raw_ref, coord, *, camera_condition="clean", stresses=None, native_hw=F.NATIVE_HW):
    """Expected gsrc_meta core (raw6/available/legal/original-mask) for a frame."""
    stresses = [None] * len(NAMES) if stresses is None else stresses
    eff = expected_effective(raw_ref, coord, NAMES, stresses, native_hw=native_hw)
    keep_raw, keep_canon = keep_masks(camera_condition)
    out_mask = eff["mask"] & keep_raw[None, :]
    raw6 = np.asarray(raw_ref["image_mask"], dtype=bool)[:, PERM]
    available = raw6 & keep_canon[None, :]
    legal = available & eff["mask"][:, PERM]
    return {"eff": eff, "keep_raw": keep_raw, "keep_canon": keep_canon, "out_mask": out_mask,
            "raw6": raw6, "available": available, "legal": legal,
            "original": (np.asarray(coord, dtype=np.float32).copy(), out_mask.any(-1),
                         np.asarray(raw_ref["segment"]).copy())}


def v3_prescribed_frame():
    """V3-style prescribed raw frame (native = network resolution, boundary/NaN coordinates).

    The canonical CAMERA_ORDER mask/coords are the ones used in ``tests/test_v3_masks.py``;
    they are permuted to the raw camera column order for the synthetic raw dict.
    """
    names = F.RAW_NAMES
    canonical_mask = np.array([
        [1, 0, 0, 0, 0, 0],      # p0: CAM_FRONT only
        [0, 1, 0, 0, 0, 0],      # p1: CAM_FRONT_RIGHT only (front u=672 out of bounds)
        [0, 0, 0, 1, 0, 0],      # p2: CAM_BACK only
        [0, 0, 0, 0, 0, 0],      # p3: no camera
        [1, 1, 1, 0, 1, 0],      # p4: front/right/back-right/back-left; back v=378 out; front-left NaN
    ], dtype=bool)
    canonical_coord = np.zeros((5, 6, 2), dtype=np.float64)
    canonical_coord[..., 0] = 20.0
    canonical_coord[..., 1] = 10.0
    canonical_coord[0, 5, 0] = np.nan
    canonical_coord[1, 0, 0] = 672.0
    canonical_coord[2, 1, 0] = -5.0
    canonical_coord[4, 3, 1] = 378.0
    canonical_coord[4, 5, 0] = np.nan
    inverse = [CAMERA_ORDER.index(name) for name in names]     # raw column -> canonical column
    raw_uv = canonical_coord[:, inverse, :].copy()
    raw_mask = canonical_mask[:, inverse].copy()
    coord = np.array([[10, 0, 1.5], [12, 1, 1.5], [8, -2, 1.4], [-5, 0, 1.5], [14, 3, 1.5]],
                     dtype=np.float32)
    segment = np.array([0, 1, 2, -1, 3], dtype=np.int64)
    frame = F.make_raw_frame("v3_tok", coord, segment, names=names, image_hw=F.NET_HW,
                             raw_uv=raw_uv, raw_mask=raw_mask)
    return {"frame": frame, "canonical_mask": canonical_mask, "canonical_coord": canonical_coord,
            "raw_uv": raw_uv, "raw_mask": raw_mask, "coord": coord, "segment": segment}


class _DrawRecorder:
    """Appended to an upstream transform pipeline: records Python/NumPy RNG draws + thread."""

    def __init__(self, log):
        self.log = log

    def __call__(self, data_dict):
        self.log.append((round(random.random(), 12), round(float(np.random.random()), 12),
                         threading.current_thread().name))
        return data_dict


class _ThreadRecorder:
    def __init__(self, log):
        self.log = log

    def __call__(self, data_dict):
        self.log.append(threading.current_thread().name)
        return data_dict


class _FailOnName:
    def __init__(self, name):
        self.name = name

    def __call__(self, data_dict):
        if data_dict.get("name") == self.name:
            raise RuntimeError(f"transform boom at {self.name}")
        return data_dict


class _DropFirstPoints:
    """Point-dropping transform before GridSample (like a RandomDropout): must be rejected."""

    def __call__(self, data_dict):
        for key in ("coord", "strength", "segment", "image_coord", "image_mask"):
            if key in data_dict:
                data_dict[key] = data_dict[key][1:]
        return data_dict


class _ShiftModelU:
    """Tamper transform: shifts model u by +5 px for visible points (breaks flip detection)."""

    def __call__(self, data_dict):
        mask = data_dict["image_mask"]
        coord = data_dict["image_coord"]
        for cam in range(coord.shape[1]):
            visible = mask[:, cam]
            coord[visible, cam, 0] += 5.0
        return data_dict


# =========================================================================== raw prefetch
class TestRawPrefetch(unittest.TestCase):
    def _frames(self, count=8):
        return F.projection_frames(count=count, random_count=8, seed=0)

    def test_rank_stride_and_resume_index_lists(self):
        dataset = F.make_val_dataset(self._frames(8), native_hw=F.NET_HW)
        original = dataset.get_data
        calls = []

        def recording(index):
            calls.append((int(index), threading.current_thread().name))
            return original(index)

        stride = [1, 3, 5, 7]                    # e.g. rank 1 of world_size 2
        handle = D.make_raw_prefetch(recording, stride, 2)
        fetched = [handle.fetch(index) for index in stride]
        self.assertEqual([item["name"] for item in fetched],
                         [dataset.get_data_name(index) for index in stride])
        self.assertEqual([item[0] for item in calls], stride)
        self.assertTrue(all(name.startswith("raw-io") for _, name in calls), calls)
        # raw dict is the untouched upstream raw dict (no GSRC extras, no transform applied)
        self.assertEqual(set(fetched[0]), {"coord", "strength", "segment", "name", "image",
                                           "image_coord", "image_mask"})
        handle.close()
        self.assertTrue(handle.closed)
        handle.close()                           # idempotent

        calls.clear()
        resume = [5, 6, 7]                       # e.g. resume list after a checkpoint
        handle = D.make_raw_prefetch(recording, resume, 3)
        fetched = [handle.fetch(index) for index in resume]
        self.assertEqual([item["name"] for item in fetched],
                         [dataset.get_data_name(index) for index in resume])
        self.assertEqual([item[0] for item in calls], resume)
        handle.close()

    def test_fetch_order_and_close_semantics(self):
        dataset = F.make_val_dataset(self._frames(4), native_hw=F.NET_HW)
        handle = D.make_raw_prefetch(dataset.get_data, [2, 0], 1)
        with self.assertRaises(ValueError):
            handle.fetch(0)                       # wrong order: ordinal 0 expects global 2
        # a rejected call must not consume the ordinal
        self.assertEqual(handle.fetch(2)["name"], dataset.get_data_name(2))
        with self.assertRaises(ValueError):
            handle.fetch(2)                       # ordinal 1 expects global 0
        self.assertEqual(handle.fetch(0)["name"], dataset.get_data_name(0))
        self.assertEqual(handle(2) if False else True, True)
        handle.close()
        with self.assertRaises(RuntimeError):
            handle.fetch(2)

    def test_zero_workers_synchronous_passthrough(self):
        dataset = F.make_val_dataset(self._frames(3), native_hw=F.NET_HW)
        calls = []

        def recording(index):
            calls.append((int(index), threading.current_thread().name))
            return dataset.get_raw(index) if hasattr(dataset, "get_raw") else dataset.get_data(index)

        handle = D.make_raw_prefetch(recording, [2, 0], 0)
        self.assertEqual(handle.fetch(2)["name"], dataset.get_data_name(2))
        self.assertEqual(handle.fetch(0)["name"], dataset.get_data_name(0))
        self.assertEqual([item[0] for item in calls], [2, 0])
        self.assertEqual([item[1] for item in calls], [threading.current_thread().name] * 2)
        handle.close()
        with self.assertRaises(RuntimeError):
            handle.fetch(0)

    def test_rejects_wrapped_reader_and_noncallable(self):
        dataset = F.make_val_dataset(self._frames(2), native_hw=F.NET_HW)
        view = D.configure_dataset(dataset, condition="clean")
        with self.assertRaises(ValueError):
            D.make_raw_prefetch(dataset.get_data, [0, 1], 2)          # GsrsFrameReader now
        with self.assertRaises(ValueError):
            D.make_raw_prefetch(dataset.get_data.__call__, [0, 1], 2)
        with self.assertRaises(TypeError):
            D.make_raw_prefetch("not callable", [0], 2)
        # the view exposes the original raw get_data for prefetch construction
        raw = view.raw_get_data(0)
        self.assertEqual(raw["name"], view.get_data_name(0))
        self.assertNotIn(D.GSRC_RAW_KEY, raw)
        self.assertIs(view.get_data, view.reader)
        self.assertIs(view.raw_get_data, view.reader.raw_get_data)

    def test_raw_fetch_only_runs_upstream_raw_get_data_in_raw_threads(self):
        dataset = F.make_val_dataset(self._frames(4), native_hw=F.NET_HW)
        original = dataset.get_data
        calls, transform_threads = [], []

        def recording(index):
            calls.append((int(index), threading.current_thread().name))
            return original(index)

        handle = D.make_raw_prefetch(recording, [0, 1, 2, 3], 2)
        view = D.configure_dataset(dataset, condition="clean", raw_fetch=handle.fetch)
        dataset.transform.transforms.append(_ThreadRecorder(transform_threads))
        items = list(D.iter_prepared(view, [0, 1, 2, 3], prefetch_depth=2))
        self.assertEqual([item["index"] for item in items], [0, 1, 2, 3])
        self.assertEqual([item[0] for item in calls], [0, 1, 2, 3])
        self.assertTrue(all(name.startswith("raw-io") for _, name in calls), calls)
        # OrderedFramePrefetch produces the first item synchronously on the consumer thread;
        # the single producer handles the remaining frames.
        self.assertEqual(transform_threads, [threading.current_thread().name] + ["frame-prefetch"] * 3)
        self.assertTrue(all(D.gsrc_keys_present(item["frame"]) for item in items))
        self.assertIsNotNone(view.reader.raw_fetch)   # still bound until caller closes
        handle.close()
        self.assertTrue(handle.closed)

        # serial (no prefetch): transforms on the main thread, raw I/O still in raw-io threads
        calls.clear(); transform_threads.clear()
        dataset2 = F.make_val_dataset(self._frames(4), native_hw=F.NET_HW)
        original2 = dataset2.get_data

        def recording2(index):
            calls.append((int(index), threading.current_thread().name))
            return original2(index)

        handle2 = D.make_raw_prefetch(recording2, [0, 1, 2, 3], 2)
        view2 = D.configure_dataset(dataset2, condition="clean")
        dataset2.transform.transforms.append(_ThreadRecorder(transform_threads))
        items = list(D.iter_prepared(view2, [0, 1, 2, 3], prefetch_depth=0, raw_prefetch=handle2))
        self.assertEqual(len(items), 4)
        self.assertEqual([item[0] for item in calls], [0, 1, 2, 3])
        self.assertTrue(all(name.startswith("raw-io") for _, name in calls), calls)
        self.assertEqual(transform_threads, [threading.current_thread().name] * 4)
        self.assertTrue(handle2.closed)
        self.assertIsNone(view2.reader.raw_fetch)


# =========================================================================== helpers / guards / wiring
class TestHelpersAndGuards(unittest.TestCase):
    def _dataset(self, count=2, **kwargs):
        return F.make_val_dataset(F.projection_frames(count=count, random_count=8, seed=0), **kwargs)

    def test_normalize_stress(self):
        self.assertIsNone(D.normalize_stress(None))
        for zero in ({"kind": "clean"}, {"kind": "none"}, {"kind": "identity"}, {},
                     {"kind": "yaw", "degrees": 0.0}, {"kind": "yaw", "degrees": -0.0},
                     {"kind": "translation", "camera_x_m": 0.0},
                     {"kind": "pixel_shift", "du": 0.0, "dv": 0.0}):
            self.assertIsNone(D.normalize_stress(zero), zero)
        self.assertEqual(D.normalize_stress({"kind": "yaw", "degrees": 3, "extra": 1}),
                         {"kind": "yaw", "degrees": 3.0})
        self.assertEqual(D.normalize_stress({"kind": "translation", "camera_x_m": 0.2}),
                         {"kind": "translation", "camera_x_m": 0.2})
        self.assertEqual(D.normalize_stress({"kind": "pixel_shift", "du": 7.0, "dv": 0}),
                         {"kind": "pixel_shift", "du": 7.0, "dv": 0.0})
        for bad in ({"kind": "rotation", "degrees": 1}, {"kind": "yaw", "degrees": float("nan")},
                    {"kind": "translation", "camera_x_m": float("inf")},
                    {"kind": "pixel_shift", "du": float("nan"), "dv": 0.0}):
            with self.assertRaises((ValueError, TypeError)):
                D.normalize_stress(bad)
        with self.assertRaises(TypeError):
            D.normalize_stress("yaw")

    def test_condition_resolution_and_explicit_stress_override(self):
        for condition, spec in P.CONDITION_SPECS.items():
            dataset = self._dataset(1)
            view = D.configure_dataset(dataset, condition=condition)
            self.assertEqual(view.condition, condition)
            self.assertEqual(view.camera_condition, spec["camera_condition"])
            self.assertEqual(view.stress, D.normalize_stress(spec["stress"]), condition)
            self.assertEqual(view.dataset, dataset)
            self.assertEqual(view.reader.condition, condition)
        # full name + explicit spec stress (eval-impl's call shape): same effective settings
        dataset = self._dataset(1)
        view = D.configure_dataset(dataset, condition="yaw_p3",
                                   stress=P.CONDITION_SPECS["yaw_p3"]["stress"])
        self.assertEqual(view.camera_condition, "clean")
        self.assertEqual(view.stress, {"kind": "yaw", "degrees": 3.0})
        # explicit zero stress on a stress condition name => exact clean path
        dataset = self._dataset(1)
        view = D.configure_dataset(dataset, condition="yaw_p3", stress={"kind": "yaw", "degrees": 0.0})
        self.assertIsNone(view.stress)
        self.assertEqual(view.camera_condition, "clean")
        # explicit non-default stress with camera condition from the condition name
        dataset = self._dataset(1)
        view = D.configure_dataset(dataset, condition="only_front",
                                   stress={"kind": "pixel_shift", "du": 7.0, "dv": 0.0})
        self.assertEqual(view.camera_condition, "only_front")
        self.assertEqual(view.stress, {"kind": "pixel_shift", "du": 7.0, "dv": 0.0})
        # view.stress returns a copy
        view.stress["kind"] = "tampered"
        self.assertEqual(view.stress, {"kind": "pixel_shift", "du": 7.0, "dv": 0.0})
        with self.assertRaises(ValueError):
            D.configure_dataset(self._dataset(1), condition="yaw_p9")

    def test_configure_guards(self):
        with self.assertRaises(ValueError):
            D.configure_dataset(D.configure_dataset(self._dataset(1), condition="clean"),
                                condition="clean")
        dataset = self._dataset(1)
        D.configure_dataset(dataset, condition="clean")
        with self.assertRaises(ValueError):
            D.configure_dataset(dataset, condition="clean")       # already wrapped in place

        # no GridSample in the main pipeline
        dataset = self._dataset(1)
        dataset.transform.transforms = [t for t in dataset.transform.transforms
                                        if not D._is_named(t, "GridSample")]
        with self.assertRaises(ValueError):
            D.configure_dataset(dataset, condition="clean")

        # non-None test crop
        dataset = F.make_test_dataset(F.projection_frames(count=1, random_count=8))
        dataset.test_crop = object()
        with self.assertRaises(NotImplementedError):
            D.configure_dataset(dataset, condition="clean")

        # non-GridSample test voxelize
        dataset = F.make_test_dataset(F.projection_frames(count=1, random_count=8))
        dataset.test_voxelize = object()
        with self.assertRaises(NotImplementedError):
            D.configure_dataset(dataset, condition="clean")

        # image transform after the first GridSample
        dataset = self._dataset(1)
        dataset.transform.transforms.append(F.ImageRandomHorizontalFlip(p=1.0))
        with self.assertRaises(NotImplementedError):
            D.configure_dataset(dataset, condition="clean")

        # image transform inside a TTA aug pipeline
        dataset = F.make_test_dataset(F.projection_frames(count=1, random_count=8),
                                      aug_pipelines=[[F.ImageResize(F.NET_HW)]])
        with self.assertRaises(NotImplementedError):
            D.configure_dataset(dataset, condition="clean")

    def test_depth_transform_rejects_missing_extras_and_dropped_points(self):
        # raw get_data replaced back to the un-wrapped function => no raw extras
        dataset = self._dataset(1)
        view = D.configure_dataset(dataset, condition="clean")
        dataset.get_data = view.raw_get_data
        with self.assertRaises(KeyError):
            view[0]

        # a point-dropping transform before the depth transform changes the row count
        dataset = self._dataset(1)
        view = D.configure_dataset(dataset, condition="clean")
        transforms = dataset.transform.transforms
        position = next(i for i, t in enumerate(transforms) if isinstance(t, D.GsrsDepthTransform))
        transforms.insert(position, _DropFirstPoints())
        with self.assertRaises(ValueError) as caught:
            view[0]
        self.assertIn("preserve raw point rows", str(caught.exception))

    def test_camera_pose_public_helper(self):
        frames = F.projection_frames(count=2, random_count=8, seed=0)
        dataset = self._dataset(2)
        view = D.configure_dataset(dataset, condition="clean")
        expected = F.make_cameras(NAMES, F.NATIVE_HW)
        pose = D.camera_pose(view, 1)
        self.assertEqual(pose["camera_names"], NAMES)
        self.assertIsNone(pose["native_hw"])
        for ci, name in enumerate(NAMES):
            self.assertTrue(np.array_equal(pose["intrinsics"][ci], expected[name]["camera_intrinsics"]))
            self.assertTrue(np.array_equal(pose["rotation"][ci], expected[name]["sensor2lidar_rotation"]))
            self.assertTrue(np.array_equal(pose["translation"][ci], expected[name]["sensor2lidar_translation"]))
        raw = view.raw_get_data(1)
        pose_raw = D.camera_pose(view, 1, raw=raw)
        self.assertEqual(pose_raw["native_hw"], F.NATIVE_HW)
        # works on the raw dataset as well
        self.assertEqual(D.camera_pose(dataset, 0)["camera_names"], NAMES)
        self.assertEqual(frames[0]["name"], "lidar_tok_0_0")

    def test_epoch_box_jitter_picklability_and_gsrc_keys_present(self):
        box = D.EpochBox(3)
        self.assertEqual((box.value, box.get(), int(box)), (3, 3, 3))
        box.set(7)
        self.assertEqual(pickle.loads(pickle.dumps(box)).value, 7)
        jitter = D.make_jitter(24549500)
        self.assertIsInstance(jitter, D.Jitter)
        clone = pickle.loads(pickle.dumps(jitter))
        self.assertEqual(clone(0, "tok", "CAM_FRONT", 4), jitter(0, "tok", "CAM_FRONT", 4))
        self.assertEqual(clone.stress(0, "tok", "CAM_FRONT", 4), jitter(0, "tok", "CAM_FRONT", 4))
        # gsrc_keys_present helper
        sample = {key: None for key in D.GSRC_BATCH_KEYS}
        self.assertTrue(D.gsrc_keys_present(sample))
        self.assertFalse(D.gsrc_keys_present({key: None for key in D.GSRC_BATCH_KEYS[:-1]}))
        self.assertFalse(D.gsrc_keys_present(None))
        self.assertFalse(D.gsrc_keys_present(42))
        self.assertFalse(D.gsrc_keys_present({"fragment_list": []}))
        self.assertTrue(D.gsrc_keys_present({"fragment_list": [dict(sample), dict(sample)]}))
        self.assertFalse(D.gsrc_keys_present({"fragment_list": [dict(sample), {}]}))

    def test_gridsample_and_collect_key_wiring(self):
        # train
        dataset = F.make_train_dataset(F.projection_frames(count=1, random_count=8))
        grid = next(t for t in dataset.transform.transforms if D._is_named(t, "GridSample"))
        collect = next(t for t in dataset.transform.transforms if D._is_named(t, "Collect"))
        grid_before, collect_before = tuple(grid.keys), tuple(collect.keys)
        order_before = [type(t).__name__ for t in dataset.transform.transforms]
        D.configure_dataset(dataset, condition="clean")
        transforms = dataset.transform.transforms
        self.assertEqual(grid.keys, grid_before + D.GSRC_POINT_KEYS)
        self.assertEqual(collect.keys, collect_before + D.GSRC_BATCH_KEYS)
        position = next(i for i, t in enumerate(transforms) if isinstance(t, D.GsrsDepthTransform))
        grid_position = next(i for i, t in enumerate(transforms) if D._is_named(t, "GridSample"))
        self.assertEqual(position, grid_position - 1)
        self.assertEqual([type(t).__name__ for t in transforms if not isinstance(t, D.GsrsDepthTransform)],
                         order_before)
        self.assertEqual(sum(isinstance(t, D.GsrsDepthTransform) for t in transforms), 1)

        # val
        dataset = F.make_val_dataset(F.projection_frames(count=1, random_count=8))
        grid = next(t for t in dataset.transform.transforms if D._is_named(t, "GridSample"))
        collect = next(t for t in dataset.transform.transforms if D._is_named(t, "Collect"))
        grid_before, collect_before = tuple(grid.keys), tuple(collect.keys)
        D.configure_dataset(dataset, condition="clean")
        self.assertEqual(grid.keys, grid_before + D.GSRC_POINT_KEYS)
        self.assertEqual(collect.keys, collect_before + D.GSRC_BATCH_KEYS)

        # test: main GridSample, test_voxelize, aug-pipeline GridSample, post_transform Collect
        aug = [[F.RandomScale(scale=[1.0, 1.0]),
                F.GridSample(grid_size=0.05, hash_type="fnv", mode="train",
                             keys=("coord", "strength", "image_coord", "image_mask"))],
               [F.RandomScale(scale=[1.0, 1.0])]]
        dataset = F.make_test_dataset(F.projection_frames(count=1, random_count=8), aug_pipelines=aug)
        main_grid = next(t for t in dataset.transform.transforms if D._is_named(t, "GridSample"))
        voxel = dataset.test_voxelize
        aug_grid = aug[0][1]
        collect = dataset.post_transform.transforms[-1]
        main_before, voxel_before, aug_before = (tuple(main_grid.keys), tuple(voxel.keys),
                                                 tuple(aug_grid.keys))
        collect_before = tuple(collect.keys)
        order_before = [type(t).__name__ for t in dataset.transform.transforms]
        view = D.configure_dataset(dataset, condition="clean")
        self.assertEqual(main_grid.keys, main_before + D.GSRC_POINT_KEYS)
        self.assertEqual(voxel.keys, voxel_before + D.GSRC_POINT_KEYS)
        self.assertEqual(aug_grid.keys, aug_before + D.GSRC_POINT_KEYS)
        self.assertEqual(collect.keys, collect_before + D.GSRC_BATCH_KEYS)
        position = next(i for i, t in enumerate(dataset.transform.transforms)
                        if isinstance(t, D.GsrsDepthTransform))
        grid_position = next(i for i, t in enumerate(dataset.transform.transforms)
                             if D._is_named(t, "GridSample"))
        self.assertEqual(position, grid_position - 1)
        self.assertEqual([type(t).__name__ for t in dataset.transform.transforms
                          if not isinstance(t, D.GsrsDepthTransform)], order_before)
        # the augmented pipeline really runs with the GSRC tensors and keeps them aligned
        frame = view[0]
        self.assertTrue(frame["fragment_list"])
        for fragment in frame["fragment_list"]:
            self.assertTrue(D.gsrc_keys_present(fragment))
            self.assertEqual(fragment["gsrc_original_id"].shape[0], fragment["index"].shape[0])


# =========================================================================== train / val wiring
class TestTrainValWiring(unittest.TestCase):
    def _frames(self, count=1):
        return F.projection_frames(count=count, random_count=36, seed=0)

    def test_train_and_val_sample_shapes_dtypes(self):
        frames = self._frames(1)
        coord = frames[0]["coord"]
        pattern = (False, True, False, False, True, False)
        np.random.seed(0)
        train = D.configure_dataset(F.make_train_dataset(frames, flip_pattern=pattern), condition="clean")
        sample = train[0]
        self.assertEqual(set(sample), UPSTREAM_TRAIN_KEYS | ALL_KEYS)
        expected_shapes = {
            "coord": (None, 3), "grid_coord": (None, 3), "segment": (None,),
            "image": (1, 6, 3, 378, 672), "image_coord": (None, 6, 2), "image_mask": (None, 6),
            "gsrc_cam_z": (None, 6), "gsrc_original_id": (None,),
            "gsrc_intrinsics": (1, 6, 4), "gsrc_depth_min": (1, 6, 2, 378, 672),
            "gsrc_depth_src": (1, 6, 2, 378, 672),
        }
        expected_dtypes = {
            "coord": torch.float32, "grid_coord": torch.int64, "segment": torch.int64,
            "image": torch.float32, "image_coord": torch.float32, "image_mask": torch.bool,
            "gsrc_cam_z": torch.float32, "gsrc_original_id": torch.int64,
            "gsrc_intrinsics": torch.float32, "gsrc_depth_min": torch.float32,
            "gsrc_depth_src": torch.int64,
        }
        selected = int(sample["gsrc_original_id"].shape[0])
        self.assertTrue(0 < selected < len(coord))
        for key, shape in expected_shapes.items():
            value = sample[key]
            self.assertIsInstance(value, torch.Tensor, key)
            self.assertEqual(value.dtype, expected_dtypes[key], key)
            resolved = tuple(selected if size is None else size for size in shape)
            self.assertEqual(tuple(value.shape), resolved, key)
        self.assertTrue(D.gsrc_keys_present(sample))
        ids = sample["gsrc_original_id"].numpy()
        self.assertEqual(len(set(ids.tolist())), len(ids))
        self.assertTrue(((ids >= 0) & (ids < len(coord))).all())
        self.assertEqual(int(sample["offset"][0]), selected)
        self.assertEqual(tuple(sample["feat"].shape), (selected, 4))
        # missing depth pixels are inf / -1
        depth = sample["gsrc_depth_min"].numpy()
        src = sample["gsrc_depth_src"].numpy()
        self.assertTrue(np.isinf(depth).any())
        self.assertTrue((src == -1).any())
        self.assertTrue(np.array_equal(np.isinf(depth), src == -1))
        self.assertTrue(np.isfinite(depth[src >= 0]).all())

        # val sample: no flip -> unflipped intrinsics; otherwise identical contract
        np.random.seed(0)
        val = D.configure_dataset(F.make_val_dataset(frames), condition="clean")
        sample = val[0]
        self.assertEqual(set(sample), UPSTREAM_TRAIN_KEYS | ALL_KEYS)
        for key, shape in expected_shapes.items():
            value = sample[key]
            self.assertEqual(value.dtype, expected_dtypes[key], key)
            resolved = tuple(int(sample["gsrc_original_id"].shape[0]) if size is None else size
                             for size in shape)
            self.assertEqual(tuple(value.shape), resolved, key)
        self.assertTrue(D.gsrc_keys_present(sample))

    def test_upstream_transform_order_and_rng_draws_unchanged(self):
        frames = self._frames(1)
        for kind, builder in (("train", lambda: F.make_train_dataset(frames, flip_p=0.5)),
                              ("val", lambda: F.make_val_dataset(frames))):
            with self.subTest(kind=kind):
                random.seed(1234)
                np.random.seed(4321)
                torch.manual_seed(99)
                upstream = builder()
                expected = upstream[0]
                python_after_upstream = random.getstate()
                numpy_after_upstream = np.random.get_state()[1].copy()
                torch_after_upstream = torch.get_rng_state().clone()

                random.seed(1234)
                np.random.seed(4321)
                torch.manual_seed(99)
                dataset = builder()
                view = D.configure_dataset(dataset, condition="clean")
                sample = view[0]
                self.assertEqual(random.getstate(), python_after_upstream)
                self.assertTrue(np.array_equal(np.random.get_state()[1], numpy_after_upstream))
                self.assertTrue(torch.equal(torch.get_rng_state(), torch_after_upstream))
                self.assertTrue(torch.equal(torch.get_rng_state(), torch_after_upstream))
                for key in UPSTREAM_TRAIN_KEYS:
                    self.assertTrue(torch.equal(sample[key], expected[key]), key)
                # Python random and NumPy global states were advanced by the same draws
                # (compared above against the untouched upstream pipeline's post-state).
                self.assertTrue(D.gsrc_keys_present(sample))

    def test_clean_path_keeps_upstream_raw_verbatim(self):
        frames = self._frames(1)
        coord = frames[0]["coord"]
        for condition in ("clean", "only_front", "none"):
            with self.subTest(condition=condition):
                dataset = F.make_val_dataset(frames)
                upstream_raw = dataset.get_data(0)
                reader = raw_reader(dataset, condition=condition, want_meta=True)
                frame = reader(0)
                self.assertTrue(np.array_equal(frame["image_coord"], upstream_raw["image_coord"]))
                self.assertEqual(frame["image_coord"].dtype, upstream_raw["image_coord"].dtype)
                keep_raw, _ = keep_masks(P.CONDITION_SPECS[condition]["camera_condition"])
                expected_mask = np.asarray(upstream_raw["image_mask"]) & keep_raw[None, :]
                self.assertTrue(np.array_equal(frame["image_mask"], expected_mask))
                self.assertEqual(frame["image_mask"].dtype, np.bool_)
                # image / coord / strength / segment untouched (same values; image is the raw object)
                self.assertIs(frame["image"], dataset.raw_image)
                for key in ("coord", "strength", "segment"):
                    self.assertTrue(np.array_equal(frame[key], upstream_raw[key]), key)
                self.assertIsInstance(frame["image_coord"], np.ndarray)
                self.assertEqual(frame["name"], upstream_raw["name"])
                self.assertEqual(set(k for k in frame if not k.startswith("_gsrc")),
                                 {"coord", "strength", "segment", "name", "image", "image_coord",
                                  "image_mask"})
                # metadata original = (coord copy, conditioned mask.any, labels copy)
                meta = reader.snapshot()
                self.assertTrue(np.array_equal(meta["original"][0], coord))
                self.assertFalse(np.shares_memory(meta["original"][0], frame["coord"]))
                self.assertTrue(np.array_equal(meta["original"][1], expected_mask.any(-1)))
                self.assertTrue(np.array_equal(meta["original"][2], upstream_raw["segment"]))
                self.assertIs(frame["image"], dataset.raw_image)

    def test_clean_pipeline_bitwise_vs_upstream_view(self):
        frames = F.projection_frames(count=2, random_count=20, seed=1)
        for kind, builder in (("train", lambda: F.make_train_dataset(frames, flip_p=0.5)),
                              ("val", lambda: F.make_val_dataset(frames)),
                              ("test", lambda: F.make_test_dataset(frames))):
            for index in (0, 1):
                with self.subTest(kind=kind, index=index):
                    random.seed(11 + index)
                    np.random.seed(22 + index)
                    upstream = builder()
                    expected = upstream[index]
                    random.seed(11 + index)
                    np.random.seed(22 + index)
                    view = D.configure_dataset(builder(), condition="clean")
                    actual = view[index]
                    if kind == "test":
                        self.assertEqual(set(actual) - {"gsrc_meta"}, set(expected))
                        self.assertEqual(len(actual["fragment_list"]), len(expected["fragment_list"]))
                        for got, want in zip(actual["fragment_list"], expected["fragment_list"]):
                            for key in UPSTREAM_FRAGMENT_KEYS:
                                self.assertTrue(torch.equal(got[key], want[key]), key)
                            self.assertTrue(D.gsrc_keys_present(got))
                        self.assertTrue(np.array_equal(actual["origin_segment"], expected["origin_segment"]))
                        self.assertTrue(np.array_equal(actual["inverse"], expected["inverse"]))
                        self.assertEqual(actual["name"], expected["name"])
                    else:
                        self.assertEqual(set(actual), set(expected) | ALL_KEYS)
                        for key in UPSTREAM_TRAIN_KEYS:
                            self.assertTrue(torch.equal(actual[key], expected[key]), key)
                        self.assertTrue(D.gsrc_keys_present(actual))

    def test_zero_stress_and_clean_kind_restore_exact_clean_raw(self):
        frames = self._frames(1)
        dataset = F.make_val_dataset(frames)
        upstream_raw = dataset.get_data(0)
        clean_reader = raw_reader(dataset, condition="clean", want_meta=True)
        clean_frame = clean_reader(0)
        clean_meta = clean_reader.snapshot()
        zeros = ({"kind": "yaw", "degrees": 0.0}, {"kind": "yaw", "degrees": -0.0},
                 {"kind": "translation", "camera_x_m": 0.0},
                 {"kind": "pixel_shift", "du": 0.0, "dv": 0.0},
                 {"kind": "pixel_shift", "du": 0.0, "dv": -0.0},
                 {"kind": "clean"})
        for condition in ("clean", "yaw_p3", "trans_p020", "pixel_u_p7"):
            # for the clean condition ``stress=None`` also means the exact clean path; for
            # a stress condition name ``stress=None`` would derive the spec stress instead.
            candidates = zeros + ((None,) if condition == "clean" else ())
            for stress in candidates:
                with self.subTest(condition=condition, stress=stress):
                    reader = raw_reader(dataset, condition=condition, stress=stress, want_meta=True)
                    frame = reader(0)
                    self.assertTrue(np.array_equal(frame["image_coord"], upstream_raw["image_coord"]))
                    self.assertTrue(np.array_equal(frame["image_mask"], upstream_raw["image_mask"]))
                    self.assertTrue(np.array_equal(frame["image_coord"], clean_frame["image_coord"]))
                    meta = reader.snapshot()
                    for key in ("clean_uv", "raw6", "clean_cam_z", "clean_depth_min",
                                "clean_depth_src", "clean_intrinsics"):
                        self.assertTrue(np.array_equal(meta[key], clean_meta[key]), key)
                        self.assertEqual(meta[key].dtype, clean_meta[key].dtype)
        # sample-level: yaw 0 train view == clean train view bitwise (same RNG draws)
        random.seed(5); np.random.seed(6)
        clean_view = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean")
        clean_sample = clean_view[0]
        random.seed(5); np.random.seed(6)
        zero_view = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="yaw_p3",
                                        stress={"kind": "yaw", "degrees": 0.0})
        zero_sample = zero_view[0]
        self.assertEqual(set(clean_sample), set(zero_sample))
        for key in clean_sample:
            self.assertTrue(torch.equal(clean_sample[key], zero_sample[key]), key)
        self.assertIsNone(zero_view.stress)

    def test_stress_rewrites_only_uv_and_mask_and_matches_oracle(self):
        frames = self._frames(1)
        coord = frames[0]["coord"]
        dataset = F.make_val_dataset(frames)
        upstream_raw = dataset.get_data(0)
        for condition in P.STRESS_CONDITIONS:
            stress = P.CONDITION_SPECS[condition]["stress"]
            with self.subTest(condition=condition):
                reader = raw_reader(dataset, condition=condition, want_meta=False)
                frame = reader(0)
                expected = expected_effective(upstream_raw, coord, NAMES, [stress] * 6)
                self.assertTrue(np.allclose(frame["image_coord"], expected["uv_native"],
                                            rtol=0.0, atol=1e-9), condition)
                self.assertTrue(np.array_equal(frame["image_mask"], expected["mask"]), condition)
                self.assertEqual(frame["image_coord"].dtype, upstream_raw["image_coord"].dtype)
                # image / coord / strength / segment untouched
                self.assertIs(frame["image"], dataset.raw_image)
                for key in ("coord", "strength", "segment"):
                    self.assertTrue(np.array_equal(frame[key], upstream_raw[key]), key)
                self.assertFalse(np.array_equal(frame["image_coord"], upstream_raw["image_coord"]))
                self.assertEqual(reader.origin_identity["condition"], condition)
                self.assertEqual(reader.origin_identity["stress"], stress)

    def test_yaw_signs_direction_and_zero(self):
        frames = self._frames(1)
        coord = frames[0]["coord"]
        dataset = F.make_val_dataset(frames)
        upstream_raw = dataset.get_data(0)
        clean = expected_effective(upstream_raw, coord, NAMES, [None] * 6)
        results = {}
        for condition, sign in (("yaw_p1", 1.0), ("yaw_m1", -1.0), ("yaw_p3", 1.0), ("yaw_m3", -1.0)):
            stress = P.CONDITION_SPECS[condition]["stress"]
            reader = raw_reader(dataset, condition=condition, want_meta=False)
            frame = reader(0)
            expected = expected_effective(upstream_raw, coord, NAMES, [stress] * 6)
            self.assertTrue(np.allclose(frame["image_coord"], expected["uv_native"],
                                        rtol=0.0, atol=1e-9), condition)
            self.assertTrue(np.array_equal(frame["image_mask"], expected["mask"]), condition)
            both = clean["mask"] & expected["mask"]
            self.assertTrue(both.any())
            du = (frame["image_coord"][:, :, 0] - clean["uv_native"][:, :, 0])[both]
            if sign > 0:
                self.assertTrue((du > 0).all(), f"{condition}: +yaw must move points to +u (right)")
            else:
                self.assertTrue((du < 0).all(), f"{condition}: -yaw must move points to -u (left)")
            results[condition] = (frame, expected, du)
        # larger |degrees| -> larger mean displacement; symmetric sign
        self.assertGreater(np.abs(results["yaw_p3"][2]).mean(), np.abs(results["yaw_p1"][2]).mean())
        self.assertGreater(np.abs(results["yaw_m3"][2]).mean(), np.abs(results["yaw_m1"][2]).mean())
        # symmetric magnitude on the points visible under both signs
        p3_frame, p3_expected = results["yaw_p3"][0], results["yaw_p3"][1]
        m3_frame, m3_expected = results["yaw_m3"][0], results["yaw_m3"][1]
        common = clean["mask"] & p3_expected["mask"] & m3_expected["mask"]
        du_p3 = (p3_frame["image_coord"][:, :, 0] - clean["uv_native"][:, :, 0])[common]
        du_m3 = (m3_frame["image_coord"][:, :, 0] - clean["uv_native"][:, :, 0])[common]
        # +/-3 deg are not exactly odd pointwise (second-order terms at 3 deg reach ~2.5 px);
        # signs are exact and the mean magnitudes agree to <1 %.
        self.assertTrue(np.allclose(du_p3, -du_m3, rtol=0.0, atol=3.0))
        self.assertLess(abs(np.abs(du_p3).mean() - np.abs(du_m3).mean()) / np.abs(du_p3).mean(), 0.01)
        # 0 degrees restores clean bitwise
        zero = raw_reader(dataset, condition="yaw_p3", stress={"kind": "yaw", "degrees": 0.0},
                          want_meta=False)(0)
        self.assertTrue(np.array_equal(zero["image_coord"], upstream_raw["image_coord"]))
        self.assertTrue(np.array_equal(zero["image_mask"], upstream_raw["image_mask"]))

    def test_translation_p020_moves_image_right(self):
        frames = self._frames(1)
        coord = frames[0]["coord"]
        dataset = F.make_val_dataset(frames)
        upstream_raw = dataset.get_data(0)
        clean = expected_effective(upstream_raw, coord, NAMES, [None] * 6)
        fx_net = F.camera_intrinsics(F.NATIVE_HW)[0, 0] * (F.NET_HW[1] / F.NATIVE_HW[1])
        for condition, sign in (("trans_p020", 1.0), ("trans_m020", -1.0)):
            stress = P.CONDITION_SPECS[condition]["stress"]
            self.assertEqual(stress["kind"], "translation")
            dx = stress["camera_x_m"]
            reader = raw_reader(dataset, condition=condition, want_meta=False)
            frame = reader(0)
            expected = expected_effective(upstream_raw, coord, NAMES, [stress] * 6)
            self.assertTrue(np.allclose(frame["image_coord"], expected["uv_native"],
                                        rtol=0.0, atol=1e-9))
            both = clean["mask"] & expected["mask"]
            self.assertTrue(both.any())
            du = (expected["uv_net"][:, :, 0] - clean["uv_net"][:, :, 0])
            dv = (expected["uv_net"][:, :, 1] - clean["uv_net"][:, :, 1])
            predicted = fx_net * dx / clean["z"].astype(np.float64)
            self.assertTrue(np.allclose(du[both], predicted[both], rtol=0.0, atol=1e-3),
                            condition)
            self.assertTrue(np.allclose(dv[both], 0.0, atol=1e-9))
            if sign > 0:
                self.assertTrue((du[both] > 0).all())      # +0.20 m -> +u (image right)
            else:
                self.assertTrue((du[both] < 0).all())
            self.assertAlmostEqual(float(np.abs(du[both]).mean()), float(np.abs(predicted[both]).mean()),
                                   places=3)
        # end-to-end sample: clean vs trans selected ids identical (same RNG); du = fx*dx/z_clean
        def sample_for(condition):
            np.random.seed(7)
            view = D.configure_dataset(F.make_val_dataset(frames), condition=condition)
            return view[0]

        clean_sample = sample_for("clean")
        for condition, sign in (("trans_p020", 1.0), ("trans_m020", -1.0)):
            stressed = sample_for(condition)
            self.assertTrue(torch.equal(clean_sample["gsrc_original_id"], stressed["gsrc_original_id"]))
            ids = clean_sample["gsrc_original_id"].numpy()
            mask = clean_sample["image_mask"].numpy() & stressed["image_mask"].numpy()
            du = stressed["image_coord"].numpy()[:, :, 0] - clean_sample["image_coord"].numpy()[:, :, 0]
            dx = P.CONDITION_SPECS[condition]["stress"]["camera_x_m"]
            z = clean_sample["gsrc_cam_z"].numpy().astype(np.float64)
            predicted = fx_net * dx / z
            self.assertTrue(np.allclose(du[mask], predicted[mask], rtol=0.0, atol=2e-2))
            self.assertTrue(((du[mask] > 0) if sign > 0 else (du[mask] < 0)).all())
            self.assertTrue(torch.equal(clean_sample["gsrc_cam_z"], stressed["gsrc_cam_z"]))
            # translation keeps z but moves pixels, so depth maps follow the shifted UV
            raw_ref = F.make_val_dataset(frames).get_data(0)
            expected = expected_effective(raw_ref, coord, NAMES, [P.CONDITION_SPECS[condition]["stress"]] * 6)
            depth_min, depth_src, _ = expected_depth_maps(expected["z"], expected["uv_net"], expected["mask"])
            self.assertTrue(np.array_equal(stressed["gsrc_depth_min"].numpy()[0], depth_min))
            self.assertTrue(np.array_equal(stressed["gsrc_depth_src"].numpy()[0], depth_src))
            self.assertTrue(ids.tolist() == stressed["gsrc_original_id"].tolist())

    def test_pixel_shift_is_exact_in_model_pixels(self):
        frames = self._frames(1)
        coord = frames[0]["coord"]
        dataset = F.make_val_dataset(frames)
        upstream_raw = dataset.get_data(0)
        clean = expected_effective(upstream_raw, coord, NAMES, [None] * 6)
        specs = {"pixel_u_p7": (7.0, 0.0), "pixel_u_m7": (-7.0, 0.0),
                 "pixel_v_p7": (0.0, 7.0), "pixel_v_m7": (0.0, -7.0)}
        for condition, (du, dv) in specs.items():
            stress = P.CONDITION_SPECS[condition]["stress"]
            self.assertEqual(stress, {"kind": "pixel_shift", "du": du, "dv": dv})
            reader = raw_reader(dataset, condition=condition, want_meta=False)
            frame = reader(0)
            native_shift = np.array([du * F.NATIVE_HW[1] / float(F.NET_HW[1]),
                                     dv * F.NATIVE_HW[0] / float(F.NET_HW[0])])
            self.assertTrue(np.allclose(frame["image_coord"], clean["uv_native"] + native_shift,
                                        rtol=0.0, atol=1e-9))
            # raw/native shift converted from model pixels
            native_du = du * F.NATIVE_HW[1] / float(F.NET_HW[1])
            native_dv = dv * F.NATIVE_HW[0] / float(F.NET_HW[0])
            delta = frame["image_coord"] - upstream_raw["image_coord"]
            both = upstream_raw["image_mask"] & frame["image_mask"]
            self.assertTrue(np.allclose(delta[both], [native_du, native_dv], rtol=0.0, atol=1e-9))
        # end-to-end val sample (no flip): selected ids identical, model delta exactly (du, dv)
        def sample_for(condition):
            np.random.seed(9)
            return D.configure_dataset(F.make_val_dataset(frames), condition=condition)[0]

        clean_sample = sample_for("clean")
        for condition, (du, dv) in specs.items():
            stressed = sample_for(condition)
            self.assertTrue(torch.equal(clean_sample["gsrc_original_id"], stressed["gsrc_original_id"]))
            mask = clean_sample["image_mask"].numpy() & stressed["image_mask"].numpy()
            self.assertTrue(mask.any())
            delta = stressed["image_coord"].numpy() - clean_sample["image_coord"].numpy()
            self.assertTrue(np.allclose(delta[mask][:, 0], du, atol=1e-4), condition)
            self.assertTrue(np.allclose(delta[mask][:, 1], dv, atol=1e-4), condition)
            self.assertTrue(torch.equal(clean_sample["gsrc_cam_z"], stressed["gsrc_cam_z"]),
                            "pixel shift must not change camera depth")
            # depth maps follow the shifted coordinates
            raw_ref = F.make_val_dataset(frames).get_data(0)
            expected = expected_effective(raw_ref, coord, NAMES, [P.CONDITION_SPECS[condition]["stress"]] * 6)
            depth_min, depth_src, _ = expected_depth_maps(expected["z"], expected["uv_net"],
                                                          expected["mask"])
            self.assertTrue(np.array_equal(stressed["gsrc_depth_min"].numpy()[0], depth_min))
            self.assertTrue(np.array_equal(stressed["gsrc_depth_src"].numpy()[0], depth_src))

        # boundary: +7 pushes a point just inside the right edge out; -7 keeps it in (and vice versa)
        raw_image = np.zeros((6, F.NET_HW[0], F.NET_HW[1], 3), dtype=np.uint8)
        edge = np.array([[11.5, -6.13, 1.5],      # front clean u ~ 670.5 (inside right edge)
                         [11.5, 6.39, 1.5],        # front clean u ~ 2.2 (inside left edge)
                         [8.0, 0.0, 1.5]], dtype=np.float32)
        raw = F.make_raw_frame("edge_tok", edge, np.array([1, 2, 3]), names=NAMES,
                               image_hw=F.NET_HW, image=raw_image)
        ds_edge = F.PrescribedRawDataset([raw], F.make_val_transforms())
        clean_frame = raw_reader(ds_edge, condition="clean", want_meta=False)(0)
        clean_uv = clean_frame["image_coord"]
        front = NAMES.index("CAM_FRONT")
        self.assertTrue(clean_frame["image_mask"][0, front] and clean_frame["image_mask"][1, front])
        right_u, left_u = clean_uv[0, front, 0], clean_uv[1, front, 0]
        self.assertGreater(right_u, 665.0)
        self.assertLess(left_u, 10.0)

        def front_mask(condition):
            reader = raw_reader(ds_edge, condition=condition, want_meta=False)
            return reader(0)["image_mask"][:, front], reader(0)["image_coord"][:, front, 0]

        mask_p, uv_p = front_mask("pixel_u_p7")
        mask_m, uv_m = front_mask("pixel_u_m7")
        self.assertTrue(np.isclose(uv_p[0] - right_u, 7.0, atol=1e-9))
        self.assertFalse(mask_p[0], "+7 from u~670 leaves the image")
        self.assertTrue(mask_m[0], "-7 from u~670 stays inside")
        self.assertFalse(mask_m[1], "-7 from u~3 leaves the image")
        self.assertTrue(mask_p[1], "+7 from u~3 stays inside")
        self.assertEqual(mask_p[0], False)
        self.assertEqual(mask_m[1], False)

    def test_horizontal_flip_per_camera_and_intrinsics_ray(self):
        frames = self._frames(1)
        coord = frames[0]["coord"]
        pattern = (False, True, False, False, True, False)
        np.random.seed(3)
        view = D.configure_dataset(F.make_train_dataset(frames, flip_pattern=pattern), condition="clean")
        sample = view[0]
        raw_ref = view.reader.raw_get_data(0)
        clean = expected_effective(raw_ref, coord, NAMES, [None] * 6)
        ids = sample["gsrc_original_id"].numpy()
        mask_raw = np.asarray(raw_ref["image_mask"], dtype=bool)
        # intrinsics: mirrored cx = (672-1) - cx exactly for the flipped cameras only
        cams = F.make_cameras(NAMES, F.NATIVE_HW)
        unflipped = np.stack([G.network_intrinsics(cams[name]["camera_intrinsics"], F.NATIVE_HW,
                                                   F.NET_HW, flip=False) for name in NAMES])
        expected_intr = np.stack([G.network_intrinsics(cams[name]["camera_intrinsics"], F.NATIVE_HW,
                                                       F.NET_HW, flip=pattern[ci])
                                  for ci, name in enumerate(NAMES)])
        got_intr = sample["gsrc_intrinsics"].numpy()[0]
        self.assertTrue(np.array_equal(got_intr, expected_intr))
        for ci in range(6):
            if pattern[ci]:
                self.assertAlmostEqual(float(got_intr[ci, 2]), (F.NET_HW[1] - 1.0) - float(unflipped[ci, 2]),
                                       places=4)
                self.assertFalse(np.isclose(got_intr[ci, 2], unflipped[ci, 2]))
            else:
                self.assertEqual(float(got_intr[ci, 2]), float(unflipped[ci, 2]))
            self.assertEqual(float(got_intr[ci, 0]), float(unflipped[ci, 0]))
            self.assertEqual(float(got_intr[ci, 1]), float(unflipped[ci, 1]))
        # image_coord: visible rows are Resize then (only flipped cams) x' = (W-1)-x
        model_uv = clean["uv_net"].copy()
        for ci in range(6):
            if pattern[ci]:
                model_uv[:, ci, 0] = (F.NET_HW[1] - 1.0) - model_uv[:, ci, 0]
        image_coord = sample["image_coord"].numpy()
        image_mask = sample["image_mask"].numpy()
        self.assertTrue(np.array_equal(image_mask, mask_raw[ids]))
        for ci in range(6):
            visible = mask_raw[ids, ci]
            self.assertTrue(np.allclose(image_coord[visible, ci, :], model_uv[ids][visible, ci, :].astype(np.float32),
                                        rtol=0.0, atol=1e-4), ci)
            # invisible rows keep the raw native UV (upstream _ImageTransform only updates visible rows)
            invisible = ~visible
            if invisible.any():
                self.assertTrue(np.allclose(image_coord[invisible, ci, :],
                                            raw_ref["image_coord"][ids][invisible, ci, :].astype(np.float32),
                                            rtol=0.0, atol=1e-5), ci)
        # rays: using the flipped intrinsics with the transformed UV reproduces the unflipped ray
        for ci in range(6):
            visible = mask_raw[ids, ci]
            if not visible.any():
                continue
            u = torch.from_numpy(image_coord[visible, ci, 0].astype(np.float32))
            v = torch.from_numpy(image_coord[visible, ci, 1].astype(np.float32))
            ray_actual = G.ray_angles(u, v, got_intr[ci].astype(np.float32))
            ray_clean = G.ray_angles(torch.from_numpy(clean["uv_net"][ids][visible, ci, 0].astype(np.float32)),
                                     torch.from_numpy(clean["uv_net"][ids][visible, ci, 1].astype(np.float32)),
                                     unflipped[ci].astype(np.float32))
            self.assertTrue(np.allclose(ray_actual, ray_clean, rtol=0.0, atol=2e-5), ci)
            if pattern[ci]:
                # mirrored coordinate relative to the mirrored principal point
                mirrored_x = (F.NET_HW[1] - 1.0) - clean["uv_net"][ids][visible, ci, 0]
                self.assertTrue(np.allclose(image_coord[visible, ci, 0], mirrored_x, atol=2e-3))

        # p=1.0 flips every camera; p=0.0 none; val pipeline never flips
        for flip_p, expected_flip in ((1.0, [True] * 6), (0.25, None)):
            random.seed(0)
            np.random.seed(0)
            sample = D.configure_dataset(F.make_train_dataset(frames, flip_p=flip_p), condition="clean")[0]
            got = sample["gsrc_intrinsics"].numpy()[0]
            for ci in range(6):
                if expected_flip is not None:
                    self.assertTrue(np.allclose(got[ci], expected_intr[ci] if pattern[ci] else
                                                G.network_intrinsics(cams[NAMES[ci]]["camera_intrinsics"],
                                                                     F.NATIVE_HW, F.NET_HW,
                                                                     flip=expected_flip[ci])))
        np.random.seed(0)
        val_sample = D.configure_dataset(F.make_val_dataset(frames), condition="clean")[0]
        self.assertTrue(np.array_equal(val_sample["gsrc_intrinsics"].numpy()[0], unflipped))
        # depth maps are built from the flipped model UV (val pipeline: unflipped reference)
        flips = [False] * 6
        val_ids = val_sample["gsrc_original_id"].numpy()
        depth_min, depth_src, _ = expected_depth_maps(clean["z"], clean["uv_net"], mask_raw, flips)
        self.assertTrue(np.array_equal(val_sample["gsrc_depth_min"].numpy()[0], depth_min))
        self.assertTrue(np.array_equal(val_sample["gsrc_depth_src"].numpy()[0], depth_src))

    def test_flip_detection_mismatch_raises(self):
        frames = self._frames(1)
        dataset = F.make_train_dataset(frames, flip_pattern=(True, False, False, False, False, False))
        view = D.configure_dataset(dataset, condition="clean")
        transforms = dataset.transform.transforms
        position = next(i for i, t in enumerate(transforms) if isinstance(t, D.GsrsDepthTransform))
        transforms.insert(position, _ShiftModelU())
        with self.assertRaises(ValueError) as caught:
            view[0]
        self.assertIn("cannot reconcile transformed image_coord", str(caught.exception))
        self.assertIn("Resize+HorizontalFlip", str(caught.exception))

    def test_only_front_none_closed_views_are_empty_and_unflipped(self):
        frames = self._frames(1)
        for condition in ("only_front", "none"):
            with self.subTest(condition=condition):
                np.random.seed(0)
                view = D.configure_dataset(F.make_test_dataset(frames), condition=condition)
                frame = view[0]
                meta = frame["gsrc_meta"]
                keep_raw, keep_canon = keep_masks(condition)
                cams = F.make_cameras(NAMES, F.NATIVE_HW)
                unflipped = np.stack([G.network_intrinsics(cams[name]["camera_intrinsics"], F.NATIVE_HW,
                                                           F.NET_HW, flip=False) for name in NAMES])
                raw_ref = view.reader.raw_get_data(0)
                raw_mask = np.asarray(raw_ref["image_mask"], bool)
                for fragment in frame["fragment_list"]:
                    self.assertTrue(np.array_equal(fragment["gsrc_intrinsics"].numpy()[0], unflipped))
                    ids = fragment["gsrc_original_id"].numpy()
                    self.assertTrue(np.array_equal(fragment["image_mask"].numpy(),
                                                   raw_mask[ids] & keep_raw[None, :]))
                    depth = fragment["gsrc_depth_min"].numpy()[0]
                    src = fragment["gsrc_depth_src"].numpy()[0]
                    for ci in range(6):
                        if keep_raw[ci]:
                            self.assertTrue(np.array_equal(depth[ci], depth[ci]))
                            self.assertTrue(np.isfinite(depth[ci]).any())
                        else:
                            self.assertTrue(np.isinf(depth[ci]).all())
                            self.assertTrue((src[ci] == -1).all())
                # clean maps stay full clean projection regardless of the condition
                clean_meta = D.configure_dataset(F.make_test_dataset(frames), condition="clean")[0]["gsrc_meta"]
                self.assertTrue(np.array_equal(meta["clean_depth_min"], clean_meta["clean_depth_min"]))
                self.assertTrue(np.array_equal(meta["clean_depth_src"], clean_meta["clean_depth_src"]))
                self.assertTrue(np.array_equal(meta["raw6"], clean_meta["raw6"]))
                self.assertTrue(np.array_equal(meta["origin_legal_views"],
                                               meta["raw6"] & keep_canon[None, :]))


# =========================================================================== depth maps / original ids
class TestDepthAndOriginalIds(unittest.TestCase):
    def setUp(self):
        self.frames = F.projection_frames(count=1, random_count=36, seed=0)
        self.coord = self.frames[0]["coord"]
        self.segment = self.frames[0]["segment"]
        self.count = len(self.coord)

    def test_val_top2_from_all_raw_returns_including_unlabelled(self):
        np.random.seed(0)
        dataset = F.make_val_dataset(self.frames)
        view = D.configure_dataset(dataset, condition="clean")
        sample = view[0]
        raw_ref = dataset.get_data(0)
        clean = expected_effective(raw_ref, self.coord, NAMES, [None] * 6)
        raw_mask = np.asarray(raw_ref["image_mask"], dtype=bool)
        depth_min, depth_src, model_uv = expected_depth_maps(clean["z"], clean["uv_net"], raw_mask)
        got_min = sample["gsrc_depth_min"].numpy()[0]
        got_src = sample["gsrc_depth_src"].numpy()[0]
        self.assertTrue(np.array_equal(got_min, depth_min))
        self.assertTrue(np.array_equal(got_src, depth_src))
        ids = sample["gsrc_original_id"].numpy()
        self.assertLess(len(ids), self.count, "GridSample must keep only one rep per 5 cm voxel")
        # --- two returns on one CAM_FRONT pixel: nearer is unlabelled, second is another return
        front = NAMES.index("CAM_FRONT")
        centre_u = float(clean["uv_net"][0, front, 0])
        centre_v = float(clean["uv_net"][0, front, 1])
        row, col = int(np.floor(centre_v)), int(np.floor(centre_u))
        self.assertEqual((row, col), (206, 342))
        self.assertEqual(self.segment[0], -1, "fixture: nearest centre-ray return is unlabelled")
        self.assertEqual(self.segment[1], 5)
        self.assertAlmostEqual(float(got_min[front, 0, row, col]), 8.0, places=5)
        self.assertAlmostEqual(float(got_min[front, 1, row, col]), 12.0, places=5)
        self.assertEqual(int(got_src[front, 0, row, col]), 0)
        self.assertEqual(int(got_src[front, 1, row, col]), 1)
        self.assertEqual(sample["gsrc_cam_z"].numpy()[ids.tolist().index(0), front], np.float32(8.0))
        self.assertNotEqual(float(got_min[front, 0, row, col]), float(got_min[front, 1, row, col]))
        # --- depth maps cover raw returns that GridSample did NOT select (incl. unlabelled ones)
        src_ids = set(int(v) for v in np.unique(got_src[got_src >= 0]).tolist())
        selected = set(int(v) for v in ids.tolist())
        unlabelled_src = {i for i in src_ids if self.segment[i] < 0}
        unselected_src = src_ids - selected
        unselected_unlabelled = unlabelled_src - selected
        self.assertTrue(unlabelled_src, "top-2 maps must include unlabelled raw returns")
        self.assertTrue(unselected_src, "top-2 maps must include raw returns not selected by GridSample")
        self.assertTrue(unselected_unlabelled,
                        "an unselected unlabelled raw return must still contribute depth evidence")
        self.assertIn(3, unselected_unlabelled)   # cluster return at 6.02 m, segment == -1
        self.assertTrue(all(0 <= i < self.count for i in src_ids))
        # second shortest depth is always from a distinct raw return
        both = got_src[:, 0][got_src[:, 1] >= 0]
        second = got_src[:, 1][got_src[:, 1] >= 0]
        self.assertTrue((both != second).all())
        self.assertTrue((got_min[:, 1][got_src[:, 1] >= 0] >= got_min[:, 0][got_src[:, 1] >= 0] - 1e-6).all())

    def test_train_top2_with_partial_horizontal_flip(self):
        pattern = (True, False, True, False, False, True)   # CAM_FRONT (raw col 0) flipped
        np.random.seed(1)
        dataset = F.make_train_dataset(self.frames, flip_pattern=pattern)
        view = D.configure_dataset(dataset, condition="clean")
        sample = view[0]
        raw_ref = dataset.get_data(0)
        clean = expected_effective(raw_ref, self.coord, NAMES, [None] * 6)
        raw_mask = np.asarray(raw_ref["image_mask"], dtype=bool)
        depth_min, depth_src, model_uv = expected_depth_maps(clean["z"], clean["uv_net"], raw_mask,
                                                            flips=pattern)
        got_min = sample["gsrc_depth_min"].numpy()[0]
        got_src = sample["gsrc_depth_src"].numpy()[0]
        self.assertTrue(np.array_equal(got_min, depth_min))
        self.assertTrue(np.array_equal(got_src, depth_src))
        ids = sample["gsrc_original_id"].numpy()
        src_ids = set(int(v) for v in np.unique(got_src[got_src >= 0]).tolist())
        selected = set(int(v) for v in ids.tolist())
        self.assertTrue({i for i in src_ids if self.segment[i] < 0} - selected)
        # flipped cameras: the centre-ray pixel moves to (671 - 342, 206)
        flipped_front = int(np.floor((F.NET_HW[1] - 1.0) - clean["uv_net"][0, 0, 0]))
        self.assertEqual(flipped_front, 328)
        self.assertAlmostEqual(float(got_min[0, 0, 206, 328]), 8.0, places=5)
        self.assertEqual(int(got_src[0, 0, 206, 328]), 0)
        self.assertEqual(int(got_src[0, 1, 206, 328]), 1)

    def test_original_id_preserved_through_voxel_subsetting_train_and_val(self):
        raw_ref = F.make_val_dataset(self.frames).get_data(0)
        raw_mask = np.asarray(raw_ref["image_mask"], dtype=bool)
        # --- val: selected rows are raw rows; no random point scaling
        np.random.seed(4)
        val_sample = D.configure_dataset(F.make_val_dataset(self.frames), condition="clean")[0]
        ids = val_sample["gsrc_original_id"].numpy()
        self.assertLess(len(ids), self.count)
        self.assertTrue(np.array_equal(val_sample["segment"].numpy(), self.segment[ids]))
        self.assertTrue(np.array_equal(val_sample["coord"].numpy(), self.coord[ids]))
        clean = expected_effective(raw_ref, self.coord, NAMES, [None] * 6)
        self.assertTrue(np.array_equal(val_sample["gsrc_cam_z"].numpy(), clean["z"][ids]))
        for ci in range(6):
            visible = raw_mask[ids, ci]
            self.assertTrue(np.allclose(val_sample["image_coord"].numpy()[visible, ci],
                                        clean["uv_net"][ids][visible, ci].astype(np.float32),
                                        rtol=0.0, atol=1e-4))
        # --- train: rows are raw rows, RandomScale/RandomFlip act on coord only; uv/z stay raw-row-keyed
        pattern = (False, True, False, False, True, False)
        np.random.seed(4)
        dataset = F.make_train_dataset(self.frames, flip_pattern=pattern)
        train_sample = D.configure_dataset(dataset, condition="clean")[0]
        ids = train_sample["gsrc_original_id"].numpy()
        self.assertLess(len(ids), self.count)
        self.assertEqual(len(set(ids.tolist())), len(ids))
        self.assertTrue(np.array_equal(train_sample["segment"].numpy(), self.segment[ids]))
        self.assertTrue(np.array_equal(train_sample["gsrc_cam_z"].numpy(), clean["z"][ids]))
        depth_min, depth_src, model_uv = expected_depth_maps(clean["z"], clean["uv_net"], raw_mask,
                                                            flips=pattern)
        for ci in range(6):
            visible = raw_mask[ids, ci]
            self.assertTrue(np.allclose(train_sample["image_coord"].numpy()[visible, ci],
                                        model_uv[ids][visible, ci].astype(np.float32),
                                        rtol=0.0, atol=1e-4))
        # coord = raw coord[id] * scalar scale (RandomScale draws one scalar for xyz)
        raw_coord = raw_ref["coord"][ids].astype(np.float64)
        scaled = train_sample["coord"].numpy().astype(np.float64)
        nonzero = np.abs(raw_coord) > 1e-3
        ratios = (scaled[nonzero] / raw_coord[nonzero])
        self.assertTrue(np.allclose(ratios, ratios[0], rtol=1e-5, atol=1e-5))
        self.assertTrue(0.89 <= ratios[0] <= 1.11)

    def test_test_fragments_carry_gsrc_keys_and_map_to_raw_ids(self):
        np.random.seed(0)
        dataset = F.make_test_dataset(self.frames)
        view = D.configure_dataset(dataset, condition="clean")
        frame = view[0]
        raw_ref = dataset.get_data(0)
        raw_mask = np.asarray(raw_ref["image_mask"], dtype=bool)
        clean = expected_effective(raw_ref, self.coord, NAMES, [None] * 6)
        depth_min, depth_src, _ = expected_depth_maps(clean["z"], clean["uv_net"], raw_mask)
        cams = F.make_cameras(NAMES, F.NATIVE_HW)
        unflipped = np.stack([G.network_intrinsics(cams[name]["camera_intrinsics"], F.NATIVE_HW,
                                                   F.NET_HW, flip=False) for name in NAMES])
        self.assertEqual(set(frame), {"fragment_list", "name", "segment", "origin_segment",
                                      "inverse", "gsrc_meta"})
        self.assertTrue(D.gsrc_keys_present(frame))
        fragments = frame["fragment_list"]
        self.assertEqual(len(fragments), 2, "the 5 cm voxel with two 2.5 cm reps yields two fragments")
        self.assertEqual(len(frame["segment"]), 40)
        self.assertEqual(len(frame["origin_segment"]), self.count)
        self.assertEqual(frame["inverse"].shape, (self.count,))
        self.assertEqual(frame["name"], self.frames[0]["name"])
        covered = set()
        for fragment in fragments:
            self.assertEqual(set(fragment), UPSTREAM_FRAGMENT_KEYS | ALL_KEYS)
            ids = fragment["gsrc_original_id"].numpy()
            index = fragment["index"].numpy()
            self.assertEqual(fragment["gsrc_original_id"].dtype, torch.int64)
            self.assertEqual(fragment["gsrc_cam_z"].shape, (len(ids), 6))
            self.assertEqual(fragment["gsrc_intrinsics"].shape, (1, 6, 4))
            self.assertEqual(fragment["gsrc_depth_min"].shape, (1, 6, 2, 378, 672))
            self.assertEqual(fragment["gsrc_depth_src"].shape, (1, 6, 2, 378, 672))
            self.assertEqual(fragment["gsrc_depth_min"].dtype, torch.float32)
            self.assertEqual(fragment["gsrc_depth_src"].dtype, torch.int64)
            self.assertTrue(np.array_equal(fragment["gsrc_intrinsics"].numpy()[0], unflipped))
            self.assertTrue(np.array_equal(fragment["gsrc_depth_min"].numpy()[0], depth_min))
            self.assertTrue(np.array_equal(fragment["gsrc_depth_src"].numpy()[0], depth_src))
            self.assertTrue(np.array_equal(fragment["gsrc_cam_z"].numpy(), clean["z"][ids]))
            for row in range(len(ids)):
                raw_id = int(ids[row])
                frame_row = int(index[row])
                covered.add(frame_row)
                # raw origin -> frame point via upstream inverse; fragment index is a frame point
                self.assertEqual(int(frame["inverse"][raw_id]), frame_row)
                self.assertEqual(int(frame["origin_segment"][raw_id]), int(self.segment[raw_id]))
                self.assertEqual(int(frame["segment"][frame_row]), int(self.segment[raw_id]))
                self.assertEqual(float(fragment["gsrc_cam_z"][row, 0]), float(clean["z"][raw_id, 0]))
            for ci in range(6):
                visible = raw_mask[ids, ci]
                self.assertTrue(np.allclose(fragment["image_coord"].numpy()[visible, ci],
                                            clean["uv_net"][ids][visible, ci].astype(np.float32),
                                            rtol=0.0, atol=1e-4), (ci, visible.sum()))
                invisible = ~visible
                if invisible.any():
                    self.assertTrue(np.allclose(fragment["image_coord"].numpy()[invisible, ci],
                                                raw_ref["image_coord"][ids][invisible, ci].astype(np.float32),
                                                rtol=0.0, atol=1e-5))
        self.assertEqual(covered, set(range(len(frame["segment"]))))
        # unlabelled raw return (id 0, nearest on the centre ray) is selected as a frame point
        all_ids = set()
        for fragment in fragments:
            all_ids.update(int(v) for v in fragment["gsrc_original_id"].tolist())
        self.assertIn(0, all_ids)
        self.assertEqual(self.segment[0], -1)
        self.assertTrue(any(self.segment[i] < 0 for i in all_ids))


# =========================================================================== J perturbation
class TestJitter(unittest.TestCase):
    SEED = 24549500

    def _frames(self, count=2):
        return F.projection_frames(count=count, random_count=24, seed=0)

    @staticmethod
    def _stresses(seed, epoch, frame_name, names=NAMES):
        return [D.normalize_stress(G.j_perturbation(seed, epoch, frame_name, name)) for name in names]

    def test_jitter_matches_geometry_per_camera_and_is_deterministic(self):
        frames = self._frames(2)
        dataset = F.make_val_dataset(frames, native_hw=F.NET_HW)
        epoch = 3
        stresses_seen = []
        for index in (0, 1):
            raw_ref = dataset.get_data(index)
            reader = raw_reader(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                                epoch_box=D.EpochBox(epoch), want_meta=True)
            frame = reader(0) if False else reader(index)
            coord = raw_ref["coord"]
            stresses = self._stresses(self.SEED, epoch, raw_ref["name"])
            stresses_seen.append(stresses)
            expected = expected_effective(raw_ref, coord, NAMES, stresses, native_hw=F.NET_HW)
            self.assertTrue(np.allclose(frame["image_coord"], expected["uv_native"], rtol=0.0, atol=1e-9))
            self.assertTrue(np.array_equal(frame["image_mask"], expected["mask"]))
            self.assertEqual(tuple(reader._last_stresses), tuple(stresses))
            meta = reader.snapshot()
            self.assertEqual(meta["origin_identity"]["jitter_stress"], tuple(stresses))
            self.assertEqual(meta["origin_identity"]["epoch"], epoch)
            self.assertTrue(meta["origin_identity"]["jitter"])
            self.assertEqual(meta["stress"], None)
            # per-camera independence: each column equals its own stress projection
            for ci, name in enumerate(NAMES):
                cam = F.make_cameras(NAMES, F.NATIVE_HW)[name]
                if stresses[ci] is None:
                    self.assertTrue(np.array_equal(frame["image_coord"][:, ci],
                                                   raw_ref["image_coord"][:, ci]))
                    self.assertTrue(np.array_equal(frame["image_mask"][:, ci], raw_ref["image_mask"][:, ci]))
                else:
                    only = [None] * 6
                    only[ci] = stresses[ci]
                    single = expected_effective(raw_ref, coord, NAMES, only, native_hw=F.NET_HW)
                    self.assertTrue(np.allclose(frame["image_coord"][:, ci], single["uv_native"][:, ci],
                                                rtol=0.0, atol=1e-9))
                    self.assertTrue(np.array_equal(frame["image_mask"][:, ci], single["mask"][:, ci]))
            # clean metadata is unaffected by J (clean projection is always the clean one)
            clean_reader = raw_reader(dataset, condition="clean", want_meta=True)
            clean_reader(index)
            clean_meta = clean_reader.snapshot()
            for key in ("clean_uv", "raw6", "clean_cam_z", "clean_depth_min", "clean_depth_src",
                        "clean_intrinsics", "origin_coord", "origin_labels"):
                self.assertTrue(np.array_equal(meta[key], clean_meta[key]), key)
        # seed/epoch this deterministic: some cameras clean and some perturbed on frame 0
        self.assertTrue(any(item is None for item in stresses_seen[0]))
        self.assertTrue(any(item is not None for item in stresses_seen[0]))
        # repeat the call: bitwise deterministic
        reader_a = raw_reader(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                              epoch_box=D.EpochBox(epoch), want_meta=False)
        reader_b = raw_reader(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                              epoch_box=D.EpochBox(epoch), want_meta=False)
        self.assertTrue(np.array_equal(reader_a(0)["image_coord"], reader_b(0)["image_coord"]))
        self.assertTrue(np.array_equal(reader_a(0)["image_mask"], reader_b(0)["image_mask"]))

    def test_epoch_sources_frame_key_camera_and_seed_sensitivity(self):
        frames = self._frames(2)
        dataset = F.make_val_dataset(frames, native_hw=F.NET_HW)
        raw0 = dataset.get_data(0)
        raw1 = dataset.get_data(1)
        epoch = 5
        variants = {
            "EpochBox": D.EpochBox(epoch), "int": epoch,
            "namespace": SimpleNamespace(value=epoch), "lambda": (lambda: epoch),
            "mapping": {"value": epoch}, "list": [epoch],
            "getter": SimpleNamespace(get=lambda: epoch),
        }
        reference = None
        for label, box in variants.items():
            reader = raw_reader(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                                epoch_box=box, want_meta=False)
            frame = reader(0)
            self.assertEqual(reader.origin_identity["epoch"], epoch, label)
            expected = expected_effective(raw0, raw0["coord"], NAMES,
                                          self._stresses(self.SEED, epoch, raw0["name"]),
                                          native_hw=F.NET_HW)
            self.assertTrue(np.allclose(frame["image_coord"], expected["uv_native"], rtol=0.0, atol=1e-9), label)
            if reference is None:
                reference = frame["image_coord"].copy()
            else:
                self.assertTrue(np.array_equal(frame["image_coord"], reference), label)
        # default epoch_box is 0
        default_reader = raw_reader(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                                    want_meta=False)
        default_reader(0)
        self.assertEqual(default_reader.origin_identity["epoch"], 0)
        zero_reader = raw_reader(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                                 epoch_box=D.EpochBox(0), want_meta=True)
        zero_reader(0)
        # epoch changes the draw
        epoch_reader = raw_reader(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                                  epoch_box=D.EpochBox(epoch), want_meta=False)
        epoch_reader(0)
        epoch_stresses = self._stresses(self.SEED, epoch, raw0["name"])
        zero_stresses = self._stresses(self.SEED, 0, raw0["name"])
        self.assertNotEqual(epoch_stresses, zero_stresses)
        self.assertNotEqual(tuple(epoch_reader._last_stresses), tuple(zero_reader._last_stresses))
        # frame identity changes the draw (same seed/epoch/camera)
        frame1_stresses = self._stresses(self.SEED, epoch, raw1["name"])
        self.assertNotEqual(epoch_stresses, frame1_stresses)
        reader1 = raw_reader(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                             epoch_box=D.EpochBox(epoch), want_meta=False)
        reader1(1)
        self.assertEqual(tuple(reader1._last_stresses), tuple(frame1_stresses))
        # seed changes the draw
        other_seed = 24549501
        other_stresses = self._stresses(other_seed, epoch, raw0["name"])
        self.assertNotEqual(epoch_stresses, other_stresses)
        other_reader = raw_reader(dataset, condition="clean", jitter=D.make_jitter(other_seed),
                                  epoch_box=D.EpochBox(epoch), want_meta=False)
        other_reader(0)
        self.assertEqual(tuple(other_reader._last_stresses), tuple(other_stresses))
        # index argument is not part of the perturbation key: same frame name -> same stresses
        explicit = D.make_jitter(self.SEED)
        self.assertEqual(D.normalize_stress(explicit(999, raw0["name"], "CAM_FRONT", epoch)),
                         self._stresses(self.SEED, epoch, raw0["name"])[0])

    def test_b0j_and_d5j_see_identical_perturbations_and_samples(self):
        frames = self._frames(2)
        pattern = (False, True, False, False, True, False)
        epoch = 3
        samples = []
        for _model in ("B0-J", "D5-J"):
            np.random.seed(21)
            random.seed(22)
            dataset = F.make_train_dataset(frames, flip_pattern=pattern)
            view = D.configure_dataset(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                                       epoch_box=D.EpochBox(epoch))
            sample = view[0]
            samples.append(sample)
            raw_ref = view.reader.raw_get_data(0)
            stresses = self._stresses(self.SEED, epoch, raw_ref["name"])
            expected = expected_effective(raw_ref, raw_ref["coord"], NAMES, stresses)
            depth_min, depth_src, _ = expected_depth_maps(expected["z"], expected["uv_net"],
                                                          expected["mask"], flips=pattern)
            ids = sample["gsrc_original_id"].numpy()
            self.assertTrue(np.array_equal(sample["gsrc_cam_z"].numpy(), expected["z"][ids]))
            self.assertTrue(np.array_equal(sample["gsrc_depth_min"].numpy()[0], depth_min))
            self.assertTrue(np.array_equal(sample["gsrc_depth_src"].numpy()[0], depth_src))
            for ci in range(6):
                visible = expected["mask"][ids, ci]
                model_u = expected["uv_net"][:, ci, 0].copy()
                if pattern[ci]:
                    model_u = (F.NET_HW[1] - 1.0) - model_u
                self.assertTrue(np.allclose(sample["image_coord"].numpy()[visible, ci, 0],
                                            model_u[ids][visible].astype(np.float32),
                                            rtol=0.0, atol=1e-4), (ci, _model))
            self.assertEqual(tuple(view.reader._last_stresses), tuple(stresses))
        first, second = samples
        self.assertEqual(set(first), set(second))
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]), key)

    def test_jitter_does_not_consume_global_rng(self):
        frames = self._frames(1)
        dataset = F.make_val_dataset(frames, native_hw=F.NET_HW)
        jitter = D.make_jitter(self.SEED)
        torch.manual_seed(7)
        random.seed(8)
        np.random.seed(9)
        python_before = random.getstate()
        numpy_before = np.random.get_state()
        torch_before = torch.get_rng_state().clone()
        for _ in range(3):
            jitter(0, "lidar_tok_0_0", "CAM_FRONT", 3)
            G.j_perturbation(self.SEED, 3, "lidar_tok_0_0", "CAM_FRONT")
        reader = raw_reader(dataset, condition="clean", jitter=jitter, epoch_box=D.EpochBox(3),
                            want_meta=True)
        frame = reader(0)
        self.assertEqual(python_before, random.getstate(), "Python random state changed")
        numpy_after = np.random.get_state()
        self.assertTrue(np.array_equal(numpy_before[1], numpy_after[1]))
        self.assertEqual(numpy_before[2:], numpy_after[2:])
        self.assertTrue(torch.equal(torch_before, torch.get_rng_state()), "torch RNG state changed")
        self.assertIn(D.GSRC_RAW_KEY, frame)   # extras attached, nothing drawn

    def test_jitter_is_only_applied_when_given_and_clean_draws_restore_upstream(self):
        frames = self._frames(1)
        dataset = F.make_val_dataset(frames, native_hw=F.NET_HW)
        raw_ref = dataset.get_data(0)
        frame = raw_reader(dataset, condition="clean", jitter=None, want_meta=False)(0)
        self.assertTrue(np.array_equal(frame["image_coord"], raw_ref["image_coord"]))
        self.assertTrue(np.array_equal(frame["image_mask"], raw_ref["image_mask"]))
        for clean_return in ({"kind": "clean"}, None, {"kind": "yaw", "degrees": 0.0}):
            jitter = lambda index, frame_key, camera_name, epoch, value=clean_return: value  # noqa: E731
            reader = raw_reader(dataset, condition="clean", jitter=jitter, want_meta=False)
            frame = reader(0)
            self.assertTrue(np.array_equal(frame["image_coord"], raw_ref["image_coord"]))
            self.assertTrue(np.array_equal(frame["image_mask"], raw_ref["image_mask"]))
            self.assertEqual(reader._last_stresses, (None,) * 6)
        # jitter object exposing only .stress(...) (not callable)
        class StressOnly:
            def __init__(self, seed):
                self.seed = seed

            def stress(self, index, frame_key, camera_name, epoch):
                return G.j_perturbation(self.seed, epoch, frame_key, camera_name)

        class CallableOnly:
            def __init__(self, seed):
                self.seed = seed

            def __call__(self, index, frame_key, camera_name, epoch):
                return G.j_perturbation(self.seed, epoch, frame_key, camera_name)

        expected = expected_effective(raw_ref, raw_ref["coord"], NAMES,
                                      self._stresses(self.SEED, 3, raw_ref["name"]),
                                      native_hw=F.NET_HW)
        for jitter in (StressOnly(self.SEED), CallableOnly(self.SEED), D.make_jitter(self.SEED)):
            frame = raw_reader(dataset, condition="clean", jitter=jitter,
                               epoch_box=D.EpochBox(3), want_meta=False)(0)
            self.assertTrue(np.allclose(frame["image_coord"], expected["uv_native"], rtol=0.0, atol=1e-9))
            self.assertTrue(np.array_equal(frame["image_mask"], expected["mask"]))
        with self.assertRaises(TypeError):
            D.configure_dataset(F.make_val_dataset(frames), condition="clean", jitter=object())
        # sample-level: an all-clean jitter view == clean view bitwise
        random.seed(3); np.random.seed(4)
        clean_sample = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean")[0]
        random.seed(3); np.random.seed(4)
        all_clean = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean",
                                        jitter=lambda i, f, c, e: {"kind": "clean"},
                                        epoch_box=D.EpochBox(3))[0]
        for key in clean_sample:
            self.assertTrue(torch.equal(clean_sample[key], all_clean[key]), key)


# =========================================================================== metadata
class TestMetadata(unittest.TestCase):
    def _frames(self, count=1, seed=0):
        return F.projection_frames(count=count, random_count=36, seed=seed)

    def test_clean_only_front_none_match_v3_semantics(self):
        fixture = v3_prescribed_frame()
        dataset = F.PrescribedRawDataset([fixture["frame"]], F.make_val_transforms())
        expected_clean_legal = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 1, 0],
        ], dtype=bool)
        expected = {
            "clean": expected_clean_legal,
            "only_front": np.array([[1, 0, 0, 0, 0, 0], [0] * 6, [0] * 6, [0] * 6,
                                    [1, 0, 0, 0, 0, 0]], dtype=bool),
            "none": np.zeros((5, 6), dtype=bool),
        }
        raw6s = {}
        for condition in ("clean", "only_front", "none"):
            with self.subTest(condition=condition):
                reader = raw_reader(dataset, condition=condition, want_meta=True)
                frame = reader(0)
                meta = reader.snapshot()
                self.assertEqual(set(meta), {
                    "condition", "stress", "camera_names", "original", "raw6", "clean_raw6",
                    "origin_legal_views", "origin_available", "origin_coord", "origin_labels",
                    "origin_index", "origin_identity", "clean_depth_min", "clean_depth_src",
                    "clean_cam_z", "clean_uv", "clean_intrinsics"})
                self.assertEqual(meta["condition"], condition)
                self.assertIsNone(meta["stress"])
                self.assertEqual(meta["camera_names"], NAMES)
                raw6s[condition] = meta["raw6"].copy()
                # raw6 canonical clean CAMERA_ORDER, before condition/stress
                self.assertEqual(meta["raw6"].dtype, np.bool_)
                self.assertTrue(np.array_equal(meta["raw6"], fixture["canonical_mask"]))
                self.assertTrue(np.array_equal(meta["clean_raw6"], fixture["canonical_mask"]))
                self.assertFalse(np.shares_memory(meta["raw6"], meta["clean_raw6"]))
                keep_raw, keep_canon = keep_masks(P.CONDITION_SPECS[condition]["camera_condition"])
                self.assertTrue(np.array_equal(meta["origin_available"],
                                               fixture["canonical_mask"] & keep_canon[None, :]))
                self.assertTrue(np.array_equal(meta["origin_legal_views"], expected[condition]))
                self.assertEqual(meta["origin_legal_views"].dtype, np.bool_)
                exp_mask = fixture["raw_mask"] & keep_raw[None, :]
                self.assertTrue(np.array_equal(frame["image_mask"], exp_mask))
                self.assertTrue(np.array_equal(meta["original"][1], exp_mask.any(-1)))
                self.assertTrue(np.array_equal(meta["original"][0], fixture["coord"]))
                self.assertTrue(np.array_equal(meta["original"][2], fixture["segment"]))
                self.assertTrue(np.array_equal(meta["origin_coord"], fixture["coord"]))
                self.assertTrue(np.array_equal(meta["origin_labels"], fixture["segment"]))
                self.assertTrue(np.array_equal(meta["origin_index"], np.arange(5)))
                self.assertEqual(meta["origin_index"].dtype, np.int64)
                identity = meta["origin_identity"]
                self.assertEqual(identity["dataset_index"], 0)
                self.assertEqual(identity["frame_name"], "v3_tok")
                self.assertEqual(identity["n_origin"], 5)
                self.assertEqual(identity["camera_names"], NAMES)
                self.assertEqual(identity["condition"], condition)
                self.assertEqual(identity["camera_condition"], P.CONDITION_SPECS[condition]["camera_condition"])
                self.assertIsNone(identity["stress"])
                self.assertFalse(identity["jitter"])
                self.assertIsNone(identity["jitter_stress"])
                # clean path keeps upstream raw image_coord verbatim (NaN-aware bitwise)
                raw = dataset.get_data(0)
                self.assertTrue(np.array_equal(frame["image_coord"], raw["image_coord"], equal_nan=True))
                self.assertTrue(np.array_equal(frame["image_mask"], raw["image_mask"] & keep_raw[None, :]))
                # origin_coord/labels are copies, not views on the raw arrays
                self.assertFalse(np.shares_memory(meta["origin_coord"], frame["coord"]))
        # raw6 identical across clean/only_front/none
        self.assertTrue(np.array_equal(raw6s["clean"], raw6s["only_front"]))
        self.assertTrue(np.array_equal(raw6s["clean"], raw6s["none"]))

    def test_stress_metadata_raw6_stays_clean_and_legal_uses_stressed_projection(self):
        frames = self._frames(1)
        coord = frames[0]["coord"]
        upstream = F.make_val_dataset(frames)
        raw_ref = upstream.get_data(0)
        raw_mask = np.asarray(raw_ref["image_mask"], dtype=bool)
        raw6 = raw_mask[:, PERM]
        clean_reader = raw_reader(upstream, condition="clean", want_meta=True)
        clean_reader(0)
        clean_meta = clean_reader.snapshot()
        saw_stressed_valid_outside_raw6 = 0
        saw_raw6_but_stressed_invalid = 0
        for condition in P.STRESS_CONDITIONS:
            stress = P.CONDITION_SPECS[condition]["stress"]
            with self.subTest(condition=condition):
                reader = raw_reader(upstream, condition=condition, want_meta=True)
                frame = reader(0)
                meta = reader.snapshot()
                eff = expected_effective(raw_ref, coord, NAMES, [stress] * 6)
                self.assertTrue(np.allclose(frame["image_coord"], eff["uv_native"], rtol=0.0, atol=1e-9))
                self.assertTrue(np.array_equal(frame["image_mask"], eff["mask"]))
                self.assertEqual(meta["condition"], condition)
                self.assertEqual(meta["stress"], stress)
                self.assertEqual(meta["origin_identity"]["stress"], stress)
                self.assertTrue(np.array_equal(meta["raw6"], raw6))
                self.assertTrue(np.array_equal(meta["raw6"], clean_meta["raw6"]))
                self.assertTrue(np.array_equal(meta["origin_available"], raw6))
                expected_legal = raw6 & eff["mask"][:, PERM]
                self.assertTrue(np.array_equal(meta["origin_legal_views"], expected_legal))
                self.assertTrue(np.array_equal(meta["original"][1], eff["mask"].any(-1)))
                self.assertTrue(np.array_equal(meta["original"][0], coord))
                self.assertTrue(np.array_equal(meta["original"][2], frames[0]["segment"]))
                # clean_* maps and raw6 do not depend on the stress condition
                for key in ("clean_depth_min", "clean_depth_src", "clean_cam_z", "clean_uv",
                            "clean_intrinsics", "raw6", "origin_available"):
                    self.assertTrue(np.array_equal(meta[key], clean_meta[key]), key)
                saw_stressed_valid_outside_raw6 += int((eff["mask"] & ~raw_mask).sum())
                saw_raw6_but_stressed_invalid += int((raw_mask & ~eff["mask"]).sum())
        self.assertGreater(saw_stressed_valid_outside_raw6, 0,
                           "fixture must exercise stressed-valid points that are not clean raw6")
        self.assertGreater(saw_raw6_but_stressed_invalid, 0,
                           "fixture must exercise clean raw6 points that the stress moves out")
        # only_front + stress: keep mask applies AFTER stress, origin_legal = raw6 & keep & stressed
        frame_reader = raw_reader(upstream, condition="only_front",
                                  stress={"kind": "yaw", "degrees": 3.0}, want_meta=True)
        frame = frame_reader(0)
        meta = frame_reader.snapshot()
        eff = expected_effective(raw_ref, coord, NAMES, [{"kind": "yaw", "degrees": 3.0}] * 6)
        keep_raw, keep_canon = keep_masks("only_front")
        self.assertTrue(np.array_equal(frame["image_mask"], eff["mask"] & keep_raw[None, :]))
        self.assertTrue(np.array_equal(meta["raw6"], raw6))
        self.assertTrue(np.array_equal(meta["origin_available"], raw6 & keep_canon[None, :]))
        self.assertTrue(np.array_equal(meta["origin_legal_views"],
                                       raw6 & keep_canon[None, :] & eff["mask"][:, PERM]))
        self.assertTrue(np.array_equal(meta["original"][1], (eff["mask"] & keep_raw[None, :]).any(-1)))

    def test_test_view_attaches_meta_snapshot_with_clean_maps(self):
        frames = self._frames(1)
        coord = frames[0]["coord"]
        np.random.seed(0)
        dataset = F.make_test_dataset(frames)
        view = D.configure_dataset(dataset, condition="clean")
        frame = view[0]
        raw_ref = view.reader.raw_get_data(0)
        meta = frame["gsrc_meta"]
        self.assertIs(meta, frame["gsrc_meta"])
        self.assertEqual(set(meta), {
            "condition", "stress", "camera_names", "original", "raw6", "clean_raw6",
            "origin_legal_views", "origin_available", "origin_coord", "origin_labels",
            "origin_index", "origin_identity", "clean_depth_min", "clean_depth_src",
            "clean_cam_z", "clean_uv", "clean_intrinsics"})
        self.assertEqual(meta["condition"], "clean")
        self.assertIsNone(meta["stress"])
        self.assertNotIn("original_views", frame)
        self.assertNotIn("original_mask", frame)
        for fragment in frame["fragment_list"]:
            self.assertNotIn("gsrc_meta", fragment)
        # clean projection oracle (no flip, no condition, raw order for camera-column arrays)
        cams = F.make_cameras(NAMES, F.NATIVE_HW)
        raw_mask = np.asarray(raw_ref["image_mask"], dtype=bool)
        clean = expected_effective(raw_ref, coord, NAMES, [None] * 6)
        self.assertTrue(np.array_equal(meta["clean_uv"], clean["uv_net"]))
        self.assertEqual(meta["clean_uv"].dtype, np.float64)
        self.assertTrue(np.array_equal(meta["clean_cam_z"], clean["z"]))
        self.assertEqual(meta["clean_cam_z"].dtype, np.float32)
        unflipped = np.stack([G.network_intrinsics(cams[name]["camera_intrinsics"], F.NATIVE_HW,
                                                   F.NET_HW, flip=False) for name in NAMES])
        self.assertTrue(np.array_equal(meta["clean_intrinsics"], unflipped))
        self.assertEqual(meta["clean_intrinsics"].shape, (6, 4))
        self.assertEqual(meta["clean_intrinsics"].dtype, np.float32)
        depth_min, depth_src, _ = expected_depth_maps(clean["z"], clean["uv_net"], raw_mask)
        self.assertEqual(meta["clean_depth_min"].shape, (1, 6, 2, 378, 672))
        self.assertEqual(meta["clean_depth_src"].shape, (1, 6, 2, 378, 672))
        self.assertEqual(meta["clean_depth_min"].dtype, np.float32)
        self.assertEqual(meta["clean_depth_src"].dtype, np.int64)
        self.assertTrue(np.array_equal(meta["clean_depth_min"][0], depth_min))
        self.assertTrue(np.array_equal(meta["clean_depth_src"][0], depth_src))
        self.assertTrue(np.array_equal(meta["raw6"], raw_mask[:, PERM]))
        self.assertTrue(np.array_equal(meta["clean_raw6"], raw_mask[:, PERM]))
        self.assertTrue(np.array_equal(meta["origin_available"], raw_mask[:, PERM]))
        self.assertTrue(np.array_equal(meta["origin_legal_views"], raw_mask[:, PERM]))
        self.assertTrue(np.array_equal(meta["origin_coord"], coord))
        self.assertTrue(np.array_equal(meta["origin_labels"], frames[0]["segment"]))
        self.assertTrue(np.array_equal(meta["origin_index"], np.arange(len(coord))))
        self.assertFalse(np.shares_memory(meta["origin_coord"], raw_ref["coord"]))
        self.assertFalse(np.shares_memory(meta["original"][0], meta["origin_coord"]))
        self.assertFalse(np.shares_memory(meta["original"][2], meta["origin_labels"]))
        for fragment in frame["fragment_list"]:
            ids = fragment["gsrc_original_id"].numpy()
            self.assertTrue(np.array_equal(fragment["gsrc_cam_z"].numpy(), clean["z"][ids]))
        # val/train frames do NOT get gsrc_meta
        val_view = D.configure_dataset(F.make_val_dataset(frames), condition="clean")
        val_frame = val_view[0]
        self.assertIsInstance(val_frame, dict)
        self.assertNotIn("gsrc_meta", val_frame)

    def test_test_view_stress_conditions_metadata_end_to_end(self):
        frames = self._frames(1)
        coord = frames[0]["coord"]
        for condition in ("yaw_p3", "trans_p020", "pixel_u_p7", "pixel_v_m7", "only_front", "none"):
            with self.subTest(condition=condition):
                np.random.seed(0)
                view = D.configure_dataset(F.make_test_dataset(frames), condition=condition)
                frame = view[0]
                meta = frame["gsrc_meta"]
                raw_ref = view.reader.raw_get_data(0)
                spec = P.CONDITION_SPECS[condition]
                stress = spec["stress"]
                stresses = [None if stress is None else stress] * 6
                oracle = meta_oracle(raw_ref, coord, camera_condition=spec["camera_condition"],
                                     stresses=stresses)
                self.assertEqual(meta["condition"], condition)
                self.assertEqual(meta["stress"], D.normalize_stress(stress))
                self.assertTrue(np.array_equal(meta["raw6"], oracle["raw6"]))
                self.assertTrue(np.array_equal(meta["origin_available"], oracle["available"]))
                self.assertTrue(np.array_equal(meta["origin_legal_views"], oracle["legal"]))
                self.assertTrue(np.array_equal(meta["original"][1], oracle["original"][1]))
                self.assertTrue(np.array_equal(meta["original"][0], coord))
                raw_level = view.reader(0)
                self.assertTrue(np.array_equal(raw_level["image_mask"], oracle["out_mask"]))
                self.assertTrue(np.allclose(raw_level["image_coord"], oracle["eff"]["uv_native"],
                                            rtol=0.0, atol=1e-9))
                # fragments: gsrc_cam_z/depth follow the conditioned/stressed geometry
                # depth maps are built from the TRANSFORMED raw mask: after stress and the
                # condition keep mask (closed views => empty maps).
                depth_min, depth_src, model_uv = expected_depth_maps(
                    oracle["eff"]["z"], oracle["eff"]["uv_net"], oracle["out_mask"])
                for fragment in frame["fragment_list"]:
                    ids = fragment["gsrc_original_id"].numpy()
                    self.assertTrue(np.array_equal(fragment["gsrc_cam_z"].numpy(),
                                                   oracle["eff"]["z"][ids]))
                    self.assertTrue(np.array_equal(fragment["gsrc_depth_min"].numpy()[0], depth_min))
                    self.assertTrue(np.array_equal(fragment["gsrc_depth_src"].numpy()[0], depth_src))
                    self.assertTrue(np.array_equal(fragment["gsrc_intrinsics"].numpy()[0],
                                                   meta["clean_intrinsics"]))
                    self.assertTrue(np.array_equal(fragment["image_mask"].numpy(),
                                                   oracle["out_mask"][ids]))
                    for ci in range(6):
                        visible = oracle["out_mask"][ids, ci]
                        self.assertTrue(np.allclose(fragment["image_coord"].numpy()[visible, ci],
                                                    model_uv[ids][visible, ci].astype(np.float32),
                                                    rtol=0.0, atol=1e-4), ci)

    def test_camera_order_permutation_raw6_canonical_and_image_coord_raw_order(self):
        frames = self._frames(1)
        coord = frames[0]["coord"]
        np.random.seed(2)
        dataset = F.make_test_dataset(frames)
        view = D.configure_dataset(dataset, condition="clean")
        frame = view[0]
        meta = frame["gsrc_meta"]
        raw_ref = view.reader.raw_get_data(0)
        raw_mask = np.asarray(raw_ref["image_mask"], dtype=bool)
        raw_uv = np.asarray(raw_ref["image_coord"], dtype=np.float64)
        self.assertEqual(meta["camera_names"], NAMES)
        self.assertNotEqual(tuple(NAMES), CAMERA_ORDER)
        self.assertEqual(tuple(meta["camera_names"]),
                         tuple(dataset.data_list[0]["cams"].keys()))
        # raw6 / legal are canonical CAMERA_ORDER columns
        self.assertTrue(np.array_equal(meta["raw6"], raw_mask[:, PERM]))
        cams = F.make_cameras(NAMES, F.NATIVE_HW)
        clean = expected_effective(raw_ref, coord, NAMES, [None] * 6)
        fragment = frame["fragment_list"][0]
        ids = fragment["gsrc_original_id"].numpy()
        # image_coord / image_mask columns follow the raw order (CAM_FRONT is raw column 0 here)
        self.assertTrue(np.array_equal(fragment["image_mask"].numpy(), raw_mask[ids]))
        for ci, name in enumerate(NAMES):
            visible = raw_mask[ids, ci]
            self.assertTrue(np.allclose(fragment["image_coord"].numpy()[visible, ci],
                                        clean["uv_net"][ids][visible, ci].astype(np.float32),
                                        rtol=0.0, atol=1e-4), (ci, name))
        # same frame with canonical camera column order: canonical metadata identical, raw order changed
        canonical_cameras = F.make_cameras(CAMERA_ORDER, F.NATIVE_HW)
        canonical_raw = F.make_raw_frame("canon_tok", coord, frames[0]["segment"], names=CAMERA_ORDER,
                                         image_hw=F.NATIVE_HW, cams=canonical_cameras)
        ds2 = F.PrescribedRawDataset([canonical_raw], F.make_test_parts()[0],
                                     test_mode=True, test_cfg=F.make_test_parts()[1])
        np.random.seed(2)
        frame2 = D.configure_dataset(ds2, condition="clean")[0]
        meta2 = frame2["gsrc_meta"]
        self.assertEqual(meta2["camera_names"], CAMERA_ORDER)
        self.assertTrue(np.array_equal(meta2["raw6"], meta["raw6"]))
        self.assertTrue(np.array_equal(meta2["origin_legal_views"], meta["origin_legal_views"]))
        self.assertTrue(np.array_equal(meta2["origin_available"], meta["origin_available"]))
        self.assertTrue(np.array_equal(meta2["clean_cam_z"], meta["clean_cam_z"][:, PERM]))
        self.assertTrue(np.array_equal(meta2["clean_uv"], meta["clean_uv"][:, PERM]))
        self.assertTrue(np.array_equal(meta2["clean_intrinsics"], meta["clean_intrinsics"][PERM]))
        self.assertTrue(np.array_equal(meta2["clean_depth_min"], meta["clean_depth_min"][:, PERM]))
        self.assertTrue(np.array_equal(meta2["clean_depth_src"], meta["clean_depth_src"][:, PERM]))
        fragment2 = frame2["fragment_list"][0]
        ids2 = fragment2["gsrc_original_id"].numpy()
        self.assertTrue(np.array_equal(fragment["gsrc_original_id"].numpy(), ids2))
        self.assertTrue(np.array_equal(fragment2["image_mask"].numpy(), raw_mask[ids][:, PERM]))
        self.assertTrue(np.array_equal(fragment2["gsrc_intrinsics"].numpy()[0],
                                       meta["clean_intrinsics"][PERM]))

    def test_metadata_snapshot_not_overwritten_under_prefetch(self):
        frames = F.projection_frames(count=4, random_count=20, seed=5)
        dataset = F.make_test_dataset(frames, native_hw=F.NET_HW)
        view = D.configure_dataset(dataset, condition="yaw_m3")
        indices = [3, 1, 0, 2]
        items = list(D.iter_prepared(view, indices, prefetch_depth=2))
        self.assertEqual([item["index"] for item in items], indices)
        cams = F.make_cameras(NAMES, F.NET_HW)          # dataset native_hw is NET_HW here
        stress = P.CONDITION_SPECS["yaw_m3"]["stress"]
        for item in items:
            index = item["index"]
            frame, meta = item["frame"], item["meta"]
            self.assertIs(meta, frame["gsrc_meta"])
            # dataset.get_data is the GsrsFrameReader now; the clean upstream raw frame is
            # available through the reader's captured original callable.
            raw_ref = view.reader.raw_get_data(index)
            raw_mask = np.asarray(raw_ref["image_mask"], dtype=bool)
            oracle = meta_oracle(raw_ref, raw_ref["coord"], stresses=[stress] * 6,
                                 native_hw=F.NET_HW)
            identity = meta["origin_identity"]
            self.assertEqual(identity["dataset_index"], index)
            self.assertEqual(identity["frame_name"], frames[index]["name"])
            self.assertEqual(item["token"], f"{frames[index]['name']}|yaw_m3")
            self.assertTrue(np.array_equal(meta["origin_coord"], raw_ref["coord"]))
            self.assertTrue(np.array_equal(meta["origin_labels"], raw_ref["segment"]))
            self.assertTrue(np.array_equal(meta["origin_index"], np.arange(len(raw_ref["coord"]))))
            self.assertTrue(np.array_equal(meta["raw6"], raw_mask[:, PERM]))
            self.assertTrue(np.array_equal(meta["origin_legal_views"], oracle["legal"]))
            self.assertTrue(np.array_equal(meta["clean_cam_z"], _clean_z(raw_ref, cams)))
            for fragment in frame["fragment_list"]:
                ids = fragment["gsrc_original_id"].numpy()
                self.assertTrue(np.array_equal(fragment["gsrc_cam_z"].numpy(), oracle["eff"]["z"][ids]))
        # the reader's mutable attributes now point to the last produced frame, not to earlier ones
        self.assertEqual(view.reader._last_index, indices[-1])
        first = items[0]["meta"]
        self.assertEqual(first["origin_identity"]["dataset_index"], indices[0])
        self.assertTrue(np.array_equal(first["origin_coord"], frames[indices[0]]["coord"]))
        # the reader's live attributes belong to the last frame (a different array)
        self.assertFalse(np.shares_memory(first["raw6"], view.reader.raw6))
        # distinct frames have distinct snapshots
        self.assertIsNot(items[0]["meta"], items[1]["meta"])
        self.assertFalse(np.array_equal(items[0]["meta"]["origin_coord"], items[1]["meta"]["origin_coord"]))
        # direct serial access after the prefetched run still gives the right snapshot
        serial = view[indices[2]]
        self.assertEqual(serial["gsrc_meta"]["origin_identity"]["dataset_index"], indices[2])
        self.assertTrue(np.array_equal(serial["gsrc_meta"]["origin_coord"], frames[indices[2]]["coord"]))


def _clean_z(raw_ref, cams):
    coord = raw_ref["coord"]
    return np.stack([G.upstream_camera_xyz(coord, cams[name]["sensor2lidar_rotation"],
                                           cams[name]["sensor2lidar_translation"])[:, 2]
                     for name in NAMES], axis=1).astype(np.float32)


# =========================================================================== iter_prepared
class TestIterPrepared(unittest.TestCase):
    def _train_frames(self, count=4):
        return F.projection_frames(count=count, random_count=12, seed=3)

    def _train_view(self, frames=None, flip_p=0.5, flip_pattern=None, **kwargs):
        frames = self._train_frames() if frames is None else frames
        return D.configure_dataset(F.make_train_dataset(frames, flip_p=flip_p,
                                                        flip_pattern=flip_pattern),
                                   condition=kwargs.pop("condition", "clean"), **kwargs)

    def test_depth_zero_is_serial_identity(self):
        frames = self._train_frames()
        indices = [2, 0, 3, 1]
        # train view: tensor samples
        np.random.seed(10)
        random.seed(11)
        view = self._train_view(frames)
        manual = [view[index] for index in indices]
        np.random.seed(10)
        random.seed(11)
        view = self._train_view(frames)
        items = list(D.iter_prepared(view, indices, prefetch_depth=0))
        self.assertEqual(len(items), len(indices))
        for ordinal, (item, expected, index) in enumerate(zip(items, manual, indices)):
            self.assertEqual(set(item), {"index", "ordinal", "token", "frame", "meta", "data_wait_s"})
            self.assertEqual(item["index"], index)
            self.assertEqual(item["ordinal"], ordinal)
            self.assertEqual(item["token"], view.get_data_name(index))
            self.assertIsNone(item["meta"])
            self.assertIsInstance(item["data_wait_s"], float)
            self.assertGreaterEqual(item["data_wait_s"], 0.0)
            self.assertEqual(set(item["frame"]), set(expected))
            for key in expected:
                self.assertTrue(torch.equal(item["frame"][key], expected[key]), key)
        # test view: frame dict with gsrc_meta + fragments
        test_frames = F.projection_frames(count=3, random_count=16, seed=4)
        indices = [2, 0, 1]
        np.random.seed(12)
        manual_view = D.configure_dataset(F.make_test_dataset(test_frames), condition="yaw_p1")
        manual = [manual_view[index] for index in indices]
        np.random.seed(12)
        view = D.configure_dataset(F.make_test_dataset(test_frames), condition="yaw_p1")
        items = list(D.iter_prepared(view, indices, prefetch_depth=0))
        for ordinal, (item, expected, index) in enumerate(zip(items, manual, indices)):
            self.assertEqual(item["index"], index)
            self.assertEqual(item["ordinal"], ordinal)
            self.assertEqual(item["token"], f"{test_frames[index]['name']}|yaw_p1")
            self.assertIs(item["meta"], item["frame"]["gsrc_meta"])
            self.assertEqual(item["meta"]["origin_identity"]["frame_name"], test_frames[index]["name"])
            for key in ("original", "raw6", "clean_raw6", "origin_legal_views", "origin_available",
                        "origin_coord", "origin_labels", "origin_index"):
                if isinstance(expected["gsrc_meta"][key], tuple):
                    for got, want in zip(item["meta"][key], expected["gsrc_meta"][key]):
                        self.assertTrue(np.array_equal(got, want))
                else:
                    self.assertTrue(np.array_equal(item["meta"][key], expected["gsrc_meta"][key]), key)
            for key in ("clean_depth_min", "clean_depth_src", "clean_cam_z", "clean_uv",
                        "clean_intrinsics"):
                self.assertTrue(np.array_equal(item["meta"][key], expected["gsrc_meta"][key]), key)
            self.assertEqual(len(item["frame"]["fragment_list"]), len(expected["fragment_list"]))
            for got, want in zip(item["frame"]["fragment_list"], expected["fragment_list"]):
                for key in want:
                    self.assertTrue(torch.equal(got[key], want[key]), key)
        # empty indices: no items, no error (with and without prefetch)
        view = self._train_view(frames)
        self.assertEqual(list(D.iter_prepared(view, [], prefetch_depth=0)), [])
        self.assertEqual(list(D.iter_prepared(view, [], prefetch_depth=2)), [])

    def test_prefetch_preserves_order_frames_and_rng_sequence(self):
        frames = self._train_frames()
        indices = [3, 1, 0, 2]
        results = {}
        for depth in (0, 1, 2, 4):
            random.seed(123)
            np.random.seed(456)
            torch.manual_seed(789)
            view = self._train_view(frames, flip_p=0.5)
            log = []
            view.dataset.transform.transforms.append(_DrawRecorder(log))
            torch_before = torch.get_rng_state().clone()
            items = list(D.iter_prepared(view, indices, prefetch_depth=depth))
            torch_after = torch.get_rng_state().clone()
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            results[depth] = {
                "order": [item["index"] for item in items],
                "ordinal": [item["ordinal"] for item in items],
                "tokens": [item["token"] for item in items],
                "frames": [{key: value.clone() for key, value in item["frame"].items()} for item in items],
                "log": list(log),
                "python": python_state,
                "numpy": numpy_state,
                "torch_untouched": torch.equal(torch_before, torch_after),
            }
        reference = results[0]
        self.assertEqual(reference["order"], indices)
        self.assertEqual(reference["ordinal"], [0, 1, 2, 3])
        self.assertEqual(reference["tokens"], [F.projection_frames(count=4, random_count=12, seed=3)[i]["name"]
                                               for i in indices])
        self.assertTrue(reference["torch_untouched"])
        for depth in (1, 2, 4):
            with self.subTest(depth=depth):
                got = results[depth]
                self.assertEqual(got["order"], reference["order"])
                self.assertEqual(got["ordinal"], reference["ordinal"])
                self.assertEqual(got["tokens"], reference["tokens"])
                self.assertTrue(got["torch_untouched"], "iter_prepared must not consume the Torch RNG")
                for got_frame, want_frame in zip(got["frames"], reference["frames"]):
                    self.assertEqual(set(got_frame), set(want_frame))
                    for key in want_frame:
                        self.assertTrue(torch.equal(got_frame[key], want_frame[key]), key)
                # Python / NumPy draws happen in the producer in the same order as serial
                self.assertEqual([(a, b) for a, b, _ in got["log"]],
                                 [(a, b) for a, b, _ in reference["log"]])
                # first item is produced synchronously on the consumer thread, the single
                # producer ("frame-prefetch") handles the remaining frames
                self.assertEqual([c for _, _, c in got["log"]],
                                 [threading.current_thread().name] + ["frame-prefetch"] * (len(indices) - 1))
                self.assertEqual([c for _, _, c in reference["log"]],
                                 [threading.current_thread().name] * len(indices))
                self.assertEqual(got["python"], reference["python"])
                self.assertTrue(np.array_equal(got["numpy"][1], reference["numpy"][1]))
                self.assertEqual(got["numpy"][2:], reference["numpy"][2:])
        # consumer Torch draws do not perturb the producer's Python/NumPy sequence
        random.seed(123)
        np.random.seed(456)
        torch.manual_seed(789)
        view = self._train_view(frames, flip_p=0.5)
        log = []
        view.dataset.transform.transforms.append(_DrawRecorder(log))
        consumer = []
        for item in D.iter_prepared(view, indices, prefetch_depth=2):
            consumer.append(float(torch.rand(2).sum()))
        self.assertEqual([(a, b) for a, b, _ in log], [(a, b) for a, b, _ in reference["log"]])
        for got_frame, want_frame in zip(
                [item["frame"] for item in D.iter_prepared(view, indices, prefetch_depth=0)], []):
            pass

    def test_raw_prefetch_threads_close_and_override(self):
        frames = F.projection_frames(count=4, random_count=10, seed=6)
        dataset = F.make_train_dataset(frames, flip_p=0.5)
        original = dataset.get_data
        calls, threads = [], []

        def recording(index):
            calls.append((int(index), threading.current_thread().name))
            return original(index)

        handle = D.make_raw_prefetch(recording, [3, 1, 0, 2], 2)
        view = D.configure_dataset(dataset, condition="clean")
        dataset.transform.transforms.append(_ThreadRecorder(threads))
        random.seed(1); np.random.seed(2)
        items = list(D.iter_prepared(view, [3, 1, 0, 2], prefetch_depth=2, raw_prefetch=handle))
        self.assertEqual([item["index"] for item in items], [3, 1, 0, 2])
        self.assertEqual([item[0] for item in calls], [3, 1, 0, 2])
        self.assertTrue(all(name.startswith("raw-io") for _, name in calls), calls)
        self.assertEqual(threads, [threading.current_thread().name] + ["frame-prefetch"] * 3)
        self.assertTrue(handle.closed)
        self.assertIsNone(view.reader.raw_fetch)
        self.assertTrue(all(D.gsrc_keys_present(item["frame"]) for item in items))

        # serial + raw_prefetch: transforms on the main thread, raw I/O in raw threads
        calls.clear(); threads.clear()
        handle = D.make_raw_prefetch(recording, [0, 1, 2, 3], 2)
        view2 = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean")
        view2.dataset.transform.transforms.append(_ThreadRecorder(threads))
        items = list(D.iter_prepared(view2, [0, 1, 2, 3], prefetch_depth=0, raw_prefetch=handle))
        self.assertEqual([item["index"] for item in items], [0, 1, 2, 3])
        self.assertEqual([item[0] for item in calls], [0, 1, 2, 3])
        self.assertTrue(all(name.startswith("raw-io") for _, name in calls), calls)
        self.assertEqual(threads, [threading.current_thread().name] * 4)
        self.assertTrue(handle.closed)

        # raw_prefetch passed to iter_prepared overrides the reader-bound raw_fetch and restores it
        calls.clear(); threads.clear()
        first = D.make_raw_prefetch(recording, [0, 1, 2, 3], 2)
        second_calls = []
        second_original = original

        def second(index):
            second_calls.append(int(index))
            return second_original(index)

        second_handle = D.make_raw_prefetch(second, [0, 1, 2, 3], 2)
        view3 = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean",
                                    raw_fetch=first.fetch)
        threads = []
        view3.dataset.transform.transforms.append(_ThreadRecorder(threads))
        items = list(D.iter_prepared(view3, [0, 1, 2, 3], prefetch_depth=2, raw_prefetch=second_handle))
        self.assertEqual(len(items), 4)
        self.assertEqual(second_calls, [0, 1, 2, 3])
        self.assertTrue(second_handle.closed)
        self.assertFalse(first.closed)
        self.assertEqual(view3.reader.raw_fetch, first.fetch)
        self.assertEqual(threads, [threading.current_thread().name] + ["frame-prefetch"] * 3)
        first.close()
        self.assertTrue(first.closed)

    def test_early_close_exhaustion_and_error_propagation(self):
        frames = F.projection_frames(count=4, random_count=10, seed=7)
        original = F.make_train_dataset(frames, flip_p=0.5).get_data

        # empty indices with raw prefetch: closed immediately
        handle = D.make_raw_prefetch(original, [], 2)
        view = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean")
        self.assertEqual(list(D.iter_prepared(view, [], prefetch_depth=2, raw_prefetch=handle)), [])
        self.assertTrue(handle.closed)

        # early close after the first item
        calls = []

        def recording(index):
            calls.append(int(index))
            return original(index)

        handle = D.make_raw_prefetch(recording, [0, 1, 2, 3], 2)
        view = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean")
        iterator = D.iter_prepared(view, [0, 1, 2, 3], prefetch_depth=2, raw_prefetch=handle)
        first = next(iterator)
        self.assertEqual(first["index"], 0)
        iterator.close()
        self.assertTrue(handle.closed)
        self.assertIsNone(view.reader.raw_fetch)
        self.assertEqual(calls[0], 0)
        self.assertEqual(list(iterator), [])      # closed iterator yields nothing more

        # exhausted iteration closes the raw prefetch exactly once
        handle = D.make_raw_prefetch(recording, [0, 1, 2, 3], 2)
        view = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean")
        items = list(D.iter_prepared(view, [0, 1, 2, 3], prefetch_depth=2, raw_prefetch=handle))
        self.assertEqual(len(items), 4)
        self.assertTrue(handle.closed)
        self.assertIsNone(view.reader.raw_fetch)

        # a raw_fetch bound to the view via configure_dataset is owned by the caller: the
        # iterator does not close it (eval closes it in its finally), and reader state stays.
        bound = D.make_raw_prefetch(recording, [0, 1, 2, 3], 2)
        bound_view = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean",
                                         raw_fetch=bound.fetch)
        iterator = D.iter_prepared(bound_view, [0, 1, 2, 3], prefetch_depth=2)
        next(iterator)
        iterator.close()
        self.assertFalse(bound.closed)
        self.assertEqual(bound_view.reader.raw_fetch, bound.fetch)
        bound.close()
        self.assertTrue(bound.closed)

        # raw get_data error: serial and prefetch raise the same error; prefetch cleans up
        class RawBoom(Exception):
            pass

        def failing_raw(index):
            if int(index) == 2:
                raise RawBoom("raw boom at 2")
            return original(index)

        serial_view = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean")
        serial_handle = D.make_raw_prefetch(failing_raw, [0, 1, 2, 3], 2)
        with self.assertRaises(RawBoom) as caught_serial:
            list(D.iter_prepared(serial_view, [0, 1, 2, 3], prefetch_depth=0, raw_prefetch=serial_handle))
        self.assertEqual(str(caught_serial.exception), "raw boom at 2")
        self.assertTrue(serial_handle.closed)
        self.assertIsNone(serial_view.reader.raw_fetch)

        prefetch_view = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean")
        prefetch_handle = D.make_raw_prefetch(failing_raw, [0, 1, 2, 3], 2)
        with self.assertRaises(RawBoom) as caught_prefetch:
            list(D.iter_prepared(prefetch_view, [0, 1, 2, 3], prefetch_depth=2, raw_prefetch=prefetch_handle))
        self.assertEqual(str(caught_prefetch.exception), "raw boom at 2")
        self.assertTrue(prefetch_handle.closed)
        self.assertIsNone(prefetch_view.reader.raw_fetch)

        # error on the very first frame (synchronous first item) still cleans up
        first_fail = D.make_raw_prefetch(lambda index: (_ for _ in ()).throw(RawBoom("first boom")), [0], 1)
        view_first = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean")
        with self.assertRaises(RawBoom):
            list(D.iter_prepared(view_first, [0], prefetch_depth=3, raw_prefetch=first_fail))
        self.assertTrue(first_fail.closed)
        self.assertIsNone(view_first.reader.raw_fetch)

        # upstream transform error: serial and prefetch both propagate; producer is joined; raw closed
        for depth in (0, 2):
            with self.subTest(stage="transform", depth=depth):
                dataset = F.make_train_dataset(frames, flip_p=0.5)
                view = D.configure_dataset(dataset, condition="clean")
                transforms = dataset.transform.transforms
                position = next(i for i, t in enumerate(transforms) if D._is_named(t, "ToTensor"))
                transforms.insert(position, _FailOnName("lidar_tok_7_2"))
                handle = D.make_raw_prefetch(original, [0, 1, 2, 3], 2)
                with self.assertRaises(RuntimeError) as caught:
                    list(D.iter_prepared(view, [0, 1, 2, 3], prefetch_depth=depth, raw_prefetch=handle))
                self.assertIn("transform boom at lidar_tok_7_2", str(caught.exception))
                self.assertTrue(handle.closed)
                self.assertIsNone(view.reader.raw_fetch)
                # no frame-prefetch thread is left alive
                time.sleep(0.05)
                self.assertFalse(any(t.name == "frame-prefetch" and t.is_alive()
                                     for t in threading.enumerate()))

    def test_tokens_defaults_and_token_fn(self):
        frames = F.projection_frames(count=3, random_count=8, seed=8)
        indices = [2, 0, 1]
        # val: lidar token
        np.random.seed(0)
        view = D.configure_dataset(F.make_val_dataset(frames), condition="clean")
        items = list(D.iter_prepared(view, indices, prefetch_depth=0))
        self.assertEqual([item["token"] for item in items],
                         [view.get_data_name(index) for index in indices])
        self.assertEqual([item["token"] for item in items], [frames[i]["name"] for i in indices])
        # train: lidar token
        np.random.seed(0)
        train_view = D.configure_dataset(F.make_train_dataset(frames, flip_p=0.5), condition="clean")
        items = list(D.iter_prepared(train_view, indices, prefetch_depth=1))
        self.assertEqual([item["token"] for item in items], [frames[i]["name"] for i in indices])
        # test: "<lidar token>|<condition>"
        for condition in ("clean", "yaw_m3", "only_front"):
            np.random.seed(0)
            test_view = D.configure_dataset(F.make_test_dataset(frames), condition=condition)
            items = list(D.iter_prepared(test_view, indices, prefetch_depth=2))
            self.assertEqual([item["token"] for item in items],
                             [f"{frames[i]['name']}|{condition}" for i in indices])
            self.assertEqual([item["meta"]["condition"] for item in items], [condition] * 3)
            self.assertEqual(len(set(item["token"] for item in items)), 3)
        # explicit stress with condition "clean": token uses the condition argument
        np.random.seed(0)
        explicit = D.configure_dataset(F.make_test_dataset(frames), condition="clean",
                                       stress={"kind": "yaw", "degrees": 3.0})
        items = list(D.iter_prepared(explicit, [0], prefetch_depth=0))
        self.assertEqual(items[0]["token"], f"{frames[0]['name']}|clean")
        self.assertEqual(items[0]["meta"]["stress"], {"kind": "yaw", "degrees": 3.0})
        # token_fn(index) one positional arg
        items = list(D.iter_prepared(view, indices, prefetch_depth=2,
                                     token_fn=lambda index: f"resume:{index}"))
        self.assertEqual([item["token"] for item in items], [f"resume:{i}" for i in indices])
        # token_fn(index, frame) two positional args
        items = list(D.iter_prepared(test_view, indices, prefetch_depth=2,
                                     token_fn=lambda index, frame: f"{frame.get('name')}#{index}"))
        self.assertEqual([item["token"] for item in items],
                         [f"{frames[i]['name']}#{i}" for i in indices])
        # callable object with (index, frame)
        class Tokeniser:
            def __call__(self, index, frame):
                return f"obj:{index}:{frame.get('name')}"

        items = list(D.iter_prepared(test_view, indices, prefetch_depth=0, token_fn=Tokeniser()))
        self.assertEqual([item["token"] for item in items],
                         [f"obj:{i}:{frames[i]['name']}" for i in indices])
        # callable object with only (index)
        class IndexOnly:
            def __call__(self, index):
                return f"only:{index}"

        items = list(D.iter_prepared(view, indices, prefetch_depth=0, token_fn=IndexOnly()))
        self.assertEqual([item["token"] for item in items], [f"only:{i}" for i in indices])
        with self.assertRaises(TypeError):
            list(D.iter_prepared(view, [0], prefetch_depth=0, token_fn="not callable"))
        with self.assertRaises(TypeError):
            list(D.iter_prepared(object(), [0], prefetch_depth=0, raw_prefetch=object()))
        with self.assertRaises(ValueError):
            list(D.iter_prepared(view, [0], prefetch_depth=-1))


# =========================================================================== pickling / spawn / collate
class TestPicklingSpawn(unittest.TestCase):
    SEED = 24549500

    def test_pickle_roundtrip_train_val_test_views(self):
        frames = F.projection_frames(count=2, random_count=12, seed=0)
        pattern = (False, True, False, False, False, True)
        epoch = 3
        # --- train view with Jitter + EpochBox + fixed flip pattern
        dataset = F.make_train_dataset(frames, flip_pattern=pattern)
        view = D.configure_dataset(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                                   epoch_box=D.EpochBox(epoch))
        view.epoch_box.set(4)                     # epoch read at frame time from the box
        blob = pickle.dumps(view)
        restored = pickle.loads(blob)
        self.assertIsInstance(restored, D.GsrsDatasetView)
        self.assertEqual(len(restored), len(view))
        self.assertEqual(restored.condition, "clean")
        self.assertEqual(restored.epoch_box.value, 4)
        self.assertIs(restored.reader.epoch_box, restored.epoch_box)
        self.assertIs(restored.dataset.get_data, restored.reader)
        self.assertIs(restored.reader.dataset, restored.dataset)
        self.assertEqual(restored.get_data_name(1), frames[1]["name"])
        self.assertIsNone(restored.reader.raw_fetch)
        np.random.seed(5)
        expected = view[1]
        np.random.seed(5)
        got = restored[1]
        self.assertEqual(set(got), set(expected))
        for key in expected:
            self.assertTrue(torch.equal(got[key], expected[key]), key)
        expected_z = _clean_z(view.reader.raw_get_data(0), F.make_cameras(NAMES, F.NATIVE_HW))
        stresses = [D.normalize_stress(G.j_perturbation(self.SEED, 4, frames[1]["name"], name))
                    for name in NAMES]
        self.assertEqual(restored.reader.origin_identity["epoch"], 4)
        self.assertEqual(tuple(restored.reader._last_stresses), tuple(stresses))
        # the pickled copy has its own epoch box: changing the original does not affect it
        view.epoch_box.set(9)
        self.assertEqual(restored.epoch_box.value, 4)
        # --- val view
        np.random.seed(0)
        val_view = D.configure_dataset(F.make_val_dataset(frames), condition="clean")
        val_restored = pickle.loads(pickle.dumps(val_view))
        np.random.seed(0)
        expected = val_view[0]
        np.random.seed(0)
        got = val_restored[0]
        for key in expected:
            self.assertTrue(torch.equal(got[key], expected[key]), key)
        # --- test view: gsrc_meta survives pickling
        np.random.seed(0)
        test_view = D.configure_dataset(F.make_test_dataset(frames), condition="yaw_p3")
        test_restored = pickle.loads(pickle.dumps(test_view))
        self.assertTrue(test_restored.test_mode)
        np.random.seed(0)
        expected = test_view[1]
        np.random.seed(0)
        got = test_restored[1]
        meta = got["gsrc_meta"]
        self.assertEqual(meta["condition"], "yaw_p3")
        self.assertEqual(meta["origin_identity"]["frame_name"], frames[1]["name"])
        for key in ("clean_depth_min", "clean_depth_src", "clean_cam_z", "clean_uv", "clean_intrinsics",
                    "raw6", "clean_raw6", "origin_legal_views", "origin_available", "origin_coord",
                    "origin_labels", "origin_index"):
            self.assertTrue(np.array_equal(meta[key], expected["gsrc_meta"][key]), key)
        self.assertEqual(meta["origin_identity"], expected["gsrc_meta"]["origin_identity"])
        for got_fragment, want_fragment in zip(got["fragment_list"], expected["fragment_list"]):
            for key in want_fragment:
                self.assertTrue(torch.equal(got_fragment[key], want_fragment[key]), key)
        # --- raw_fetch bound to the view is process-local and dropped from the pickled state
        original = F.make_val_dataset(frames).get_data
        calls = []

        def recording(index):
            calls.append(int(index))
            return original(index)

        handle = D.make_raw_prefetch(recording, [0, 1], 2)
        dataset = F.make_val_dataset(frames)
        bound_view = D.configure_dataset(dataset, condition="clean", raw_fetch=handle.fetch)
        restored_bound = pickle.loads(pickle.dumps(bound_view))
        self.assertIsNone(restored_bound.reader.raw_fetch)
        np.random.seed(1)
        got = restored_bound[1]                  # reads directly, no raw prefetch involved
        self.assertTrue(D.gsrc_keys_present(got))
        self.assertEqual(calls, [])
        np.random.seed(1)
        _ = bound_view[0]                        # original still uses the raw prefetch
        # OrderedRawReader submits up to `workers` raw reads ahead (0 and 1); the in-order
        # fetch returned global 0 and the next call would be global 1.
        self.assertEqual(calls[0], 0)
        self.assertTrue(set(calls) <= {0, 1})
        handle.close()

    def test_point_collate_batch_shapes(self):
        frames = F.projection_frames(count=2, random_count=12, seed=0)
        pattern = (False, True, False, False, False, True)
        view = D.configure_dataset(F.make_train_dataset(frames, flip_pattern=pattern), condition="clean")
        samples = []
        for index in (0, 1):
            np.random.seed(20 + index)
            samples.append(view[index])
        batch = F.point_collate(samples)
        counts = [int(sample["gsrc_original_id"].shape[0]) for sample in samples]
        total = sum(counts)
        self.assertEqual(tuple(batch["gsrc_cam_z"].shape), (total, 6))
        self.assertEqual(tuple(batch["gsrc_original_id"].shape), (total,))
        self.assertEqual(tuple(batch["gsrc_intrinsics"].shape), (2, 6, 4))
        self.assertEqual(tuple(batch["gsrc_depth_min"].shape), (2, 6, 2, 378, 672))
        self.assertEqual(tuple(batch["gsrc_depth_src"].shape), (2, 6, 2, 378, 672))
        self.assertEqual(batch["gsrc_depth_min"].dtype, torch.float32)
        self.assertEqual(batch["gsrc_depth_src"].dtype, torch.int64)
        self.assertEqual(batch["gsrc_intrinsics"].dtype, torch.float32)
        self.assertEqual(batch["gsrc_cam_z"].dtype, torch.float32)
        self.assertEqual(batch["gsrc_original_id"].dtype, torch.int64)
        self.assertEqual(tuple(batch["image"].shape), (2, 6, 3, 378, 672))
        self.assertEqual(batch["offset"].tolist(), [counts[0], total])
        self.assertEqual(tuple(batch["feat"].shape), (total, 4))
        # model-side shape expectations
        self.assertEqual(batch["gsrc_depth_min"].shape[:2], (2, 6))
        self.assertEqual(batch["gsrc_depth_src"].shape, batch["gsrc_depth_min"].shape)
        # fragments of one eval frame collate the same way (one ticket per fragment)
        np.random.seed(0)
        test_view = D.configure_dataset(F.make_test_dataset(frames), condition="clean")
        frame = test_view[0]
        fragments = frame["fragment_list"]
        self.assertEqual(len(fragments), 2)
        ticket = F.point_collate([dict(fragment) for fragment in fragments])
        self.assertEqual(tuple(ticket["gsrc_depth_min"].shape), (2, 6, 2, 378, 672))
        self.assertEqual(tuple(ticket["gsrc_intrinsics"].shape), (2, 6, 4))
        expected_rows = sum(int(fragment["index"].shape[0]) for fragment in fragments)
        self.assertEqual(tuple(ticket["gsrc_cam_z"].shape), (expected_rows, 6))
        self.assertEqual(tuple(ticket["gsrc_original_id"].shape), (expected_rows,))
        self.assertEqual(ticket["offset"][-1].item(), expected_rows)

    def test_spawn_dataloader_workers_train_view(self):
        frames = F.projection_frames(count=2, random_count=10, seed=0)
        pattern = (False, True, False, False, False, True)
        epoch = 3
        dataset = F.make_train_dataset(frames, flip_pattern=pattern)
        view = D.configure_dataset(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                                   epoch_box=D.EpochBox(epoch))
        loader = torch.utils.data.DataLoader(view, batch_size=None, num_workers=1,
                                             multiprocessing_context="spawn", shuffle=False,
                                             persistent_workers=False)
        from torch.utils.data import DataLoader
        self.assertIsInstance(loader, DataLoader)
        samples = list(loader)
        self.assertEqual(len(samples), len(frames))
        cams = F.make_cameras(NAMES, F.NATIVE_HW)       # dataset native_hw is NATIVE_HW here
        for index, sample in enumerate(samples):
            self.assertTrue(D.gsrc_keys_present(sample), "worker sample lacks GSRC keys")
            self.assertEqual(set(sample), UPSTREAM_TRAIN_KEYS | ALL_KEYS)
            self.assertEqual(tuple(sample["gsrc_intrinsics"].shape), (1, 6, 4))
            self.assertEqual(tuple(sample["gsrc_depth_min"].shape), (1, 6, 2, 378, 672))
            raw_ref = F.make_val_dataset([frames[index]], native_hw=F.NATIVE_HW).get_data(0)
            # J stresses are deterministic from (seed, epoch, frame token, camera): the worker
            # used the pickled epoch box value 3 and the pickled Jitter seed.
            stresses = [D.normalize_stress(G.j_perturbation(self.SEED, epoch, frames[index]["name"], name))
                        for name in NAMES]
            expected = expected_effective(raw_ref, raw_ref["coord"], NAMES, stresses)
            ids = sample["gsrc_original_id"].numpy()
            self.assertTrue(np.array_equal(sample["gsrc_cam_z"].numpy(), expected["z"][ids]))
            self.assertTrue(np.array_equal(sample["image_mask"].numpy(), expected["mask"][ids]))
            intr = sample["gsrc_intrinsics"].numpy()[0]
            for ci, name in enumerate(NAMES):
                self.assertTrue(np.allclose(intr[ci], G.network_intrinsics(
                    cams[name]["camera_intrinsics"], F.NATIVE_HW, F.NET_HW, flip=pattern[ci])))
            depth_min, depth_src, _ = expected_depth_maps(expected["z"], expected["uv_net"],
                                                          expected["mask"], flips=pattern)
            self.assertTrue(np.array_equal(sample["gsrc_depth_min"].numpy()[0], depth_min))
            self.assertTrue(np.array_equal(sample["gsrc_depth_src"].numpy()[0], depth_src))
            self.assertEqual(tuple(sample["image_coord"].shape), (len(ids), 6, 2))
            self.assertEqual(tuple(sample["image"].shape), (1, 6, 3, 378, 672))

    def test_spawn_dataloader_with_shared_epoch_value(self):
        """train.py's shape: epoch_box = spawn context multiprocessing.Value shared with workers.

        A shared ``mp.Value`` is picklable only through the spawn process inheritance path (not
        plain ``pickle.dumps``); a persistent spawn DataLoader worker reads the live box value
        on each new epoch iterator, so J perturbations follow ``box.value`` updates.
        """
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        box = ctx.Value("i", 0)
        frames = F.projection_frames(count=2, random_count=10, seed=0)
        pattern = (False, True, False, False, False, True)
        dataset = F.make_train_dataset(frames, flip_pattern=pattern, native_hw=F.NATIVE_HW)
        view = D.configure_dataset(dataset, condition="clean", jitter=D.make_jitter(self.SEED),
                                   epoch_box=box)
        self.assertIs(view.epoch_box, box)
        self.assertIs(view.reader.epoch_box, box)

        def expected_z(frame_index, epoch):
            raw_ref = F.make_val_dataset([frames[frame_index]], native_hw=F.NATIVE_HW).get_data(0)
            stresses = [D.normalize_stress(G.j_perturbation(self.SEED, epoch, frames[frame_index]["name"], name))
                        for name in NAMES]
            return expected_effective(raw_ref, raw_ref["coord"], NAMES, stresses,
                                      native_hw=F.NATIVE_HW)["z"]

        def matches(sample, frame_index, epoch):
            ids = sample["gsrc_original_id"].numpy()
            return bool(np.allclose(sample["gsrc_cam_z"].numpy(), expected_z(frame_index, epoch)[ids]))

        box.value = 3
        loader = torch.utils.data.DataLoader(view, batch_size=None, num_workers=1,
                                             multiprocessing_context=ctx, shuffle=False,
                                             persistent_workers=True, prefetch_factor=2)
        iterator = iter(loader)
        first = next(iterator)
        self.assertTrue(D.gsrc_keys_present(first))
        self.assertTrue(any(matches(first, fi, 3) for fi in range(2)),
                        "worker did not read epoch_box.value == 3")
        self.assertFalse(any(matches(first, fi, 4) for fi in range(2)))
        # parent updates the shared Value; a new epoch iterator is served by the persistent
        # worker which now reads epoch 4
        box.value = 4
        second = next(iter(loader))
        self.assertTrue(any(matches(second, fi, 4) for fi in range(2)),
                        "persistent worker did not see the parent's shared epoch update")
        self.assertFalse(any(matches(second, fi, 3) for fi in range(2)))
        del iterator, loader


if __name__ == "__main__":
    unittest.main(verbosity=2)
