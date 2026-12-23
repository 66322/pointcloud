"""GSRC-Probe: zero-training mechanism diagnostics for the GSRC visual-correction family.

The probe never trains, never updates weights and never writes into a run directory.
It only reads real data frames through ``experiments.alignment.gsrc.data`` (lazy
import: pointcept / CUDA are required only for the real-data paths, never for
``--self-check`` or the pure helpers).  Every section is marked ``measured``,
``pending`` or ``not_applicable`` with an explicit reason; a missing weight, GPU,
dataset or label source can never turn into a fabricated number.

Sections (see ``probe.json`` / ``probe_report.md``)
---------------------------------------------------
1. DINO final-map feature neighbourhood differences at 2/4/7/14/28 input pixels
   (frozen encoder only; no learned head weights are involved).
2. Independent depth support rate (last valid clean raw view, 3x3 window around the
   clean centre pixel, excluding the query return itself; maps built from ALL raw
   returns including unlabelled ones).
3. Offline-oracle cell majority map: centre correctness and whether a 3x3 / 5x5 cell
   neighbourhood around the centre cell contains the point's true label.
4. Real yaw reprojection displacement (V3 ego-z yaw, camera centre fixed) for
   yaw +/-1 deg and +/-3 deg at 378x672 network pixels; lost/gained and 0 deg restore.
5. Offline-oracle search-window classification under yaw +/-1 deg and pixel shifts
   +/-7 px: centre correct / inside F9 3x3 window / outside window but in image /
   out of image or target absent; secondary D5 5-anchor (+/-7 px) window.
6. Same-weight correction ability on a deterministic probe subset: active GSRC vs
   forced lambda=0 ("forced centre") and vs point head, via V3 ``PairAccumulator``
   on real same-point predictions for clean and the four pixel-shift conditions.
7. Same-weight forced lambda=0 counterfactual: mIoU difference and four-cell counts.
8. Error-scenario concentration from probe pairs (top-1/top-5 scene share of net
   corrections, HHI, region slots); distance slots are not available and are never
   inferred from confusion matrices.
9. GPU memory & throughput (CUDA events, warmup + timed frames, peak memory, DINO
   call/cache stats); baseline weight/config, when given, is benchmarked as the
   B0 throughput/memory reference only.

RGB head: strict compatibility precheck only.  A separate RGB adapter is not
implemented here; status stays ``pending`` with an explicit reason and is marked
unverified, never fabricated.

Coordinate conventions
----------------------
* Geometry: camera-to-ego pose (R, t) with ``x_ego = R @ x_cam + t``; yaw is the V3
  ego-z convention ``R' = Rz(deg) @ R`` about the ego up axis (camera centre fixed),
  identical to ``geometry.perturb_project`` / ``v3.conditions.stress.project_ego_points``.
  Positive yaw moves fixed scene points toward +u.
* Pixel shifts are in 378x672 network-input pixels (``u`` right, ``v`` down).
* Feature cells are 14x14 input pixels: cell ``(row, col) = (floor(v/14), floor(u/14))``
  on a 27x48 grid; DINO reads use the model's pixel-centre bilinear convention
  ``(u+0.5)/14 - 0.5`` with ``align_corners=False`` equivalent.
* Camera columns: ``gsrc_meta`` camera-indexed arrays (``clean_uv``, ``clean_cam_z``,
  ``clean_intrinsics``, depth maps) are in the raw ``camera_names`` order; ``raw6`` /
  ``clean_raw6`` are canonical ``protocol.CAMERA_ORDER``.  The probe maps canonical
  masks back to raw order before using them.  The "last valid clean raw view" is the
  highest raw column index with a valid clean projection, matching the model's
  ``last_view``.

Usage (server, cwd = full_training/)::

    python -m experiments.alignment.gsrc.probe --paths configs/paths.local.json \\
        --config <gsrc effective config.json> --out <new probe dir> --gpu 0 \\
        [--weight PATH --weight-role last|best] \\
        [--baseline-weight PATH --baseline-config PATH] \\
        [--rgb-weight PATH --rgb-config PATH] \\
        [--limit N] [--ability-frames 150] \\
        [--benchmark-warmup 50 --benchmark-frames 500] [--dino-cache] [--allow-subset]

CPU only::

    python -m experiments.alignment.gsrc.probe --self-check
    python -m pytest full_training/experiments/alignment/gsrc/tests/test_gsrc_probe.py -q
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS_DIR = HERE.parents[1]                 # full_training/experiments
FT_ROOT = HERE.parents[2]                         # full_training
REPO_ROOT = HERE.parents[3]
for _path in (str(EXPERIMENTS_DIR), str(FT_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

if __package__ in (None, ""):                     # direct `python .../probe.py`
    from experiments.alignment.gsrc import geometry as G
    from experiments.alignment.gsrc import protocol as GSRC
else:
    from . import geometry as G
    from . import protocol as GSRC

SCHEMA = "gsrc_probe_v1"
REPORT_SCHEMA = "gsrc_probe_report_v1"
DEFAULT_ABILITY_FRAMES = 150
DEFAULT_BENCHMARK_WARMUP = 50
DEFAULT_BENCHMARK_FRAMES = 500

RADII_PX = (2, 4, 7, 14, 28)
FEATURE_DIRECTIONS = ("du_plus", "du_minus", "dv_plus", "dv_minus")
FEATURE_DIRECTION_OFFSETS = {
    "du_plus": (1.0, 0.0),     # (u + r, v)
    "du_minus": (-1.0, 0.0),   # (u - r, v)
    "dv_plus": (0.0, 1.0),     # (u, v + r)
    "dv_minus": (0.0, -1.0),   # (u, v - r)
}
COMBINED = "combined"
IMAGE_HW = (int(GSRC.IMAGE_H), int(GSRC.IMAGE_W))
FEATURE_GRID = (int(GSRC.FEATURE_H), int(GSRC.FEATURE_W))
PATCH_PX = int(GSRC.PATCH_SIZE)
CLASS_NAMES = tuple(GSRC.CLASS_NAMES)
CLASSES = int(GSRC.CLASSES)
IGNORE_LABELS = tuple(GSRC.IGNORE_LABELS)
FOCUS_CLASS_NAMES = tuple(GSRC.FOCUS_CLASSES)
FOCUS_CLASS_INDICES = tuple(CLASS_NAMES.index(name) for name in FOCUS_CLASS_NAMES)

#: yaw conditions used by sections 4 and 5 (V3 ego-z convention, degrees).
YAW_DEGREES = {"yaw_p1": 1.0, "yaw_m1": -1.0, "yaw_p3": 3.0, "yaw_m3": -3.0}
SEARCH_YAW_CONDS = ("yaw_p1", "yaw_m1")
#: condition -> (du, dv) in 378x672 network pixels.
PIXEL_SHIFTS = {
    "pixel_u_p7": (7.0, 0.0),
    "pixel_u_m7": (-7.0, 0.0),
    "pixel_v_p7": (0.0, 7.0),
    "pixel_v_m7": (0.0, -7.0),
}
SEARCH_CONDITIONS = ("clean",) + tuple(PIXEL_SHIFTS) + SEARCH_YAW_CONDS
PAIR_CONDITIONS = ("clean", "pixel_u_p7", "pixel_u_m7", "pixel_v_p7", "pixel_v_m7")
D5_ANCHORS_PX = ((0.0, 0.0), (-7.0, 0.0), (7.0, 0.0), (0.0, -7.0), (0.0, 7.0))

DISTANCE_BANDS = (("dist_0_20", 0.0, 20.0), ("dist_20_40", 20.0, 40.0),
                  ("dist_40_plus", 40.0, float("inf")))
SEARCH_CATEGORIES = ("centre_correct", "inside_search_window", "outside_search_window",
                     "out_of_image_or_absent")
ANCHOR_CATEGORIES = ("centre_correct", "inside_anchor_window", "outside_anchor_window",
                     "out_of_image_or_absent")


# ============================================================================ utilities
def _utc_now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _to_builtin(value):
    """Recursively convert numpy / Path / tuple containers to strict-JSON-safe values.

    Non-finite floats (NaN, +/-inf) become ``None``; numpy integers/floats become Python
    int/float.  Dict keys are stringified.  ``None`` stays ``None``.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _to_builtin(value.item())
    if isinstance(value, np.ndarray):
        return [_to_builtin(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_builtin(item) for item in value]
    if hasattr(value, "tolist"):
        return _to_builtin(value.tolist())
    raise TypeError(f"value of type {type(value).__name__} is not JSON-safe")


def strict_json_dumps(payload, *, indent=1):
    """Serialize to strict JSON: no NaN/Infinity tokens, only JSON-native values."""
    built = _to_builtin(payload)
    text = json.dumps(built, ensure_ascii=False, allow_nan=False, indent=indent)
    json.loads(text)                               # round-trip must be valid strict JSON
    if "NaN" in text or "Infinity" in text:
        raise ValueError("strict JSON serialization produced a non-finite token")
    return text + "\n"


def write_text_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    return path


def write_json_atomic(path, payload):
    return write_text_atomic(path, strict_json_dumps(payload))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rate(numerator, denominator):
    """Exact ratio as float, or ``None`` when the denominator is zero."""
    numerator, denominator = int(numerator), int(denominator)
    return (float(numerator) / float(denominator)) if denominator > 0 else None


def percent(numerator, denominator):
    value = rate(numerator, denominator)
    return None if value is None else 100.0 * value


def pending(reason, **extra):
    payload = {"status": "pending", "reason": str(reason)}
    payload.update(extra)
    return payload


def not_applicable(reason, **extra):
    payload = {"status": "not_applicable", "reason": str(reason)}
    payload.update(extra)
    return payload


def _check_finite_number(value, name):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


# ============================================================================ distributions
class StreamingDistribution:
    """Bounded-memory one-dimensional distribution: exact count/mean/std/min/max,
    histogram-estimated median/p90 with an explicit bin width.

    Mean and variance use Chan's parallel update in float64; quantiles are read from a
    fixed histogram over ``[lo, hi)``; values outside the range are counted as
    ``underflow``/``overflow`` and do not enter the quantile estimate (they still enter
    count/mean/std/min/max).  The quantile error is bounded by one bin width for values
    inside the histogram range.
    """

    def __init__(self, lo, hi, bin_width):
        self.lo = float(lo)
        self.hi = float(hi)
        self.bin_width = float(bin_width)
        if not (math.isfinite(self.lo) and math.isfinite(self.hi) and self.hi > self.lo):
            raise ValueError("histogram range must be finite and increasing")
        if not (math.isfinite(self.bin_width) and self.bin_width > 0.0):
            raise ValueError("bin width must be positive and finite")
        self.n_bins = int(math.ceil((self.hi - self.lo) / self.bin_width))
        self.counts = np.zeros(self.n_bins, dtype=np.int64)
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf
        self.underflow = 0
        self.overflow = 0
        self.nonfinite = 0

    def add(self, values):
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        if array.size == 0:
            return self
        finite = np.isfinite(array)
        if not bool(finite.all()):
            self.nonfinite += int(array.size - int(finite.sum()))
            array = array[finite]
            if array.size == 0:
                return self
        batch_count = int(array.size)
        batch_mean = float(array.mean())
        batch_m2 = float(np.square(array - batch_mean).sum())
        if self.count == 0:
            self.mean = batch_mean
            self.m2 = batch_m2
        else:
            delta = batch_mean - self.mean
            total = self.count + batch_count
            self.mean = self.mean + delta * (batch_count / total)
            self.m2 = self.m2 + batch_m2 + delta * delta * (self.count * batch_count / total)
        self.count += batch_count
        self.minimum = min(self.minimum, float(array.min()))
        self.maximum = max(self.maximum, float(array.max()))
        inside = array[(array >= self.lo) & (array < self.hi)]
        self.underflow += int((array < self.lo).sum())
        self.overflow += int((array >= self.hi).sum())
        if inside.size:
            index = np.floor((inside - self.lo) / self.bin_width).astype(np.int64)
            index = np.clip(index, 0, self.n_bins - 1)
            self.counts += np.bincount(index, minlength=self.n_bins).astype(np.int64)
        return self

    def quantile(self, probability):
        probability = float(probability)
        if not (0.0 <= probability <= 1.0):
            raise ValueError("quantile probability must be in [0, 1]")
        if self.count == 0:
            return None
        ranked_total = int(self.counts.sum())
        if ranked_total == 0:
            return None
        target = probability * float(ranked_total - 1)
        cumulative = np.cumsum(self.counts)
        position = int(np.searchsorted(cumulative, target, side="left"))
        position = min(position, self.n_bins - 1)
        previous = int(cumulative[position - 1]) if position > 0 else 0
        inside = int(self.counts[position])
        fraction = ((target - previous + 0.5) / inside) if inside > 0 else 0.5
        fraction = min(max(fraction, 0.0), 1.0)
        return self.lo + (position + fraction) * self.bin_width

    def summary(self):
        if self.count == 0:
            return {"count": 0, "mean": None, "std": None, "median": None, "p90": None,
                    "p95": None, "min": None, "max": None, "underflow": int(self.underflow),
                    "overflow": int(self.overflow), "nonfinite": int(self.nonfinite),
                    "quantile_method": "histogram", "bin_width": self.bin_width,
                    "quantile_max_error": self.bin_width}
        variance = max(self.m2 / float(self.count), 0.0)
        return {
            "count": int(self.count),
            "mean": float(self.mean),
            "std": float(math.sqrt(variance)),
            "median": self.quantile(0.5),
            "p90": self.quantile(0.9),
            "p95": self.quantile(0.95),
            "min": float(self.minimum),
            "max": float(self.maximum),
            "underflow": int(self.underflow),
            "overflow": int(self.overflow),
            "nonfinite": int(self.nonfinite),
            "quantile_method": "histogram",
            "bin_width": self.bin_width,
            "quantile_max_error": self.bin_width,
        }


# ============================================================================ camera order / meta
def raw_order_indices(camera_names):
    """Return ``perm`` with ``canonical[:, perm[j]] == raw[:, j]`` for raw camera columns.

    ``camera_names`` is the raw-order tuple stored in ``gsrc_meta``; the canonical mask
    columns are ``protocol.CAMERA_ORDER``.  Unknown / duplicated names are rejected.
    """
    names = tuple(str(name) for name in camera_names)
    if len(names) != int(GSRC.VIEWS):
        raise ValueError(f"expected {GSRC.VIEWS} camera names, got {names}")
    if len(set(names)) != len(names) or set(names) != set(GSRC.CAMERA_ORDER):
        raise ValueError(f"camera_names must be a permutation of {GSRC.CAMERA_ORDER}, got {names}")
    return tuple(GSRC.CAMERA_ORDER.index(name) for name in names)


def canonical_to_raw(values, camera_names):
    """Reorder canonical-CAMERA_ORDER columns to the raw camera order of ``gsrc_meta``."""
    array = np.asarray(values)
    perm = raw_order_indices(camera_names)
    return array[..., list(perm)]


def raw_to_canonical(values, camera_names):
    """Reorder raw-order camera columns to canonical ``CAMERA_ORDER``."""
    array = np.asarray(values)
    names = tuple(str(name) for name in camera_names)
    if len(names) != int(GSRC.VIEWS) or set(names) != set(GSRC.CAMERA_ORDER):
        raise ValueError(f"camera_names must be a permutation of {GSRC.CAMERA_ORDER}, got {names}")
    perm = [names.index(name) for name in GSRC.CAMERA_ORDER]
    return array[..., perm]


def clean_meta_arrays(meta, *, require_depth=False):
    """Validate and normalize the stress-independent clean part of ``frame["gsrc_meta"]``.

    Returns dict of numpy arrays in raw camera order:
    ``camera_names, raw6_raw (N,6) bool, clean_uv (N,6,2) f64, clean_cam_z (N,6) f32,
    clean_intrinsics (6,4) f32, coord (N,3) f64, labels (N,) i64, origin_index (N,) i64``
    plus ``clean_depth_min/src (6,2,H,W)`` when present/required.
    """
    if not isinstance(meta, dict):
        raise TypeError("gsrc_meta must be a dict")
    names = tuple(str(name) for name in meta.get("camera_names", ()))
    raw_order_indices(names)                       # validates the six nuScenes cameras
    raw6 = meta.get("raw6")
    if raw6 is None:
        raw6 = meta.get("clean_raw6")
    if raw6 is None:
        raise KeyError("gsrc_meta is missing raw6 / clean_raw6")
    raw6 = np.asarray(raw6, dtype=bool)
    if raw6.ndim != 2 or raw6.shape[1] != int(GSRC.VIEWS):
        raise ValueError(f"raw6 must be (N,{GSRC.VIEWS}), got {raw6.shape}")
    n = int(raw6.shape[0])
    raw6_raw = np.ascontiguousarray(canonical_to_raw(raw6, names))
    raw6_canonical = np.ascontiguousarray(raw6, dtype=bool)
    uv = np.asarray(meta["clean_uv"], dtype=np.float64)
    if uv.shape != (n, int(GSRC.VIEWS), 2):
        raise ValueError(f"clean_uv must be ({n},{GSRC.VIEWS},2), got {uv.shape}")
    cam_z = np.asarray(meta["clean_cam_z"], dtype=np.float32)
    if cam_z.shape != (n, int(GSRC.VIEWS)):
        raise ValueError(f"clean_cam_z must be ({n},{GSRC.VIEWS}), got {cam_z.shape}")
    intr = np.asarray(meta["clean_intrinsics"], dtype=np.float32)
    if intr.shape != (int(GSRC.VIEWS), 4):
        raise ValueError(f"clean_intrinsics must be ({GSRC.VIEWS},4), got {intr.shape}")
    original = meta.get("original")
    coord = meta.get("origin_coord")
    if coord is None:
        if original is None:
            raise KeyError("gsrc_meta is missing origin_coord / original")
        coord = original[0]
    coord = np.asarray(coord, dtype=np.float64)
    if coord.shape != (n, 3):
        raise ValueError(f"origin_coord must be ({n},3), got {coord.shape}")
    labels = meta.get("origin_labels")
    if labels is None:
        if original is None:
            raise KeyError("gsrc_meta is missing origin_labels / original")
        labels = original[2]
    labels = np.asarray(labels).reshape(-1)
    if labels.shape != (n,):
        raise ValueError(f"origin_labels must be ({n},), got {labels.shape}")
    if labels.dtype.kind not in "iu":
        raise ValueError(f"origin_labels must be integer, got dtype {labels.dtype}")
    labels = labels.astype(np.int64, copy=False)
    origin_index = meta.get("origin_index")
    if origin_index is None:
        origin_index = np.arange(n, dtype=np.int64)
    else:
        origin_index = np.asarray(origin_index, dtype=np.int64).reshape(-1)
        if origin_index.shape != (n,):
            raise ValueError(f"origin_index must be ({n},), got {origin_index.shape}")
    out = {
        "camera_names": names,
        "raw6_raw": raw6_raw,
        "raw6_canonical": raw6_canonical,
        "clean_uv": uv,
        "clean_cam_z": cam_z,
        "clean_intrinsics": intr,
        "coord": coord,
        "labels": labels,
        "origin_index": origin_index,
        "n_raw": n,
    }
    depth_min = meta.get("clean_depth_min")
    depth_src = meta.get("clean_depth_src")
    if depth_min is not None and depth_src is not None:
        depth_min = np.asarray(depth_min)
        depth_src = np.asarray(depth_src)
        if depth_min.ndim == 5 and depth_min.shape[0] == 1:
            depth_min = depth_min[0]
        if depth_src.ndim == 5 and depth_src.shape[0] == 1:
            depth_src = depth_src[0]
        if depth_min.shape != (int(GSRC.VIEWS), 2, IMAGE_HW[0], IMAGE_HW[1]):
            raise ValueError(f"clean_depth_min must be (1,6,2,{IMAGE_HW[0]},{IMAGE_HW[1]}), "
                             f"got {np.asarray(meta.get('clean_depth_min')).shape}")
        if depth_src.shape != depth_min.shape:
            raise ValueError("clean_depth_src shape must match clean_depth_min")
        out["clean_depth_min"] = depth_min
        out["clean_depth_src"] = depth_src
    elif require_depth:
        raise KeyError("gsrc_meta is missing clean_depth_min / clean_depth_src")
    return out


def last_valid_view_raw(valid_raw):
    """Highest raw camera column index that is valid; ``-1`` where no view is valid."""
    valid_raw = np.asarray(valid_raw, dtype=bool)
    any_valid = valid_raw.any(axis=1)
    last = (valid_raw.shape[1] - 1) - np.argmax(valid_raw[:, ::-1], axis=1)
    return np.where(any_valid, last, -1).astype(np.int64)


def _strata_masks(coord, labels, raw6_canonical):
    """Boolean strata (per raw origin point): region, distance bands, focus classes.

    ``raw6_canonical`` is the canonical CAMERA_ORDER mask, so column 0 is always
    CAM_FRONT regardless of the raw camera column order of the frame.
    """
    raw6_canonical = np.asarray(raw6_canonical, dtype=bool)
    n = len(labels)
    any_view = raw6_canonical.any(axis=1)
    front = raw6_canonical[:, 0]
    other = any_view & ~front
    outside = ~any_view
    distance = np.linalg.norm(np.asarray(coord, dtype=np.float64)[:, :3], axis=1)
    labelled = (labels >= 0) & (labels < CLASSES)
    focus = np.isin(labels, np.asarray(FOCUS_CLASS_INDICES, dtype=np.int64))
    strata = {
        "all": np.ones(n, dtype=bool),
        "front": front,
        "other": other,
        "outside": outside,
        "dist_0_20": distance < 20.0,
        "dist_20_40": (distance >= 20.0) & (distance < 40.0),
        "dist_40_plus": distance >= 40.0,
        "focus": focus & labelled,
        "labelled": labelled,
        "unlabelled_or_ignored": ~labelled,
    }
    return strata, distance


# ============================================================================ section 1 helpers
def feature_difference(center, shifted):
    """FP32 feature differences between two readouts of the frozen final DINO map.

    ``center`` / ``shifted``: ``(..., 1024)`` arrays (or a single ``(1024,)`` vector).
    Returns ``(l2, cosine_distance, ok)`` all in FP32:
    * ``l2 = ||center - shifted||_2`` (Euclidean distance, not squared);
    * ``cosine_distance = 1 - <c,s>/(||c|| ||s||)`` clamped to ``[0, 2]``;
    * ``ok`` is False for non-finite inputs or a zero-norm vector (values become NaN).
    """
    c = np.asarray(center, dtype=np.float32)
    s = np.asarray(shifted, dtype=np.float32)
    if c.shape != s.shape:
        raise ValueError(f"feature shapes differ: {c.shape} vs {s.shape}")
    if c.ndim < 1 or c.shape[-1] != int(GSRC.IMAGE_CHANNELS):
        raise ValueError(f"features must end with {GSRC.IMAGE_CHANNELS} channels, got {c.shape}")
    diff = c - s
    squared = np.sum(diff * diff, axis=-1, dtype=np.float32)
    l2 = np.sqrt(np.maximum(squared, np.float32(0.0))).astype(np.float32)
    dot = np.sum(c * s, axis=-1, dtype=np.float32)
    norm_c = np.sqrt(np.maximum(np.sum(c * c, axis=-1, dtype=np.float32), np.float32(0.0)))
    norm_s = np.sqrt(np.maximum(np.sum(s * s, axis=-1, dtype=np.float32), np.float32(0.0)))
    denominator = (norm_c * norm_s).astype(np.float32)
    ok = (np.isfinite(l2) & np.isfinite(dot) & np.isfinite(denominator)
          & (denominator > np.float32(1e-12)))
    safe_denominator = np.where(ok, denominator, np.float32(1.0))
    cosine_similarity = np.where(ok, dot / safe_denominator, np.float32(0.0))
    cosine_similarity = np.clip(cosine_similarity, np.float32(-1.0), np.float32(1.0)).astype(np.float32)
    cosine_distance = (np.float32(1.0) - cosine_similarity).astype(np.float32)
    l2 = np.where(ok, l2, np.float32(np.nan)).astype(np.float32)
    cosine_distance = np.where(ok, cosine_distance, np.float32(np.nan)).astype(np.float32)
    return l2, cosine_distance, ok


def shifted_uv_in_bounds(uv, du, dv, image_hw=IMAGE_HW):
    """Shift ``uv`` (...,2) by ``(du,dv)`` pixels; return ``(shifted_uv, in_bounds)``.

    In-bounds is the half-open network-image rule ``0 <= u < W`` and ``0 <= v < H``
    (``u=671.99`` legal, ``u=672`` illegal), applied to the shifted coordinate only;
    the caller guarantees the centre is valid.
    """
    uv = np.asarray(uv, dtype=np.float64)
    height, width = int(image_hw[0]), int(image_hw[1])
    shifted = uv + np.array([float(du), float(dv)], dtype=np.float64)
    finite = np.isfinite(shifted).all(axis=-1)
    in_bounds = (finite & (shifted[..., 0] >= 0.0) & (shifted[..., 0] < float(width))
                 & (shifted[..., 1] >= 0.0) & (shifted[..., 1] < float(height)))
    return shifted, in_bounds


class FeatureDiffAccumulator:
    """Streaming per-radius feature-difference statistics (bounded memory).

    For each radius in ``RADII_PX`` and each direction ``du_plus/du_minus/dv_plus/
    dv_minus`` plus ``combined``, keeps a :class:`StreamingDistribution` for L2 (range
    ``[0, 256)``, bin 0.02) and cosine distance (range ``[0, 2]``, bin 0.0005).  Mean /
    std / count are exact; median / p90 are histogram estimates with an explicit bin
    width.  ``combined`` pools every in-bounds shifted sample of that radius.
    """

    L2_RANGE = (0.0, 256.0, 0.02)
    COSINE_RANGE = (0.0, 2.0005, 0.0005)

    def __init__(self, radii=RADII_PX):
        self.radii = tuple(int(radius) for radius in radii)
        self._dists = {}
        for radius in self.radii:
            self._dists[radius] = {}
            for direction in FEATURE_DIRECTIONS + (COMBINED,):
                self._dists[radius][direction] = {
                    "l2": StreamingDistribution(*self.L2_RANGE),
                    "cosine": StreamingDistribution(*self.COSINE_RANGE),
                }
        self.frames_processed = 0
        self.points_total = 0
        self.points_with_valid_view = 0
        self.excluded_out_of_bounds = {radius: {direction: 0 for direction in FEATURE_DIRECTIONS}
                                       for radius in self.radii}

    def add(self, radius, direction, l2, cosine):
        if radius not in self._dists:
            raise KeyError(f"radius {radius} not configured")
        l2 = np.asarray(l2, dtype=np.float32).reshape(-1)
        cosine = np.asarray(cosine, dtype=np.float32).reshape(-1)
        if l2.shape != cosine.shape:
            raise ValueError("l2 and cosine arrays must have the same length")
        finite = np.isfinite(l2) & np.isfinite(cosine)
        if not bool(finite.all()):
            l2 = l2[finite]
            cosine = cosine[finite]
        if l2.size == 0:
            return
        for target in (direction, COMBINED):
            self._dists[radius][target]["l2"].add(l2)
            self._dists[radius][target]["cosine"].add(cosine)

    def note_points(self, total, with_valid_view):
        self.points_total += int(total)
        self.points_with_valid_view += int(with_valid_view)

    def note_excluded(self, radius, direction, count):
        self.excluded_out_of_bounds[radius][direction] += int(count)

    def result(self, *, dino_only=False, weight_used=False, extra_notes=()):
        radii = {}
        for radius in self.radii:
            entry = {"radius_px": int(radius), "radius_cells": float(radius) / float(PATCH_PX),
                     "excluded_out_of_bounds": dict(self.excluded_out_of_bounds[radius])}
            for direction in FEATURE_DIRECTIONS + (COMBINED,):
                l2 = self._dists[radius][direction]["l2"].summary()
                cosine = self._dists[radius][direction]["cosine"].summary()
                entry[direction] = {
                    "count": int(l2["count"]),
                    "l2": l2,
                    "cosine_distance": cosine,
                }
            radii[str(radius)] = entry
        notes = [
            "Frozen DINO final spatial map (B,V,1024,27,48) only; no GSRC/F05a learned head weights are used.",
            "L2 and cosine distance are computed in FP32 at the bilinear readouts; mean/std are exact "
            "(float64 accumulation of FP32 values), median/p90 are histogram estimates with the stated bin width.",
            "Each raw origin point with a valid clean projection is sampled at its clean centre UV in the "
            "last valid clean raw view; each shift direction is counted only when the shifted pixel stays in bounds.",
            "Positive du = +u (right), positive dv = +v (down); feature cell size is 14x14 input pixels.",
        ]
        if dino_only:
            notes.append("DINO-only: no --weight was given; MidKey (if any) is evaluated on the final map only.")
        if not weight_used:
            notes.append("Weight omitted: this section is independent of the trained head and used DINO only.")
        notes.extend(extra_notes)
        return {
            "status": "measured",
            "feature_map": {"source": "frozen DINO final spatial map",
                            "shape": [int(GSRC.IMAGE_CHANNELS), FEATURE_GRID[0], FEATURE_GRID[1]],
                            "cell_size_px": PATCH_PX, "grid": list(FEATURE_GRID)},
            "readout": "bilinear at pixel-centre mapping x=(u+0.5)/14-0.5, align_corners=False equivalent "
                       "(same convention as gsrc.model._bilinear_from_pixels)",
            "dino_only": bool(dino_only),
            "weight_used": bool(weight_used),
            "frames_processed": int(self.frames_processed),
            "points_total": int(self.points_total),
            "points_sampled_with_valid_view": int(self.points_with_valid_view),
            "radii_px": list(self.radii),
            "radii": radii,
            "methodology_notes": notes,
        }


# ============================================================================ section 2 helpers
DEPTH_STRATA = ("all", "front", "other", "outside", "dist_0_20", "dist_20_40",
                "dist_40_plus", "focus", "labelled", "unlabelled_or_ignored")


class DepthSupportAccumulator:
    """Section 2: independent depth support from raw-return Top-2 depth maps.

    For every raw origin point (labelled or unlabelled) with a valid clean projection,
    the used view is the last valid clean raw view.  ``geometry.independent_depth_window``
    looks up the nearest depth in the 3x3 network-pixel window around the clean centre
    UV, preferring top-1 unless it belongs to the query raw return itself (then top-2).
    ``known`` requires a finite, positive depth from a *different* raw return; presence
    only (no tolerance threshold) defines support.
    """

    def __init__(self):
        self.strata = {name: {"points": 0, "evaluated": 0, "supported": 0} for name in DEPTH_STRATA}
        self.by_camera = {name: {"evaluated": 0, "supported": 0} for name in GSRC.CAMERA_ORDER}
        self.by_focus_class = {name: {"evaluated": 0, "supported": 0} for name in FOCUS_CLASS_NAMES}
        self.frames_processed = 0
        self.points_total = 0

    def add_frame(self, meta):
        arrays = clean_meta_arrays(meta, require_depth=True)
        names = arrays["camera_names"]
        raw6_raw = arrays["raw6_raw"]
        uv = arrays["clean_uv"]
        cam_z = arrays["clean_cam_z"]
        labels = arrays["labels"]
        n = int(arrays["n_raw"])
        any_valid = raw6_raw.any(axis=1)
        last_view = last_valid_view_raw(raw6_raw)
        rows = np.flatnonzero(any_valid)
        supported = np.zeros(n, dtype=bool)
        if rows.size:
            views = last_view[rows]
            depth_min = arrays["clean_depth_min"]
            depth_src = arrays["clean_depth_src"]
            for view in np.unique(views):
                group = rows[views == view]
                maps = {
                    "min1": depth_min[view, 0], "min2": depth_min[view, 1],
                    "src1": depth_src[view, 0], "src2": depth_src[view, 1],
                }
                candidate_uv = uv[group, view][:, None, :]
                z_query = cam_z[group, view]
                oid = arrays["origin_index"][group]
                _z_ind, known = G.independent_depth_window(
                    z_query, oid, candidate_uv, maps, window=int(G.DEPTH_WINDOW))
                supported[group] = np.asarray(known[:, 0], dtype=bool)
        evaluated = any_valid
        strata, _distance = _strata_masks(arrays["coord"], labels, arrays["raw6_canonical"])
        for name in DEPTH_STRATA:
            mask = strata[name]
            self.strata[name]["points"] += int(mask.sum())
            self.strata[name]["evaluated"] += int((mask & evaluated).sum())
            self.strata[name]["supported"] += int((mask & supported).sum())
        for view, camera_name in enumerate(names):
            if camera_name not in self.by_camera:
                self.by_camera[camera_name] = {"evaluated": 0, "supported": 0}
            chosen = evaluated & (last_view == view)
            self.by_camera[camera_name]["evaluated"] += int(chosen.sum())
            self.by_camera[camera_name]["supported"] += int((chosen & supported).sum())
        for class_name, class_index in zip(FOCUS_CLASS_NAMES, FOCUS_CLASS_INDICES):
            chosen = evaluated & (labels == class_index)
            self.by_focus_class[class_name]["evaluated"] += int(chosen.sum())
            self.by_focus_class[class_name]["supported"] += int((chosen & supported).sum())
        self.frames_processed += 1
        self.points_total += n

    @staticmethod
    def _row(counter, *, note=None):
        points = int(counter["points"])
        evaluated = int(counter["evaluated"])
        supported = int(counter["supported"])
        unknown = evaluated - supported
        row = {
            "points": points,
            "evaluated": evaluated,
            "supported": supported,
            "unknown": unknown,
            "unevaluated": points - evaluated,
            "unevaluated_rate": rate(points - evaluated, points),
            "support_rate": rate(supported, evaluated),
            "unknown_rate": rate(unknown, evaluated),
        }
        if note is not None:
            row["note"] = note
        return row

    def result(self):
        strata = {}
        for name in DEPTH_STRATA:
            note = None
            if name == "outside":
                note = ("outside points have no valid clean view: independent depth support is "
                        "undefined; all are unevaluated/unknown, not zero-support")
            strata[name] = self._row(self.strata[name], note=note)
        by_camera = {}
        for name, counter in self.by_camera.items():
            evaluated = int(counter["evaluated"])
            supported = int(counter["supported"])
            by_camera[name] = {
                "evaluated": evaluated, "supported": supported,
                "unknown": evaluated - supported,
                "support_rate": rate(supported, evaluated),
                "note": "points whose chosen last valid clean raw view is this camera",
            }
        by_focus_class = {}
        for name, counter in self.by_focus_class.items():
            evaluated = int(counter["evaluated"])
            supported = int(counter["supported"])
            by_focus_class[name] = {
                "evaluated": evaluated, "supported": supported,
                "unknown": evaluated - supported,
                "support_rate": rate(supported, evaluated),
            }
        overall = dict(strata["all"])
        return {
            "status": "measured",
            "universe": "all raw origin returns including unlabelled/ignored returns "
                        "(depth maps are built from all raw returns)",
            "query_view": "last valid clean raw view (highest raw camera column with clean validity)",
            "support_definition": "independent 3x3 window around clean centre UV, nearest depth from a "
                                  "different raw return; top-1 unless it is the query return itself, then top-2; "
                                  "known = finite positive depth (presence, no tolerance threshold)",
            "count_unit": "raw origin points (not camera-point tickets)",
            "frames_processed": int(self.frames_processed),
            "points_total": int(self.points_total),
            "overall": overall,
            "unknown_rate_overall": overall["unknown_rate"],
            "unevaluated_rate_overall": rate(overall["unevaluated"], overall["points"]),
            "strata": strata,
            "by_used_camera": by_camera,
            "by_focus_class": by_focus_class,
        }


# ============================================================================ sections 3/5 cell oracle
def build_cell_majority_maps(clean_uv, valid_raw, labels, *, image_hw=IMAGE_HW, cell_px=PATCH_PX):
    """Per-camera 27x48 cell majority label map from labelled raw origin points.

    Parameters
    ----------
    clean_uv : (N,6,2) clean network UV in raw camera order.
    valid_raw : (N,6) bool clean validity in raw camera order.
    labels : (N,) integer origin labels; values outside ``0..15`` are ignored.

    Returns ``(maps, counts)``: ``maps`` int16 ``(6,27,48)`` with ``-1`` for cells that
    contain no labelled raw point (unknown); ``counts`` int64 ``(6,27,48,16)`` label
    histograms.  Majority = argmax count; ties resolve to the smallest label because
    ``argmax`` returns the first maximum.  A cell covers network pixels
    ``[14*row,14*(row+1)) x [14*col,14*(col+1))``; the cell of a point is
    ``(floor(v/14), floor(u/14))``.
    """
    uv = np.asarray(clean_uv, dtype=np.float64)
    valid = np.asarray(valid_raw, dtype=bool)
    labels = np.asarray(labels).reshape(-1)
    if uv.ndim != 3 or uv.shape[-1] != 2 or valid.shape != uv.shape[:2]:
        raise ValueError(f"clean_uv {uv.shape} / valid {valid.shape} shape mismatch")
    n, views = uv.shape[0], uv.shape[1]
    if labels.shape != (n,):
        raise ValueError(f"labels must be ({n},), got {labels.shape}")
    height, width = int(image_hw[0]), int(image_hw[1])
    rows, cols = height // int(cell_px), width // int(cell_px)
    counts = np.zeros((views, rows, cols, CLASSES), dtype=np.int64)
    labelled = (labels >= 0) & (labels < CLASSES)
    if not bool(labelled.any()):
        return np.full((views, rows, cols), -1, dtype=np.int16), counts
    finite = np.isfinite(uv).all(axis=-1)
    inside = (finite & (uv[..., 0] >= 0.0) & (uv[..., 0] < float(width))
              & (uv[..., 1] >= 0.0) & (uv[..., 1] < float(height)))
    use = valid & inside & labelled[:, None]
    for view in range(views):
        rows_idx = np.flatnonzero(use[:, view])
        if rows_idx.size == 0:
            continue
        cell_r = np.floor(uv[rows_idx, view, 1] / float(cell_px)).astype(np.int64)
        cell_c = np.floor(uv[rows_idx, view, 0] / float(cell_px)).astype(np.int64)
        cell_r = np.clip(cell_r, 0, rows - 1)
        cell_c = np.clip(cell_c, 0, cols - 1)
        flat = (cell_r * cols + cell_c) * CLASSES + labels[rows_idx]
        counts[view] += np.bincount(flat, minlength=rows * cols * CLASSES).reshape(rows, cols, CLASSES)
    maps = np.argmax(counts, axis=-1).astype(np.int16)
    maps[counts.sum(axis=-1) == 0] = -1
    return maps, counts


def cell_window_contains(maps, view, centre_row, centre_col, label, radius_cells):
    """True if any existing cell within ``radius_cells`` (Chebyshev) of the centre cell
    in ``maps[view]`` has majority label ``label``.  The window is clipped at the image
    border (no padding cells)."""
    rows, cols = maps.shape[1], maps.shape[2]
    r0, r1 = max(0, int(centre_row) - int(radius_cells)), min(rows, int(centre_row) + int(radius_cells) + 1)
    c0, c1 = max(0, int(centre_col) - int(radius_cells)), min(cols, int(centre_col) + int(radius_cells) + 1)
    if r1 <= r0 or c1 <= c0:
        return False
    return bool(np.any(maps[view, r0:r1, c0:c1] == int(label)))


def _cell_of_uv(uv, *, image_hw=IMAGE_HW, cell_px=PATCH_PX):
    uv = np.asarray(uv, dtype=np.float64)
    rows, cols = int(image_hw[0]) // int(cell_px), int(image_hw[1]) // int(cell_px)
    cell_r = np.clip(np.floor(uv[..., 1] / float(cell_px)).astype(np.int64), 0, rows - 1)
    cell_c = np.clip(np.floor(uv[..., 0] / float(cell_px)).astype(np.int64), 0, cols - 1)
    return cell_r, cell_c


def _oracle_centre_rows(arrays):
    """Labelled raw origin points that have a last valid clean raw view.

    Returns ``(rows, views, centre_uv, labels, maps, counts)``; rows index raw origin
    points, views are the chosen last valid clean raw view in raw column order.
    """
    labels = arrays["labels"]
    raw6_raw = arrays["raw6_raw"]
    uv = arrays["clean_uv"]
    maps, counts = build_cell_majority_maps(uv, raw6_raw, labels)
    last_view = last_valid_view_raw(raw6_raw)
    labelled = (labels >= 0) & (labels < CLASSES)
    rows = np.flatnonzero(labelled & (last_view >= 0))
    views = last_view[rows]
    centre_uv = uv[rows, views] if rows.size else np.zeros((0, 2), dtype=np.float64)
    return rows, views, centre_uv, labels[rows], maps, counts


ORACLE_NOTE = ("OFFLINE ORACLE ONLY: cell majority maps are built from ground-truth labels of "
               "all labelled raw origin points; they are never available to or used at inference.")


class CellOracleAccumulator:
    """Section 3: centre correctness and neighbourhood label presence (offline oracle)."""

    STRATA = ("all", "front", "other", "dist_0_20", "dist_20_40", "dist_40_plus", "focus")

    def __init__(self):
        self.strata = {name: {"evaluated": 0, "centre_correct": 0, "contains_r1": 0,
                              "contains_r2": 0, "wrong_centre": 0, "wrong_contains_r1": 0,
                              "wrong_contains_r2": 0} for name in self.STRATA}
        self.by_class = {name: {"evaluated": 0, "centre_correct": 0, "contains_r1": 0,
                                "contains_r2": 0} for name in CLASS_NAMES}
        self.frames_processed = 0
        self.labelled_origin_points_total = 0
        self.evaluated_points = 0
        self.unevaluated_labelled = 0
        self.labelled_with_any_view = 0

    def add_frame(self, meta):
        arrays = clean_meta_arrays(meta)
        labels_all = arrays["labels"]
        raw6_raw = arrays["raw6_raw"]
        raw6_canonical = arrays["raw6_canonical"]
        labelled = (labels_all >= 0) & (labels_all < CLASSES)
        any_valid = raw6_raw.any(axis=1)
        rows, views, centre_uv, labels, maps, _counts = _oracle_centre_rows(arrays)
        self.frames_processed += 1
        self.labelled_origin_points_total += int(labelled.sum())
        self.unevaluated_labelled += int((labelled & ~any_valid).sum())
        n = int(rows.size)
        self.evaluated_points += n
        self.labelled_with_any_view += int((labelled & any_valid).sum())
        if n == 0:
            return
        cell_r, cell_c = _cell_of_uv(centre_uv)
        centre_majority = maps[views, cell_r, cell_c]
        centre_correct = centre_majority == labels
        contains_r1 = np.zeros(n, dtype=bool)
        contains_r2 = np.zeros(n, dtype=bool)
        for view in np.unique(views):
            idx = np.flatnonzero(views == view)
            for i in idx:
                label = int(labels[i])
                row, col = int(cell_r[i]), int(cell_c[i])
                contains_r1[i] = cell_window_contains(maps, int(view), row, col, label, 1)
                contains_r2[i] = cell_window_contains(maps, int(view), row, col, label, 2)
        strata, _distance = _strata_masks(arrays["coord"][rows], labels, arrays["raw6_canonical"][rows])
        wrong = ~centre_correct
        for name in self.STRATA:
            mask = strata[name]
            counter = self.strata[name]
            counter["evaluated"] += int(mask.sum())
            counter["centre_correct"] += int((mask & centre_correct).sum())
            counter["contains_r1"] += int((mask & contains_r1).sum())
            counter["contains_r2"] += int((mask & contains_r2).sum())
            counter["wrong_centre"] += int((mask & wrong).sum())
            counter["wrong_contains_r1"] += int((mask & wrong & contains_r1).sum())
            counter["wrong_contains_r2"] += int((mask & wrong & contains_r2).sum())
        for class_index, class_name in enumerate(CLASS_NAMES):
            mask = labels == class_index
            counter = self.by_class[class_name]
            counter["evaluated"] += int(mask.sum())
            counter["centre_correct"] += int((mask & centre_correct).sum())
            counter["contains_r1"] += int((mask & contains_r1).sum())
            counter["contains_r2"] += int((mask & contains_r2).sum())

    @staticmethod
    def _block(counter):
        evaluated = int(counter["evaluated"])
        centre_correct = int(counter["centre_correct"])
        wrong = int(counter["wrong_centre"]) if "wrong_centre" in counter else evaluated - centre_correct
        wrong_r1 = int(counter.get("wrong_contains_r1", 0))
        wrong_r2 = int(counter.get("wrong_contains_r2", 0))
        return {
            "evaluated": evaluated,
            "centre_correct": {"count": centre_correct, "rate": rate(centre_correct, evaluated)},
            "centre_wrong": {"count": wrong, "rate": rate(wrong, evaluated)},
            "neighbourhood_contains_label": {
                "radius_1_cells_3x3": {"count": int(counter["contains_r1"]),
                                       "rate": rate(int(counter["contains_r1"]), evaluated)},
                "radius_2_cells_5x5": {"count": int(counter["contains_r2"]),
                                       "rate": rate(int(counter["contains_r2"]), evaluated)},
            },
            "among_wrong_centre": {
                "denominator": wrong,
                "contains_label_radius_1_cells_3x3": {
                    "count": wrong_r1 if wrong_r1 else None,
                    "rate": (rate(wrong_r1, wrong) if wrong_r1 or "wrong_contains_r1" in counter else None)},
                "contains_label_radius_2_cells_5x5": {
                    "count": wrong_r2 if wrong_r2 else None,
                    "rate": (rate(wrong_r2, wrong) if wrong_r2 or "wrong_contains_r2" in counter else None)},
            },
        }

    def result(self):
        all_block = self._block(self.strata["all"])
        # fill among-wrong for the overall block properly (0 counts are real zeros)
        wrong = int(self.strata["all"]["wrong_centre"])
        all_block["among_wrong_centre"] = {
            "denominator": wrong,
            "contains_label_radius_1_cells_3x3": {
                "count": int(self.strata["all"]["wrong_contains_r1"]),
                "rate": rate(self.strata["all"]["wrong_contains_r1"], wrong)},
            "contains_label_radius_2_cells_5x5": {
                "count": int(self.strata["all"]["wrong_contains_r2"]),
                "rate": rate(self.strata["all"]["wrong_contains_r2"], wrong)},
        }
        by_stratum = {}
        for name in self.STRATA:
            block = self._block(self.strata[name])
            wrong_n = int(self.strata[name]["wrong_centre"])
            block["among_wrong_centre"] = {
                "denominator": wrong_n,
                "contains_label_radius_1_cells_3x3": {
                    "count": int(self.strata[name]["wrong_contains_r1"]),
                    "rate": rate(self.strata[name]["wrong_contains_r1"], wrong_n)},
                "contains_label_radius_2_cells_5x5": {
                    "count": int(self.strata[name]["wrong_contains_r2"]),
                    "rate": rate(self.strata[name]["wrong_contains_r2"], wrong_n)},
            }
            by_stratum[name] = block
        by_class = {}
        for name in CLASS_NAMES:
            counter = self.by_class[name]
            evaluated = int(counter["evaluated"])
            by_class[name] = {
                "evaluated": evaluated,
                "centre_correct": {"count": int(counter["centre_correct"]),
                                   "rate": rate(int(counter["centre_correct"]), evaluated)},
                "neighbourhood_contains_label": {
                    "radius_1_cells_3x3": {"count": int(counter["contains_r1"]),
                                           "rate": rate(int(counter["contains_r1"]), evaluated)},
                    "radius_2_cells_5x5": {"count": int(counter["contains_r2"]),
                                           "rate": rate(int(counter["contains_r2"]), evaluated)},
                },
            }
        return {
            "status": "measured",
            "oracle": True,
            "offline_only": True,
            "inference_use": "forbidden",
            "note": ORACLE_NOTE,
            "cell_grid": list(FEATURE_GRID),
            "cell_size_px": PATCH_PX,
            "cell_rule": "cell(row,col) = (floor(v/14), floor(u/14)); majority over labelled raw origin "
                         "points cleanly projected into the cell; ties -> smallest label; cells without "
                         "any labelled point are unknown (-1)",
            "search_window": {"f9_radius_1_cells_3x3": "9 cells centred on the projected cell, covering "
                                                       "+/-14 px around the projection (F9 fixed offsets)",
                              "radius_2_cells_5x5": "25 cells, +/-28 px around the projection (diagnostic only)"},
            "frames_processed": int(self.frames_processed),
            "labelled_origin_points_total": int(self.labelled_origin_points_total),
            "evaluated_points": int(self.evaluated_points),
            "unevaluated_labelled_no_clean_view": int(self.unevaluated_labelled),
            "overall": all_block,
            "by_stratum": by_stratum,
            "by_class": by_class,
        }


# ============================================================================ section 4 helpers
def network_intrinsics_to_k3(intrinsics_net):
    """Build (V,3,3) float64 pinhole matrices from meta ``clean_intrinsics`` [fx,fy,cx,cy]."""
    intr = np.asarray(intrinsics_net, dtype=np.float64)
    if intr.ndim != 2 or intr.shape[1] != 4:
        raise ValueError(f"intrinsics must be (V,4), got {intr.shape}")
    views = intr.shape[0]
    k3 = np.zeros((views, 3, 3), dtype=np.float64)
    k3[:, 0, 0] = intr[:, 0]
    k3[:, 1, 1] = intr[:, 1]
    k3[:, 0, 2] = intr[:, 2]
    k3[:, 1, 2] = intr[:, 3]
    k3[:, 2, 2] = 1.0
    return k3


def _validate_extrinsics(rotations, translations, views):
    rotations = np.asarray(rotations, dtype=np.float64)
    translations = np.asarray(translations, dtype=np.float64)
    if rotations.shape != (int(views), 3, 3):
        raise ValueError(f"rotations must be ({views},3,3), got {rotations.shape}")
    if translations.shape != (int(views), 3):
        raise ValueError(f"translations must be ({views},3), got {translations.shape}")
    if not (np.isfinite(rotations).all() and np.isfinite(translations).all()):
        raise ValueError("extrinsics contain non-finite values")
    return rotations, translations


def _pair_projection_stats(clean, yaw, *, height, width):
    """Counts and both-valid displacement for one camera under one yaw."""
    clean_valid = clean["valid"].astype(bool)
    yaw_valid = yaw["valid"].astype(bool)
    both = clean_valid & yaw_valid
    gained = (~clean_valid) & yaw_valid
    yaw_depth_ok = yaw["z"] > G.EPS
    u = yaw["uv"][:, 0]
    v = yaw["uv"][:, 1]
    finite_u = np.isfinite(u)
    finite_v = np.isfinite(v)
    bad_u = (~finite_u) | (u < 0.0) | (u >= float(width))
    bad_v = (~finite_v) | (v < 0.0) | (v >= float(height))
    out_of_frame = clean_valid & yaw_depth_ok & (bad_u | bad_v)
    nonpositive_depth = clean_valid & (~yaw_valid) & (~yaw_depth_ok)
    lost = clean_valid & (~yaw_valid)
    du = yaw["uv"][both, 0] - clean["uv"][both, 0]
    dv = yaw["uv"][both, 1] - clean["uv"][both, 1]
    stats = {
        "clean_valid": int(clean_valid.sum()),
        "yaw_valid": int(yaw_valid.sum()),
        "valid_both": int(both.sum()),
        "lost": int(lost.sum()),
        "gained": int(gained.sum()),
        "out_of_frame": int(out_of_frame.sum()),
        "nonpositive_depth": int(nonpositive_depth.sum()),
        "boundary_breakdown": {
            "u_lt_0": int(np.sum(out_of_frame & finite_u & (u < 0.0))),
            "u_ge_w": int(np.sum(out_of_frame & finite_u & (u >= float(width)))),
            "v_lt_0": int(np.sum(out_of_frame & finite_v & (v < 0.0))),
            "v_ge_h": int(np.sum(out_of_frame & finite_v & (v >= float(height)))),
            "nonfinite_u": int(np.sum(out_of_frame & (~finite_u))),
            "nonfinite_v": int(np.sum(out_of_frame & (~finite_v))),
        },
    }
    return stats, du, dv


def yaw_reprojection_frame(points, rotations, translations, intrinsics_net, meta=None,
                           *, degrees=None, image_hw=IMAGE_HW, camera_names=None):
    """Reproject ego-frame raw points under V3 ego-z yaw for one frame (pure NumPy).

    ``points`` (N,3) ego/lidar XYZ (``meta["origin_coord"]``), ``rotations`` (V,3,3)
    camera-to-ego R, ``translations`` (V,3) camera centre, ``intrinsics_net`` (V,4)
    network-pixel ``[fx,fy,cx,cy]`` in raw camera order.  Uses
    ``geometry.perturb_project`` with the network 378x672 pinhole matrix: the clean path
    (``stress=None``) and the independent ``yaw 0`` path are compared bitwise.

    Returns ``{"conditions": {name: {"yaw_deg", "per_camera": {name: {"stats", "du", "dv"}},
    "overall": {"stats", "du", "dv"}}}, "zero_restore": {...}}``.  The full-array form is
    meant for unit tests / small inputs; the streaming probe feeds the same per-camera
    arrays into :class:`YawDisplacementAccumulator` without retaining them.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must be (N,3), got {points.shape}")
    intr = np.asarray(intrinsics_net, dtype=np.float64)
    views = intr.shape[0]
    rotations, translations = _validate_extrinsics(rotations, translations, views)
    k3 = network_intrinsics_to_k3(intr)
    degrees = dict(YAW_DEGREES if degrees is None else degrees)
    height, width = int(image_hw[0]), int(image_hw[1])
    names = tuple(str(name) for name in camera_names) if camera_names is not None else tuple(GSRC.CAMERA_ORDER)
    if len(names) != views:
        raise ValueError(f"camera_names {names} disagree with intrinsics views {views}")
    clean = [G.perturb_project(points, rotations[v], translations[v], k3[v], (height, width), None)
             for v in range(views)]
    zero = [G.perturb_project(points, rotations[v], translations[v], k3[v], (height, width),
                              {"kind": "yaw", "degrees": 0.0}) for v in range(views)]
    zero_restore = _zero_restore_from_projections(clean, zero, meta=meta, names=names,
                                                   camera_names=camera_names)
    conditions = {}
    for condition, degree in degrees.items():
        per_camera = {}
        du_parts, dv_parts = [], []
        clean_total = yaw_total = both_total = lost_total = gained_total = 0
        out_total = nonpos_total = 0
        boundary_total = {"u_lt_0": 0, "u_ge_w": 0, "v_lt_0": 0, "v_ge_h": 0,
                          "nonfinite_u": 0, "nonfinite_v": 0}
        for v, name in enumerate(names):
            yaw = G.perturb_project(points, rotations[v], translations[v], k3[v], (height, width),
                                    {"kind": "yaw", "degrees": float(degree)})
            stats, du, dv = _pair_projection_stats(clean[v], yaw, height=height, width=width)
            per_camera[name] = {"stats": stats, "du": du, "dv": dv}
            du_parts.append(du)
            dv_parts.append(dv)
            clean_total += stats["clean_valid"]
            yaw_total += stats["yaw_valid"]
            both_total += stats["valid_both"]
            lost_total += stats["lost"]
            gained_total += stats["gained"]
            out_total += stats["out_of_frame"]
            nonpos_total += stats["nonpositive_depth"]
            for key in boundary_total:
                boundary_total[key] += stats["boundary_breakdown"][key]
        du_all = np.concatenate(du_parts) if du_parts else np.zeros(0, dtype=np.float64)
        dv_all = np.concatenate(dv_parts) if dv_parts else np.zeros(0, dtype=np.float64)
        overall_stats = {
            "clean_valid": int(clean_total), "yaw_valid": int(yaw_total),
            "valid_both": int(both_total), "lost": int(lost_total), "gained": int(gained_total),
            "out_of_frame": int(out_total), "nonpositive_depth": int(nonpos_total),
            "boundary_breakdown": {key: int(value) for key, value in boundary_total.items()},
        }
        conditions[condition] = {"yaw_deg": float(degree), "per_camera": per_camera,
                                 "overall": {"stats": overall_stats, "du": du_all, "dv": dv_all}}
    return {"conditions": conditions, "zero_restore": zero_restore}


def _zero_restore_from_projections(clean, zero, *, meta, names, camera_names):
    """Bitwise internal 0-deg restore check and (non-bitwise by construction) meta agreement."""
    views = len(clean)
    internal = {"uv_exact": True, "valid_exact": True, "depth_exact": True,
                "camera_xyz_exact": True}
    for v in range(views):
        internal["uv_exact"] &= bool(np.array_equal(zero[v]["uv"], clean[v]["uv"]))
        internal["valid_exact"] &= bool(np.array_equal(zero[v]["valid"], clean[v]["valid"]))
        internal["depth_exact"] &= bool(np.array_equal(zero[v]["z"], clean[v]["z"]))
        internal["camera_xyz_exact"] &= bool(np.array_equal(zero[v]["camera_xyz"], clean[v]["camera_xyz"]))
    internal["exact"] = all(internal.values())
    result = {
        "internal": internal,
        "meta": {"available": False},
        "note": ("internal: yaw=0 through geometry.perturb_project reproduces the stress=None clean "
                 "reprojection (uv/valid/depth/camera_xyz) bitwise; meta: clean_uv comes from the "
                 "upstream points2image + resize path, so compare validity/depth bitwise and UV "
                 "numerically (tolerance 1e-3 px), not bitwise"),
    }
    if meta is None:
        result["exact"] = bool(internal["exact"] and meta is None)
        result["meta_exact"] = None
        result["meta_required_for_full_claim"] = True
        return result
    arrays = meta if isinstance(meta, dict) and "raw6_raw" in meta and "camera_names" in meta \
        and "clean_uv" in meta and "clean_cam_z" in meta and not isinstance(meta.get("clean_uv"), (list, tuple)) \
        else clean_meta_arrays(meta)
    if camera_names is not None and tuple(str(n) for n in camera_names) != arrays["camera_names"]:
        raise ValueError("camera_names disagree with gsrc_meta camera_names")
    names = arrays["camera_names"]
    raw6_raw = arrays["raw6_raw"]
    meta_uv = arrays["clean_uv"]
    meta_z = arrays["clean_cam_z"]
    per_camera = {}
    valid_exact_all = True
    depth_exact_all = True
    uv_exact_all = True
    uv_close_all = True
    max_uv_diff = 0.0
    max_depth_diff = 0.0
    tolerance = 1e-3
    for v, name in enumerate(names):
        zero_uv = zero[v]["uv"]
        zero_z = zero[v]["z"]
        zero_valid = zero[v]["valid"].astype(bool)
        meta_valid = raw6_raw[:, v].astype(bool)
        valid_exact = bool(np.array_equal(zero_valid, meta_valid))
        both = zero_valid & meta_valid
        uv_diff = float(np.max(np.abs(zero_uv[both] - meta_uv[both, v]))) if bool(both.any()) else 0.0
        depth_diff = (float(np.max(np.abs(zero_z[both] - meta_z[both, v].astype(np.float64))))
                      if bool(both.any()) else 0.0)
        uv_exact = bool(np.array_equal(zero_uv[both], meta_uv[both, v])) if bool(both.any()) else True
        depth_exact = bool(np.array_equal(zero_z[both].astype(np.float32), meta_z[both, v])) \
            if bool(both.any()) else True
        per_camera[name] = {
            "valid_mask_exact_vs_raw6": valid_exact,
            "uv_bitwise_exact": uv_exact,
            "uv_max_abs_diff_px": uv_diff,
            "uv_close_within_tolerance": bool(uv_diff <= tolerance),
            "depth_float32_bitwise_exact": depth_exact,
            "depth_max_abs_diff_m": depth_diff,
        }
        valid_exact_all &= valid_exact
        depth_exact_all &= depth_exact
        uv_exact_all &= uv_exact
        uv_close_all &= bool(uv_diff <= tolerance)
        max_uv_diff = max(max_uv_diff, uv_diff)
        max_depth_diff = max(max_depth_diff, depth_diff)
    meta_block = {
        "available": True,
        "valid_mask_bitwise_exact": bool(valid_exact_all),
        "depth_float32_bitwise_exact": bool(depth_exact_all),
        "uv_bitwise_exact": bool(uv_exact_all),
        "uv_close_within_tolerance": bool(uv_close_all),
        "uv_tolerance_px": tolerance,
        "max_abs_uv_diff_px": max_uv_diff,
        "max_abs_depth_diff_m": max_depth_diff,
        "per_camera": per_camera,
    }
    meta_exact = bool(valid_exact_all and depth_exact_all)
    result["meta"] = meta_block
    result["meta_exact"] = meta_exact
    result["exact"] = bool(internal["exact"] and valid_exact_all and depth_exact_all and uv_close_all)
    return result


class YawDisplacementAccumulator:
    """Section 4 streaming accumulator: yaw displacement distribution + 0-deg restore.

    Displacement statistics are over camera-point tickets valid in BOTH the clean and
    the yaw projection.  Counts are exact; ``du``/``dv`` (signed, px) and magnitude (px)
    keep exact mean/std/min/max and histogram-estimated median/p90/p95 (bin 0.05 px).
    """

    TICKET_KEYS = ("clean_valid", "yaw_valid", "valid_both", "lost", "gained",
                   "out_of_frame", "nonpositive_depth")
    BOUNDARY_KEYS = ("u_lt_0", "u_ge_w", "v_lt_0", "v_ge_h", "nonfinite_u", "nonfinite_v")
    DISP_RANGE = {"du": (-512.0, 512.0, 0.05), "dv": (-512.0, 512.0, 0.05),
                  "magnitude": (0.0, 1024.0, 0.05)}

    def __init__(self, degrees=None):
        self.degrees = dict(YAW_DEGREES if degrees is None else degrees)
        self.counts = {}
        self.disp = {}
        for condition in self.degrees:
            self.counts[condition] = {}
            self.disp[condition] = {}
            for group in ("overall",) + tuple(GSRC.CAMERA_ORDER):
                self.counts[condition][group] = {key: 0 for key in self.TICKET_KEYS}
                self.counts[condition][group]["boundary_breakdown"] = {key: 0 for key in self.BOUNDARY_KEYS}
                self.disp[condition][group] = {
                    name: StreamingDistribution(*limits) for name, limits in self.DISP_RANGE.items()}
        self._zero_internal = {"uv_exact": True, "valid_exact": True, "depth_exact": True,
                               "camera_xyz_exact": True}
        self._zero_meta = {"available": False, "valid_mask_bitwise_exact": True,
                           "depth_float32_bitwise_exact": True, "uv_bitwise_exact": True,
                           "uv_close_within_tolerance": True, "max_abs_uv_diff_px": 0.0,
                           "max_abs_depth_diff_m": 0.0}
        self._meta_tolerance_px = 1e-3
        self.frames_processed = 0
        self.points_total = 0

    def add_frame(self, points, rotations, translations, intrinsics_net, meta=None):
        frame = yaw_reprojection_frame(points, rotations, translations, intrinsics_net, meta=meta)
        zero = frame["zero_restore"]
        for key in ("uv_exact", "valid_exact", "depth_exact", "camera_xyz_exact"):
            self._zero_internal[key] = bool(self._zero_internal[key] and zero["internal"][key])
        meta_block = zero["meta"]
        if meta_block.get("available"):
            self._zero_meta["available"] = True
            for key in ("valid_mask_bitwise_exact", "depth_float32_bitwise_exact", "uv_bitwise_exact",
                        "uv_close_within_tolerance"):
                self._zero_meta[key] = bool(self._zero_meta[key] and meta_block[key])
            self._zero_meta["uv_tolerance_px"] = meta_block["uv_tolerance_px"]
            self._zero_meta["max_abs_uv_diff_px"] = max(self._zero_meta["max_abs_uv_diff_px"],
                                                        float(meta_block["max_abs_uv_diff_px"]))
            self._zero_meta["max_abs_depth_diff_m"] = max(self._zero_meta["max_abs_depth_diff_m"],
                                                          float(meta_block["max_abs_depth_diff_m"]))
        for condition, payload in frame["conditions"].items():
            for group in ("overall",) + tuple(GSRC.CAMERA_ORDER):
                if group == "overall":
                    stats = payload["overall"]["stats"]
                    du = payload["overall"]["du"]
                    dv = payload["overall"]["dv"]
                else:
                    item = payload["per_camera"].get(group)
                    if item is None:
                        continue
                    stats = item["stats"]
                    du = item["du"]
                    dv = item["dv"]
                counter = self.counts[condition][group]
                for key in self.TICKET_KEYS:
                    counter[key] += int(stats[key])
                for key in self.BOUNDARY_KEYS:
                    counter["boundary_breakdown"][key] += int(stats["boundary_breakdown"][key])
                if len(du):
                    self.disp[condition][group]["du"].add(du)
                    self.disp[condition][group]["dv"].add(dv)
                    self.disp[condition][group]["magnitude"].add(np.sqrt(du * du + dv * dv))
        self.frames_processed += 1
        self.points_total += int(np.asarray(points).shape[0])

    def _disp_block(self, condition, group):
        distributions = self.disp[condition][group]
        du = distributions["du"].summary()
        dv = distributions["dv"].summary()
        magnitude = distributions["magnitude"].summary()
        return {
            "valid_both": int(du["count"]),
            "du": du,
            "dv": dv,
            "magnitude": magnitude,
            "du_mean_px": du["mean"],
            "dv_mean_px": dv["mean"],
            "du_median_px": du["median"],
            "dv_median_px": dv["median"],
            "du_p95_px": du["p95"],
            "dv_p95_px": dv["p95"],
            "magnitude_mean_px": magnitude["mean"],
            "magnitude_median_px": magnitude["median"],
            "magnitude_p95_px": magnitude["p95"],
            "magnitude_max_px": magnitude["max"],
        }

    def result(self, *, meta_required=True, extra_zero=None):
        conditions = {}
        for condition, degree in self.degrees.items():
            per_camera = {}
            for name in GSRC.CAMERA_ORDER:
                counter = self.counts[condition][name]
                block = {key: int(counter[key]) for key in self.TICKET_KEYS}
                block["boundary_breakdown"] = {key: int(counter["boundary_breakdown"][key])
                                               for key in self.BOUNDARY_KEYS}
                block["displacement"] = self._disp_block(condition, name)
                per_camera[name] = block
            counter = self.counts[condition]["overall"]
            overall = {key: int(counter[key]) for key in self.TICKET_KEYS}
            overall["boundary_breakdown"] = {key: int(counter["boundary_breakdown"][key])
                                             for key in self.BOUNDARY_KEYS}
            overall["displacement"] = self._disp_block(condition, "overall")
            conditions[condition] = {"yaw_deg": float(degree), "overall": overall,
                                     "per_camera": per_camera}
        internal = dict(self._zero_internal)
        internal["exact"] = all(internal.values())
        meta_block = dict(self._zero_meta)
        meta_block["per_camera"] = None
        if meta_block["available"]:
            meta_exact = bool(meta_block["valid_mask_bitwise_exact"]
                              and meta_block["depth_float32_bitwise_exact"])
        else:
            meta_exact = None
        zero_restore = {
            "internal": internal,
            "meta": meta_block,
            "meta_exact": meta_exact,
            "exact": bool(internal["exact"] and meta_block["available"] and meta_exact
                          and meta_block["uv_close_within_tolerance"]),
            "note": ("internal: yaw=0 via geometry.perturb_project reproduces the stress=None clean "
                     "reprojection (uv/valid/depth/camera_xyz) bitwise. meta: stored clean_uv comes "
                     "from the upstream points2image + resize path, so validity and float32 depth are "
                     "compared bitwise and UV numerically (tolerance 1e-3 px); 'exact' requires all "
                     "three plus the internal check."),
        }
        if extra_zero is not None:
            zero_restore["data_layer_view_check"] = extra_zero
        return {
            "status": "measured",
            "coordinate_convention": {
                "pose": "camera-to-ego (R, t): x_ego = R @ x_cam + t",
                "yaw": "R' = Rz(deg) @ R around ego +z (up); camera centre fixed; positive yaw turns the "
                       "camera toward ego +y (left), fixed points move toward +u",
                "projection": "network-pixel pinhole K3 from meta.clean_intrinsics (378x672)",
                "implementation": "geometry.perturb_project with stress={'kind':'yaw','degrees':deg}",
                "reference": "v3.conditions.stress.project_ego_points / geometry.perturb_project",
                "valid_rule": "z>1e-8, finite uv, 0<=u<672, 0<=v<378 (half-open)",
            },
            "count_unit": "camera-point tickets (one ego point may count in several cameras); displacement "
                          "statistics use only tickets valid in both clean and yaw projections",
            "quantile_method": "median/p90/p95 from fixed histograms (du/dv bin 0.05 px, magnitude bin 0.05 px); "
                               "mean/std/min/max exact",
            "frames_processed": int(self.frames_processed),
            "points_total": int(self.points_total),
            "conditions": conditions,
            "zero_restore": zero_restore,
        }


# ============================================================================ section 5 helpers
def _cell_presence_tables(maps):
    """Flattened per-(view,label,cell) presence table and per-(view,label) image presence."""
    views, rows, cols = maps.shape
    labels = np.arange(CLASSES, dtype=np.int16)
    cells = (maps[:, None, :, :] == labels[None, :, None, None])     # (V,16,rows,cols)
    present_flat = np.ascontiguousarray(cells.reshape(-1))
    present_any = cells.reshape(views, CLASSES, rows * cols).any(axis=-1)
    return present_flat, present_any


def _window_contains_vectorized(present_flat, views, labels, cell_r, cell_c, radius, *, rows, cols):
    """Any cell within Chebyshev ``radius`` of (cell_r,cell_c) has majority == label.

    ``present_flat`` is the flattened ``(view,label,cell)`` table; out-of-image window
    positions are clipped to the nearest existing cell, which is equivalent to using
    only existing cells (duplicates do not change an ``any``).
    """
    base = ((views.astype(np.int64) * CLASSES + labels.astype(np.int64)) * (rows * cols))
    contains = np.zeros(len(views), dtype=bool)
    for dy in range(-int(radius), int(radius) + 1):
        rr = np.clip(cell_r + dy, 0, rows - 1)
        for dx in range(-int(radius), int(radius) + 1):
            cc = np.clip(cell_c + dx, 0, cols - 1)
            contains |= present_flat[base + rr * cols + cc]
    return contains


def _empty_search_bucket():
    return {"n_labelled_origin_points": 0, "evaluated": 0, "centre_correct": 0,
            "inside": 0, "outside": 0, "out_of_image_or_absent": 0,
            "projection_invalid": 0, "no_correct_cell_in_image": 0}


def _classify_summary(bucket, inside_key, outside_key, *, note=None):
    evaluated = int(bucket["evaluated"])
    labelled_points = int(bucket["n_labelled_origin_points"])
    centre_correct = int(bucket["centre_correct"])
    wrong = evaluated - centre_correct
    out = int(bucket["out_of_image_or_absent"])
    summary = {
        "n_labelled_origin_points": labelled_points,
        "evaluated": evaluated,
        "unevaluated": labelled_points - evaluated,
        "categories": {
            "centre_correct": {"count": centre_correct, "pct_of_evaluated": percent(centre_correct, evaluated)},
            inside_key: {"count": int(bucket["inside"]), "pct_of_evaluated": percent(int(bucket["inside"]), evaluated)},
            outside_key: {"count": int(bucket["outside"]), "pct_of_evaluated": percent(int(bucket["outside"]), evaluated)},
            "out_of_image_or_absent": {
                "count": out, "pct_of_evaluated": percent(out, evaluated),
                "projection_invalid": int(bucket["projection_invalid"]),
                "no_correct_cell_in_image": int(bucket["no_correct_cell_in_image"]),
            },
        },
        "among_centre_wrong": {
            "denominator": wrong,
            inside_key: {"count": int(bucket["inside"]), "pct_of_centre_wrong": percent(int(bucket["inside"]), wrong)},
            outside_key: {"count": int(bucket["outside"]), "pct_of_centre_wrong": percent(int(bucket["outside"]), wrong)},
            "out_of_image_or_absent": {"count": out, "pct_of_centre_wrong": percent(out, wrong),
                                        "projection_invalid": int(bucket["projection_invalid"]),
                                        "no_correct_cell_in_image": int(bucket["no_correct_cell_in_image"])},
        },
        "explicit_denominators": {
            "evaluated_labelled_points_with_clean_view": evaluated,
            "centre_wrong": wrong,
            "n_labelled_origin_points": labelled_points,
        },
    }
    if note is not None:
        summary["note"] = note
    return summary


class SearchWindowAccumulator:
    """Section 5: offline-oracle search-window / outside-window / out-of-image classification.

    For every labelled raw origin point with a last valid clean raw view (clean centre
    UV and cell majority map from section 3), each condition produces a shifted
    projection: pixel shifts add ``(du,dv)`` in 378x672 network pixels; yaw conditions
    reproject with ``geometry.perturb_project`` using network intrinsics and the V3
    ego-z convention.  Classification (mutually exclusive, over evaluated points):

    1. ``centre_correct``: clean centre cell majority equals the point label.
    2. otherwise, if the shifted projection is invalid (non-positive depth / outside the
       image) -> ``out_of_image_or_absent`` with subtype ``projection_invalid``.
    3. otherwise, primary F9 window = 3x3 cells around the *shifted* projection cell
       (+/-14 px): any cell with majority == label -> ``inside_search_window``.
    4. otherwise, if any cell of the same camera's clean label map has majority ==
       label -> ``outside_search_window``.
    5. otherwise -> ``out_of_image_or_absent`` with subtype ``no_correct_cell_in_image``.

    Secondary D5 initial anchors: the five candidates are the shifted projection itself
    and the four +/-7 px anchors around it; the anchor window is the set of in-image
    cells hit by those five candidates (``inside_anchor_window`` / ``outside_anchor_window``).
    """

    def __init__(self, conditions=SEARCH_CONDITIONS):
        self.conditions = tuple(conditions)
        self.data = {}
        for condition in self.conditions:
            self.data[condition] = {}
            for scheme in ("f9", "d5"):
                self.data[condition][scheme] = {
                    "overall": _empty_search_bucket(),
                    "by_camera": {name: _empty_search_bucket() for name in GSRC.CAMERA_ORDER},
                    "by_region": {name: _empty_search_bucket() for name in ("front", "other", "outside")},
                }
        self.frames_processed = 0
        self.labelled_origin_points_total = 0
        self.evaluated_points = 0
        self.unevaluated_labelled = 0

    @staticmethod
    def _shifted_projection(condition, coord, views, centre_uv, arrays, rotations, translations):
        n = len(views)
        shifted_uv = np.array(centre_uv, dtype=np.float64, copy=True)
        shifted_valid = np.zeros(n, dtype=bool)
        if condition == "clean":
            shifted_valid[:] = True
            return shifted_uv, shifted_valid
        if condition in PIXEL_SHIFTS:
            du, dv = PIXEL_SHIFTS[condition]
            shifted_uv, in_bounds = shifted_uv_in_bounds(centre_uv, du, dv, IMAGE_HW)
            # Centre points already have a valid clean projection (z>0, in image); the
            # shifted projection is valid iff the shifted network pixel is in bounds.
            return shifted_uv, np.asarray(in_bounds, dtype=bool)
        if condition in YAW_DEGREES:
            if rotations is None or translations is None:
                raise ValueError(f"extrinsics are required for yaw condition {condition!r}")
            rotations, translations = _validate_extrinsics(
                rotations, translations, int(GSRC.VIEWS))
            k3 = network_intrinsics_to_k3(arrays["clean_intrinsics"])
            degree = float(YAW_DEGREES[condition])
            for view in np.unique(views):
                group = np.flatnonzero(views == view)
                projected = G.perturb_project(coord[group], rotations[int(view)], translations[int(view)],
                                              k3[int(view)], IMAGE_HW,
                                              {"kind": "yaw", "degrees": degree})
                shifted_uv[group] = projected["uv"]
                shifted_valid[group] = projected["valid"]
            return shifted_uv, shifted_valid
        raise ValueError(f"unsupported search condition {condition!r}")

    def add_frame(self, meta, rotations=None, translations=None):
        arrays = clean_meta_arrays(meta)
        coord = arrays["coord"]
        labels_all = arrays["labels"]
        raw6_raw = arrays["raw6_raw"]
        raw6_canonical = arrays["raw6_canonical"]
        labelled = (labels_all >= 0) & (labels_all < CLASSES)
        any_valid = raw6_raw.any(axis=1)
        rows, views, centre_uv, labels, maps, _counts = _oracle_centre_rows(arrays)
        self.frames_processed += 1
        self.labelled_origin_points_total += int(labelled.sum())
        self.unevaluated_labelled += int((labelled & ~any_valid).sum())
        n = int(rows.size)
        self.evaluated_points += n
        if n == 0:
            return
        views = views.astype(np.int64)
        rows_i = rows.astype(np.int64)
        centre_r, centre_c = _cell_of_uv(centre_uv)
        g_rows, g_cols = int(FEATURE_GRID[0]), int(FEATURE_GRID[1])
        present_flat, present_any = _cell_presence_tables(maps)
        centre_majority = maps[views, centre_r, centre_c]
        centre_correct = centre_majority == labels
        camera_names = arrays["camera_names"]
        region_masks = {
            "front": raw6_canonical[rows_i, 0],
            "other": any_valid[rows_i] & ~raw6_canonical[rows_i, 0],
            "outside": ~any_valid[rows_i],
        }
        labelled_region_total = {
            "front": int((labelled & raw6_canonical[:, 0]).sum()),
            "other": int((labelled & any_valid & ~raw6_canonical[:, 0]).sum()),
            "outside": int((labelled & ~any_valid).sum()),
        }
        for condition in self.conditions:
            shifted_uv, shifted_valid = self._shifted_projection(
                condition, coord, views, centre_uv, arrays, rotations, translations)
            shifted_r, shifted_c = _cell_of_uv(shifted_uv)
            validity = np.asarray(shifted_valid, dtype=bool)
            # --- primary F9: 3x3 cells around the shifted projection cell
            contains = np.zeros(n, dtype=bool)
            if bool(validity.any()):
                contains[validity] = _window_contains_vectorized(
                    present_flat, views[validity], labels[validity],
                    shifted_r[validity], shifted_c[validity], 1, rows=g_rows, cols=g_cols)
            base = (views * CLASSES + labels) * (g_rows * g_cols)
            present_in_image = present_any[views, labels]
            inside = (~centre_correct) & validity & contains
            outside = (~centre_correct) & validity & (~contains) & present_in_image
            invalid = (~centre_correct) & (~validity)
            absent = (~centre_correct) & validity & (~contains) & (~present_in_image)
            # --- secondary D5 initial anchors: centre + 4 anchors at +/-7 px
            anchors = np.asarray(D5_ANCHORS_PX, dtype=np.float64)       # (5,2)
            anchor_uv = shifted_uv[:, None, :] + anchors[None, :, :]     # (n,5,2)
            anchor_in = (np.isfinite(anchor_uv).all(axis=-1)
                         & (anchor_uv[..., 0] >= 0.0) & (anchor_uv[..., 0] < float(IMAGE_HW[1]))
                         & (anchor_uv[..., 1] >= 0.0) & (anchor_uv[..., 1] < float(IMAGE_HW[0])))
            anchor_r, anchor_c = _cell_of_uv(anchor_uv)
            anchor_hit = present_flat[base[:, None] + anchor_r * g_cols + anchor_c] & anchor_in
            anchor_contains = anchor_hit.any(axis=1)
            anchor_inside = (~centre_correct) & validity & anchor_contains
            anchor_outside = (~centre_correct) & validity & (~anchor_contains) & present_in_image
            anchor_invalid = invalid
            anchor_absent = absent
            for scheme, (in_mask, out_mask, scheme_invalid, scheme_absent) in (
                    ("f9", (inside, outside, invalid, absent)),
                    ("d5", (anchor_inside, anchor_outside, anchor_invalid, anchor_absent))):
                store = self.data[condition][scheme]
                # overall (all evaluated): n_labelled_origin_points = evaluated points here
                store["overall"]["n_labelled_origin_points"] += n
                self._accumulate_bucket(store["overall"], np.ones(n, dtype=bool), centre_correct,
                                        in_mask, out_mask, invalid_mask=scheme_invalid,
                                        absent_mask=scheme_absent)
                # per camera: grouping by the chosen last valid clean raw view
                for cam_index, cam_name in enumerate(camera_names):
                    cam_mask = views == cam_index
                    bucket = store["by_camera"][cam_name]
                    bucket["n_labelled_origin_points"] += int(cam_mask.sum())
                    self._accumulate_bucket(bucket, cam_mask, centre_correct, in_mask, out_mask,
                                            invalid_mask=scheme_invalid, absent_mask=scheme_absent)
                # per region: front / other / outside; the labelled-point denominators include
                # unevaluated points, the classification counts only evaluated points
                for region_name in ("front", "other", "outside"):
                    bucket = store["by_region"][region_name]
                    bucket["n_labelled_origin_points"] += labelled_region_total[region_name]
                    self._accumulate_bucket(bucket, region_masks[region_name], centre_correct,
                                            in_mask, out_mask, invalid_mask=scheme_invalid,
                                            absent_mask=scheme_absent)

    @staticmethod
    def _accumulate_bucket(bucket, mask, centre_correct, in_mask, out_mask,
                           *, invalid_mask, absent_mask):
        evaluated = int(mask.sum())
        bucket["evaluated"] += evaluated
        bucket["centre_correct"] += int((mask & centre_correct).sum())
        bucket["inside"] += int((mask & in_mask).sum())
        bucket["outside"] += int((mask & out_mask).sum())
        bucket["projection_invalid"] += int((mask & invalid_mask).sum())
        bucket["no_correct_cell_in_image"] += int((mask & absent_mask).sum())
        bucket["out_of_image_or_absent"] += int((mask & (invalid_mask | absent_mask)).sum())

    def result(self):
        conditions = {}
        for condition in self.conditions:
            entry = {}
            for scheme in ("f9", "d5"):
                store = self.data[condition][scheme]
                if scheme == "f9":
                    inside_key, outside_key = "inside_search_window", "outside_search_window"
                    scheme_name = "primary_f9_search_window"
                else:
                    inside_key, outside_key = "inside_anchor_window", "outside_anchor_window"
                    scheme_name = "secondary_d5_initial_anchors"
                by_camera = {name: _classify_summary(store["by_camera"][name], inside_key, outside_key)
                             for name in GSRC.CAMERA_ORDER}
                by_region = {}
                for region_name in ("front", "other", "outside"):
                    note = None
                    if region_name == "outside":
                        note = ("outside points have no clean valid view: not evaluable; all labelled "
                                "outside points are unevaluated and excluded from the denominator")
                    by_region[region_name] = _classify_summary(
                        store["by_region"][region_name], inside_key, outside_key, note=note)
                entry[scheme_name] = {
                    "overall": _classify_summary(store["overall"], inside_key, outside_key),
                    "by_camera": by_camera,
                    "by_region": by_region,
                }
            conditions[condition] = entry
        return {
            "status": "measured",
            "oracle": True,
            "offline_only": True,
            "inference_use": "forbidden",
            "note": ORACLE_NOTE + " Classification compares the point's true label with the clean cell majority "
                                  "map at the perturbed projection and its neighbourhood.",
            "conditions_evaluated": list(self.conditions),
            "pixel_shift_unit": "378x672 network pixels (u right, v down)",
            "f9_search_window": "primary: 3x3 cells (+/-14 px) around the shifted projection cell (F9 offsets)",
            "d5_anchor_window": "secondary: cells hit by the shifted projection + four +/-7 px anchors "
                                "(5 candidates, D5 initial anchor layout)",
            "category_definitions": {
                "centre_correct": "clean centre cell majority == point label",
                "inside_search_window": "centre wrong; shifted projection valid; a cell in the 3x3 window "
                                        "around the shifted projection cell has majority == point label",
                "outside_search_window": "centre wrong; shifted projection valid; target label not in the 3x3 "
                                         "window but appears as a majority label somewhere in the same camera image",
                "out_of_image_or_absent": "centre wrong and either the shifted projection is invalid "
                                          "(projection_invalid) or no cell in the camera image has the target "
                                          "majority label (no_correct_cell_in_image)",
            },
            "frames_processed": int(self.frames_processed),
            "labelled_origin_points_total": int(self.labelled_origin_points_total),
            "evaluated_points": int(self.evaluated_points),
            "unevaluated_labelled_no_clean_view": int(self.unevaluated_labelled),
            "conditions": conditions,
        }


# ============================================================================ sections 6/7/8 helpers
def pair_counts_rates(counts):
    """Four-cell counts -> counts + rates (all recomputed from the integers).

    ``net = wc - cw``; ``net_rate = net / valid``; ``rescue_rate = wc / (wc + ww)``;
    ``harm_rate = cw / (cc + cw)``; zero denominators -> ``None``.
    """
    cc, wc, cw, ww = (int(counts[key]) for key in ("cc", "wc", "cw", "ww"))
    valid = cc + wc + cw + ww
    net = wc - cw
    return {
        "cc": cc, "wc": wc, "cw": cw, "ww": ww,
        "valid": valid, "net": net,
        "net_rate": rate(net, valid),
        "rescue_rate": rate(wc, wc + ww),
        "harm_rate": rate(cw, cc + cw),
        "reference_correct": cc + cw,
        "candidate_correct": cc + wc,
    }


def compact_pair_result(pair_result, *, reference, candidate, condition, clean_net=None):
    """Compact summary of one V3 PairAccumulator result (raw result stays in the pair file)."""
    if not isinstance(pair_result, dict) or "counts" not in pair_result or "partitions" not in pair_result:
        raise ValueError("pair_result must be a v3 PairAccumulator result")
    counts = pair_counts_rates(pair_result["counts"])
    if int(counts["valid"]) != int(pair_result["n_valid"]):
        raise ValueError("four-cell sum disagrees with pair_result.n_valid")
    regions = {}
    for name, item in pair_result["partitions"].items():
        block = pair_counts_rates(item["counts"])
        regions[name] = block
    overlap = pair_result.get("overlap")
    summary = {
        "reference": reference, "candidate": candidate, "condition": condition,
        "pair_schema": pair_result.get("schema"),
        "pair_method": pair_result.get("pair_method"),
        "n_frames": int(pair_result["n_frames"]),
        "n_scenes": int(pair_result["n_scenes"]),
        "n_raw": int(pair_result["n_raw"]),
        "n_valid": int(pair_result["n_valid"]),
        "n_ignored": int(pair_result["n_ignored"]),
        **counts,
        "delta_net_vs_clean": (None if clean_net is None else int(counts["net"]) - int(clean_net)),
        "regions": regions,
        "overlap": (pair_counts_rates(overlap["counts"]) if isinstance(overlap, dict) and "counts" in overlap else None),
        "checks": pair_result.get("checks"),
        "declared_condition_change": pair_result.get("declared_condition_change"),
        "conditions": pair_result.get("conditions"),
    }
    return summary


def error_concentration(pair_result, *, top_k=(1, 5)):
    """Section 8: error-scenario concentration from same-point probe pairs only.

    Net correction per scene ``net_s = wc_s - cw_s``; total ``net = sum_s net_s``.
    When ``net > 0``: top-k scenes are those with the largest net; ``top1_share`` /
    ``top5_share`` = sum of their net / total net (can exceed 1 when other scenes have
    negative net; reported as-is, not clipped); ``hhi`` = sum_s (net_s / net)^2 and
    ``effective_scenes`` = 1 / hhi.  ``abs_net_top1_share`` = |net_top1| / sum_s |net_s|
    is always defined when any scene changes net.  Shares are ``None`` when the total
    net is <= 0 (a share of non-positive net corrections is not interpretable).
    Region slots come from the pair result partitions; distance slots are not supported
    by PairAccumulator and are never inferred from confusion matrices.
    """
    if not isinstance(pair_result, dict) or "scenes" not in pair_result or "counts" not in pair_result:
        raise ValueError("pair_result must be a v3 PairAccumulator result")
    scenes = pair_result["scenes"]
    nets = np.asarray([int(scene["counts"]["net"]) for scene in scenes], dtype=np.int64)
    total_net = int(pair_result["counts"]["net"])
    if int(nets.sum()) != total_net:
        raise AssertionError("scene net sum disagrees with total net")
    order = np.argsort(-nets, kind="stable")
    abs_sum = int(np.abs(nets).sum())
    top = {}
    for k in top_k:
        k = int(k)
        selected = order[:k]
        top[f"top{k}_net"] = int(nets[selected].sum()) if selected.size else 0
        if total_net > 0 and selected.size:
            top[f"top{k}_share_of_total_net"] = float(nets[selected].sum()) / float(total_net)
        else:
            top[f"top{k}_share_of_total_net"] = None
        top[f"top{k}_abs_net_share"] = (float(np.abs(nets[selected]).sum()) / float(abs_sum)
                                         if abs_sum > 0 and selected.size else None)
    top_scenes = []
    for index in order[: max(int(max(top_k)), 1)]:
        scene = scenes[int(index)]
        cc, wc, cw, ww = (int(scene["counts"]["cc"]), int(scene["counts"]["wc"]),
                          int(scene["counts"]["cw"]), int(scene["counts"]["ww"]))
        valid = cc + wc + cw + ww
        net = int(nets[int(index)])
        top_scenes.append({
            "scene_token": scene["scene_token"],
            "n_frames": int(scene["n_frames"]),
            "cc": cc, "wc": wc, "cw": cw, "ww": ww, "valid": valid, "net": net,
            "net_rate": rate(net, valid),
            "rescue_rate": rate(wc, wc + ww),
            "harm_rate": rate(cw, cc + cw),
            "share_of_total_net": (float(net) / float(total_net) if total_net > 0 else None),
        })
    if total_net > 0:
        shares = nets.astype(np.float64) / float(total_net)
        hhi = float(np.square(shares).sum())
        effective = (1.0 / hhi) if hhi > 0 else None
    else:
        hhi, effective = None, None
    regions = {}
    for name, item in pair_result["partitions"].items():
        block = pair_counts_rates(item["counts"])
        regions[name] = {
            "net": block["net"], "net_rate": block["net_rate"],
            "rescue_rate": block["rescue_rate"], "harm_rate": block["harm_rate"],
            "share_of_total_net": (float(block["net"]) / float(total_net) if total_net > 0 else None),
            "abs_net_share": (float(abs(block["net"])) / float(abs_sum) if abs_sum > 0 else None),
        }
    top_scene = top_scenes[0] if top_scenes else None
    return {
        "status": "measured" if scenes else "pending",
        "source": "probe same-point pairs (PairAccumulator), never confusion matrices",
        "n_scenes": len(scenes),
        "n_frames": int(pair_result["n_frames"]),
        "total_net": total_net,
        "total_valid": int(pair_result["n_valid"]),
        "total_net_rate": rate(total_net, int(pair_result["n_valid"])),
        "positive_net_scenes": int((nets > 0).sum()),
        "negative_net_scenes": int((nets < 0).sum()),
        "zero_net_scenes": int((nets == 0).sum()),
        **top,
        "hhi_net_share": hhi,
        "effective_scene_count": effective,
        "top_scenes": top_scenes,
        "top_scene_rescue_rate": (top_scene["rescue_rate"] if top_scene else None),
        "top_scene_harm_rate": (top_scene["harm_rate"] if top_scene else None),
        "top_scene_net": (top_scene["net"] if top_scene else None),
        "regions": regions,
        "distance": {"status": "not_available",
                     "reason": "PairAccumulator slots are all/front/other/outside/overlap only; "
                               "distance-band error concentration is not inferred from confusion matrices"},
        "shares_note": "top-k share = sum of top-k scene nets / total net, only when total net > 0; "
                       "negative-net scenes can make shares exceed 1 (not clipped); abs_net shares use sum |net_s|",
    }


# ============================================================================ RGB head precheck
RGB_CONFIG_REQUIRED_CAMERA = "CAM_FRONT"


def rgb_config_precheck(config, *, class_names=CLASS_NAMES, ignore_labels=IGNORE_LABELS):
    """Strict metadata precheck of an RGB-head config against the GSRC label protocol.

    Pure function on the parsed JSON dict.  Returns ``{"compatible": bool|None,
    "checks": {...}, "reasons": [...]}``; ``compatible`` is True only when every check
    is affirmatively verified (a field that is not declared is never assumed to match).
    """
    reasons = []
    checks = {}
    if not isinstance(config, dict):
        return {"compatible": False, "checks": {"config_is_mapping": False},
                "reasons": ["RGB config is not a JSON object"]}
    checks["schema"] = config.get("schema")
    checks["id"] = config.get("id")
    labels = config.get("labels") if isinstance(config.get("labels"), dict) else {}
    model = config.get("model") if isinstance(config.get("model"), dict) else {}
    data = config.get("data") if isinstance(config.get("data"), dict) else {}
    protocol = config.get("protocol") if isinstance(config.get("protocol"), dict) else {}
    loss = protocol.get("loss") if isinstance(protocol.get("loss"), dict) else {}
    checks["declared_classes"] = model.get("classes")
    if model.get("classes") != len(class_names):
        reasons.append(f"RGB config model.classes={model.get('classes')!r} != {len(class_names)}")
    declared_names = None
    for source, container in (("labels", labels), ("model", model), ("data", data), ("config", config)):
        for key in ("class_names", "classes_order", "class_order", "class_names_order"):
            if isinstance(container.get(key), (list, tuple)):
                declared_names = (source, key, tuple(str(v) for v in container[key]))
                break
        if declared_names is not None:
            break
    if declared_names is None:
        checks["class_names_order"] = "not_declared_in_config"
        reasons.append("RGB config does not declare the 16 class names/order; cannot verify they equal "
                       "protocol.CLASS_NAMES from metadata alone")
    else:
        source, key, names = declared_names
        equal = names == tuple(class_names)
        checks["class_names_order"] = {"source": f"{source}.{key}", "equal_to_protocol": bool(equal),
                                       "declared": list(names)}
        if not equal:
            reasons.append(f"RGB config {source}.{key} class order differs from protocol.CLASS_NAMES")
    ignore_index = loss.get("ignore_index")
    checks["ignore_index"] = ignore_index
    if ignore_index != -1:
        reasons.append(f"RGB config protocol.loss.ignore_index={ignore_index!r} is not -1: RGB unlabelled targets are "
                       f"-1 (protocol additionally ignores 255; ignore labels = {ignore_labels})")
    ignore_text = str(labels.get("ignore", ""))
    checks["labels_ignore_declared"] = ignore_text or None
    if "-1" not in ignore_text:
        reasons.append("RGB config labels.ignore does not declare -1 as the unlabelled/ignored label")
    checks["ignore_255_declared"] = ("255" in ignore_text) or (255 in (ignore_index,))
    if not checks["ignore_255_declared"]:
        reasons.append("RGB config does not declare whether 255 is ignored (protocol ignores -1 and 255); "
                       "RGB target generation maps labels to -1 only")
    camera = data.get("camera")
    checks["camera"] = camera
    if camera != RGB_CONFIG_REQUIRED_CAMERA:
        reasons.append(f"RGB config data.camera={camera!r} != {RGB_CONFIG_REQUIRED_CAMERA!r}")
    input_hw = data.get("input_hw")
    checks["input_hw"] = input_hw
    if list(input_hw or []) != list(IMAGE_HW):
        reasons.append(f"RGB config data.input_hw={input_hw!r} != {list(IMAGE_HW)}")
    checks["model_name"] = model.get("name")
    if not str(model.get("name", "")).startswith("vit_large_patch14_dinov2"):
        reasons.append(f"RGB config model.name={model.get('name')!r} is not the frozen DINOv2-L/14 backbone family")
    checks["three_dimensional_input"] = data.get("three_dimensional_input")
    compatible = len(reasons) == 0
    return {"compatible": compatible, "checks": checks, "reasons": reasons}


def rgb_weight_precheck(weight_path, *, class_names=CLASS_NAMES, ignore_labels=IGNORE_LABELS):
    """Best-effort metadata inspection of an RGB-head weight payload (torch loaded lazily)."""
    path = Path(weight_path)
    if not path.is_file():
        return {"readable": False, "compatible": None, "reasons": [f"RGB weight not found: {path}"],
                "payload_keys": None, "checks": {}}
    try:
        import torch
    except Exception as error:                       # pragma: no cover - torch is optional for the pure path
        return {"readable": None, "compatible": None, "reasons": [f"torch unavailable for weight inspection: {error}"],
                "payload_keys": None, "checks": {}}
    reasons, checks = [], {}
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as error:
        return {"readable": False, "compatible": False, "reasons": [f"cannot load RGB weight payload: {error}"],
                "payload_keys": None, "checks": {}}
    if not isinstance(payload, dict):
        return {"readable": True, "compatible": False, "reasons": ["RGB weight payload is not a dict"],
                "payload_keys": type(payload).__name__, "checks": {}}
    checks["payload_keys"] = sorted(str(key) for key in payload.keys())
    state = payload.get("state_dict") if isinstance(payload.get("state_dict"), dict) else None
    checks["has_state_dict"] = bool(state)
    if not state:
        reasons.append("RGB weight payload has no state_dict")
    found_names = None
    for key in ("class_names", "classes_order", "class_order"):
        if isinstance(payload.get(key), (list, tuple)):
            found_names = tuple(str(v) for v in payload[key])
            checks["declared_class_names_key"] = key
            break
    if found_names is None:
        checks["class_names_order"] = "not_declared_in_weight_payload"
        reasons.append("RGB weight payload does not declare the 16 class names/order; cannot verify label mapping")
    else:
        equal = found_names == tuple(class_names)
        checks["class_names_order"] = {"equal_to_protocol": bool(equal), "declared": list(found_names)}
        if not equal:
            reasons.append("RGB weight payload class order differs from protocol.CLASS_NAMES")
    declared_classes = payload.get("classes", payload.get("num_classes"))
    checks["declared_classes"] = declared_classes
    if declared_classes is not None and declared_classes != len(class_names):
        reasons.append(f"RGB weight payload classes={declared_classes!r} != {len(class_names)}")
    for key in ("ignore_labels", "ignore_index"):
        if key in payload:
            checks[key] = payload[key]
            values = tuple(payload[key]) if isinstance(payload[key], (list, tuple)) else (payload[key],)
            if not set(v for v in values if v is not None).issubset(set(ignore_labels)):
                reasons.append(f"RGB weight payload {key}={payload[key]!r} not subset of protocol ignore labels {ignore_labels}")
    for key in ("treatment", "variant", "config_id", "config", "epoch", "run_id"):
        value = payload.get(key)
        if value is not None and not isinstance(value, (dict, list)):
            checks[key] = value
        elif isinstance(value, dict):
            checks[f"{key}_keys"] = sorted(str(item) for item in value.keys())[:16]
    if state:
        head_keys = [key for key in state.keys() if "head" in str(key).lower() or "classifier" in str(key).lower()]
        checks["head_state_keys_sample"] = head_keys[:8]
        checks["state_tensor_count"] = len(state)
    compatible = len(reasons) == 0
    return {"readable": True, "compatible": compatible, "reasons": reasons,
            "payload_keys": checks["payload_keys"], "checks": checks}


def rgb_head_precheck(rgb_weight=None, rgb_config=None, *, class_names=CLASS_NAMES,
                      ignore_labels=IGNORE_LABELS):
    """RGB-head diagnostics: strict compatibility precheck only (adapter not implemented).

    Always returns ``status="pending"``: missing inputs, an unreadable/incompatible
    config or weight, or a compatible-but-unexecuted adapter all stay pending with an
    explicit reason.  Never reports fabricated RGB metrics.
    """
    base = {"executable": False, "unverified": True, "adapter_implemented": False,
            "claimed_metrics": None, "note": "RGB head diagnostics are precheck-only in GSRC-Probe; "
                                             "no RGB prediction or metric is produced or claimed"}
    if not rgb_weight or not rgb_config:
        missing = [name for name, value in (("--rgb-weight", rgb_weight), ("--rgb-config", rgb_config)) if not value]
        return {"status": "pending", "reason": f"RGB head not requested/configured (missing {', '.join(missing)})",
                "reasons": [f"missing {', '.join(missing)}"], **base}
    reasons = []
    config_path = Path(rgb_config)
    checks = {"rgb_config_path": str(config_path), "rgb_weight_path": str(Path(rgb_weight))}
    config = None
    if not config_path.is_file():
        reasons.append(f"RGB config not found: {config_path}")
    else:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            checks["rgb_config_sha256"] = sha256_file(config_path)
        except Exception as error:
            reasons.append(f"RGB config is not valid JSON: {error}")
    config_check = (rgb_config_precheck(config, class_names=class_names, ignore_labels=ignore_labels)
                    if config is not None else {"compatible": False, "checks": {}, "reasons": []})
    checks["config"] = config_check
    reasons.extend(f"config: {item}" for item in config_check["reasons"])
    weight_path = Path(rgb_weight)
    weight_check = rgb_weight_precheck(weight_path, class_names=class_names, ignore_labels=ignore_labels)
    checks["weight"] = weight_check
    if weight_path.is_file():
        try:
            checks["rgb_weight_sha256"] = sha256_file(weight_path)
        except Exception:
            pass
    reasons.extend(f"weight: {item}" for item in weight_check["reasons"])
    compatible = bool(config_check.get("compatible")) and bool(weight_check.get("compatible"))
    if reasons:
        return {"status": "pending",
                "reason": "RGB compatibility precheck did not pass: " + "; ".join(reasons[:6]),
                "reasons": reasons, "compatible_precheck": False, "checks": checks, **base}
    return {"status": "pending",
            "reason": "RGB config/weight metadata precheck passed, but the RGB adapter is not implemented in "
                      "GSRC-Probe; RGB head not executed (unverified, no metrics claimed)",
            "reasons": ["adapter not implemented"], "compatible_precheck": True,
            "checks": checks, **base}


# ============================================================================ report
_STATUS_LABEL = {"measured": "测量 measured", "pending": "待定 pending",
                 "not_applicable": "不适用 not_applicable"}


def _fmt(value, digits=3):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _pct(value, digits=2):
    return "—" if value is None else f"{100.0 * float(value):.{digits}f}%"


def _status_line(section):
    status = section.get("status", "pending") if isinstance(section, dict) else "pending"
    label = _STATUS_LABEL.get(status, str(status))
    reason = section.get("reason") if isinstance(section, dict) else None
    return f"**{label}**" + (f" — {reason}" if reason else "")


def build_probe_report(probe):
    """Build the concise Chinese Markdown report from the probe payload (pure function)."""
    lines = []
    run = probe.get("run", {})
    config = probe.get("config", {})
    weight = probe.get("weight") or {}
    lines.append("# GSRC-Probe 零训练机制诊断报告")
    lines.append("")
    lines.append(f"- 生成时间：{probe.get('timestamp')}")
    lines.append(f"- schema：`{probe.get('schema')}`")
    lines.append(f"- 配置：`{config.get('path')}`（variant={config.get('variant')}, gsrc_enabled={config.get('gsrc_enabled')}）")
    if weight.get("loaded"):
        lines.append(f"- 权重：`{weight.get('path')}`（role={weight.get('role')}，sha256={str(weight.get('sha256'))[:16]}…，已加载）")
    elif weight:
        lines.append(f"- 权重：`{weight.get('path')}`（role={weight.get('role')}；**未加载/未提供**：{weight.get('reason', '—')}）")
    else:
        lines.append("- 权重：未提供（DINO-only / 几何与离线 oracle 诊断）")
    lines.append(f"- 设备：{run.get('device')}；cuda_available={run.get('cuda_available')}；gpu_claimed={run.get('gpu_claimed')}")
    lines.append(f"- 帧数：dataset_frames={run.get('dataset_frames')}；limit={run.get('limit')}；"
                 f"ability_frames={run.get('ability_frames')}；benchmark_frames={run.get('benchmark_frames')}")
    lines.append(f"- 子集标记：subset={run.get('subset')}；subset_flags={run.get('subset_flags')}；"
                 f"**full_val_claim={run.get('full_val_claim')}**（本探针不产出正式全量成绩）")
    lines.append("")
    lines.append("> 本报告由 GSRC-Probe 自动生成，只做零训练机制诊断与同权重反事实/吞吐测量；"
                 "不训练、不更新权重、不访问服务器。标 **待定 pending** 的段落没有实测数字，"
                 "缺失项不会被填成 0 或推测值。离线 oracle 段落使用真值标签构建单元多数图，**仅离线分析，"
                 "推理时禁止使用**。")
    lines.append("")
    sections = probe.get("sections", {})
    frames = probe.get("frames_processed", {})
    if frames:
        lines.append(f"- frames_processed：{frames}")
        lines.append("")

    # ---- 1
    s1 = sections.get("1_feature_neighborhood", {})
    lines.append("## 1. DINO 特征邻域差异（2/4/7/14/28 输入像素）")
    lines.append("")
    lines.append(f"状态：{_status_line(s1)}")
    if s1.get("status") == "measured":
        lines.append("")
        lines.append(f"DINO-only={s1.get('dino_only')}；frames_processed={s1.get('frames_processed')}；"
                     f"points_total={s1.get('points_total')}；sampled={s1.get('points_sampled_with_valid_view')}；"
                     f"特征图 {s1.get('feature_map', {}).get('shape')}，cell={s1.get('feature_map', {}).get('cell_size_px')}px。")
        lines.append("")
        lines.append("| r(px) | 方向 | count | L2 mean | L2 median | L2 p90 | cos mean | cos median | cos p90 |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for radius in s1.get("radii_px", []):
            entry = s1["radii"][str(radius)]
            for direction in ("du_plus", "du_minus", "dv_plus", "dv_minus", "combined"):
                item = entry[direction]
                l2, cos = item["l2"], item["cosine_distance"]
                lines.append(f"| {radius} | {direction} | {item['count']:,} | {_fmt(l2['mean'], 4)} | "
                             f"{_fmt(l2['median'], 4)} | {_fmt(l2['p90'], 4)} | {_fmt(cos['mean'], 5)} | "
                             f"{_fmt(cos['median'], 5)} | {_fmt(cos['p90'], 5)} |")
        lines.append("")
        lines.append("L2/余弦距离在 FP32 读值上计算；mean/std 精确，median/p90 为固定直方图估计（见 probe.json 的 bin_width）。"
                     "每个偏移方向只统计移位后仍在 378×672 图内的样本。")
    lines.append("")

    # ---- 2
    s2 = sections.get("2_independent_depth_support", {})
    lines.append("## 2. 独立深度支持率（Top-2 深度图，排除查询自身返回值）")
    lines.append("")
    lines.append(f"状态：{_status_line(s2)}")
    if s2.get("status") == "measured":
        overall = s2["overall"]
        lines.append("")
        lines.append(f"frames={s2.get('frames_processed')}；原始原点数（含未标注）= {overall['points']:,}；"
                     f"可评估={overall['evaluated']:,}；有独立支持={overall['supported']:,}；"
                     f"**支持率={_pct(overall['support_rate'])}；unknown率（可评估中无支持）={_pct(overall['unknown_rate'])}**；"
                     f"无有效 clean 视图（不可评估）={overall['unevaluated']:,}。")
        lines.append("")
        lines.append("| 分层 | points | evaluated | supported | support_rate | unknown_rate |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name in ("all", "front", "other", "outside", "dist_0_20", "dist_20_40", "dist_40_plus",
                     "focus", "labelled", "unlabelled_or_ignored"):
            row = s2["strata"][name]
            lines.append(f"| {name} | {row['points']:,} | {row['evaluated']:,} | {row['supported']:,} | "
                         f"{_pct(row['support_rate'])} | {_pct(row['unknown_rate'])} |")
        lines.append("")
        lines.append("按使用的最后有效 clean 相机：")
        lines.append("")
        lines.append("| 相机 | evaluated | supported | support_rate |")
        lines.append("|---|---:|---:|---:|")
        for name in GSRC.CAMERA_ORDER:
            row = s2["by_used_camera"].get(name, {})
            lines.append(f"| {name} | {_fmt(row.get('evaluated'), 0)} | {_fmt(row.get('supported'), 0)} | "
                         f"{_pct(row.get('support_rate'))} |")
        lines.append("")
        lines.append("outside 点没有任何 clean 有效视图，全部为不可评估/未知（支持率不适用），不等于 0 支持；"
                     "深度图由全部原始返回值（含未标注点）构建。")
    lines.append("")

    # ---- 3
    s3 = sections.get("3_cell_oracle", {})
    lines.append("## 3. 单元多数图：中心是否正确与邻域是否含正确语义（离线 oracle）")
    lines.append("")
    lines.append(f"状态：{_status_line(s3)}")
    if s3.get("status") == "measured":
        overall = s3["overall"]
        wrong = s3["overall"]["among_wrong_centre"]
        lines.append("")
        lines.append(f"frames={s3.get('frames_processed')}；有标注原点总数={s3.get('labelled_origin_points_total'):,}；"
                     f"可评估（有最后有效 clean 视图）={s3.get('evaluated_points'):,}；"
                     f"无 clean 视图未评估={s3.get('unevaluated_labelled_no_clean_view'):,}。")
        lines.append("")
        lines.append(f"- 中心 cell 多数类 == 点标签（centre_correct）：{overall['centre_correct']['count']:,} / "
                     f"{overall['evaluated']:,} = **{_pct(overall['centre_correct']['rate'])}**")
        lines.append(f"- 3×3 邻域（F9 ±14px）含点标签：{overall['neighbourhood_contains_label']['radius_1_cells_3x3']['count']:,} / "
                     f"{overall['evaluated']:,} = {_pct(overall['neighbourhood_contains_label']['radius_1_cells_3x3']['rate'])}")
        lines.append(f"- 5×5 邻域（±28px）含点标签：{overall['neighbourhood_contains_label']['radius_2_cells_5x5']['count']:,} / "
                     f"{overall['evaluated']:,} = {_pct(overall['neighbourhood_contains_label']['radius_2_cells_5x5']['rate'])}")
        lines.append(f"- 中心错误 {wrong['denominator']:,} 点中，3×3 邻域含点标签：{wrong['contains_label_radius_1_cells_3x3']['count']:,} / "
                     f"{wrong['denominator']:,} = **{_pct(wrong['contains_label_radius_1_cells_3x3']['rate'])}**；"
                     f"5×5：{_pct(wrong['contains_label_radius_2_cells_5x5']['rate'])}")
        lines.append("")
        lines.append("| 分层 | evaluated | centre_correct | 3×3 含标签（全体） | 3×3 含标签（中心错误中） |")
        lines.append("|---|---:|---:|---:|---:|")
        for name in ("all", "front", "other", "dist_0_20", "dist_20_40", "dist_40_plus", "focus"):
            block = s3["by_stratum"][name]
            lines.append(f"| {name} | {block['evaluated']:,} | {_pct(block['centre_correct']['rate'])} | "
                         f"{_pct(block['neighbourhood_contains_label']['radius_1_cells_3x3']['rate'])} | "
                         f"{_pct(block['among_wrong_centre']['contains_label_radius_1_cells_3x3']['rate'])} |")
        lines.append("")
        lines.append("**离线 oracle**：27×48 cell 多数标签图由全部有标注原始点的 clean 投影构建（同票数取最小标签，无标注 cell 记 unknown）；"
                     "推理时不可用。")
    lines.append("")

    # ---- 4
    s4 = sections.get("4_yaw_displacement", {})
    lines.append("## 4. 真实 yaw 重投影位移分布（V3 ego-z，378×672 网络像素）")
    lines.append("")
    lines.append(f"状态：{_status_line(s4)}")
    if s4.get("status") == "measured":
        zero = s4["zero_restore"]
        lines.append("")
        lines.append("| 条件 | clean_valid | yaw_valid | valid_both | lost | gained | du mean | du median | du p95 | du max | dv mean | dv p95 | |Δ| mean | |Δ| p95 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name in ("yaw_p1", "yaw_m1", "yaw_p3", "yaw_m3"):
            condition = s4["conditions"][name]
            overall = condition["overall"]
            disp = overall["displacement"]
            lines.append(f"| {name} | {overall['clean_valid']:,} | {overall['yaw_valid']:,} | {overall['valid_both']:,} | "
                         f"{overall['lost']:,} | {overall['gained']:,} | {_fmt(disp['du']['mean'], 3)} | {_fmt(disp['du']['median'], 3)} | "
                         f"{_fmt(disp['du']['p95'], 3)} | {_fmt(disp['du']['max'], 3)} | {_fmt(disp['dv']['mean'], 3)} | "
                         f"{_fmt(disp['dv']['p95'], 3)} | {_fmt(disp['magnitude']['mean'], 3)} | {_fmt(disp['magnitude']['p95'], 3)} |")
        lines.append("")
        lines.append(f"- 0° 还原（内部重投影逐位）：exact={zero['internal']['exact']}（uv={zero['internal']['uv_exact']}, "
                     f"valid={zero['internal']['valid_exact']}, depth={zero['internal']['depth_exact']}）；"
                     f"与 gsrc_meta 对比：{('valid_mask_bitwise=' + str(zero['meta'].get('valid_mask_bitwise_exact')) + ', depth_f32_bitwise=' + str(zero['meta'].get('depth_float32_bitwise_exact')) + ', uv_max_abs_diff_px=' + _fmt(zero['meta'].get('max_abs_uv_diff_px'), 6)) if zero['meta'].get('available') else 'meta 不可用'}；"
                     f"**zero_restore.exact={zero.get('exact')}**")
        if zero.get("data_layer_view_check"):
            lines.append(f"- 数据层 0° 视图对照（clean 视图 vs yaw 0° 视图）：{zero['data_layer_view_check']}")
        per_camera = s4["conditions"]["yaw_p3"]["per_camera"]
        lines.append("")
        lines.append("yaw_p3 逐相机（du mean / p95 / lost / gained）：" + "；".join(
            f"{name}: {_fmt(per_camera[name]['displacement']['du']['mean'], 2)}/{_fmt(per_camera[name]['displacement']['du']['p95'], 2)} px, "
            f"lost {per_camera[name]['lost']}, gained {per_camera[name]['gained']}" for name in GSRC.CAMERA_ORDER))
        lines.append("")
        lines.append("计数单位为相机-点票；位移只在 clean 与 yaw 都有效的票上统计；median/p90/p95 为直方图估计（du/dv bin 0.05 px），mean/std/min/max 精确。")
    lines.append("")

    # ---- 5
    s5 = sections.get("5_search_window", {})
    lines.append("## 5. 搜索窗 / 窗外 / 出图统计（yaw±1°、像素平移 ±7px；离线 oracle）")
    lines.append("")
    lines.append(f"状态：{_status_line(s5)}")
    if s5.get("status") == "measured":
        lines.append("")
        lines.append(f"frames={s5.get('frames_processed')}；有标注原点总数={s5.get('labelled_origin_points_total'):,}；"
                     f"可评估={s5.get('evaluated_points'):,}；无 clean 视图未评估={s5.get('unevaluated_labelled_no_clean_view'):,}。")
        lines.append("")
        lines.append("主口径 F9：3×3 cells（±14px，9 候选）。百分比分母为各条件可评估标签点数（同一分母 N）。")
        lines.append("")
        lines.append("| 条件 | N | centre_correct | inside_search_window | outside_search_window | out_of_image_or_absent | 其中 projection_invalid | 其中 no_correct_cell_in_image | 中心错误中 inside / outside / out |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for condition in s5.get("conditions_evaluated", []):
            block = s5["conditions"][condition]["primary_f9_search_window"]["overall"]
            cats = block["categories"]
            wrong = block["among_centre_wrong"]
            lines.append(f"| {condition} | {block['evaluated']:,} | {_pct(cats['centre_correct']['pct_of_evaluated'])} | "
                         f"{_pct(cats['inside_search_window']['pct_of_evaluated'])} | {_pct(cats['outside_search_window']['pct_of_evaluated'])} | "
                         f"{_pct(cats['out_of_image_or_absent']['pct_of_evaluated'])} | {cats['out_of_image_or_absent']['projection_invalid']:,} | "
                         f"{cats['out_of_image_or_absent']['no_correct_cell_in_image']:,} | "
                         f"{_pct(wrong['inside_search_window']['pct_of_centre_wrong'])} / {_pct(wrong['outside_search_window']['pct_of_centre_wrong'])} / {_pct(wrong['out_of_image_or_absent']['pct_of_centre_wrong'])} |")
        lines.append("")
        lines.append("次口径 D5 初始锚点（中心 + 4 个 ±7px 锚点，共 5 候选）：")
        lines.append("")
        lines.append("| 条件 | N | centre_correct | inside_anchor_window | outside_anchor_window | out_of_image_or_absent |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for condition in s5.get("conditions_evaluated", []):
            block = s5["conditions"][condition]["secondary_d5_initial_anchors"]["overall"]
            cats = block["categories"]
            lines.append(f"| {condition} | {block['evaluated']:,} | {_pct(cats['centre_correct']['pct_of_evaluated'])} | "
                         f"{_pct(cats['inside_anchor_window']['pct_of_evaluated'])} | {_pct(cats['outside_anchor_window']['pct_of_evaluated'])} | "
                         f"{_pct(cats['out_of_image_or_absent']['pct_of_evaluated'])} |")
        lines.append("")
        pixel = s5["conditions"].get("pixel_u_p7", {}).get("primary_f9_search_window", {})
        if pixel:
            lines.append("pixel_u_p7 按区域（front/other/outside）与逐相机计数见 probe.json；outside 无 clean 视图，全部未评估。")
        lines.append("")
        lines.append("**离线 oracle**：分类只用于诊断；移位后投影无效（出图/非正深度）与投影有效但窗内无正确 cell 分别计入 "
                     "projection_invalid 与 no_correct_cell_in_image。")
    lines.append("")

    # ---- 6/7/8
    s6 = sections.get("6_correction_ability", {})
    s7 = sections.get("7_forced_lambda_zero", {})
    s8 = sections.get("8_error_concentration", {})
    lines.append("## 6. 人工水平/垂直 ±7px 纠正能力（同权重，探针子集）")
    lines.append("")
    lines.append(f"状态：{_status_line(s6)}")
    if s6.get("status") == "measured":
        lines.append("")
        lines.append(f"ability_frames={s6.get('ability_frames')}（确定性探针子集，**非正式全量成绩**；subset={s6.get('subset')}）。"
                     "四格来自真实同点预测累计（v3 PairAccumulator），reference 在前、candidate=active 在后；"
                     "cc/wc/cw/ww：两边都对 / 参对候错 / 参错候对（救回）/ 两边都错；net=wc−cw；"
                     "net_rate=net/valid；rescue=wc/(wc+ww)；harm=cw/(cc+cw)。")
        lines.append("")
        lines.append("| 条件 | 参照 | cc | wc | cw | ww | valid | net | net_rate | rescue_rate | harm_rate | Δnet vs clean |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for reference_key, label in (("vs_forced_center", "forced_center(λ=0)"), ("vs_point_head", "point_head(z)")):
            for condition in s6.get("conditions_evaluated", []):
                item = s6.get(reference_key, {}).get(condition)
                if not item:
                    continue
                lines.append(f"| {condition} | {label} | {item['cc']:,} | {item['wc']:,} | {item['cw']:,} | {item['ww']:,} | "
                             f"{item['valid']:,} | {item['net']:,} | {_fmt(item['net_rate'], 5)} | {_fmt(item['rescue_rate'], 4)} | "
                             f"{_fmt(item['harm_rate'], 4)} | {_fmt(item.get('delta_net_vs_clean'), 0)} |")
        lines.append("")
        cache = s6.get("dino_cache_stats") or {}
        if cache:
            lines.append(f"DINO cache：enabled={cache.get('enabled')}, calls={cache.get('calls')}, hits={cache.get('hits')}, "
                         f"computations={cache.get('computations')}, encoder_calls={cache.get('encoder_calls')}。")
        lines.append("")
        lines.append("配对原始结果（含逐场景、逐类、分区与整数混淆矩阵）见 `pairs_active_vs_forced_center.json` 与 "
                     "`pairs_active_vs_point_head.json`；不保存逐点预测。")
    lines.append("")
    lines.append("## 7. 同权重强制 λ=0 反事实（mIoU 与四格）")
    lines.append("")
    lines.append(f"状态：{_status_line(s7)}")
    if s7.get("status") == "measured":
        lines.append("")
        lines.append("同一权重、同一子集、同一前向结构；仅把 `model.lab_gsrc.force_lambda_zero=True`（f_corr=center_value）。"
                     "mIoU 为仓库 16 类固定均值（空并集按 0）；差值为 active − forced，单位百分点（pp）。")
        lines.append("")
        lines.append("| 条件 | active mIoU | forced λ=0 mIoU | point_head mIoU | active−forced (pp) | active−point_head (pp) | 四格 cc/wc/cw/ww | net |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|")
        for condition in s7.get("conditions_evaluated", []):
            item = s7["conditions"][condition]
            four = item["active_vs_forced"]
            lines.append(f"| {condition} | {_fmt(item['active_miou_pct'], 4)} | {_fmt(item['forced_miou_pct'], 4)} | "
                         f"{_fmt(item['point_head_miou_pct'], 4)} | {_fmt(item['active_minus_forced_miou_pp'], 4)} | "
                         f"{_fmt(item['active_minus_point_head_miou_pp'], 4)} | {four['cc']:,}/{four['wc']:,}/{four['cw']:,}/{four['ww']:,} | {four['net']:,} |")
    lines.append("")
    lines.append("## 8. 错误场景集中度（仅来自探针同点配对）")
    lines.append("")
    lines.append(f"状态：{_status_line(s8)}")
    if s8.get("status") == "measured":
        lines.append("")
        lines.append("| 条件 | 参照 | total_net | top1 net/份额 | top5 份额 | HHI | 有效场景数 | top1 场景 rescue/harm | 正/负净场景数 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---|")
        for condition in s8.get("conditions_evaluated", []):
            for reference_key, label in (("vs_forced_center", "forced_center"), ("vs_point_head", "point_head")):
                item = s8["by_condition"].get(condition, {}).get(reference_key)
                if not item:
                    continue
                lines.append(f"| {condition} | {label} | {item['total_net']:,} | {item['top1_net']:,} / {_pct(item['top1_share_of_total_net'])} | "
                             f"{_pct(item['top5_share_of_total_net'])} | {_fmt(item['hhi_net_share'], 4)} | {_fmt(item['effective_scene_count'], 2)} | "
                             f"{_fmt(item['top_scene_rescue_rate'], 4)} / {_fmt(item['top_scene_harm_rate'], 4)} | "
                             f"{item['positive_net_scenes']}/{item['negative_net_scenes']} |")
        lines.append("")
        lines.append("净改对份额仅在 total_net>0 时定义；其他场景可为负净，份额可能超过 1（不截断）。"
                     "分区集中度（front/other/outside/overlap）见 probe.json；PairAccumulator 没有距离槽，"
                     "**距离带集中度不提供、也不从混淆矩阵反推**。")
    lines.append("")

    # ---- 9
    s9 = sections.get("9_memory_throughput", {})
    lines.append("## 9. GPU 显存与吞吐")
    lines.append("")
    lines.append(f"状态：{_status_line(s9)}")
    if s9.get("status") == "measured":
        lines.append("")
        lines.append(f"device={s9.get('device')}；gpu_claimed={s9.get('gpu_claimed')}；warmup={s9.get('warmup_frames')}；"
                     f"timed_frames={s9.get('timed_frames')}；formal_benchmark={s9.get('formal_benchmark')}（<500 帧或子集仅调试，不是正式吞吐）；"
                     f"dino_cache={s9.get('dino_cache')}。")
        lines.append("")
        lines.append("| 条件 | timed | frames/s | mean ms | P50 ms | P95 ms | peak alloc MB | peak reserved MB | DINO enc calls | fragments | points |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for condition, row in s9.get("conditions", {}).items():
            lines.append(f"| {condition} | {row.get('timed_frames', 0):,} | {_fmt(row.get('frames_per_s'), 3)} | {_fmt(row.get('mean_ms'), 2)} | "
                         f"{_fmt(row.get('p50_ms'), 2)} | {_fmt(row.get('p95_ms'), 2)} | "
                         f"{_fmt((row.get('peak_allocated_bytes') or 0) / 1e6 if row.get('peak_allocated_bytes') is not None else None, 1)} | "
                         f"{_fmt((row.get('peak_reserved_bytes') or 0) / 1e6 if row.get('peak_reserved_bytes') is not None else None, 1)} | "
                         f"{_fmt(row.get('dino_encoder_calls'), 0)} | {_fmt(row.get('fragments'), 0)} | {_fmt(row.get('points'), 0)} |")
        cache = s9.get("cache") or {}
        lines.append("")
        lines.append(f"DINO cache：{cache}。计时用 CUDA Events 包住每帧 model forward；峰值显存来自 torch.cuda.max_memory_allocated / reserved；"
                     "常规诊断路径不做逐步强制同步。")
        baseline = s9.get("baseline")
        if isinstance(baseline, dict) and baseline.get("status") == "measured":
            lines.append("")
            lines.append("基线吞吐/显存参照（仅 clean；不做配对/反事实）：" + "；".join(
                f"{cond}: {_fmt(row.get('frames_per_s'), 3)} frames/s, P50 {_fmt(row.get('p50_ms'), 2)} ms, "
                f"peak alloc {_fmt((row.get('peak_allocated_bytes') or 0) / 1e6, 1)} MB"
                for cond, row in baseline.get("conditions", {}).items()))
        elif isinstance(baseline, dict) and baseline.get("reason"):
            lines.append(f"\n基线参照：{baseline.get('status')} — {baseline.get('reason')}")
    lines.append("")

    # ---- RGB
    rgb = sections.get("rgb_head", probe.get("rgb_head", {}))
    lines.append("## RGB-head 诊断（可选）")
    lines.append("")
    lines.append(f"状态：{_status_line(rgb)}")
    if rgb.get("reasons"):
        for reason in rgb["reasons"][:8]:
            lines.append(f"- {reason}")
    lines.append("")
    lines.append("RGB 头不在 GSRC-Probe 中执行预测/评测；只做配置与权重元数据的严格兼容性预检，"
                 "未执行项标记为未验证（unverified），不报告任何 RGB 数字。")
    lines.append("")
    notes = probe.get("methodology_notes") or []
    if notes:
        lines.append("## 方法与限制")
        lines.append("")
        for note in notes:
            lines.append(f"- {note}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ============================================================================ synthetic fixtures (self-check / tests)
#: Synthetic pinhole intrinsics used by the CPU fixtures (network 378x672 pixels).
SYNTH_FX = 500.0
SYNTH_FY = 500.0
SYNTH_CX = 336.0
SYNTH_CY = 189.0
#: Camera-to-ego rotation: camera optical +z -> ego +x (forward); camera +x (right) -> ego -y;
#: camera +y (down) -> ego -z.  With this R a positive ego-z yaw moves scene points toward +u.
SYNTH_ROTATION = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
SYNTH_INTRINSICS_NET = np.array([[SYNTH_FX, SYNTH_FY, SYNTH_CX, SYNTH_CY]], dtype=np.float32).repeat(6, axis=0)
SYNTH_NATIVE_TRANSLATION = np.zeros(3, dtype=np.float64)


def _synth_coord_for_uv(u, v, z):
    """Ego XYZ that projects to camera UV ``(u, v)`` at optical depth ``z`` (SYNTH_ROTATION)."""
    xc = (float(u) - SYNTH_CX) / SYNTH_FX * float(z)
    yc = (float(v) - SYNTH_CY) / SYNTH_FY * float(z)
    return SYNTH_ROTATION @ np.array([xc, yc, float(z)], dtype=np.float64)


def synthetic_extrinsics(rotations=None, translations=None):
    """Per-camera extrinsics for the synthetic fixtures: ``(R_stack, t_stack, intrinsics)``.

    CAM_FRONT sits at the ego origin; the other five cameras are placed 1000 m ahead so
    every synthetic point has non-positive optical depth there (invalid projection,
    consistent with raw6 having only the CAM_FRONT column set).
    """
    if rotations is None:
        rotations = np.stack([SYNTH_ROTATION] * 6, axis=0)
    if translations is None:
        translations = np.stack([SYNTH_NATIVE_TRANSLATION]
                                + [np.array([1000.0, 0.0, 0.0], dtype=np.float64)] * 5, axis=0)
    return np.asarray(rotations, dtype=np.float64), np.asarray(translations, dtype=np.float64), SYNTH_INTRINSICS_NET.copy()


def _assemble_synthetic_meta(coord, labels, raw6_raw, poses):
    """Build a gsrc_meta-shaped dict from raw-order validity and per-camera (R, t)."""
    # round-trip through float32 exactly like upstream origin_coord -> clean projection
    coord = np.asarray(coord, dtype=np.float32).astype(np.float64)
    n = coord.shape[0]
    k3 = network_intrinsics_to_k3(SYNTH_INTRINSICS_NET)
    clean_uv = np.zeros((n, 6, 2), dtype=np.float64)
    clean_cam_z = np.zeros((n, 6), dtype=np.float32)
    for view in range(6):
        rotation, translation = poses[view]
        projected = G.perturb_project(coord, rotation, translation, k3[view], IMAGE_HW, None)
        clean_uv[:, view] = projected["uv"]
        clean_cam_z[:, view] = projected["z"].astype(np.float32)
    names = tuple(GSRC.CAMERA_ORDER)
    meta = {
        "condition": "clean", "stress": None, "camera_names": names,
        "raw6": canonical_to_raw(raw6_raw, names).copy(),
        "origin_coord": coord.astype(np.float32).astype(np.float64),
        "origin_labels": np.asarray(labels, dtype=np.int64),
        "origin_index": np.arange(n, dtype=np.int64),
        "clean_uv": clean_uv,
        "clean_cam_z": clean_cam_z,
        "clean_intrinsics": SYNTH_INTRINSICS_NET.copy(),
    }
    meta["original"] = (meta["origin_coord"].copy(), np.asarray(raw6_raw, dtype=bool).any(axis=1),
                        meta["origin_labels"].copy())
    return meta


def synthetic_depth_meta():
    """8 raw returns for section 2: self-top1+neighbour, neighbour-only, top2-other-return,
    outside, second camera, and unlabelled helper returns (included in the depth maps).

    Camera columns are raw ``CAMERA_ORDER``; all cameras share the same synthetic pinhole.
    Expected: evaluated 7, supported 6 (row 2 pedestrian at pixel (200,100) unsupported);
    front 4/5, other 2/2, outside 0/0; CAM_FRONT 4/5, CAM_BACK_RIGHT 2/2.
    """
    desired = [  # (cam, u, v, z, label, role)
        (0, 100.3, 50.2, 10.0, 3, "p0 car: own top1 + unlabelled neighbour h0 -> supported"),
        (0, 101.2, 50.7, 12.0, -1, "h0 unlabelled helper next to p0"),
        (0, 200.4, 100.6, 20.0, 6, "p1 pedestrian: only its own return in 3x3 -> unknown"),
        (0, 300.9, 150.1, 25.0, -1, "h1 unlabelled helper sharing pixel (300,150) with p2"),
        (0, 300.5, 150.5, 30.0, 7, "p2 traffic_cone: top1 is h1 (other return) -> supported"),
        (None, 150.0, 150.0, 5.0, 3, "p3 car: no valid clean view (outside)"),
        (2, 400.2, 200.8, 35.0, 9, "p4 truck: valid only in CAM_BACK_RIGHT"),
        (2, 401.0, 201.0, 33.0, -1, "h2 unlabelled helper in CAM_BACK_RIGHT"),
    ]
    n = len(desired)
    coord = np.zeros((n, 3), dtype=np.float64)
    labels = np.zeros(n, dtype=np.int64)
    raw6_raw = np.zeros((n, 6), dtype=bool)
    for row, (view, u, v, z, label, _role) in enumerate(desired):
        coord[row] = _synth_coord_for_uv(u, v, z)
        labels[row] = label
        if view is not None:
            raw6_raw[row, view] = True
    poses = [(SYNTH_ROTATION, SYNTH_NATIVE_TRANSLATION)] * 6
    meta = _assemble_synthetic_meta(coord, labels, raw6_raw, poses)
    # rebuild clean_uv / z from the exact desired values so pixel placement is deterministic
    uv = np.zeros((n, 6, 2), dtype=np.float64)
    cam_z = np.zeros((n, 6), dtype=np.float32)
    for row, (view, u, v, z, _label, _role) in enumerate(desired):
        uv[row, :, 0] = u
        uv[row, :, 1] = v
        cam_z[row, :] = z
    meta["clean_uv"] = uv
    meta["clean_cam_z"] = cam_z
    ids = np.arange(n, dtype=np.int64)
    depth_min = np.empty((1, 6, 2, IMAGE_HW[0], IMAGE_HW[1]), dtype=np.float32)
    depth_src = np.empty((1, 6, 2, IMAGE_HW[0], IMAGE_HW[1]), dtype=np.int64)
    for view in range(6):
        top2 = G.build_top2_depth(cam_z[:, view], uv[:, view], raw6_raw[:, view],
                                  height=IMAGE_HW[0], width=IMAGE_HW[1], original_id=ids)
        depth_min[0, view, 0], depth_min[0, view, 1] = top2["min1"], top2["min2"]
        depth_src[0, view, 0], depth_src[0, view, 1] = top2["src1"], top2["src2"]
    meta["clean_depth_min"] = depth_min
    meta["clean_depth_src"] = depth_src
    meta["origin_coord"] = coord.astype(np.float32).astype(np.float64)
    meta["original"] = (meta["origin_coord"].copy(), raw6_raw.any(axis=1), labels.copy())
    return meta


def synthetic_oracle_meta():
    """17 labelled raw returns in 9 cells of CAM_FRONT for sections 3 and 5.

    Cell majorities: (2,5)=bus, (2,6)=car, (20,40)=bicycle, (22,10)=traffic_cone,
    (5,40)=bus, (8,5)=bus, (25,45)=motorcycle, (2,47)=vegetation.  Centre-correct 13,
    centre-wrong 4: q_ok (car in bus cell; car majority adjacent at (2,6)), q_truck
    (truck never a majority), q_moto (motorcycle majority only in far cell (25,45)),
    q_edge (car at u=670, vegetation cell; +7px/+yaw leaves the image).
    """
    points = [  # (u, v, label, tag)
        (72.5, 30.5, 3, "q_ok"), (74.5, 31.5, 2, "bus_a1"), (76.5, 32.5, 2, "bus_a2"),
        (86.5, 30.5, 3, "car_b1"), (88.5, 31.5, 3, "car_b2"),
        (565.5, 285.5, 1, "bicycle_c"),
        (150.5, 310.5, 7, "cone_d"),
        (566.5, 74.5, 2, "bus_f1"), (570.5, 76.5, 2, "bus_f2"), (568.5, 75.5, 9, "q_truck"),
        (74.5, 118.5, 2, "bus_g1"), (76.5, 119.5, 2, "bus_g2"), (72.5, 120.5, 5, "q_moto"),
        (635.5, 355.5, 5, "moto_h"),
        (670.0, 30.5, 3, "q_edge"), (669.5, 30.0, 15, "veg_i1"), (668.5, 31.0, 15, "veg_i2"),
    ]
    n = len(points)
    coord = np.stack([_synth_coord_for_uv(u, v, 15.0) for u, v, _label, _tag in points], axis=0)
    labels = np.array([label for _u, _v, label, _tag in points], dtype=np.int64)
    raw6_raw = np.zeros((n, 6), dtype=bool)
    raw6_raw[:, 0] = True
    poses = [(SYNTH_ROTATION, SYNTH_NATIVE_TRANSLATION)] * 6
    meta = _assemble_synthetic_meta(coord, labels, raw6_raw, poses)
    meta["clean_uv"][:, :, 0] = np.array([u for u, _v, _label, _tag in points])[:, None]
    meta["clean_uv"][:, :, 1] = np.array([v for _u, v, _label, _tag in points])[:, None]
    meta["clean_cam_z"][:, :] = 15.0
    return meta


def synthetic_yaw_meta():
    """Six central CAM_FRONT points (valid only in CAM_FRONT) for section 4 statistics."""
    points = [(120.5, 100.5, 12.0), (160.5, 140.5, 16.0), (220.5, 80.5, 18.0),
              (300.5, 200.5, 22.0), (380.5, 180.5, 20.0), (450.5, 260.5, 28.0)]
    n = len(points)
    coord = np.stack([_synth_coord_for_uv(u, v, z) for u, v, z in points], axis=0)
    labels = np.array([3, 3, 6, 9, 10, 15], dtype=np.int64)
    raw6_raw = np.zeros((n, 6), dtype=bool)
    raw6_raw[:, 0] = True
    # cams 1..5 sit 1000 m ahead so every point has non-positive optical depth -> invalid
    poses = [(SYNTH_ROTATION, SYNTH_NATIVE_TRANSLATION)]
    for _ in range(1, 6):
        poses.append((SYNTH_ROTATION, np.array([1000.0, 0.0, 0.0], dtype=np.float64)))
    meta = _assemble_synthetic_meta(coord, labels, raw6_raw, poses)
    # CAM_FRONT clean_uv / clean_cam_z are the clean projection of origin_coord itself, so a
    # zero-degree reprojection of origin_coord must reproduce them bitwise.
    return meta


# ============================================================================ self-check
def run_self_check(verbose=False):
    """CPU-only synthetic self-check of the pure probe helpers and report generation.

    No data, pointcept, CUDA, network or weight files are touched.  Returns the list of
    passed check names; raises AssertionError on the first failure.  The same assertions
    are exercised by ``tests/test_gsrc_probe.py``.
    """
    passed = []

    def ok(name, condition):
        if not bool(condition):
            raise AssertionError(f"self-check failed: {name}")
        passed.append(name)

    # ---- 1. feature difference helper + accumulator + in-bounds shift
    center = np.zeros(1024, dtype=np.float32)
    center[0] = 1.0
    shifted = np.zeros(1024, dtype=np.float32)
    shifted[1] = 1.0
    l2, cos, valid = feature_difference(center, shifted)
    ok("feature_diff_l2_sqrt2", abs(float(l2) - math.sqrt(2.0)) < 1e-6 and bool(valid))
    ok("feature_diff_cosine_orthogonal", abs(float(cos) - 1.0) < 1e-6)
    l2_same, cos_same, _ = feature_difference(center, center)
    ok("feature_diff_identical_zero", float(l2_same) == 0.0 and abs(float(cos_same)) < 1e-7)
    _l2_zero, _cos_zero, ok_zero = feature_difference(np.zeros(1024, np.float32), center)
    ok("feature_diff_zero_vector_rejected", not bool(ok_zero))
    batch_center = np.stack([center, center * 2.0])
    batch_shifted = np.stack([shifted, center * 2.0])
    l2_b, cos_b, ok_b = feature_difference(batch_center, batch_shifted)
    ok("feature_diff_batch", l2_b.shape == (2,) and bool(ok_b.all())
       and abs(float(l2_b[1])) < 1e-6 and abs(float(cos_b[1])) < 1e-6)
    _shifted, in_bounds = shifted_uv_in_bounds(np.array([[668.0, 30.5], [10.0, 374.0], [100.0, 100.0]]), 7.0, 0.0)
    ok("shift_uv_in_bounds_u", in_bounds.tolist() == [False, True, True])
    _shifted, in_bounds = shifted_uv_in_bounds(np.array([[100.0, 100.0], [100.0, 30.0]]), -7.0, 7.0)
    ok("shift_uv_in_bounds_negative", in_bounds.tolist() == [True, True])
    _shifted, in_bounds = shifted_uv_in_bounds(np.array([[100.0, 372.0], [3.0, 100.0]]), -7.0, 7.0)
    ok("shift_uv_out_of_bounds", in_bounds.tolist() == [False, False])
    acc = FeatureDiffAccumulator(radii=(2, 14))
    rng = np.random.default_rng(7)
    samples = rng.normal(size=(300, 1024)).astype(np.float32)
    shifts = (samples + rng.normal(scale=0.05, size=samples.shape)).astype(np.float32)
    l2_s, cos_s, _ = feature_difference(samples, shifts)
    for i in range(len(samples)):
        acc.add(2, "du_plus", l2_s[i:i + 1], cos_s[i:i + 1])
    acc.note_points(10, 8)
    acc.note_excluded(2, "du_minus", 3)
    res1 = acc.result(dino_only=True, weight_used=False)
    entry = res1["radii"]["2"]["du_plus"]
    ok("feature_acc_count", entry["count"] == 300 and res1["radii"]["2"]["combined"]["count"] == 300)
    ok("feature_acc_mean_exact", abs(entry["l2"]["mean"] - float(l2_s.astype(np.float64).mean())) < 1e-9)
    ok("feature_acc_median_histogram", abs(entry["l2"]["median"] - float(np.median(l2_s.astype(np.float64))))
       <= entry["l2"]["bin_width"] + 1e-9)
    ok("feature_acc_excluded", res1["radii"]["2"]["excluded_out_of_bounds"]["du_minus"] == 3)
    ok("feature_acc_dino_only_flag", res1["dino_only"] is True and res1["weight_used"] is False)
    ok("feature_acc_other_dir_empty", res1["radii"]["2"]["dv_plus"]["count"] == 0
       and res1["radii"]["14"]["du_plus"]["count"] == 0)

    # ---- 2. depth support on the synthetic meta
    depth_meta = synthetic_depth_meta()
    depth_acc = DepthSupportAccumulator()
    depth_acc.add_frame(depth_meta)
    depth = depth_acc.result()
    ok("depth_overall_counts", depth["overall"]["points"] == 8 and depth["overall"]["evaluated"] == 7
       and depth["overall"]["supported"] == 6 and depth["overall"]["unknown"] == 1)
    ok("depth_overall_support_rate", abs(depth["overall"]["support_rate"] - 6.0 / 7.0) < 1e-12)
    ok("depth_unknown_rate", abs(depth["unknown_rate_overall"] - 1.0 / 7.0) < 1e-12)
    ok("depth_front", depth["strata"]["front"]["points"] == 5 and depth["strata"]["front"]["evaluated"] == 5
       and depth["strata"]["front"]["supported"] == 4)
    ok("depth_other_second_camera", depth["strata"]["other"]["points"] == 2
       and depth["strata"]["other"]["supported"] == 2)
    ok("depth_outside_unknown", depth["strata"]["outside"]["points"] == 1
       and depth["strata"]["outside"]["evaluated"] == 0
       and depth["strata"]["outside"]["support_rate"] is None
       and depth["strata"]["outside"]["unknown_rate"] is None
       and depth["strata"]["outside"]["unevaluated"] == 1)
    ok("depth_unlabelled_returns_in_universe", depth["strata"]["unlabelled_or_ignored"]["points"] == 3
       and depth["strata"]["unlabelled_or_ignored"]["evaluated"] == 3
       and depth["strata"]["unlabelled_or_ignored"]["supported"] == 3
       and depth["strata"]["labelled"]["evaluated"] == 4 and depth["strata"]["labelled"]["supported"] == 3)
    ok("depth_focus_class", depth["strata"]["focus"]["evaluated"] == 3 and depth["strata"]["focus"]["supported"] == 2)
    ok("depth_by_camera", depth["by_used_camera"]["CAM_FRONT"]["evaluated"] == 5
       and depth["by_used_camera"]["CAM_FRONT"]["supported"] == 4
       and depth["by_used_camera"]["CAM_BACK_RIGHT"]["evaluated"] == 2
       and depth["by_used_camera"]["CAM_BACK_RIGHT"]["supported"] == 2
       and depth["by_used_camera"]["CAM_BACK"]["evaluated"] == 0)
    ok("depth_focus_class_rows", depth["by_focus_class"]["pedestrian"]["evaluated"] == 1
       and depth["by_focus_class"]["pedestrian"]["support_rate"] == 0.0
       and depth["by_focus_class"]["truck"]["support_rate"] == 1.0)

    # ---- 3. cell majority maps + oracle classification
    tie_uv = np.zeros((2, 6, 2), dtype=np.float64)
    tie_uv[0, 0] = (10.3, 10.7)
    tie_uv[1, 0] = (11.2, 11.4)
    tie_valid = np.zeros((2, 6), dtype=bool)
    tie_valid[:, 0] = True
    tie_maps, tie_counts = build_cell_majority_maps(tie_uv, tie_valid, np.array([7, 4]))
    ok("cell_tie_smallest_label", int(tie_maps[0, 0, 0]) == 4 and int(tie_counts[0, 0, 0, 4]) == 1
       and int(tie_counts[0, 0, 0, 7]) == 1)
    ok("cell_unknown_is_minus_one", int(tie_maps[0, 5, 5]) == -1 and int(tie_maps[1, 0, 0]) == -1)
    maps_unknown, _ = build_cell_majority_maps(tie_uv, tie_valid, np.array([-1, 255]))
    ok("cell_ignored_labels_do_not_fill", bool((maps_unknown == -1).all()))
    oracle_meta = synthetic_oracle_meta()
    oracle_acc = CellOracleAccumulator()
    oracle_acc.add_frame(oracle_meta)
    oracle = oracle_acc.result()
    overall3 = oracle["overall"]
    ok("oracle_evaluated", oracle["evaluated_points"] == 17 and overall3["evaluated"] == 17)
    ok("oracle_centre_correct", overall3["centre_correct"]["count"] == 13
       and abs(overall3["centre_correct"]["rate"] - 13.0 / 17.0) < 1e-12)
    ok("oracle_centre_wrong", overall3["centre_wrong"]["count"] == 4
       and overall3["among_wrong_centre"]["denominator"] == 4)
    ok("oracle_contains_r1", overall3["neighbourhood_contains_label"]["radius_1_cells_3x3"]["count"] == 14
       and overall3["among_wrong_centre"]["contains_label_radius_1_cells_3x3"]["count"] == 1
       and abs(overall3["among_wrong_centre"]["contains_label_radius_1_cells_3x3"]["rate"] - 0.25) < 1e-12)
    ok("oracle_contains_r2", overall3["neighbourhood_contains_label"]["radius_2_cells_5x5"]["count"] == 14
       and overall3["among_wrong_centre"]["contains_label_radius_2_cells_5x5"]["count"] == 1)
    ok("oracle_stratum_front", oracle["by_stratum"]["front"]["evaluated"] == 17
       and oracle["by_stratum"]["front"]["centre_correct"]["count"] == 13)
    ok("oracle_oracle_flags", oracle["oracle"] is True and oracle["inference_use"] == "forbidden")
    arrays_o = clean_meta_arrays(oracle_meta)
    maps_o, counts_o = build_cell_majority_maps(arrays_o["clean_uv"], arrays_o["raw6_raw"], arrays_o["labels"])
    ok("oracle_cell_majorities", int(maps_o[0, 2, 5]) == 2 and int(maps_o[0, 2, 6]) == 3
       and int(maps_o[0, 25, 45]) == 5 and int(maps_o[0, 0, 0]) == -1)
    ok("cell_window_contains_clipped", cell_window_contains(maps_o, 0, 2, 47, 3, 1) is False
       and cell_window_contains(maps_o, 0, 2, 5, 3, 1) is True
       and cell_window_contains(maps_o, 0, 1, 5, 2, 1) is True
       and cell_window_contains(maps_o, 0, 0, 6, 3, 1) is False)

    # ---- 4. yaw zero restore + displacement statistics
    yaw_meta = synthetic_yaw_meta()
    rotations, translations, intr = synthetic_extrinsics()
    points = clean_meta_arrays(yaw_meta)["coord"]
    frame4 = yaw_reprojection_frame(points, rotations, translations, intr, meta=yaw_meta,
                                    camera_names=GSRC.CAMERA_ORDER)
    zero = frame4["zero_restore"]
    ok("yaw_zero_internal_exact", zero["internal"]["exact"] is True and zero["internal"]["uv_exact"]
       and zero["internal"]["valid_exact"] and zero["internal"]["depth_exact"])
    ok("yaw_zero_meta_exact", zero["meta"]["available"] and zero["meta_exact"] is True
       and zero["meta"]["valid_mask_bitwise_exact"] and zero["meta"]["depth_float32_bitwise_exact"]
       and zero["meta"]["uv_bitwise_exact"] and zero["exact"] is True)
    yaw_acc = YawDisplacementAccumulator()
    yaw_acc.add_frame(points, rotations, translations, intr, meta=yaw_meta)
    yaw_result = yaw_acc.result()
    zero_acc = yaw_result["zero_restore"]
    ok("yaw_acc_zero_exact", zero_acc["internal"]["exact"] and zero_acc["meta_exact"] and zero_acc["exact"])
    yaw_p1 = yaw_result["conditions"]["yaw_p1"]["overall"]
    yaw_m1 = yaw_result["conditions"]["yaw_m1"]["overall"]
    yaw_p3 = yaw_result["conditions"]["yaw_p3"]["overall"]
    ok("yaw_acc_counts", yaw_p1["clean_valid"] == 6 and yaw_p1["yaw_valid"] == 6
       and yaw_p1["valid_both"] == 6 and yaw_p1["lost"] == 0 and yaw_p1["gained"] == 0)
    ok("yaw_positive_du", yaw_p1["displacement"]["du"]["mean"] > 5.0
       and yaw_p1["displacement"]["dv"]["mean"] is not None)
    ok("yaw_negative_du", yaw_m1["displacement"]["du"]["mean"] < -5.0)
    ok("yaw_magnitude_orders", yaw_p3["displacement"]["magnitude"]["mean"] > yaw_p1["displacement"]["magnitude"]["mean"] > 5.0)
    others = [yaw_result["conditions"]["yaw_p1"]["per_camera"][name] for name in GSRC.CAMERA_ORDER[1:]]
    ok("yaw_other_cameras_empty", all(row["clean_valid"] == 0 and row["yaw_valid"] == 0 and row["lost"] == 0
                                      for row in others))
    ok("yaw_cam_front_counts", yaw_result["conditions"]["yaw_p1"]["per_camera"]["CAM_FRONT"]["valid_both"] == 6)
    direct = frame4["conditions"]["yaw_p1"]["per_camera"]["CAM_FRONT"]
    direct_du = direct["du"].astype(np.float64)
    direct_mag = np.hypot(direct_du, direct["dv"].astype(np.float64))
    acc_du = yaw_p1["displacement"]["du"]
    acc_mag = yaw_p1["displacement"]["magnitude"]
    ok("yaw_mean_exact", abs(acc_du["mean"] - float(direct_du.mean())) < 1e-9
       and abs(acc_mag["std"] - float(direct_mag.std())) < 1e-9)
    ok("yaw_median_histogram", abs(acc_du["median"] - float(np.median(direct_du))) <= acc_du["bin_width"] + 1e-9
       and abs(acc_mag["median"] - float(np.median(direct_mag))) <= acc_mag["bin_width"] + 1e-9
       and float(np.sort(direct_mag)[-2]) - acc_mag["bin_width"] <= acc_mag["p95"] <= float(direct_mag.max()) + 1e-9)
    ok("yaw_max_exact", abs(acc_mag["max"] - float(direct_mag.max())) < 1e-9)
    # histogram quantiles converge to the exact quantiles for a large sample (error <= bin width)
    large = np.random.default_rng(11).normal(loc=0.3, scale=1.0, size=200000)
    large_dist = StreamingDistribution(-512.0, 512.0, 0.05)
    large_dist.add(large)
    large_summary = large_dist.summary()
    ok("histogram_quantiles_large_sample",
       all(abs(large_summary[key] - float(np.percentile(large, q))) <= large_summary["bin_width"] + 1e-9
           for key, q in (("median", 50.0), ("p90", 90.0), ("p95", 95.0)))
       and abs(large_summary["mean"] - float(large.mean())) < 1e-9
       and abs(large_summary["std"] - float(large.std())) < 1e-9)
    bad_meta = dict(yaw_meta)
    bad_meta["raw6"] = np.zeros_like(np.asarray(yaw_meta["raw6"]))
    bad = yaw_reprojection_frame(points, rotations, translations, intr, meta=bad_meta)
    ok("yaw_zero_meta_mismatch_detected", bad["zero_restore"]["meta"]["valid_mask_bitwise_exact"] is False
       and bad["zero_restore"]["exact"] is False and bad["zero_restore"]["internal"]["exact"] is True)
    ok("pixel_shift_constants", PIXEL_SHIFTS["pixel_u_p7"] == (7.0, 0.0) and PIXEL_SHIFTS["pixel_v_m7"] == (0.0, -7.0)
       and YAW_DEGREES["yaw_p3"] == 3.0 and D5_ANCHORS_PX[0] == (0.0, 0.0))

    # ---- 5. search-window classification on the oracle meta
    search = SearchWindowAccumulator(conditions=SEARCH_CONDITIONS)
    search.add_frame(oracle_meta, rotations=rotations, translations=translations)
    s5 = search.result()
    ok("search_frames", s5["frames_processed"] == 1 and s5["evaluated_points"] == 17
       and s5["labelled_origin_points_total"] == 17)
    expected_f9 = {  # condition: (centre correct, inside, outside, out total, projection_invalid, absent)
        "clean": (13, 1, 2, 1, 0, 1),
        "pixel_u_p7": (13, 1, 1, 2, 1, 1),
        "pixel_u_m7": (13, 0, 3, 1, 0, 1),
        "pixel_v_p7": (13, 1, 2, 1, 0, 1),
        "pixel_v_m7": (13, 1, 2, 1, 0, 1),
        "yaw_p1": (13, 1, 1, 2, 1, 1),
        "yaw_m1": (13, 0, 3, 1, 0, 1),
    }
    expected_d5 = {  # condition: (centre correct, inside, outside, out total, projection_invalid, absent)
        "clean": (13, 0, 3, 1, 0, 1),
        "pixel_u_p7": (13, 1, 1, 2, 1, 1),
        "pixel_u_m7": (13, 0, 3, 1, 0, 1),
        "pixel_v_p7": (13, 0, 3, 1, 0, 1),
        "pixel_v_m7": (13, 0, 3, 1, 0, 1),
        "yaw_p1": (13, 1, 1, 2, 1, 1),
        "yaw_m1": (13, 0, 3, 1, 0, 1),
    }
    for condition, (correct, inside, outside, out, invalid, absent) in expected_f9.items():
        block = s5["conditions"][condition]["primary_f9_search_window"]["overall"]
        cats = block["categories"]
        ok(f"search_f9_{condition}",
           block["evaluated"] == 17 and cats["centre_correct"]["count"] == correct
           and cats["inside_search_window"]["count"] == inside
           and cats["outside_search_window"]["count"] == outside
           and cats["out_of_image_or_absent"]["count"] == out
           and cats["out_of_image_or_absent"]["projection_invalid"] == invalid
           and cats["out_of_image_or_absent"]["no_correct_cell_in_image"] == absent
           and correct + inside + outside + out == 17)
        wrong = block["among_centre_wrong"]
        ok(f"search_f9_{condition}_denominators",
           wrong["denominator"] == 4 and wrong["inside_search_window"]["count"] == inside
           and wrong["outside_search_window"]["count"] == outside
           and wrong["out_of_image_or_absent"]["count"] == out)
        block5 = s5["conditions"][condition]["secondary_d5_initial_anchors"]["overall"]
        cats5 = block5["categories"]
        c5, i5, o5, out5, inv5, abs5 = expected_d5[condition]
        ok(f"search_d5_{condition}",
           cats5["centre_correct"]["count"] == c5 and cats5["inside_anchor_window"]["count"] == i5
           and cats5["outside_anchor_window"]["count"] == o5
           and cats5["out_of_image_or_absent"]["count"] == out5
           and cats5["out_of_image_or_absent"]["projection_invalid"] == inv5
           and cats5["out_of_image_or_absent"]["no_correct_cell_in_image"] == abs5)
        ok(f"search_f9_{condition}_pct", abs(cats["centre_correct"]["pct_of_evaluated"] - 100.0 * correct / 17.0) < 1e-9)
    front = s5["conditions"]["pixel_u_p7"]["primary_f9_search_window"]["by_region"]["front"]
    outside_region = s5["conditions"]["pixel_u_p7"]["primary_f9_search_window"]["by_region"]["outside"]
    ok("search_region_front", front["evaluated"] == 17 and front["categories"]["inside_search_window"]["count"] == 1)
    ok("search_region_outside_unevaluated", outside_region["evaluated"] == 0
       and outside_region["n_labelled_origin_points"] == 0 and outside_region["categories"]["centre_correct"]["count"] == 0)
    cam_front = s5["conditions"]["pixel_u_p7"]["primary_f9_search_window"]["by_camera"]["CAM_FRONT"]
    ok("search_camera_front", cam_front["evaluated"] == 17 and cam_front["categories"]["outside_search_window"]["count"] == 1)
    ok("search_oracle_flags", s5["oracle"] is True and s5["offline_only"] is True and s5["inference_use"] == "forbidden")

    # ---- 6. pair four-cell rates + concentration from real PairAccumulator on synthetic frames
    from v3 import pairing as v3_pairing

    def frame(scene, token, labels, reference, candidate, raw6, condition="clean"):
        return {
            "data_version": "synthetic_v1", "scene_token": scene, "lidar_frame_token": token,
            "original_index": np.arange(len(labels), dtype=np.int64),
            "labels": np.asarray(labels, dtype=np.int64),
            "prediction": np.asarray(reference, dtype=np.int64),
            "raw6": np.asarray(raw6, dtype=bool), "condition": condition,
        }

    def candidate_frame(base, candidate, condition="clean"):
        out = dict(base)
        out["prediction"] = np.asarray(candidate, dtype=np.int64)
        out["condition"] = condition
        return out

    car, bus, truck = 3, 4, 9
    all_front = np.zeros((4, 6), dtype=bool)
    all_front[:, 0] = True
    a2_raw6 = np.zeros((4, 6), dtype=bool)
    a2_raw6[0, 1] = True
    a2_raw6[1, 1] = True
    a2_raw6[3, 0] = True
    b_raw6 = np.zeros((4, 6), dtype=bool)
    b_raw6[0, 0] = True
    b_raw6[1, 0] = True
    b_raw6[2, 2] = True
    b_raw6[3, 1] = True
    pairs = []
    labels_a1 = [car, car, car, car]
    pairs.append((frame("sceneA", "A1", labels_a1, [car, bus, car, bus], [car, car, bus, bus], all_front),
                  [car, car, bus, bus]))
    labels_a2 = [car, car, car, car]
    pairs.append((frame("sceneA", "A2", labels_a2, [truck, truck, truck, car], [car, car, car, car], a2_raw6),
                  [car, car, car, car]))
    labels_b = [car, car, car, car]
    pairs.append((frame("sceneB", "B1", labels_b, [car, car, truck, truck], [truck, car, truck, car], b_raw6),
                  [truck, car, truck, car]))
    labels_c = [car, car, car, car]
    pairs.append((frame("sceneC", "C1", labels_c, [car, truck, truck, truck], [truck, truck, truck, truck], all_front),
                  [truck, truck, truck, truck]))
    accumulator = v3_pairing.PairAccumulator(max_examples=0)
    for reference, candidate_pred in pairs:
        accumulator.add_frame(reference, candidate_frame(reference, candidate_pred))
    pair_result = accumulator.result()
    ok("pair_n_frames", pair_result["n_frames"] == 4 and pair_result["n_scenes"] == 3
       and pair_result["n_valid"] == 16 and pair_result["n_raw"] == 16)
    counts = pair_counts_rates(pair_result["counts"])
    ok("pair_four_cells", (counts["cc"], counts["wc"], counts["cw"], counts["ww"]) == (3, 5, 3, 5)
       and counts["valid"] == 16 and counts["net"] == 2)
    ok("pair_rates", abs(counts["net_rate"] - 2.0 / 16.0) < 1e-12
       and abs(counts["rescue_rate"] - 5.0 / 10.0) < 1e-12
       and abs(counts["harm_rate"] - 3.0 / 6.0) < 1e-12)
    compact = compact_pair_result(pair_result, reference="forced_center", candidate="active",
                                  condition="clean")
    ok("pair_compact", compact["cc"] == 3 and compact["net"] == 2 and compact["n_frames"] == 4
       and compact["regions"]["front"]["net"] == -2 and compact["regions"]["other"]["net"] == 3
       and compact["regions"]["outside"]["net"] == 1 and compact["regions"]["all"]["valid"] == 16
       and compact["overlap"]["valid"] == 0)
    ok("pair_regions_sum", sum(compact["regions"][name]["valid"] for name in ("front", "other", "outside")) == 16
       and sum(compact["regions"][name]["net"] for name in ("front", "other", "outside")) == 2)
    conc = error_concentration(pair_result)
    ok("concentration_total", conc["total_net"] == 2 and conc["n_scenes"] == 3 and conc["n_frames"] == 4)
    ok("concentration_top1", conc["top1_net"] == 3 and abs(conc["top1_share_of_total_net"] - 1.5) < 1e-12
       and abs(conc["top1_abs_net_share"] - 0.75) < 1e-12)
    ok("concentration_top5", conc["top5_net"] == 2 and abs(conc["top5_share_of_total_net"] - 1.0) < 1e-12)
    ok("concentration_hhi", abs(conc["hhi_net_share"] - 2.5) < 1e-12
       and abs(conc["effective_scene_count"] - 0.4) < 1e-12)
    ok("concentration_scene_counts", conc["positive_net_scenes"] == 1 and conc["negative_net_scenes"] == 1
       and conc["zero_net_scenes"] == 1 and conc["top_scenes"][0]["scene_token"] == "sceneA"
       and abs(conc["top_scenes"][0]["rescue_rate"] - 4.0 / 5.0) < 1e-12
       and abs(conc["top_scenes"][0]["harm_rate"] - 1.0 / 3.0) < 1e-12)
    ok("concentration_regions", conc["regions"]["other"]["net"] == 3
       and abs(conc["regions"]["other"]["share_of_total_net"] - 1.5) < 1e-12
       and conc["distance"]["status"] == "not_available")
    negative_result = v3_pairing.PairAccumulator(max_examples=0)
    negative_reference = frame("sceneN", "N1", labels_c, [car, car, truck, truck], [truck, car, truck, car], all_front)
    negative_result.add_frame(dict(negative_reference, condition="pixel_u_p7"),
                              candidate_frame(negative_reference, [truck, truck, truck, truck], "pixel_u_p7"))
    conc_neg = error_concentration(negative_result.result())
    ok("concentration_nonpositive_net", conc_neg["total_net"] == -2
       and conc_neg["top1_share_of_total_net"] is None and conc_neg["hhi_net_share"] is None
       and abs(conc_neg["top1_abs_net_share"] - 1.0) < 1e-12)
    changed = v3_pairing.PairAccumulator(declared_condition_change=("clean", "pixel_u_p7"), max_examples=0)
    changed.add_frame(reference, candidate_frame(dict(reference), candidate_pred, "pixel_u_p7"))
    ok("pair_declared_condition_change", changed.result()["declared_condition_change"] == ["clean", "pixel_u_p7"])
    try:
        v3_pairing.PairAccumulator(max_examples=0).add_frame(
            reference, candidate_frame(dict(reference), candidate_pred, "pixel_u_p7"))
        undeclared_rejected = False
    except v3_pairing.PairingError:
        undeclared_rejected = True
    ok("pair_undeclared_condition_rejected", undeclared_rejected)

    # ---- 7. RGB precheck (pure, no files needed for the metadata checks)
    rgb_missing = rgb_head_precheck()
    ok("rgb_missing_pending", rgb_missing["status"] == "pending" and rgb_missing["executable"] is False
       and rgb_missing["claimed_metrics"] is None)
    rgb_bad_config = {"schema": "image_rgb_feature_variants_v1", "model": {"classes": 16, "name": "vit_large_patch14_dinov2"},
                      "data": {"camera": "CAM_BACK", "input_hw": [900, 1600]},
                      "labels": {"ignore": "-1 only"}, "protocol": {"loss": {"ignore_index": -1}}}
    rgb_bad = rgb_config_precheck(rgb_bad_config)
    ok("rgb_precheck_flags_mismatch", rgb_bad["compatible"] is False
       and any("class names" in reason for reason in rgb_bad["reasons"])
       and any("camera" in reason for reason in rgb_bad["reasons"])
       and any("input_hw" in reason for reason in rgb_bad["reasons"])
       and any("255" in reason for reason in rgb_bad["reasons"]))
    rgb_good_config = {"schema": "image_rgb_feature_variants_v1", "model": {"classes": 16, "name": "vit_large_patch14_dinov2",
                                                                         "class_names": list(CLASS_NAMES)},
                       "data": {"camera": "CAM_FRONT", "input_hw": [378, 672]},
                       "labels": {"ignore": "unlabelled -1; 255 also ignored"}, "protocol": {"loss": {"ignore_index": -1}}}
    rgb_good = rgb_config_precheck(rgb_good_config)
    ok("rgb_precheck_good_config", rgb_good["compatible"] is True and rgb_good["reasons"] == [])
    rgb_not_declared = dict(rgb_good_config)
    rgb_not_declared["model"] = {"classes": 16, "name": "vit_large_patch14_dinov2"}
    ok("rgb_precheck_undeclared_not_assumed", rgb_config_precheck(rgb_not_declared)["compatible"] is False)

    # ---- 8. strict report JSON + markdown generation
    def measured(section):
        return {"status": "measured", "reason": None, **section}

    probe_payload = {
        "schema": SCHEMA, "timestamp": "2026-01-01T00:00:00+00:00",
        "config": {"path": "synthetic_config.json", "variant": "D5", "gsrc_enabled": True, "sha256": "0" * 64},
        "protocol": {"schema": GSRC.PROTOCOL_SCHEMA, "class_names": list(CLASS_NAMES), "ignore_labels": list(IGNORE_LABELS)},
        "weight": {"path": None, "role": None, "loaded": False, "reason": "synthetic self-check"},
        "baseline": None,
        "rgb_head": rgb_missing,
        "run": {"device": "cpu", "cuda_available": False, "gpu_claimed": False, "dataset_frames": 1,
                "limit": 1, "ability_frames": 0, "benchmark_frames": 0, "subset": True,
                "subset_flags": {"sections_1_5": True, "ability": True, "benchmark": True},
                "full_val_claim": False},
        "frames_processed": {"sections_1_5": 1, "ability": 0, "benchmark": 0},
        "sections": {
            "1_feature_neighborhood": measured(res1),
            "2_independent_depth_support": measured(depth),
            "3_cell_oracle": measured(oracle),
            "4_yaw_displacement": measured(yaw_result),
            "5_search_window": measured(s5),
            "6_correction_ability": pending("synthetic self-check: no weight", subset=True),
            "7_forced_lambda_zero": pending("synthetic self-check: no weight", subset=True),
            "8_error_concentration": pending("synthetic self-check: no pairs"),
            "9_memory_throughput": pending("synthetic self-check: no GPU", device="cpu", gpu_claimed=False),
            "rgb_head": rgb_missing,
        },
        "coordinate_conventions": {
            "yaw": "V3 ego-z: R' = Rz(deg) @ R, camera centre fixed", "translation": "camera-x",
            "pixel_shifts": "378x672 network pixels", "feature_cell_px": 14, "feature_grid": [27, 48],
            "camera_order_note": "meta camera-indexed arrays are raw camera_names order; raw6 is canonical CAMERA_ORDER"},
        "methodology_notes": ["synthetic self-check"],
    }
    probe_payload["sections"]["9_memory_throughput"]["debug_nonfinite_removed"] = float("nan")
    text = strict_json_dumps(probe_payload)
    ok("json_strict_no_nan_tokens", "NaN" not in text and "Infinity" not in text)
    reloaded = json.loads(text)
    ok("json_roundtrip_sections", set(reloaded["sections"]) == {
        "1_feature_neighborhood", "2_independent_depth_support", "3_cell_oracle", "4_yaw_displacement",
        "5_search_window", "6_correction_ability", "7_forced_lambda_zero", "8_error_concentration",
        "9_memory_throughput", "rgb_head"})
    ok("json_nonfinite_is_none", reloaded["sections"]["9_memory_throughput"]["debug_nonfinite_removed"] is None)
    report = build_probe_report(reloaded)
    ok("report_has_sections", all(heading in report for heading in (
        "## 1. DINO", "## 2. 独立深度支持率", "## 3. 单元多数图", "## 4. 真实 yaw", "## 5. 搜索窗",
        "## 6. 人工水平", "## 7. 同权重强制", "## 8. 错误场景集中度", "## 9. GPU 显存与吞吐", "## RGB-head")))
    ok("report_labels", "测量 measured" in report and "待定 pending" in report
       and "full_val_claim=False" in report and "离线 oracle" in report)
    ok("report_contains_measured_numbers", "85.71%" in report)
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        probe_path = Path(directory) / "probe.json"
        report_path = Path(directory) / "probe_report.md"
        write_json_atomic(probe_path, reloaded)
        write_text_atomic(report_path, report)
        ok("json_file_roundtrip", json.loads(probe_path.read_text(encoding="utf-8"))["schema"] == SCHEMA)
        ok("report_file_written", report_path.read_text(encoding="utf-8") == report)

    if verbose:
        for name in passed:
            print(f"  ok  {name}")
    return passed


# ============================================================================ real-run plumbing (lazy imports)
def _gsrc_module(name):
    if __package__ in (None, ""):
        return importlib.import_module(f"experiments.alignment.gsrc.{name}")
    return importlib.import_module(f"{__package__}.{name}")


def _config_identity(config_path):
    path = Path(config_path).resolve()
    text = path.read_text(encoding="utf-8")
    protocol = json.loads(text)
    if not isinstance(protocol, dict):
        raise ValueError("config JSON must be an object")
    gsrc_raw = protocol.get("gsrc") if isinstance(protocol.get("gsrc"), dict) else {}
    v3 = protocol.get("v3") if isinstance(protocol.get("v3"), dict) else {}
    variant = str(gsrc_raw.get("variant", "B0"))
    enabled = bool(gsrc_raw.get("enabled", False)) and variant not in ("B0", "B0-J")
    identity = {
        "path": str(path), "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "id": protocol.get("id"), "schema": protocol.get("schema"),
        "variant": variant, "gsrc_enabled": enabled,
        "j_training": bool(gsrc_raw.get("j_training", False)),
        "v3_enabled": bool(v3.get("enabled", False)), "family": v3.get("family"),
        "run_id": v3.get("run_id"),
    }
    return identity, protocol


def _safe_builtin(value):
    """JSON-safe conversion that never fails a model build on an exotic metadata object."""
    try:
        return _to_builtin(value)
    except Exception as error:                           # pragma: no cover - defensive metadata path
        return {"unserializable": type(value).__name__, "error": str(error)}


def _weight_identity(path, role):
    if not path:
        return {"path": None, "role": None, "loaded": False, "reason": "no --weight given"}
    target = Path(path).resolve()
    identity = {"path": str(target), "role": role, "loaded": False}
    if not target.is_file():
        identity["reason"] = "weight file not found"
        return identity
    try:
        identity["sha256"] = sha256_file(target)
    except Exception as error:                          # pragma: no cover - filesystem error
        identity["sha256"] = None
        identity["sha256_error"] = str(error)
    identity["bytes"] = int(target.stat().st_size)
    return identity


def _missing_environment_sections(reason):
    """All sections pending with one explicit reason (no fabricated values)."""
    return {
        "1_feature_neighborhood": pending(reason, dino_only=True),
        "2_independent_depth_support": pending(reason),
        "3_cell_oracle": pending(reason),
        "4_yaw_displacement": pending(reason),
        "5_search_window": pending(reason),
        "6_correction_ability": pending(reason, subset=True),
        "7_forced_lambda_zero": pending(reason, subset=True),
        "8_error_concentration": pending(reason),
        "9_memory_throughput": pending(reason, device="cpu", gpu_claimed=False, conditions={}),
    }


def _inject_eval_fields(frame, meta):
    frame["original_views"] = meta["origin_legal_views"]
    frame["original_mask"] = meta["original"][1]
    frame["camera_names"] = meta["camera_names"]
    return frame


def _data_layer_zero_check(runtime, gsrc_data, clean_frame, index):
    """Build a second upstream dataset configured with stress yaw 0 deg and compare frame 0."""
    try:
        dataset_zero = runtime["build_dataset"](runtime["cfg"].data.test)
        view_zero = gsrc_data.configure_dataset(dataset_zero, condition="clean",
                                                stress={"kind": "yaw", "degrees": 0.0})
        item = next(iter(gsrc_data.iter_prepared(view_zero, [int(index)], prefetch_depth=0)))
        frame_zero = item["frame"]
        meta_zero = item.get("meta") or frame_zero.get("gsrc_meta")
        meta_clean = clean_frame["gsrc_meta"]
        meta_equal = {}
        for key in ("clean_uv", "raw6", "clean_cam_z", "clean_depth_min", "clean_depth_src",
                    "clean_intrinsics", "origin_coord", "origin_labels"):
            if key in meta_zero and key in meta_clean:
                meta_equal[key] = bool(np.array_equal(np.asarray(meta_zero[key]), np.asarray(meta_clean[key])))
        fragment_equal = {"fragments": int(len(clean_frame.get("fragment_list") or [])),
                          "same_fragment_count": len(clean_frame.get("fragment_list") or []) == len(frame_zero.get("fragment_list") or [])}
        import torch
        for position, (left, right) in enumerate(zip(clean_frame.get("fragment_list") or [],
                                                      frame_zero.get("fragment_list") or [])):
            if position > 0:                             # compare the first fragment tensor-by-tensor
                break
            for key in ("gsrc_cam_z", "gsrc_original_id", "gsrc_intrinsics", "gsrc_depth_min",
                        "gsrc_depth_src", "image_coord", "image_mask", "index", "coord", "segment"):
                if key in left and key in right:
                    a, b = left[key], right[key]
                    equal = bool(torch.equal(a, b)) if torch.is_tensor(a) and torch.is_tensor(b) \
                        else bool(np.array_equal(np.asarray(a), np.asarray(b)))
                    fragment_equal[key] = equal
        for key in ("segment", "origin_segment", "inverse"):
            if key in clean_frame and key in frame_zero:
                a, b = np.asarray(clean_frame[key]), np.asarray(frame_zero[key])
                fragment_equal[f"frame_{key}"] = bool(np.array_equal(a, b))
        # error indicators (absolute pixels / metres / raw ids) for any non-bitwise key
        exact = all(meta_equal.values()) and all(fragment_equal.values())
        return {"checked": True, "frame_token": str(clean_frame.get("name") or ""),
                "condition_clean_vs_stress_yaw0": {"clean": "clean", "zero": {"kind": "yaw", "degrees": 0.0}},
                "meta_bitwise_equal": meta_equal, "fragment_bitwise_equal": fragment_equal,
                "exact": bool(exact),
                "note": "second upstream dataset instance configured with explicit stress yaw 0 deg "
                        "(normalizes to the clean path); meta clean_* arrays and fragment tensors are compared bitwise"}
    except Exception as error:                          # best-effort; never blocks other sections
        return {"checked": False, "error": f"{type(error).__name__}: {error}"}


def _feature_frame(accumulator, encoder, frame, meta, device):
    """Run one frozen DINO forward on a frame's images and update section-1 histograms."""
    import torch
    gsrc_model = _gsrc_module("model")
    fragments = frame.get("fragment_list") or []
    images = None
    for fragment in fragments:
        if "image" in fragment:
            images = fragment["image"]
            break
    if images is None:
        raise RuntimeError("frame has no fragment image for DINO feature extraction")
    if images.dim() == 5:
        flat = images.reshape(-1, *images.shape[-3:])
    elif images.dim() == 4:
        flat = images
    else:
        raise ValueError(f"unexpected image tensor shape {tuple(images.shape)}")
    if int(flat.shape[0]) != int(GSRC.VIEWS):
        raise ValueError(f"DINO expects {GSRC.VIEWS} camera images, got {tuple(flat.shape)}")
    with torch.no_grad():
        output = encoder(flat.to(device))
    final_map = output[0] if isinstance(output, (tuple, list)) else output
    if not torch.is_tensor(final_map) or final_map.dim() != 4 or tuple(final_map.shape[1:]) != (
            int(GSRC.IMAGE_CHANNELS), FEATURE_GRID[0], FEATURE_GRID[1]):
        raise ValueError(f"unexpected DINO final map {tuple(final_map.shape) if torch.is_tensor(final_map) else type(final_map)}")
    value_map = final_map.reshape(1, int(GSRC.VIEWS), *final_map.shape[1:]).float()
    arrays = clean_meta_arrays(meta)
    raw6_raw = arrays["raw6_raw"]
    last_view = last_valid_view_raw(raw6_raw)
    rows = np.flatnonzero(last_view >= 0)
    accumulator.frames_processed += 1
    accumulator.note_points(int(arrays["n_raw"]), int(rows.size))
    if rows.size == 0:
        return
    views = last_view[rows]
    centre_uv = arrays["clean_uv"][rows, views]
    with torch.no_grad():
        centre_feats = gsrc_model._bilinear_from_pixels(
            value_map, torch.zeros(len(rows), dtype=torch.long, device=device),
            torch.as_tensor(views, dtype=torch.long, device=device),
            torch.as_tensor(centre_uv, dtype=torch.float32, device=device)).float().cpu().numpy()
        for radius in RADII_PX:
            for direction in FEATURE_DIRECTIONS:
                base_du, base_dv = FEATURE_DIRECTION_OFFSETS[direction]
                shifted, in_bounds = shifted_uv_in_bounds(centre_uv, base_du * radius, base_dv * radius, IMAGE_HW)
                accumulator.note_excluded(radius, direction, int((~in_bounds).sum()))
                if not bool(in_bounds.any()):
                    continue
                selected = np.flatnonzero(in_bounds)
                shifted_feats = gsrc_model._bilinear_from_pixels(
                    value_map, torch.zeros(len(selected), dtype=torch.long, device=device),
                    torch.as_tensor(views[selected], dtype=torch.long, device=device),
                    torch.as_tensor(shifted[selected], dtype=torch.float32, device=device)).float().cpu().numpy()
                l2, cosine, _ok = feature_difference(centre_feats[selected], shifted_feats)
                accumulator.add(radius, direction, l2, cosine)


def run_observation_sections(args, runtime, encoder=None, device=None, weight_loaded=False):
    """Sections 1-5: stream the clean test frames once; pure NumPy geometry + optional DINO."""
    gsrc_data = _gsrc_module("data")
    dataset = runtime["build_dataset"](runtime["cfg"].data.test)
    n_frames = int(len(dataset))
    n_process = n_frames if args.limit is None else max(0, min(int(args.limit), n_frames))
    indices = list(range(n_process))
    view = gsrc_data.configure_dataset(dataset, condition="clean", stress=None, raw_fetch=None)
    feature_acc = FeatureDiffAccumulator() if encoder is not None else None
    depth_acc = DepthSupportAccumulator()
    oracle_acc = CellOracleAccumulator()
    yaw_acc = YawDisplacementAccumulator()
    search_acc = SearchWindowAccumulator()
    zero_check = None
    started = time.perf_counter()
    for item in gsrc_data.iter_prepared(view, indices, prefetch_depth=0, raw_prefetch=None):
        frame = item["frame"]
        meta = item.get("meta") or frame.get("gsrc_meta")
        index = int(item["index"])
        if zero_check is None and meta is not None:
            zero_check = _data_layer_zero_check(runtime, gsrc_data, frame, index)
        depth_acc.add_frame(meta)
        oracle_acc.add_frame(meta)
        pose = gsrc_data.camera_pose(view, index)
        rotations, translations = pose["rotation"], pose["translation"]
        yaw_acc.add_frame(meta["origin_coord"], rotations, translations, meta["clean_intrinsics"], meta=meta)
        search_acc.add_frame(meta, rotations=rotations, translations=translations)
        if feature_acc is not None:
            _feature_frame(feature_acc, encoder, frame, meta, device)
    elapsed = time.perf_counter() - started
    n_done = int(depth_acc.frames_processed)
    sections = {}
    if feature_acc is not None:
        sections["1_feature_neighborhood"] = feature_acc.result(
            dino_only=True, weight_used=bool(weight_loaded),
            extra_notes=(f"frames processed: {feature_acc.frames_processed}/{n_frames}; "
                         "DINO forward ran on each frame's images for the clean condition.",))
        sections["1_feature_neighborhood"]["extraction_wall_seconds"] = float(elapsed)
        sections["1_feature_neighborhood"]["extraction_frames_per_s"] = (
            float(feature_acc.frames_processed) / elapsed if elapsed > 0 else None)
    else:
        sections["1_feature_neighborhood"] = pending(
            "frozen DINO feature extraction not executed: " + str(runtime.get("dino_unavailable_reason", "encoder unavailable")))
    sections["2_independent_depth_support"] = depth_acc.result()
    oracle_result = oracle_acc.result()
    search_result = search_acc.result()
    if int(oracle_result.get("labelled_origin_points_total") or 0) == 0:
        label_reason = ("semantic labels unavailable: none of the processed origin points carries a label in 0..15 "
                        "(all ignored -1/255); oracle cell-majority diagnostics are pending")
        sections["3_cell_oracle"] = pending(label_reason, oracle=True, offline_only=True, inference_use="forbidden")
        sections["5_search_window"] = pending(label_reason, oracle=True, offline_only=True, inference_use="forbidden")
    else:
        sections["3_cell_oracle"] = oracle_result
        sections["5_search_window"] = search_result
    yaw_result = yaw_acc.result(extra_zero=zero_check)
    sections["4_yaw_displacement"] = yaw_result
    return sections, {"frames_total": n_frames, "frames_processed_sections_1_5": n_done,
                      "observation_wall_seconds": float(elapsed)}, zero_check


def _install_dino_cache(model):
    """Single-frame cache around ``GsrsNetwork._image_maps`` (final map + MidKey mid maps)."""
    import torch
    network = getattr(model, "lab_gsrc", None)
    stats = {"enabled": False, "calls": 0, "hits": 0, "computations": 0, "misses": 0,
             "reason": None, "type": "probe_single_frame_image_maps_cache"}
    if network is None:
        stats["reason"] = "model has no GSRC network (B0 baseline); cache not applicable"
        return stats, None
    original = network._image_maps
    holder = {"value": None, "image": None, "shape": None, "dtype": None, "device": None, "stride": None}
    stats["enabled"] = True

    def cached(api, backbone, data):
        stats["calls"] += 1
        images = data.get("image")
        hit = (holder["value"] is not None and torch.is_tensor(images)
               and tuple(images.shape) == holder["shape"] and images.dtype == holder["dtype"]
               and images.device == holder["device"] and images.stride() == holder["stride"]
               and torch.equal(images, holder["image"]))
        if hit:
            stats["hits"] += 1
            network.last_maps_source = "probe_dino_cache_hit"
            return holder["value"]
        stats["misses"] += 1
        output = original(api, backbone, data)
        stats["computations"] += 1
        holder.update(value=output, image=images.detach().clone(), shape=tuple(images.shape),
                      dtype=images.dtype, device=images.device, stride=images.stride())
        return output

    network._image_maps = cached

    def restore():
        network._image_maps = original
        network.last_maps_source = "upstream_get_image_feat"
    return stats, restore


def _install_encoder_counter(model):
    stats = {"installed": False, "calls": 0, "target": None}
    encoder = getattr(getattr(model, "backbone", None), "img_enc", None)
    target = encoder if hasattr(encoder, "register_forward_hook") else getattr(encoder, "vit", None)
    if target is not None and hasattr(target, "register_forward_hook"):
        def hook(module, inputs, output):
            stats["calls"] += 1
        handle = target.register_forward_hook(hook)
        stats["installed"] = True
        stats["target"] = type(target).__name__
        stats["remove"] = handle.remove
    return stats


def _pair_frame(prediction, labels, *, scene_token, lidar_token, raw6, condition, data_version):
    return {
        "data_version": data_version, "scene_token": scene_token,
        "lidar_frame_token": lidar_token,
        "original_index": np.arange(len(labels), dtype=np.int64),
        "labels": labels, "prediction": prediction,
        "raw6": raw6, "condition": condition,
    }


def run_ability_sections(args, runtime, model_ctx, n_frames, scene_mapping, data_version, out_dir):
    """Sections 6/7/8: same-weight active vs forced-lambda-zero vs point-head pairs on a subset."""
    empty = {"pairs": None, "pair_files": {}, "clean_net": {}, "cache_stats": None}
    if not args.weight:
        reason = "no --weight given; same-weight correction ability / forced-lambda-zero / pair concentration need a trained GSRC weight"
        return {
            "6": pending(reason, subset=True, ability_frames=0),
            "7": pending(reason, subset=True, ability_frames=0),
            "8": pending(reason, subset=True, source="probe same-point pairs"),
            "cache_stats": None, "pair_files": {}, "files_written": [],
        }, empty
    if model_ctx is None:
        reason = "model could not be built: " + str(runtime.get("model_error") or "unknown error")
        return {
            "6": pending(reason, subset=True, ability_frames=0),
            "7": pending(reason, subset=True, ability_frames=0),
            "8": pending(reason, subset=True, source="probe same-point pairs"),
            "cache_stats": None, "pair_files": {}, "files_written": [],
        }, empty
    gsrc_enabled = bool(model_ctx.get("gsrc_enabled"))
    if not gsrc_enabled:
        reason = ("config disables GSRC (B0/B0-J baseline): no active visual aggregation, forced lambda=0 "
                  "counterfactual is not applicable and active-vs-forced pairs do not exist")
        return {
            "6": not_applicable(reason, subset=True, ability_frames=0),
            "7": not_applicable(reason, subset=True, ability_frames=0),
            "8": not_applicable("no GSRC pairs: baseline config (B0/B0-J) has no lambda/active path", subset=True),
            "cache_stats": None, "pair_files": {}, "files_written": [],
        }, empty
    device = model_ctx["device"]
    if getattr(device, "type", str(device)) != "cuda":
        reason = "CUDA unavailable / model on CPU: same-weight counterfactual forward not attempted"
        return {
            "6": pending(reason, subset=True, ability_frames=0),
            "7": pending(reason, subset=True, ability_frames=0),
            "8": pending(reason, subset=True),
            "cache_stats": None, "pair_files": {}, "files_written": [],
        }, empty
    import torch
    gsrc_data = _gsrc_module("data")
    gsrc_evaluate = _gsrc_module("evaluate")
    from v3 import pairing as v3_pairing
    model = model_ctx["model"]
    network = model_ctx["gsrc_network"]
    ability_frames = int(args.ability_frames)
    if ability_frames <= 0:
        reason = "--ability-frames must be positive"
        return ({"6": pending(reason, subset=True), "7": pending(reason, subset=True),
                 "8": pending(reason), "cache_stats": None, "pair_files": {}, "files_written": []}, empty)
    n_ability = min(ability_frames, int(n_frames))
    indices = list(range(n_ability))
    views, iterators = {}, {}
    for condition in PAIR_CONDITIONS:
        dataset = runtime["build_dataset"](runtime["cfg"].data.test)
        views[condition] = gsrc_data.configure_dataset(
            dataset, condition=condition, stress=GSRC.CONDITION_SPECS[condition]["stress"], raw_fetch=None)
        iterators[condition] = gsrc_data.iter_prepared(views[condition], indices, prefetch_depth=0, raw_prefetch=None)
    accumulators = {ref: {condition: v3_pairing.PairAccumulator(declared_condition_change=None, max_examples=0)
                          for condition in PAIR_CONDITIONS}
                    for ref in ("forced_center", "point_head")}
    confusions = {condition: {name: np.zeros((CLASSES, CLASSES), dtype=np.int64)
                              for name in ("active", "forced", "point_head")} for condition in PAIR_CONDITIONS}
    predicted_counts = {condition: {name: np.zeros(CLASSES, dtype=np.int64)
                                    for name in ("active", "forced", "point_head")} for condition in PAIR_CONDITIONS}
    changed_counts = {condition: {"active_vs_forced": 0, "active_vs_point_head": 0} for condition in PAIR_CONDITIONS}
    frame_tokens = []
    cache_stats, restore_cache = _install_dino_cache(model) if args.dino_cache else ({"enabled": False, "calls": 0, "hits": 0,
                                                                                      "computations": 0, "misses": 0,
                                                                                      "reason": "not requested"}, None)
    encoder_counter = _install_encoder_counter(model)
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            for ordinal in range(n_ability):
                items = {condition: next(iterators[condition]) for condition in PAIR_CONDITIONS}
                for condition in PAIR_CONDITIONS:
                    item = items[condition]
                    frame = item["frame"]
                    meta = item.get("meta") or frame.get("gsrc_meta")
                    _inject_eval_fields(frame, meta)
                    token = str(frame.get("name") or item["token"])
                    scene_token = str(scene_mapping.get(token, token))
                    if condition == "clean":
                        frame_tokens.append(token)
                    network.force_lambda_zero = False
                    active_out = gsrc_evaluate.frame_outputs(
                        model, frame, device, skip_vision=False, collect_stats=False,
                        camera_names=meta["camera_names"], return_probabilities=False)
                    network.force_lambda_zero = True
                    forced_out = gsrc_evaluate.frame_outputs(
                        model, frame, device, skip_vision=False, collect_stats=False,
                        camera_names=meta["camera_names"], return_probabilities=False)
                    network.force_lambda_zero = False
                    active = np.asarray(active_out["fused_argmax"], dtype=np.int64).reshape(-1)
                    forced = np.asarray(forced_out["fused_argmax"], dtype=np.int64).reshape(-1)
                    point_head = np.asarray(active_out["point_argmax"], dtype=np.int64).reshape(-1)
                    labels = np.asarray(active_out["labels"], dtype=np.int64).reshape(-1)
                    if not (len(active) == len(forced) == len(point_head) == len(labels)):
                        raise ValueError("active/forced/point_head/labels length mismatch")
                    if not np.array_equal(labels, np.asarray(forced_out["labels"], dtype=np.int64).reshape(-1)):
                        raise ValueError("labels differ between active and forced forwards")
                    if not np.array_equal(labels, np.asarray(meta["origin_labels"], dtype=np.int64).reshape(-1)):
                        raise ValueError("frame_outputs labels differ from meta origin_labels")
                    raw6 = np.asarray(meta["raw6"], dtype=bool)
                    if raw6.shape != (len(labels), int(GSRC.VIEWS)):
                        raise ValueError(f"raw6 shape {raw6.shape} disagrees with {len(labels)} origins")
                    identity = {"scene_token": scene_token, "lidar_token": token, "raw6": raw6,
                                "condition": condition, "data_version": data_version}
                    accumulators["forced_center"][condition].add_frame(
                        _pair_frame(forced, labels, **identity), _pair_frame(active, labels, **identity))
                    accumulators["point_head"][condition].add_frame(
                        _pair_frame(point_head, labels, **identity), _pair_frame(active, labels, **identity))
                    valid = (labels >= 0) & (labels < CLASSES)
                    for name, prediction in (("active", active), ("forced", forced), ("point_head", point_head)):
                        confusions[condition][name] += v3_pairing.matrix_from_predictions(prediction, labels)
                        if bool(valid.any()):
                            predicted_counts[condition][name] += np.bincount(
                                prediction[valid], minlength=CLASSES).astype(np.int64)
                    changed_counts[condition]["active_vs_forced"] += int((active[valid] != forced[valid]).sum())
                    changed_counts[condition]["active_vs_point_head"] += int((active[valid] != point_head[valid]).sum())
    finally:
        try:
            network.force_lambda_zero = False
        except Exception:
            pass
        if restore_cache is not None:
            restore_cache()
        if encoder_counter.get("remove") is not None:
            encoder_counter["remove"]()
    elapsed = time.perf_counter() - started
    encoder_calls = int(encoder_counter["calls"]) if encoder_counter.get("installed") else None
    cache_stats = dict(cache_stats)
    cache_stats["encoder_calls"] = encoder_calls
    cache_stats["encoder_hook_installed"] = bool(encoder_counter.get("installed"))

    pair_results = {ref: {condition: accumulators[ref][condition].result() for condition in PAIR_CONDITIONS}
                    for ref in ("forced_center", "point_head")}
    summaries = {ref: {} for ref in ("forced_center", "point_head")}
    clean_net = {}
    for ref in ("forced_center", "point_head"):
        clean_net[ref] = int(pair_results[ref]["clean"]["counts"]["net"])
    for ref in ("forced_center", "point_head"):
        reference_name = "forced_center" if ref == "forced_center" else "point_head"
        for condition in PAIR_CONDITIONS:
            summaries[ref][condition] = compact_pair_result(
                pair_results[ref][condition], reference=reference_name, candidate="active",
                condition=condition,
                clean_net=(None if condition == "clean" else clean_net[ref]))
    predicted_block = {}
    for condition in PAIR_CONDITIONS:
        predicted_block[condition] = {
            "active": [int(v) for v in predicted_counts[condition]["active"]],
            "forced": [int(v) for v in predicted_counts[condition]["forced"]],
            "point_head": [int(v) for v in predicted_counts[condition]["point_head"]],
            "changed_active_vs_forced": int(changed_counts[condition]["active_vs_forced"]),
            "changed_active_vs_point_head": int(changed_counts[condition]["active_vs_point_head"]),
        }
    pair_meta = {"subset": True, "ability_frames": n_ability, "dataset_frames": int(n_frames),
                 "frames": frame_tokens,
                 "weight": {"path": model_ctx["weight_identity"]["path"], "role": model_ctx["weight_identity"]["role"],
                            "sha256": model_ctx["weight_identity"].get("sha256")},
                 "config": {"path": runtime["config_identity"]["path"], "sha256": runtime["config_identity"]["sha256"],
                            "variant": runtime["config_identity"]["variant"]},
                 "candidate": "active", "declared_condition_change": None,
                 "timing": {"wall_seconds": float(elapsed), "frames": n_ability,
                            "wall_ms_per_frame": (1000.0 * elapsed / n_ability if n_ability else None),
                            "dino_cache": cache_stats}}
    pair_files = {}
    for ref, filename in (("forced_center", "pairs_active_vs_forced_center.json"),
                          ("point_head", "pairs_active_vs_point_head.json")):
        payload = {
            "schema": "gsrc_pair_file_v1", "pair_schema": v3_pairing.SCHEMA,
            "reference": ref, "candidate": "active",
            **pair_meta,
            "conditions": pair_results[ref],
            "summaries": summaries[ref],
            "predicted_counts": predicted_block,
        }
        pair_files[filename] = payload

    # ---- section 6
    section6 = {
        "status": "measured", "subset": True,
        "subset_note": "deterministic probe subset (first ability_frames frames); NOT a formal full-validation score",
        "ability_frames": int(n_ability), "dataset_frames": int(n_frames),
        "conditions_evaluated": list(PAIR_CONDITIONS),
        "pair_method": "same_point_predictions (v3.pairing.PairAccumulator); reference first, candidate=active",
        "weight": pair_meta["weight"], "config": pair_meta["config"],
        "vs_forced_center": summaries["forced_center"],
        "vs_point_head": summaries["point_head"],
        "clean_reference_net": {"forced_center": clean_net["forced_center"], "point_head": clean_net["point_head"]},
        "delta_net_vs_clean": {
            ref: {condition: (None if condition == "clean" else int(summaries[ref][condition]["net"]) - clean_net[ref])
                  for condition in PAIR_CONDITIONS} for ref in ("forced_center", "point_head")},
        "predicted_counts": predicted_block,
        "dino_cache_stats": cache_stats,
        "pair_files": {ref: filename for ref, filename in (
            ("forced_center", "pairs_active_vs_forced_center.json"),
            ("point_head", "pairs_active_vs_point_head.json"))},
        "timing": pair_meta["timing"],
    }

    # ---- section 7
    counterfactual = {}
    for condition in PAIR_CONDITIONS:
        active_miou = float(v3_pairing.matrix_metrics(confusions[condition]["active"])["miou_pct"])
        forced_miou = float(v3_pairing.matrix_metrics(confusions[condition]["forced"])["miou_pct"])
        point_miou = float(v3_pairing.matrix_metrics(confusions[condition]["point_head"])["miou_pct"])
        four = summaries["forced_center"][condition]
        four_keys = {key: int(four[key]) for key in ("cc", "wc", "cw", "ww", "valid", "net", "net_rate",
                                                      "rescue_rate", "harm_rate")}
        counterfactual[condition] = {
            "active_miou_pct": active_miou,
            "forced_miou_pct": forced_miou,
            "point_head_miou_pct": point_miou,
            "active_minus_forced_miou_pp": active_miou - forced_miou,
            "active_minus_point_head_miou_pp": active_miou - point_miou,
            "active_vs_forced": four_keys,
            "active_vs_forced_net_rate": four["net_rate"],
            "active_vs_forced_regions": {name: {key: int(block[key]) for key in ("cc", "wc", "cw", "ww", "valid", "net")}
                                         for name, block in four["regions"].items()},
            "predicted_points": {"served": int(confusions[condition]["active"].sum()),
                                 "labelled": int(sum(predicted_block[condition]["active"]))},
        }
    section7 = {
        "status": "measured", "subset": True, "ability_frames": int(n_ability),
        "counterfactual": "same weights, same frames; model.lab_gsrc.force_lambda_zero=True sets lambda=0 so "
                          "f_corr=center_value (active candidates disabled, correction head still applied); "
                          "no parameter/state_dict change",
        "subset_note": "probe subset only; mIoU is descriptive on these frames, not a formal full-validation score",
        "conditions_evaluated": list(PAIR_CONDITIONS),
        "conditions": counterfactual,
        "four_cell_reference": "active is the candidate; forced lambda=0 is the reference for active_vs_forced",
    }

    # ---- section 8
    by_condition = {}
    for condition in PAIR_CONDITIONS:
        by_condition[condition] = {
            "vs_forced_center": error_concentration(pair_results["forced_center"][condition]),
            "vs_point_head": error_concentration(pair_results["point_head"][condition]),
        }
    section8 = {
        "status": "measured", "subset": True, "ability_frames": int(n_ability),
        "source": "probe same-point pairs (PairAccumulator scenes/partitions); never confusion matrices",
        "conditions_evaluated": list(PAIR_CONDITIONS),
        "by_condition": by_condition,
        "distance": {"status": "not_available",
                     "reason": "PairAccumulator exposes all/front/other/outside/overlap slots only; "
                               "distance-band error concentration is not inferred from confusion matrices"},
    }
    return {
        "6": section6, "7": section7, "8": section8,
        "cache_stats": cache_stats, "pair_files": pair_files,
        "files_written": ["pairs_active_vs_forced_center.json", "pairs_active_vs_point_head.json"],
    }, {"pairs": pair_results, "summaries": summaries, "clean_net": clean_net, "cache_stats": cache_stats}


def _benchmark_one_model(runtime, args, model, device, n_frames, conditions, encoder_counter=None):
    """Warmup + CUDA-event timing + peak memory per fixed condition for one built model."""
    import torch
    gsrc_data = _gsrc_module("data")
    gsrc_evaluate = _gsrc_module("evaluate")
    rows = {}
    dataset_probe = runtime["build_dataset"](runtime["cfg"].data.test)
    n_frames = min(int(n_frames), int(len(dataset_probe)))
    del dataset_probe
    for condition in conditions:
        dataset = runtime["build_dataset"](runtime["cfg"].data.test)
        view = gsrc_data.configure_dataset(
            dataset, condition=condition, stress=GSRC.CONDITION_SPECS[condition]["stress"], raw_fetch=None)
        warmup = min(int(args.benchmark_warmup), n_frames)
        timed = min(int(args.benchmark_frames), max(0, n_frames - warmup))
        if timed <= 0:
            warmup, timed = 0, min(int(args.benchmark_frames), n_frames)
        warm_indices = list(range(warmup))
        timed_indices = list(range(warmup, warmup + timed))

        def run_frame(item):
            frame = item["frame"]
            meta = item.get("meta") or frame.get("gsrc_meta")
            _inject_eval_fields(frame, meta)
            fragments = frame.get("fragment_list") or []
            gsrc_evaluate.frame_outputs(model, frame, device, skip_vision=False, collect_stats=False,
                                        camera_names=meta["camera_names"], return_probabilities=False)
            rows_points = int(sum(int(np.asarray(frag["coord"]).shape[0]) for frag in fragments))
            return len(fragments), rows_points, int(len(meta["origin_coord"]))

        torch.cuda.synchronize()
        with torch.inference_mode():
            for item in gsrc_data.iter_prepared(view, warm_indices, prefetch_depth=0, raw_prefetch=None):
                run_frame(item)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            dino_before = int(encoder_counter["calls"]) if encoder_counter and encoder_counter.get("installed") else 0
            events, wall_ms = [], []
            fragments_total = points_total = origins_total = 0
            for item in gsrc_data.iter_prepared(view, timed_indices, prefetch_depth=0, raw_prefetch=None):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                wall_started = time.perf_counter()
                start.record()
                fragments, points, origins = run_frame(item)
                end.record()
                wall_ms.append(1000.0 * (time.perf_counter() - wall_started))
                events.append((start, end))
                fragments_total += fragments
                points_total += points
                origins_total += origins
            torch.cuda.synchronize()
            event_ms = [float(start.elapsed_time(end)) for start, end in events]
            peak_alloc = int(torch.cuda.max_memory_allocated())
            peak_reserved = int(torch.cuda.max_memory_reserved())
            dino_calls = (int(encoder_counter["calls"]) - dino_before) if encoder_counter and encoder_counter.get("installed") else None
        if event_ms:
            event_array = np.asarray(event_ms, dtype=np.float64)
            wall_array = np.asarray(wall_ms, dtype=np.float64)
            rows[condition] = {
                "condition": condition, "warmup_frames": int(warmup), "timed_frames": int(timed),
                "frames_per_s": float(1000.0 / event_array.mean()) if event_array.mean() > 0 else None,
                "mean_ms": float(event_array.mean()),
                "p50_ms": float(np.percentile(event_array, 50)),
                "p95_ms": float(np.percentile(event_array, 95)),
                "max_ms": float(event_array.max()),
                "wall_ms_per_frame_mean": float(wall_array.mean()),
                "event_ms_all": [float(v) for v in event_ms],
                "peak_allocated_bytes": peak_alloc, "peak_reserved_bytes": peak_reserved,
                "fragments": int(fragments_total), "points": int(points_total),
                "origin_points": int(origins_total),
                "dino_encoder_calls": dino_calls,
                "dino_calls_per_frame": (float(dino_calls) / timed if dino_calls is not None and timed else None),
                "timing_note": "CUDA events wrap one evaluate.frame_outputs call per frame (all fragments + H2D/D2H "
                               "assembly); peak memory reset before the timed loop at this fixed condition",
            }
        else:
            rows[condition] = {"condition": condition, "warmup_frames": int(warmup), "timed_frames": 0,
                               "frames_per_s": None, "mean_ms": None, "p50_ms": None, "p95_ms": None,
                               "max_ms": None, "peak_allocated_bytes": None, "peak_reserved_bytes": None,
                               "fragments": 0, "points": 0, "origin_points": 0,
                               "dino_encoder_calls": None, "dino_calls_per_frame": None}
    return rows


def run_benchmark_section(args, runtime, model_ctx, baseline_ctx, n_frames, ability_cache_stats, observation):
    """Section 9: GPU memory & throughput (pending with device=cpu when CUDA is unavailable)."""
    import torch
    device = runtime.get("device")
    cuda = bool(runtime.get("cuda_available"))
    base = {"device": str(device) if device is not None else "cpu", "cuda_available": cuda,
            "gpu_claimed": bool(cuda), "warmup_frames": int(args.benchmark_warmup),
            "benchmark_frames_requested": int(args.benchmark_frames),
            "dino_cache": bool(args.dino_cache), "conditions": {},
            "cache": ability_cache_stats}
    baseline_block = None
    if args.baseline_weight or args.baseline_config:
        if baseline_ctx is None:
            baseline_block = pending("baseline model not built: " + str(runtime.get("baseline_error") or "unavailable"))
        elif not cuda:
            baseline_block = pending("CUDA unavailable; baseline benchmark not run", device="cpu", gpu_claimed=False)
        else:
            baseline_block = None
    if not cuda:
        payload = pending("CUDA unavailable: GPU throughput/memory not measured; device=cpu, gpu_claimed=false, "
                          "all GPU figures null", **base)
        payload["baseline"] = baseline_block or not_applicable("no baseline requested")
        payload["dino_only_observation"] = observation
        return payload
    if not args.weight:
        payload = pending("no --weight given: GSRC model throughput/memory requires a trained weight; "
                          "DINO-only extraction timing is recorded under dino_only_observation",
                          **base)
        payload["dino_only_observation"] = observation
        if baseline_ctx is not None:
            enabled = _install_encoder_counter(baseline_ctx["model"])
            try:
                with torch.inference_mode():
                    baseline_block = {"status": "measured", "role": baseline_ctx["weight_identity"].get("role"),
                                      "conditions": _benchmark_one_model(
                                          runtime, args, baseline_ctx["model"], baseline_ctx["device"],
                                          n_frames, ("clean",), encoder_counter=enabled)}
            finally:
                if enabled.get("remove") is not None:
                    enabled["remove"]()
            payload["baseline"] = baseline_block
        else:
            payload["baseline"] = baseline_block or not_applicable("no baseline requested")
        return payload
    if model_ctx is None:
        payload = pending("model could not be built: " + str(runtime.get("model_error") or "unknown error"), **base)
        payload["baseline"] = baseline_block or not_applicable("no baseline requested")
        return payload
    encoder_counter = _install_encoder_counter(model_ctx["model"])
    try:
        with torch.inference_mode():
            rows = _benchmark_one_model(runtime, args, model_ctx["model"], model_ctx["device"],
                                        n_frames, PAIR_CONDITIONS, encoder_counter=encoder_counter)
    finally:
        if encoder_counter.get("remove") is not None:
            encoder_counter["remove"]()
    timed_per_condition = [int(row.get("timed_frames") or 0) for row in rows.values()]
    formal = bool(cuda and args.limit is None and args.benchmark_frames >= 500
                  and int(n_frames) == int(GSRC.VALIDATION_FRAMES)
                  and all(count >= min(500, int(n_frames)) for count in timed_per_condition))
    payload = {
        "status": "measured", **base,
        "conditions": rows,
        "timed_frames_per_condition": int(min(timed_per_condition) if timed_per_condition else 0),
        "total_timed_frames": int(sum(timed_per_condition)),
        "formal_benchmark": formal,
        "subset": not formal,
        "benchmark_note": ("formal throughput benchmark (>=500 timed frames per condition, full 6019-frame dataset, "
                           "no --limit)" if formal else
                           "DEBUG/SUBSET benchmark: fewer than 500 timed frames per condition, --limit subset or "
                           "short dataset; not a formal benchmark"),
        "device": str(model_ctx["device"]), "gpu_claimed": True,
        "cache": ability_cache_stats,
        "cache_note": "--dino-cache applies to the ability/counterfactual loop (sections 6/7); benchmark times each "
                      "fixed condition independently with its own DINO forward per frame",
        "baseline": baseline_block or (not_applicable("no --baseline-weight/--baseline-config given")),
    }
    if baseline_ctx is not None:
        enabled = _install_encoder_counter(baseline_ctx["model"])
        try:
            with torch.inference_mode():
                baseline_rows = _benchmark_one_model(runtime, args, baseline_ctx["model"],
                                                     baseline_ctx["device"], n_frames, ("clean",),
                                                     encoder_counter=enabled)
        finally:
            if enabled.get("remove") is not None:
                enabled["remove"]()
        payload["baseline"] = {"status": "measured", "role": baseline_ctx["weight_identity"].get("role"),
                               "role_note": "baseline role chosen to validate the given weight payload",
                               "conditions": baseline_rows,
                               "note": "B0 baseline throughput/memory reference only; no pairs/counterfactual"}
    return payload


def _prepare_real_runtime(args, out_dir):
    """Lazy environment setup: paths, protocol, upstream config, CUDA device."""
    import torch
    f05a_dir = EXPERIMENTS_DIR / "fusion" / "point_independent_correction"
    base_dir = EXPERIMENTS_DIR / "fusion" / "_ditr_base"
    for path in (str(f05a_dir), str(base_dir), str(REPO_ROOT)):
        if path not in sys.path:
            sys.path.append(path)
    from experiments.fusion._ditr_base import paths as paths_module
    from experiments.fusion._ditr_base import setup as setup_mod
    from experiments.fusion._ditr_base import record as record_mod
    config_identity, protocol = _config_identity(args.config)
    paths = paths_module.load(str(Path(args.paths).resolve()))
    provenance = paths_module.enter_upstream(paths)
    cuda_available = bool(torch.cuda.is_available())
    device = torch.device("cuda") if cuda_available else torch.device("cpu")
    if cuda_available:
        torch.cuda.set_device(0)
    runtime = {
        "config_identity": config_identity, "protocol": protocol, "paths": paths,
        "provenance": provenance, "cuda_available": cuda_available, "device": device,
        "paths_module": paths_module, "setup_mod": setup_mod, "record_mod": record_mod,
        "build_dataset": None, "cfg": None,
    }
    return runtime


def _build_dino_only_runtime(runtime, out_dir):
    """Build the upstream model (DINO + point backbone) without any trained weight."""
    import torch
    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed
    gsrc_model = _gsrc_module("model")
    protocol = runtime["protocol"]
    cfg, audit = runtime["setup_mod"].build_config(runtime["paths"], protocol, str(out_dir / "model"), evaluate=True)
    cfg.data.test.test_cfg.aug_transform = [[]]
    cfg = default_setup(cfg)
    set_seed(int((protocol.get("protocol") or {}).get("seed", 0)))
    cfg.data.test.test_cfg.aug_transform = [[]]
    runtime["cfg"] = cfg
    runtime["build_dataset"] = build_dataset
    runtime["audit"] = audit
    return cfg


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="GSRC-Probe: zero-training mechanism diagnostics + optional same-weight counterfactual/throughput",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", help="paths.local.json (ditr_root/config/data_root/hf_cache/info)")
    parser.add_argument("--config", help="GSRC effective config JSON (v3.enabled=true, family=gsrc)")
    parser.add_argument("--out", help="new output directory for probe.json / probe_report.md / pair files")
    parser.add_argument("--gpu", choices=("0", "1"), default="0", help="physical GPU id (default 0)")
    parser.add_argument("--weight", help="trained GSRC weight (model_last.pth / model_best.pth)")
    parser.add_argument("--weight-role", choices=("last", "best"), help="required with --weight: last|best")
    parser.add_argument("--baseline-weight", help="optional B0 baseline weight (throughput/memory reference only)")
    parser.add_argument("--baseline-config", help="optional B0 baseline config (must pair with --baseline-weight)")
    parser.add_argument("--rgb-weight", help="optional RGB-head weight (precheck only)")
    parser.add_argument("--rgb-config", help="optional RGB-head config (precheck only)")
    parser.add_argument("--limit", type=int, default=None,
                        help="process only the first N frames for sections 1-5 (marks subset=true)")
    parser.add_argument("--ability-frames", type=int, default=DEFAULT_ABILITY_FRAMES,
                        help="deterministic probe subset size for sections 6/7/8 (default 150; always subset)")
    parser.add_argument("--benchmark-warmup", type=int, default=DEFAULT_BENCHMARK_WARMUP,
                        help="warmup frames per condition (default 50)")
    parser.add_argument("--benchmark-frames", type=int, default=DEFAULT_BENCHMARK_FRAMES,
                        help="timed frames per condition (default 500; <500 marks debug/subset)")
    parser.add_argument("--dino-cache", action="store_true",
                        help="single-frame DINO final/mid map cache across conditions and active/forced forwards")
    parser.add_argument("--self-check", action="store_true", help="CPU-only synthetic self-check (no data/GPU)")
    parser.add_argument("--allow-subset", action="store_true",
                        help="allow a dataset shorter than the protocol validation frame count")
    return parser.parse_args(argv)


def _protocol_summary(protocol, config_identity):
    v3 = protocol.get("v3") if isinstance(protocol.get("v3"), dict) else {}
    return {
        "name": GSRC.SERIES, "schema": GSRC.PROTOCOL_SCHEMA,
        "protocol_json_schema": GSRC.PROTOCOL_SCHEMA,
        "class_names": list(CLASS_NAMES), "ignore_labels": list(IGNORE_LABELS),
        "views": int(GSRC.VIEWS), "camera_order": list(GSRC.CAMERA_ORDER),
        "image_hw": list(IMAGE_HW), "patch_size": PATCH_PX, "feature_grid": list(FEATURE_GRID),
        "validation_frames": int(GSRC.VALIDATION_FRAMES), "validation_scenes": int(GSRC.VALIDATION_SCENES),
        "config_schema": protocol.get("schema"), "config_id": protocol.get("id"),
        "v3_enabled": config_identity["v3_enabled"], "family": v3.get("family"),
        "run_id": v3.get("run_id"), "variant": config_identity["variant"],
        "focus_classes": list(FOCUS_CLASS_NAMES), "search_conditions": list(SEARCH_CONDITIONS),
        "pair_conditions": list(PAIR_CONDITIONS),
    }


def _coordinate_conventions():
    return {
        "ego_frame": "raw origin_coord = upstream lidar/ego XYZ (float32); camera-to-ego pose (R,t): x_ego = R @ x_cam + t",
        "yaw": "V3 ego-z convention: R' = Rz(degrees) @ R about ego +z (up), camera centre fixed; "
               "x_cam' = R'^T (x_ego - t); positive yaw turns the camera toward ego +y and moves fixed "
               "points toward +u (right). Same as geometry.perturb_project / v3.conditions.stress.project_ego_points.",
        "translation": "camera-x lateral shift (not measured by the probe sections; recorded for completeness)",
        "pixel_shifts": "378x672 network-input pixels: u right, v down; +7 px moves the projection toward +u/+v; "
                        "half-open in-bounds rule 0<=u<672, 0<=v<378",
        "feature_cell": "14x14 input pixels; cell(row,col) = (floor(v/14), floor(u/14)); grid 27x48; "
                        "DINO readout at x=(u+0.5)/14-0.5 (align_corners=False equivalent, border replication)",
        "camera_order": "gsrc_meta camera-indexed arrays (clean_uv/clean_cam_z/clean_intrinsics/clean_depth_*/"
                        "image_coord) follow the raw camera_names order; raw6 / clean_raw6 / origin_legal_views "
                        "are canonical protocol.CAMERA_ORDER. The probe maps raw6 back to raw order; the "
                        "'last valid clean raw view' is the highest raw column index with a clean valid projection.",
        "yaw_probe_projection": "geometry.perturb_project(origin_coord, R_cam, t_cam, K3_network, (378,672)) with "
                                "K3 built from meta.clean_intrinsics [fx,fy,cx,cy]; differs from the data-layer "
                                "native-K projection followed by resize by float32 K_net rounding (~1e-4 px).",
        "depth_support": "clean_uv centre pixel; 3x3 network-pixel window in the Top-2 depth maps built from all raw "
                         "returns in raw camera order; query raw return excluded by original id.",
    }


def _run_real(args, out_dir, config_identity, protocol, weight_id, rgb_section, baseline_weight_id):
    """Execute the real-data probe; every stage is isolated so a missing component stays pending."""
    manual = {
        "device": "cpu", "cuda_available": False, "gpu_claimed": False,
        "frames_total": None, "observation": None, "model_ctx": None, "baseline_ctx": None,
    }
    sections = {}
    runtime = None
    env_error = None
    try:
        runtime = _prepare_real_runtime(args, out_dir)
    except BaseException as error:                       # noqa: BLE001 - reported as pending reason
        env_error = f"{type(error).__name__}: {error}"
    if runtime is None:
        reason = f"real data/pointcept environment unavailable: {env_error}"
        sections.update(_missing_environment_sections(reason))
        sections["rgb_head"] = rgb_section
        return {
            "sections": sections, "frames_processed": {"sections_1_5": 0, "ability": 0, "benchmark": 0},
            "run": {"device": "cpu", "cuda_available": False, "gpu_claimed": False, "dataset_frames": None,
                    "env_error": env_error},
            "pair_files": {}, "files_written": [],
        }
    import torch
    cuda = bool(runtime["cuda_available"])
    device = runtime["device"]
    manual["device"] = str(device)
    manual["cuda_available"] = cuda
    manual["gpu_claimed"] = cuda
    protocol_v3 = protocol.get("v3") or {}
    gsrc_target = bool(config_identity["gsrc_enabled"])
    model_ctx = None
    encoder = None
    dino_reason = None
    # ---- model build: weight path via evaluate.build_eval_model; DINO-only path without weight
    if args.weight and cuda and not config_identity["v3_enabled"]:
        runtime["model_error"] = ("config is not a GSRC effective config (v3.enabled != true); "
                                  "weight validation/pairing requires an effective config generated by configgen")
    elif args.weight and not cuda:
        dino_reason = "CUDA unavailable: weight model build / DINO extraction on CPU not attempted"
    elif args.weight and cuda:
        try:
            gsrc_evaluate = _gsrc_module("evaluate")
            built = gsrc_evaluate.build_eval_model(
                protocol, runtime["paths"], str(out_dir / "_model"), str(Path(args.weight).resolve()),
                weight_role=args.weight_role, device=device)
            runtime["cfg"] = built["cfg"]
            from pointcept.datasets import build_dataset
            runtime["build_dataset"] = build_dataset
            model_ctx = {
                "model": built["model"], "device": built["device"],
                "gsrc_enabled": bool(built.get("gsrc_enabled")),
                "gsrc_network": built.get("gsrc_network"),
                "gsrc_describe": _safe_builtin(built.get("gsrc_describe")),
                "weight_meta": _safe_builtin(built.get("weight_meta")),
                "weight_identity": weight_id,
            }
            weight_id["loaded"] = True
            weight_id["meta"] = _safe_builtin(built.get("weight_meta"))
            weight_id["gsrc_enabled_in_model"] = bool(built.get("gsrc_enabled"))
            weight_id["gsrc_describe"] = _safe_builtin(built.get("gsrc_describe"))
            encoder = built["model"].backbone.img_enc
        except BaseException as error:                   # noqa: BLE001
            runtime["model_error"] = f"{type(error).__name__}: {error}"
    if runtime["cfg"] is None:
        try:
            _build_dino_only_runtime(runtime, out_dir)
        except BaseException as error:                   # noqa: BLE001
            reason = f"data/upstream config build failed: {type(error).__name__}: {error}"
            sections.update(_missing_environment_sections(reason))
            sections["rgb_head"] = rgb_section
            return {
                "sections": sections, "frames_processed": {"sections_1_5": 0, "ability": 0, "benchmark": 0},
                "run": {"device": str(device), "cuda_available": cuda, "gpu_claimed": cuda,
                        "dataset_frames": None, "env_error": reason},
                "pair_files": {}, "files_written": [],
            }
    if encoder is None and cuda and model_ctx is None:
        try:
            from pointcept.models import build_model
            gsrc_model = _gsrc_module("model")
            model = build_model(runtime["cfg"].model)
            gsrc_model.f05a.freeze_vision(model)
            model.to(device).eval()
            encoder = model.backbone.img_enc
            manual["dino_only_model"] = True
        except BaseException as error:                   # noqa: BLE001
            dino_reason = f"DINO-only model build failed: {type(error).__name__}: {error}"
    if encoder is None:
        dino_reason = dino_reason or runtime.get("model_error") or "encoder unavailable"
        runtime["dino_unavailable_reason"] = dino_reason
    # ---- sections 1-5
    obs = {"frames_total": None, "frames_processed_sections_1_5": 0, "observation_wall_seconds": None}
    try:
        if (args.limit is None and not args.allow_subset):
            probe_len = int(len(runtime["build_dataset"](runtime["cfg"].data.test)))
            expected = int(protocol.get("validation_frames") or GSRC.VALIDATION_FRAMES)
            if probe_len != expected:
                raise RuntimeError(f"dataset has {probe_len} frames but protocol validation_frames={expected}; "
                                   "pass --limit N or --allow-subset for an explicit subset")
        s15, obs, _zero = run_observation_sections(
            args, runtime, encoder=encoder, device=device, weight_loaded=bool(weight_id.get("loaded")))
        sections.update(s15)
    except BaseException as error:                       # noqa: BLE001
        reason = f"sections 1-5 data stream failed: {type(error).__name__}: {error}"
        for key in ("1_feature_neighborhood", "2_independent_depth_support", "3_cell_oracle",
                    "4_yaw_displacement", "5_search_window"):
            sections[key] = pending(reason)
        obs = {"frames_total": None, "frames_processed_sections_1_5": 0, "observation_wall_seconds": None}
    manual["frames_total"] = obs.get("frames_total")
    manual["observation"] = obs
    n_frames = int(obs.get("frames_total") or 0)
    # ---- baseline model (B0 throughput/memory reference only)
    baseline_ctx = None
    baseline_info = {
        "requested": bool(args.baseline_weight or args.baseline_config),
        "weight": baseline_weight_id if (args.baseline_weight or args.baseline_config) else None,
        "config": None,
        "usage": "identity + section-9 throughput/memory reference only; pairs/counterfactual are N/A for a B0 baseline",
    }
    baseline_reason = None
    if args.baseline_weight:
        try:
            baseline_identity, baseline_protocol = _config_identity(args.baseline_config)
            baseline_info["config"] = baseline_identity
            if baseline_identity["gsrc_enabled"]:
                baseline_reason = ("baseline config enables GSRC (variant != B0/B0-J); not a B0 baseline reference")
            elif not cuda:
                baseline_reason = "CUDA unavailable: baseline model not built/benchmarked"
            else:
                gsrc_evaluate = _gsrc_module("evaluate")
                last_error = None
                preferred = args.weight_role or "last"
                for role in (preferred, "best" if preferred == "last" else "last"):
                    try:
                        built_b = gsrc_evaluate.build_eval_model(
                            baseline_protocol, runtime["paths"], str(out_dir / "_baseline_model"),
                            str(Path(args.baseline_weight).resolve()), weight_role=role, device=device)
                        baseline_ctx = {
                            "model": built_b["model"], "device": built_b["device"], "role": role,
                            "weight_identity": dict(baseline_weight_id or {}, role=role, loaded=True,
                                                    meta=_safe_builtin(built_b.get("weight_meta"))),
                        }
                        if baseline_weight_id is not None:
                            baseline_weight_id["loaded"] = True
                            baseline_weight_id["role_used"] = role
                            baseline_weight_id["meta"] = _safe_builtin(built_b.get("weight_meta"))
                        baseline_info["weight"] = baseline_weight_id
                        break
                    except BaseException as error:           # noqa: BLE001
                        last_error = error
                if baseline_ctx is None:
                    baseline_reason = f"baseline weight/model build failed: {type(last_error).__name__}: {last_error}"
        except BaseException as error:                   # noqa: BLE001
            baseline_reason = f"baseline config/identity failed: {type(error).__name__}: {error}"
        if baseline_reason:
            runtime["baseline_error"] = baseline_reason
            baseline_info["reason"] = baseline_reason
    # ---- sections 6/7/8
    ability_obs = {"frames_processed": 0, "wall_seconds": None, "cache_stats": None}
    pair_files, files_written = {}, []
    if runtime.get("model_error") and not gsrc_target:
        model_error_reason = str(runtime.get("model_error"))
    else:
        model_error_reason = str(runtime.get("model_error")) if runtime.get("model_error") else None
    if args.weight and cuda and model_error_reason:
        for key in ("6", "7", "8"):
            sections[{"6": "6_correction_ability", "7": "7_forced_lambda_zero",
                      "8": "8_error_concentration"}[key]] = pending(
                "weight model could not be built: " + model_error_reason, subset=True, ability_frames=0)
    elif (not args.weight) or (not cuda) or (model_ctx is None) or (not gsrc_target):
        # no weight / CPU only / model not built / B0 config: run_ability_sections returns an explicit
        # pending / not_applicable payload without any forward pass
        try:
            ability_sections, ability_extra = run_ability_sections(
                args, runtime, model_ctx, n_frames, {},
                str(weight_id.get("sha256") or protocol.get("id") or "probe"), out_dir)
        except BaseException as error:                   # noqa: BLE001
            reason = f"ability loop failed: {type(error).__name__}: {error}"
            ability_sections = {
                "6": pending(reason, subset=True), "7": pending(reason, subset=True), "8": pending(reason, subset=True),
                "cache_stats": None, "pair_files": {}, "files_written": []}
            ability_extra = {}
    else:
        # weight + CUDA + GSRC enabled: scene mapping is needed for PairAccumulator scene slots
        scene_mapping = None
        scene_error = "scene mapping returned None"
        try:
            from pointcept.datasets import build_dataset
            names_dataset = build_dataset(runtime["cfg"].data.test)
            names = [str(names_dataset.get_data_name(i)) for i in range(len(names_dataset))]
            scene_mapping = runtime["record_mod"].frame_scene_map(runtime["paths"], names)
        except BaseException as error:                   # noqa: BLE001
            scene_mapping = None
            scene_error = f"{type(error).__name__}: {error}"
        if scene_mapping is None:
            reason = f"scene mapping unavailable (needed for same-point pair scene slots): {scene_error}"
            ability_sections = {
                "6": pending(reason, subset=True), "7": pending(reason, subset=True), "8": pending(reason),
                "cache_stats": None, "pair_files": {}, "files_written": []}
            ability_extra = {}
        else:
            try:
                ability_sections, ability_extra = run_ability_sections(
                    args, runtime, model_ctx, n_frames, scene_mapping,
                    str(weight_id.get("sha256") or protocol.get("id") or "probe"), out_dir)
            except BaseException as error:               # noqa: BLE001
                reason = f"ability loop failed: {type(error).__name__}: {error}"
                ability_sections = {
                    "6": pending(reason, subset=True), "7": pending(reason, subset=True), "8": pending(reason),
                    "cache_stats": None, "pair_files": {}, "files_written": []}
                ability_extra = {}
    sections["6_correction_ability"] = ability_sections["6"]
    sections["7_forced_lambda_zero"] = ability_sections["7"]
    sections["8_error_concentration"] = ability_sections["8"]
    pair_files = ability_sections.get("pair_files") or {}
    files_written = list(ability_sections.get("files_written") or [])
    cache_stats = ability_sections.get("cache_stats")
    if sections["6_correction_ability"].get("status") == "measured":
        ability_obs = {"frames_processed": int(sections["6_correction_ability"].get("ability_frames") or 0),
                       "wall_seconds": (sections["6_correction_ability"].get("timing") or {}).get("wall_seconds"),
                       "cache_stats": cache_stats}
    # ---- section 9
    try:
        section9 = run_benchmark_section(args, runtime, model_ctx, baseline_ctx, n_frames, cache_stats, obs)
    except BaseException as error:                       # noqa: BLE001
        section9 = pending(f"benchmark failed: {type(error).__name__}: {error}", device=str(device),
                           cuda_available=cuda, gpu_claimed=cuda, conditions={})
    sections["9_memory_throughput"] = section9
    sections["rgb_head"] = rgb_section
    return {
        "sections": sections,
        "frames_processed": {"sections_1_5": int(obs.get("frames_processed_sections_1_5") or 0),
                             "ability": int(ability_obs.get("frames_processed") or 0),
                             "benchmark": int(section9.get("total_timed_frames") or 0)
                             if section9.get("status") == "measured" else 0},
        "run": {"device": str(device), "cuda_available": cuda, "gpu_claimed": cuda,
                "dataset_frames": obs.get("frames_total"), "model_error": runtime.get("model_error"),
                "dino_unavailable_reason": runtime.get("dino_unavailable_reason"),
                "observation_wall_seconds": obs.get("observation_wall_seconds")},
        "pair_files": pair_files, "files_written": files_written,
        "baseline_info": baseline_info, "ability_obs": ability_obs,
    }


def main(argv=None):
    args = parse_args(argv)
    if args.self_check:
        passed = run_self_check(verbose=True)
        print(f"GSRC-Probe self-check passed: {len(passed)} checks (CPU only, synthetic inputs; no data/GPU/weights)")
        return 0
    for name in ("paths", "config", "out"):
        if not getattr(args, name):
            raise SystemExit(f"probe needs --{name} (or use --self-check)")
    if args.weight and not args.weight_role:
        raise SystemExit("--weight requires an explicit --weight-role last|best")
    if args.weight_role and not args.weight:
        raise SystemExit("--weight-role requires --weight")
    if bool(args.baseline_weight) != bool(args.baseline_config):
        raise SystemExit("--baseline-weight and --baseline-config must be given together")
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be a positive integer")
    if args.ability_frames <= 0:
        raise SystemExit("--ability-frames must be positive")
    if args.benchmark_warmup < 0 or args.benchmark_frames <= 0:
        raise SystemExit("--benchmark-warmup must be >=0 and --benchmark-frames >0")
    out_dir = Path(args.out).expanduser().resolve()
    if (out_dir / "probe.json").exists() or (out_dir / "probe_report.md").exists():
        raise SystemExit(f"refusing to overwrite existing probe output in {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if selected_gpu is not None and selected_gpu != str(args.gpu):
        raise SystemExit(f"probe must not override CUDA_VISIBLE_DEVICES: env={selected_gpu} arg={args.gpu}")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    # ---- config / weight identities (pure file inspection; failures mark sections pending)
    config_identity = {"path": str(Path(args.config).resolve()), "id": None, "variant": None,
                       "gsrc_enabled": False, "v3_enabled": False}
    protocol = {}
    config_error = None
    try:
        config_identity, protocol = _config_identity(args.config)
    except BaseException as error:                       # noqa: BLE001
        config_error = f"{type(error).__name__}: {error}"
    weight_id = _weight_identity(args.weight, args.weight_role) if args.weight else {
        "path": None, "role": None, "loaded": False, "reason": "no --weight given"}
    baseline_weight_id = (_weight_identity(args.baseline_weight, args.weight_role)
                          if args.baseline_weight else None)
    rgb_section = rgb_head_precheck(args.rgb_weight, args.rgb_config)
    if config_error is not None:
        sections = _missing_environment_sections(f"config unreadable: {config_error}")
        sections["rgb_head"] = rgb_section
        result = {"sections": sections, "frames_processed": {"sections_1_5": 0, "ability": 0, "benchmark": 0},
                  "run": {"device": "cpu", "cuda_available": False, "gpu_claimed": False, "dataset_frames": None,
                          "config_error": config_error}, "pair_files": {}, "files_written": [],
                  "baseline_info": {"requested": bool(args.baseline_weight or args.baseline_config),
                                    "weight": baseline_weight_id, "config": None}}
    else:
        try:
            result = _run_real(args, out_dir, config_identity, protocol, weight_id, rgb_section, baseline_weight_id)
        except BaseException as error:                   # noqa: BLE001 - last-resort: never fabricate
            reason = f"probe run failed unexpectedly: {type(error).__name__}: {error}"
            sections = _missing_environment_sections(reason)
            sections["rgb_head"] = rgb_section
            result = {"sections": sections, "frames_processed": {"sections_1_5": 0, "ability": 0, "benchmark": 0},
                      "run": {"device": "cpu", "cuda_available": False, "gpu_claimed": False,
                              "dataset_frames": None, "error": reason, "traceback": traceback.format_exc(limit=6)},
                      "pair_files": {}, "files_written": [],
                      "baseline_info": {"requested": bool(args.baseline_weight or args.baseline_config),
                                        "weight": baseline_weight_id, "config": None}}
    run_info = result["run"]
    frames_total = run_info.get("dataset_frames")
    sections = result["sections"]
    section9 = sections.get("9_memory_throughput", {})
    benchmark_formal = bool(section9.get("status") == "measured" and section9.get("formal_benchmark"))
    sections_1_5_subset = bool(args.limit is not None or args.allow_subset
                               or (frames_total is not None and int(frames_total) != int(GSRC.VALIDATION_FRAMES)))
    subset = bool(args.limit is not None or args.allow_subset or sections_1_5_subset)
    baseline_info = result.get("baseline_info") or {"requested": False, "weight": None, "config": None}
    if args.baseline_weight and baseline_info.get("reason"):
        baseline_info["status"] = "pending"
    elif args.baseline_weight:
        baseline_info["status"] = "measured" if isinstance(section9.get("baseline"), dict) and section9["baseline"].get("status") == "measured" else "configured"
    else:
        baseline_info["status"] = "not_applicable"
    methodology_notes = [
        "Zero-training probe: no optimizer step, no weight update, no checkpoint written; weights are only loaded read-only for sections 6-9.",
        "Offline oracle sections 3 and 5 build cell majority maps from ground-truth labels; they are diagnostic only and must never be used at inference.",
        "Sections 1-5 stream the clean condition test frames in dataset order (all frames, or the first --limit frames); frames_processed records the actual count.",
        "Feature L2/cosine and yaw displacement quantiles (median/p90/p95) are histogram estimates with explicit bin widths; count/mean/std/min/max are exact.",
        "Pair four-cell counts come only from real same-point predictions accumulated by v3.pairing.PairAccumulator; never inferred from confusion matrices.",
        "Sections 6/7 use the deterministic probe subset (first --ability-frames frames); they are NOT a formal full-validation score and the probe never claims one.",
        "Forced lambda=0 sets model.lab_gsrc.force_lambda_zero=True on the same weights; it adds no parameters and leaves the state_dict unchanged.",
        "Section 9 benchmarks each fixed condition independently with CUDA events; --dino-cache applies to the ability/counterfactual loop (sections 6/7).",
        "The B0 baseline (when --baseline-weight/--baseline-config are given) is used only for identity and section-9 throughput/memory reference; pairs/counterfactual are N/A for it.",
        "RGB head: compatibility precheck only; no RGB prediction/metric is computed or claimed, status stays pending/unverified.",
        "--limit / --allow-subset / a short dataset set subset=true and full_val_claim=false; full_val_claim is always false for probe outputs.",
    ]
    probe = {
        "schema": SCHEMA, "timestamp": _utc_now(),
        "config": config_identity,
        "protocol": _protocol_summary(protocol, config_identity),
        "weight": weight_id,
        "baseline": baseline_info,
        "rgb_head": rgb_section,
        "run": {
            "args": {key: getattr(args, key) for key in (
                "paths", "config", "out", "gpu", "weight", "weight_role", "baseline_weight", "baseline_config",
                "rgb_weight", "rgb_config", "limit", "ability_frames", "benchmark_warmup", "benchmark_frames",
                "dino_cache", "allow_subset")},
            "device": run_info.get("device"), "cuda_available": bool(run_info.get("cuda_available")),
            "gpu_claimed": bool(run_info.get("gpu_claimed")), "dataset_frames": frames_total,
            "limit": args.limit, "ability_frames": int(args.ability_frames),
            "benchmark_frames": int(args.benchmark_frames), "benchmark_warmup": int(args.benchmark_warmup),
            "dino_cache": bool(args.dino_cache),
            "subset": subset, "subset_flags": {"sections_1_5": sections_1_5_subset, "ability": True,
                                               "benchmark": not benchmark_formal},
            "full_val_claim": False,
            "full_val_claim_note": "always false: probe sections are diagnostics and the ability/benchmark scopes are subsets; "
                                   "no formal full-validation score is produced by this tool",
            "model_error": run_info.get("model_error"), "dino_unavailable_reason": run_info.get("dino_unavailable_reason"),
            "env_error": run_info.get("env_error") or run_info.get("config_error"),
            "observation_wall_seconds": run_info.get("observation_wall_seconds"),
            "output_dir": str(out_dir),
        },
        "frames_processed": result["frames_processed"],
        "sections": sections,
        "coordinate_conventions": _coordinate_conventions(),
        "methodology_notes": methodology_notes,
    }
    if run_info.get("traceback"):
        probe["run"]["traceback"] = run_info["traceback"]
    # ---- write outputs (pair files first, then probe.json, then report)
    written = []
    for filename, payload in (result.get("pair_files") or {}).items():
        write_json_atomic(out_dir / filename, payload)
        written.append(filename)
    write_json_atomic(out_dir / "probe.json", probe)
    report = build_probe_report(probe)
    write_text_atomic(out_dir / "probe_report.md", report)
    written.extend(["probe.json", "probe_report.md"])
    print(f"[GSRC-Probe] schema={SCHEMA} device={run_info.get('device')} frames={frames_total} "
          f"subset={subset} full_val_claim=False -> {out_dir}")
    for section_name in ("1_feature_neighborhood", "2_independent_depth_support", "3_cell_oracle",
                         "4_yaw_displacement", "5_search_window", "6_correction_ability",
                         "7_forced_lambda_zero", "8_error_concentration", "9_memory_throughput", "rgb_head"):
        item = sections.get(section_name, {})
        status = item.get("status", "pending") if isinstance(item, dict) else "pending"
        reason = item.get("reason") if isinstance(item, dict) else None
        print(f"  {section_name}: {status}" + (f" — {reason}" if reason and status != "measured" else ""))
    print("  written: " + ", ".join(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["SCHEMA", "REPORT_SCHEMA", "run_self_check", "main", "parse_args"]
