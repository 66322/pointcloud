"""GSRC formal evaluator (F05a-compatible original-point evaluation with GSRC mechanism stats).

Pipeline (one weight, one point forward, three outputs)
-------------------------------------------------------
For every validation frame the upstream test fragments are forwarded one by one.
Softmax probabilities are accumulated onto frame points by fragment ``index`` and
mass-normalised; each fragment vote is then accumulated onto the **original points**
through ``inverse`` using the V3 per-ticket fallback:

* a ticket (one fragment / TTA vote) accepts the fused probability of its
  representative frame row only when ``(origin_legal_views & reported_views).any(-1)``;
* otherwise that ticket uses the *same ticket's* point-head probability on the same
  representative row (``closed_vision`` -> point head);
* per-origin totals are divided by their accumulated ticket mass.

``closure``: ``closed_vision`` is the very same tensor as ``point_head``; the fused
logits equal point logits exactly where the model reports ``own == False`` (outside
changes are a hard failure).

Outputs
-------
* ``fused``         : corrected fused probabilities (``F``)
* ``point_head``    : pure point-head probabilities (``z``)
* ``closed_vision`` : closed-vision diagnostic (identically ``z``)
* original-point 16-class mIoU / mAcc / OA / per-class, fused and point matrices
* per-scene (150 rows), region (front/other/outside) and GSRC strata matrices
* mechanism stats: F05a layers / correction-gate histogram among own rows, V3
  per-ticket fallback counters, GSRC lambda histogram, reliability inputs, offset
  and pairwise-distance statistics, score magnitudes
* atomic scene-block checkpoint / resume in ``_eval_state`` (see ``eval_state.py``)

This file only imports NumPy / the standard library at module import time.  Torch,
pointcept (upstream DITR / PTv3), ``data.py`` and the GSRC model are imported lazily
inside the functions that need them, so pure helpers and ``--self-check`` run on a
CPU-only machine without pointcept / DINO.

The reference semantics are ``experiments/fusion/point_independent_correction/evaluate.py``
(F05a).  ``tests/test_gsrc_eval.py`` and ``--self-check`` compare this implementation
against that reference on synthetic overlapping fragments.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
FULL_TRAINING_ROOT = HERE.parents[2]                    # full_training/
REPO_ROOT = FULL_TRAINING_ROOT.parent                   # repository root
_DITR_BASE = FULL_TRAINING_ROOT / "experiments" / "fusion" / "_ditr_base"
for _path in (str(FULL_TRAINING_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.append(_path)

# PEP 366 bootstrap: `python experiments/alignment/gsrc/evaluate.py` (script mode) must
# still resolve package-relative imports (`.protocol`, `.data`, `.model`, `.eval_state`).
if __package__ in (None, ""):
    __package__ = "experiments.alignment.gsrc"

try:  # package import (tests / `python -m` / script mode after the bootstrap)
    from . import eval_state as eval_state_mod
    from . import geometry as gsrc_geometry
    from . import protocol as gsrc_protocol
    _PACKAGE = __package__
except ImportError:  # last-resort fallback for unusual loaders
    _PACKAGE = None
    import eval_state as eval_state_mod  # type: ignore
    import geometry as gsrc_geometry  # type: ignore
    import protocol as gsrc_protocol  # type: ignore

CLASSES = int(gsrc_protocol.CLASSES)
CLASS_NAMES = tuple(gsrc_protocol.CLASS_NAMES)
IGNORE_LABELS = tuple(gsrc_protocol.IGNORE_LABELS)
FOCUS_CLASSES = tuple(gsrc_protocol.FOCUS_CLASSES)
VIEWS = int(gsrc_protocol.VIEWS)
CAMERA_ORDER = tuple(gsrc_protocol.CAMERA_ORDER)
IMAGE_H, IMAGE_W = int(gsrc_protocol.IMAGE_H), int(gsrc_protocol.IMAGE_W)
PATCH_SIZE = int(gsrc_protocol.PATCH_SIZE)
FEATURE_H, FEATURE_W = int(gsrc_protocol.FEATURE_H), int(gsrc_protocol.FEATURE_W)

LEVEL_NAMES = ("40cm", "20cm", "10cm", "5cm")
GATE_BINS = 10
OUTPUT_HEADS = ("fused", "point_head", "closed_vision")
TICKET_STAT_KEYS = (
    "tickets_total", "rep_writable_tickets", "accepted_tickets",
    "fallback_illegal_tickets", "native_fallback_tickets",
    "native_would_write_tickets", "native_blocked_tickets",
)
TRANSITION_KEYS = (
    "labelled_points", "changed_points", "wrong_to_right", "right_to_wrong",
    "wrong_to_other_wrong", "wrong_stays_wrong", "net_correction",
)
CHANGE_KEYS = ("changed_inside", "changed_outside", "inside_points", "outside_points")

REGION_NAMES = ("front", "other", "outside")
STRATA_NAMES = (
    "all", "dist_0_20", "dist_20_40", "dist_40_plus",
    "boundary_3d_mixed", "depth_jump_2d", "boundary_intersect_depth_jump",
    "depth_unknown_independent", "mixed_patch",
    "front", "other", "outside", "overlap",
)
_REGION_INDEX = {name: REGION_NAMES.index(name) for name in REGION_NAMES}

# GSRC mechanism statistics ------------------------------------------------------------
GSRC_SCALAR_KEYS = (
    "lambda", "center_weight", "entropy", "valid_candidates", "depth_support_rate",
    "depth_span", "feature_diff", "gap", "gate_increment",
)
GSRC_SCORE_KEYS = ("sem_scale", "geo_scale", "pos_scale")       # semantic / geometry / position
GSRC_SCORE_LABELS = ("semantic", "geometry", "position")
GSRC_LAMBDA_BINS = 20
GSRC_LAMBDA_RANGE = (0.0, 1.0)
GSRC_OFFSET_HIST_BINS = 200
GSRC_OFFSET_HIST_RANGE = (0.0, 20.0)
GSRC_OFFSET_SATURATION_PX = 0.95 * float(PATCH_SIZE)             # 13.3 px, same as train telemetry
GSRC_PAIR_OVERLAP_PX = 1.0
GSRC_OFFSET_TRUNCATION = "values clamped to [0, 20] px for the histogram (offsets are bounded by sqrt(2)*14 ~= 19.8 px)"
GSRC_SCALAR_DEFINITIONS = {
    "lambda": "reliability gate lambda per supported (own) row, sigmoid output or exact 0 when --force-lambda-zero",
    "center_weight": "softmax weight of the centre candidate per supported row",
    "entropy": "normalised entropy of candidate weights in [0,1] per supported row",
    "valid_candidates": "number of legal candidates per supported row (centre included)",
    "depth_support_rate": "fraction of legal candidates with independent depth support per supported row",
    "depth_span": "max-min of normalised depth difference d over known legal candidates (>=2 known), clamped [0,32]",
    "feature_diff": "1 - cosine(centre value, matched value) per supported row",
    "gap": "best candidate score minus centre score (clamped [-32,32]) per supported row",
    "gate_increment": "zero-initialised reliability increment added to the F05a gate logit per supported row",
}
GSRC_ARRAY_SPEC = (
    # scalar diagnostics: sum / sum of squares / count / min / max over supported rows
    ("gsrc_scalar_sum", (len(GSRC_SCALAR_KEYS),), np.float64),
    ("gsrc_scalar_sumsq", (len(GSRC_SCALAR_KEYS),), np.float64),
    ("gsrc_scalar_count", (len(GSRC_SCALAR_KEYS),), np.int64),
    ("gsrc_scalar_min", (len(GSRC_SCALAR_KEYS),), np.float64),
    ("gsrc_scalar_max", (len(GSRC_SCALAR_KEYS),), np.float64),
    ("gsrc_lambda_hist", (GSRC_LAMBDA_BINS,), np.int64),
    # |S_sem|, |S_geo|, |S_pos| over all supported-row x candidate entries (illegal = 0)
    ("gsrc_score_sum_all", (3,), np.float64),
    ("gsrc_score_sumsq_all", (3,), np.float64),
    ("gsrc_score_count_all", (3,), np.int64),
    # same over legal candidates only
    ("gsrc_score_sum_legal", (3,), np.float64),
    ("gsrc_score_sumsq_legal", (3,), np.float64),
    ("gsrc_score_count_legal", (3,), np.int64),
    # moving-candidate offsets (centre zero excluded)
    ("gsrc_offset_sum", (), np.float64),
    ("gsrc_offset_sumsq", (), np.float64),
    ("gsrc_offset_count", (), np.int64),
    ("gsrc_offset_min", (), np.float64),
    ("gsrc_offset_max", (), np.float64),
    ("gsrc_offset_sat_count", (), np.int64),
    ("gsrc_offset_hist", (GSRC_OFFSET_HIST_BINS,), np.int64),
    # pairwise distances among moving candidates (upper triangle, centre excluded)
    ("gsrc_pair_sum", (), np.float64),
    ("gsrc_pair_sumsq", (), np.float64),
    ("gsrc_pair_count", (), np.int64),
    ("gsrc_pair_min", (), np.float64),
    ("gsrc_pair_overlap_count", (), np.int64),
    # candidate legality
    ("gsrc_legal_sum", (), np.int64),
    ("gsrc_legal_count", (), np.int64),
)
GSRC_MIN_NAMES = frozenset({"gsrc_scalar_min", "gsrc_offset_min", "gsrc_pair_min"})
GSRC_MAX_NAMES = frozenset({"gsrc_scalar_max", "gsrc_offset_max"})
GSRC_ARRAY_NAMES = tuple(name for name, _shape, _dtype in GSRC_ARRAY_SPEC)
GSRC_ARRAY_DTYPES = {name: dtype for name, _shape, dtype in GSRC_ARRAY_SPEC}

DERIVED_STRATA = ("all", "dist_0_20", "dist_20_40", "dist_40_plus",
                  "boundary_3d_mixed", "depth_jump_2d", "boundary_intersect_depth_jump",
                  "depth_unknown_independent", "mixed_patch", "front", "other", "outside",
                  "overlap")


def _gsrc_module(name):
    """Import ``experiments.alignment.gsrc.<name>`` lazily (works as script or package)."""
    if _PACKAGE:
        return importlib.import_module(f"{_PACKAGE}.{name}")
    return importlib.import_module(f"experiments.alignment.gsrc.{name}")


def _record():
    """F05a/D0 record module (metrics, scene layout, JSON helper)."""
    try:
        return importlib.import_module("experiments.fusion._ditr_base.record")
    except Exception:  # noqa: BLE001 - direct script path fallback
        if str(_DITR_BASE) not in sys.path:
            sys.path.insert(0, str(_DITR_BASE))
        return importlib.import_module("record")


def _load_f05a_evaluate():
    """Load the untouched F05a evaluator under a private module name (reference only)."""
    name = "gsrc._f05a_evaluate_reference"
    if name in sys.modules:
        return sys.modules[name]
    if str(_DITR_BASE) not in sys.path:
        sys.path.insert(0, str(_DITR_BASE))
    path = FULL_TRAINING_ROOT / "experiments" / "fusion" / "point_independent_correction" / "evaluate.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# =========================================================================== pure helpers
def absolute(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


def check_labels(labels, classes=CLASSES, ignore=IGNORE_LABELS):
    """Validate label range: only 0..15 and ignore (-1/255); anything else raises."""
    labels = np.asarray(labels)
    invalid = (labels < -1) | ((labels >= classes) & (labels != 255))
    if invalid.any():
        values = sorted({int(value) for value in np.asarray(labels)[invalid]})
        raise ValueError(f"labels outside 0..{classes - 1} / -1 / 255: {values[:8]}")
    return labels


def camera_permutation(names, order=CAMERA_ORDER):
    """Raw camera column order -> canonical order (column indices); names must be a permutation."""
    names = tuple(str(name) for name in names)
    order = tuple(str(name) for name in order)
    if len(names) != len(order) or len(set(names)) != len(names) or set(names) != set(order):
        raise ValueError(f"camera columns must be a permutation of {order}, got {names}")
    position = {name: index for index, name in enumerate(names)}
    return tuple(position[name] for name in order)


def _origin_mapping(frame, num_frame):
    """(origin labels, origin -> frame point inverse int64); no origin_segment => origin == frame."""
    if "origin_segment" in frame:
        labels = np.asarray(frame["origin_segment"]).reshape(-1)
        inverse = np.asarray(frame["inverse"])
        if (inverse.shape != (len(labels),) or not np.issubdtype(inverse.dtype, np.integer)
                or (inverse < 0).any() or (inverse >= num_frame).any()):
            raise ValueError(f"invalid origin inverse mapping: {frame.get('name')}")
        return labels, inverse.astype(np.int64)
    return np.asarray(frame["segment"]).reshape(-1), np.arange(num_frame, dtype=np.int64)


def ticket_eligible(origin_views, rep_views, rep_writable, original_mask=None):
    """Per-ticket write eligibility (identical to F05a ``evaluate.ticket_eligible``)."""
    if origin_views is not None and rep_views is not None:
        if origin_views.dim() != 2 or origin_views.shape != rep_views.shape:
            raise ValueError(f"origin_views{tuple(origin_views.shape)} and rep_views"
                             f"{tuple(rep_views.shape)} must share shape (N,V)")
        return (origin_views.bool() & rep_views.bool()).any(-1)
    eligible = rep_writable.bool()
    if original_mask is not None:
        eligible = eligible & original_mask.bool()
    return eligible


def select_by_mask(fused, point, mask):
    """Origin-level selection: m=1 -> fused probability, m=0 -> point probability."""
    if fused.shape != point.shape or fused.shape[0] != len(mask):
        raise ValueError("select_by_mask needs matching (F, z, m) shapes")
    return fused.where(mask.to(fused.device).unsqueeze(-1), point)


def transition_counts(predicted, labels, reference, classes=CLASSES):
    """Same-point correction transitions (wrong->right / right->wrong / wrong->other wrong)."""
    predicted = np.asarray(predicted).reshape(-1)
    reference = np.asarray(reference).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if not (len(predicted) == len(reference) == len(labels)):
        raise ValueError("predicted / reference / labels lengths disagree")
    keep = (labels >= 0) & (labels < classes)
    point_ok = reference == labels
    fused_ok = predicted == labels
    changed = predicted != reference
    return {
        "labelled_points": int(keep.sum()),
        "changed_points": int((changed & keep).sum()),
        "wrong_to_right": int((keep & ~point_ok & fused_ok).sum()),
        "right_to_wrong": int((keep & point_ok & ~fused_ok).sum()),
        "wrong_to_other_wrong": int((keep & ~point_ok & ~fused_ok & changed).sum()),
        "wrong_stays_wrong": int((keep & ~point_ok & ~fused_ok & ~changed).sum()),
        "net_correction": int((keep & ~point_ok & fused_ok).sum())
                          - int((keep & point_ok & ~fused_ok).sum()),
    }


def change_counts(predicted, reference, mask):
    """Fused-vs-point argmax changes inside / outside the origin-level write mask."""
    predicted = np.asarray(predicted).reshape(-1)
    reference = np.asarray(reference).reshape(-1)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if not (len(predicted) == len(reference) == len(mask)):
        raise ValueError("change_counts lengths disagree")
    changed = predicted != reference
    return {"changed_inside": int((changed & mask).sum()),
            "changed_outside": int((changed & ~mask).sum()),
            "inside_points": int(mask.sum()), "outside_points": int((~mask).sum())}


def matrix_from(predicted, labels, classes=CLASSES):
    """(prediction, label) -> int64 CxC confusion matrix; ignore labels excluded."""
    predicted = np.asarray(predicted).reshape(-1)
    labels = check_labels(np.asarray(labels).reshape(-1))
    keep = (labels >= 0) & (labels < classes)
    return np.bincount(classes * labels[keep].astype(np.int64) + predicted[keep].astype(np.int64),
                       minlength=classes * classes).reshape(classes, classes).astype(np.int64)


def _mean_std_from_sums(total, sumsq, count):
    """Population mean/std from accumulated sum, sum of squares and count (None if empty)."""
    count = int(count)
    if count <= 0:
        return None, None
    mean = float(total) / count
    variance = float(sumsq) / count - mean * mean
    return mean, math.sqrt(max(variance, 0.0))


def _finite_or_none(value):
    value = float(value)
    return value if math.isfinite(value) else None


def histogram_p90(counts, *, high=GSRC_OFFSET_HIST_RANGE[1], low=GSRC_OFFSET_HIST_RANGE[0]):
    """Linear-interpolated 90th percentile from a uniform histogram (documented estimate)."""
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    total = float(counts.sum())
    if total <= 0 or counts.size == 0:
        return None
    target = 0.90 * total
    cumulative = np.cumsum(counts)
    index = int(np.searchsorted(cumulative, target, side="left"))
    index = min(max(index, 0), counts.size - 1)
    before = float(cumulative[index - 1]) if index > 0 else 0.0
    inside = float(counts[index])
    fraction = (target - before) / inside if inside > 0 else 0.0
    width = (float(high) - float(low)) / counts.size
    return float(low + (index + min(max(fraction, 0.0), 1.0)) * width)


def strata_definition():
    """Documentation of every per-origin-point strata mask (written to summary.json)."""
    return {
        "point_level": (
            "original points (origin labels; ignore -1/255 and other invalid labels are "
            "excluded by the labelled mask after check_labels; no per-point predictions stored)"
        ),
        "all": "every origin point with an observed label 0..15",
        "dist_0_20": "original-point sensor-coordinate Euclidean distance in [0, 20) m",
        "dist_20_40": "distance in [20, 40) m",
        "dist_40_plus": "distance >= 40 m",
        "boundary_3d_mixed": (
            "1 m voxels floor(origin_coord[:3] / 1.0); among voxels with observed origin labels, "
            "max_label > min_label; all origin points in such mixed voxels"
        ),
        "depth_jump_2d": (
            "clean geometry (no stress/condition): last valid clean raw view v (clean_raw6 & "
            "finite clean_uv & 0<=u<672 & 0<=v<378, canonical camera order); independent "
            "depth z_excl = nearest depth of *other* raw returns in the 3x3 network-pixel "
            "window around floor(clean_uv), from clean top-2 depth maps (own raw-return id "
            "excluded); known iff any other return exists; jump iff known & finite "
            "clean_cam_z>0 & |z_query - z_excl| >= 1.0 m"
        ),
        "boundary_intersect_depth_jump": "boundary_3d_mixed & depth_jump_2d",
        "depth_unknown_independent": (
            "no valid clean raw view OR independent clean depth is not known for the last "
            "valid clean raw view (complement of known); never treated as agreement"
        ),
        "mixed_patch": (
            "14x14 network feature cell (floor(clean_uv / 14), 27x48 grid) under the last "
            "valid clean raw view contains >1 observed class among all raw returns valid in "
            "that view (clean_raw6 & finite clean_uv inside 672x378); per frame/camera cell "
            "label min/max built from clean_uv + origin labels of all returns; classes >1"
        ),
        "front": "clean_raw6[:, CAM_FRONT] (canonical column 0); clean, condition-independent",
        "other": "any(clean_raw6) & ~front",
        "outside": "~any(clean_raw6)",
        "overlap": "sum(clean_raw6, axis=1) >= 2 (independent flag, not a fourth exclusive region)",
        "regions": "front / other / outside use clean_raw6 and observed origin labels; identical matrices to those strata",
        "note": (
            "all spatial strata (regions, overlap, distance, boundary, depth, patch) are fixed "
            "by the clean raw geometry; camera conditions and stress perturbations change the "
            "model input only, never the strata or regions"
        ),
    }


def _clean_canonical(meta):
    """Return clean geometry arrays in canonical CAMERA_ORDER (meta stores raw order)."""
    names = meta.get("camera_names")
    if names is None:
        names = CAMERA_ORDER
    perm = camera_permutation(tuple(names))
    uv = np.asarray(meta["clean_uv"], dtype=np.float64)
    z = np.asarray(meta["clean_cam_z"], dtype=np.float64)
    depth_min = np.asarray(meta["clean_depth_min"], dtype=np.float32)
    depth_src = np.asarray(meta["clean_depth_src"])
    if uv.ndim != 3 or uv.shape[1:] != (VIEWS, 2):
        raise ValueError(f"meta clean_uv must be (N_raw,6,2), got {uv.shape}")
    if z.shape != (uv.shape[0], VIEWS):
        raise ValueError(f"meta clean_cam_z must be (N_raw,6), got {z.shape}")
    if depth_min.ndim != 5 or depth_min.shape[:3] != (1, VIEWS, 2):
        raise ValueError(f"meta clean_depth_min must be (1,6,2,H,W), got {depth_min.shape}")
    if depth_src.shape != depth_min.shape:
        raise ValueError(f"meta clean_depth_src {depth_src.shape} != clean_depth_min {depth_min.shape}")
    return {
        "perm": perm,
        "uv": uv[:, perm, :],
        "z": z[:, perm],
        "depth_min": depth_min[:, perm],
        "depth_src": depth_src[:, perm].astype(np.int64),
    }


def build_frame_masks(meta, labels, *, classes=CLASSES, patch_size=PATCH_SIZE,
                      image_hw=(IMAGE_H, IMAGE_W), feature_hw=(FEATURE_H, FEATURE_W),
                      voxel_size=1.0, depth_jump_m=1.0, window=3):
    """Build every per-origin-point strata mask from ``gsrc_meta`` + origin labels.

    Pure NumPy (+``geometry.independent_depth_window``); no torch / pointcept needed.
    Returns ``dict[str, np.ndarray[bool]]`` with exactly the keys in ``DERIVED_STRATA``.
    """
    labels = np.asarray(labels).reshape(-1)
    n_origin = int(len(labels))
    coords = meta.get("origin_coord")
    if coords is None:
        coords = meta["original"][0]
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] != n_origin or coords.shape[1] < 3:
        raise ValueError(f"origin_coord must be (N_origin,3) matching {n_origin} labels, got {coords.shape}")
    coords3 = coords[:, :3]
    clean_raw6 = meta.get("clean_raw6")
    if clean_raw6 is None:
        clean_raw6 = meta.get("raw6")
    if clean_raw6 is None:
        raise ValueError("gsrc_meta is missing clean_raw6/raw6")
    raw6 = np.asarray(clean_raw6, dtype=bool)
    if raw6.ndim != 2 or raw6.shape[1] != VIEWS:
        raise ValueError(f"clean_raw6 must be (N_raw,6), got {raw6.shape}")
    n_raw = int(raw6.shape[0])
    origin_index = meta.get("origin_index")
    if origin_index is None:
        if n_raw != n_origin:
            raise ValueError(f"N_raw={n_raw} != N_origin={n_origin} without origin_index")
        oidx = np.arange(n_origin, dtype=np.int64)
    else:
        oidx = np.asarray(origin_index).reshape(-1)
        if len(oidx) != n_origin or not np.issubdtype(oidx.dtype, np.integer):
            raise ValueError(f"origin_index must be an int array of length {n_origin}")
        oidx = oidx.astype(np.int64)
        if oidx.size and (oidx.min() < 0 or oidx.max() >= n_raw):
            raise ValueError(f"origin_index out of range for N_raw={n_raw}")
    # duplicate origin rows would make raw-label mapping ambiguous; reject explicitly
    if len(np.unique(oidx)) != len(oidx):
        raise ValueError("origin_index contains duplicates; raw-row mapping is ambiguous")
    raw6_o = raw6[oidx]
    observed = (labels >= 0) & (labels < classes)

    masks = {}
    # ---- distance bins -----------------------------------------------------------------
    distance = np.linalg.norm(coords3, axis=1)
    masks["all"] = np.ones(n_origin, dtype=bool)
    masks["dist_0_20"] = distance < 20.0
    masks["dist_20_40"] = (distance >= 20.0) & (distance < 40.0)
    masks["dist_40_plus"] = distance >= 40.0

    # ---- boundary_3d_mixed: 1 m voxel label range > 0 ----------------------------------
    cells = np.floor(coords3 / float(voxel_size)).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    boundary = np.zeros(n_origin, dtype=bool)
    if observed.any() and len(counts):
        low = np.full(len(counts), np.iinfo(np.int64).max, dtype=np.int64)
        high = np.full(len(counts), -1, dtype=np.int64)
        np.minimum.at(low, inverse[observed], labels[observed].astype(np.int64))
        np.maximum.at(high, inverse[observed], labels[observed].astype(np.int64))
        boundary = (high > low)[inverse]
    masks["boundary_3d_mixed"] = boundary

    # ---- clean geometry (raw camera order in meta -> canonical) ------------------------
    clean = _clean_canonical(meta)
    perm = list(clean["perm"])
    uv_raw = clean["uv"]                       # (N_raw,6,2) canonical
    z_raw = clean["z"]                         # (N_raw,6) canonical
    depth_min = clean["depth_min"]             # (1,6,2,H,W) canonical
    depth_src = clean["depth_src"]             # (1,6,2,H,W) canonical
    height, width = int(image_hw[0]), int(image_hw[1])

    uv_o = uv_raw[oidx]                        # (N_origin,6,2)
    z_o = z_raw[oidx]                          # (N_origin,6)
    finite_o = np.isfinite(uv_o).all(-1)
    u_o, v_o = uv_o[..., 0], uv_o[..., 1]
    inside_o = (u_o >= 0.0) & (u_o < float(width)) & (v_o >= 0.0) & (v_o < float(height))
    clean_valid = raw6_o & finite_o & inside_o
    any_clean = clean_valid.any(-1)
    last_view = (VIEWS - 1) - np.argmax(clean_valid[:, ::-1], axis=1)   # meaningful where any_clean

    known = np.zeros(n_origin, dtype=bool)
    z_ind = np.full(n_origin, np.inf, dtype=np.float32)
    z_query = np.zeros(n_origin, dtype=np.float32)
    if any_clean.any():
        rows = np.nonzero(any_clean)[0]
        last = last_view[rows]
        z_query[rows] = z_o[rows, last].astype(np.float32)
        candidate_uv = uv_o[rows, last][:, None, :].astype(np.float32)     # (m,1,2)
        maps = {"min1": depth_min[:, :, 0], "min2": depth_min[:, :, 1],
                "src1": depth_src[:, :, 0], "src2": depth_src[:, :, 1]}
        z_sel, known_sel = gsrc_geometry.independent_depth_window(
            z_query[rows].astype(np.float32), oidx[rows].astype(np.int64), candidate_uv, maps,
            window=int(window), candidate_valid=np.ones((len(rows), 1), dtype=bool),
            batch_index=np.zeros(len(rows), dtype=np.int64), view_index=last.astype(np.int64))
        z_ind[rows] = z_sel[:, 0]
        known[rows] = known_sel[:, 0]
    finite_pos = np.isfinite(z_query) & (z_query > 0)
    with np.errstate(invalid="ignore", over="ignore"):
        absolute_gap = np.abs(z_query.astype(np.float64) - z_ind.astype(np.float64))
    jump = known & finite_pos & np.isfinite(z_ind) & (absolute_gap >= float(depth_jump_m))
    masks["depth_jump_2d"] = jump
    masks["boundary_intersect_depth_jump"] = boundary & jump
    masks["depth_unknown_independent"] = ~known

    # ---- mixed_patch: 14x14 feature cell class range among all labelled raw returns ----
    fh, fw = int(feature_hw[0]), int(feature_hw[1])
    raw_labels = np.full(n_raw, -1, dtype=np.int64)
    raw_labels[oidx] = labels.astype(np.int64)
    raw_observed = (raw_labels >= 0) & (raw_labels < classes)
    finite_raw = np.isfinite(uv_raw).all(-1)
    u_raw, v_raw = uv_raw[..., 0], uv_raw[..., 1]
    inside_raw = ((u_raw >= 0.0) & (u_raw < float(width))
                  & (v_raw >= 0.0) & (v_raw < float(height)))
    cell_u = np.floor(np.where(inside_raw & finite_raw, u_raw, 0.0) / float(patch_size)).astype(np.int64)
    cell_v = np.floor(np.where(inside_raw & finite_raw, v_raw, 0.0) / float(patch_size)).astype(np.int64)
    cell_u = np.clip(cell_u, 0, fw - 1)
    cell_v = np.clip(cell_v, 0, fh - 1)
    cell_flat = (cell_v * fw + cell_u).reshape(n_raw, VIEWS)
    cell_min = np.full((VIEWS, fh * fw), np.iinfo(np.int64).max, dtype=np.int64)
    cell_max = np.full((VIEWS, fh * fw), -1, dtype=np.int64)
    raw_valid_cells = raw6 & finite_raw & inside_raw
    for view in range(VIEWS):
        selected = raw_observed & raw_valid_cells[:, view]
        if not selected.any():
            continue
        flat = cell_flat[selected, view]
        np.minimum.at(cell_min[view], flat, raw_labels[selected])
        np.maximum.at(cell_max[view], flat, raw_labels[selected])
    cell_mixed = cell_max > cell_min                      # (6, 27*48)
    mixed = np.zeros(n_origin, dtype=bool)
    if any_clean.any():
        rows = np.nonzero(any_clean)[0]
        last = last_view[rows]
        pu = np.clip(np.floor(uv_o[rows, last, 0] / float(patch_size)).astype(np.int64), 0, fw - 1)
        pv = np.clip(np.floor(uv_o[rows, last, 1] / float(patch_size)).astype(np.int64), 0, fh - 1)
        mixed[rows] = cell_mixed[last, pv * fw + pu]
    masks["mixed_patch"] = mixed

    # ---- fixed regions from clean raw6 --------------------------------------------------
    any_view = raw6_o.any(-1)
    front = raw6_o[:, 0]
    other = any_view & ~front
    outside = ~any_view
    masks["front"] = front
    masks["other"] = other
    masks["outside"] = outside
    masks["overlap"] = raw6_o.astype(np.int32).sum(-1) > 1
    return {name: np.asarray(masks[name], dtype=bool) for name in DERIVED_STRATA}


# =========================================================================== GSRC device stats
def _new_gsrc_device_acc(device):
    import torch

    accumulators = {}
    for name, shape, dtype in GSRC_ARRAY_SPEC:
        torch_dtype = torch.int64 if dtype == np.int64 else torch.float64
        if name in GSRC_MIN_NAMES:
            accumulators[name] = torch.full(shape, float("inf"), dtype=torch_dtype, device=device)
        elif name in GSRC_MAX_NAMES:
            accumulators[name] = torch.full(shape, float("-inf"), dtype=torch_dtype, device=device)
        else:
            accumulators[name] = torch.zeros(shape, dtype=torch_dtype, device=device)
    return accumulators


def _accumulate_gsrc_output(acc, output, device):
    """Accumulate detached GSRC diagnostics of one fragment on the device (no syncs)."""
    import torch

    diag = output.get("gsrc_diagnostics")
    supported = output.get("gsrc_supported_rows")
    if not isinstance(diag, dict) or supported is None:
        raise ValueError("GSRC model output is missing gsrc_diagnostics / gsrc_supported_rows")
    m = int(supported.numel()) if torch.is_tensor(supported) else len(supported)
    offsets_out = output.get("gsrc_offsets")
    legal_out = output.get("gsrc_legal")
    if m == 0:
        if torch.is_tensor(offsets_out) and offsets_out.numel():
            raise ValueError("gsrc_offsets is non-empty while gsrc_supported_rows is empty")
        if torch.is_tensor(legal_out) and legal_out.numel():
            raise ValueError("gsrc_legal is non-empty while gsrc_supported_rows is empty")
        return
    required = list(GSRC_SCALAR_KEYS) + list(GSRC_SCORE_KEYS) + ["offsets", "legal"]
    missing = [key for key in required if key not in diag or diag[key] is None]
    if missing:
        raise ValueError(f"GSRC diagnostics missing keys for {m} supported rows: {missing}")
    scalars = []
    for key in GSRC_SCALAR_KEYS:
        value = diag[key].detach().float().reshape(-1)
        if value.numel() != m:
            raise ValueError(f"gsrc diagnostic {key} has {value.numel()} values for {m} supported rows")
        scalars.append(value)
    scalar_matrix = torch.stack(scalars, dim=0).to(torch.float64)                 # (9, m)
    acc["gsrc_scalar_sum"] += scalar_matrix.sum(dim=1)
    acc["gsrc_scalar_sumsq"] += (scalar_matrix * scalar_matrix).sum(dim=1)
    acc["gsrc_scalar_count"] += m
    acc["gsrc_scalar_min"] = torch.minimum(acc["gsrc_scalar_min"], scalar_matrix.min(dim=1).values)
    acc["gsrc_scalar_max"] = torch.maximum(acc["gsrc_scalar_max"], scalar_matrix.max(dim=1).values)
    lam = diag["lambda"].detach().float().reshape(-1).clamp(0.0, 1.0)
    acc["gsrc_lambda_hist"] += torch.histc(lam, bins=GSRC_LAMBDA_BINS, min=0.0, max=1.0).to(torch.int64)

    legal = diag["legal"].detach().to(device=device).bool().reshape(m, -1)
    score_values = []
    for key in GSRC_SCORE_KEYS:
        value = diag[key].detach().float().reshape(m, -1)
        if value.shape != legal.shape:
            raise ValueError(f"gsrc diagnostic {key} shape {tuple(value.shape)} != legal {tuple(legal.shape)}")
        score_values.append(value)
    scores = torch.stack(score_values, dim=0).to(torch.float64)                  # (3, m, C)
    acc["gsrc_score_sum_all"] += scores.sum(dim=(1, 2))
    acc["gsrc_score_sumsq_all"] += (scores * scores).sum(dim=(1, 2))
    acc["gsrc_score_count_all"] += int(scores.shape[1] * scores.shape[2])
    legal_expanded = legal.unsqueeze(0).expand_as(scores)
    score_legal = torch.where(legal_expanded, scores, torch.zeros_like(scores))
    acc["gsrc_score_sum_legal"] += score_legal.sum(dim=(1, 2))
    acc["gsrc_score_sumsq_legal"] += (score_legal * score_legal).sum(dim=(1, 2))
    legal_per_row = legal.sum(dtype=torch.int64)
    acc["gsrc_score_count_legal"] += legal_per_row
    acc["gsrc_legal_sum"] += legal_per_row
    acc["gsrc_legal_count"] += int(legal.numel())

    offsets = diag.get("offsets")
    if offsets is None:
        offsets = offsets_out
    if offsets is None:
        raise ValueError("GSRC diagnostics missing offsets")
    offsets = offsets.detach().float().reshape(m, -1, 2)
    moving = offsets[:, 1:, :]
    if moving.shape[1] > 0:
        norm = torch.linalg.vector_norm(moving, dim=-1)                          # (m, K)
        flat_norm = norm.reshape(-1).to(torch.float64)
        acc["gsrc_offset_sum"] += flat_norm.sum()
        acc["gsrc_offset_sumsq"] += (flat_norm * flat_norm).sum()
        acc["gsrc_offset_count"] += int(flat_norm.numel())
        acc["gsrc_offset_min"] = torch.minimum(acc["gsrc_offset_min"], flat_norm.min())
        acc["gsrc_offset_max"] = torch.maximum(acc["gsrc_offset_max"], flat_norm.max())
        acc["gsrc_offset_sat_count"] += (norm > GSRC_OFFSET_SATURATION_PX).sum().to(torch.int64)
        histogram_input = norm.reshape(-1).clamp(GSRC_OFFSET_HIST_RANGE[0], GSRC_OFFSET_HIST_RANGE[1])
        acc["gsrc_offset_hist"] += torch.histc(
            histogram_input, bins=GSRC_OFFSET_HIST_BINS,
            min=GSRC_OFFSET_HIST_RANGE[0], max=GSRC_OFFSET_HIST_RANGE[1]).to(torch.int64)
        k = int(moving.shape[1])
        if k >= 2:
            deltas = moving[:, :, None, :] - moving[:, None, :, :]
            distances = torch.linalg.vector_norm(deltas, dim=-1)                 # (m, K, K)
            pair_mask = torch.triu(torch.ones((k, k), dtype=torch.bool, device=device), diagonal=1)
            pairwise = distances[:, pair_mask]                                   # (m, P)
            flat_pair = pairwise.reshape(-1).to(torch.float64)
            acc["gsrc_pair_sum"] += flat_pair.sum()
            acc["gsrc_pair_sumsq"] += (flat_pair * flat_pair).sum()
            acc["gsrc_pair_count"] += int(flat_pair.numel())
            acc["gsrc_pair_min"] = torch.minimum(acc["gsrc_pair_min"], flat_pair.min())
            acc["gsrc_pair_overlap_count"] += (pairwise < GSRC_PAIR_OVERLAP_PX).sum().to(torch.int64)


# =========================================================================== per-frame forward
CHECK_NAMES = (
    "covered_all_frame_points", "fused_mass_positive", "point_mass_positive",
    "selected_fused_mass_positive", "selected_point_mass_positive", "index_and_views_valid",
)


def frame_outputs(model, frame, device, *, skip_vision=False, collect_stats=False,
                  camera_names=None, return_probabilities=False, device_stats=False):
    """Optimized F05a-equivalent single-frame evaluation with at most one D2H transfer.

    Returns a dict of NumPy results (origin-level predictions/masks, ticket counters,
    layer/gate statistics, GSRC statistics, changes).  With
    ``return_probabilities=True`` the origin-level probabilities ``fused`` / ``point`` /
    ``closed`` (torch float32 on ``device``; ``closed is point``) and transformed
    probabilities are included for reference parity tests / probe use.
    """
    import torch
    from pointcept.datasets.utils import collate_fn

    device = torch.device(device)
    classes = CLASSES
    segment = check_labels(np.asarray(frame["segment"]).reshape(-1))
    num_frame = int(len(segment))
    origin_labels_raw, inverse_np = _origin_mapping(frame, num_frame)
    num_origin = int(len(origin_labels_raw))
    inverse = torch.from_numpy(inverse_np).to(device)
    origin_views = frame.get("original_views")
    if origin_views is not None:
        origin_views = torch.as_tensor(np.asarray(origin_views), device=device, dtype=torch.bool)
        if tuple(origin_views.shape) != (num_origin, 6):
            raise ValueError(f"original_views shape must be {(num_origin, 6)}, got "
                             f"{tuple(origin_views.shape)}: {frame.get('name')}")
    original_mask = frame.get("original_mask")
    if original_mask is not None:
        original_mask = torch.as_tensor(np.asarray(original_mask), device=device,
                                        dtype=torch.bool).reshape(-1)
        if int(original_mask.numel()) != num_origin:
            raise ValueError(f"original_mask length {int(original_mask.numel())} != origin count "
                             f"{num_origin}: {frame.get('name')}")
    if camera_names is None:
        camera_names = frame.get("camera_names")
    view_order = None
    if camera_names is not None:
        view_order = list(camera_permutation(tuple(camera_names)))

    # ---- frame-point and origin-level accumulators (device) ---------------------------
    prob_fused = torch.zeros((num_frame, classes), device=device)
    prob_point = torch.zeros_like(prob_fused)
    mask_count = torch.zeros(num_frame, dtype=torch.int32, device=device)
    covered = torch.zeros(num_frame, dtype=torch.int32, device=device)
    selected_fused = torch.zeros((num_origin, classes), device=device)
    selected_point = torch.zeros_like(selected_fused)
    selected_fused_mass = torch.zeros(num_origin, device=device, dtype=selected_fused.dtype)
    selected_point_mass = torch.zeros(num_origin, device=device, dtype=selected_point.dtype)
    origin_any_accepted = torch.zeros(num_origin, dtype=torch.bool, device=device)
    ticket_counts = torch.zeros(len(TICKET_STAT_KEYS), dtype=torch.int64, device=device)
    violation = torch.zeros((), dtype=torch.bool, device=device)
    layer_rows = torch.zeros(len(LEVEL_NAMES), dtype=torch.int64, device=device)
    layer_valid = torch.zeros(len(LEVEL_NAMES), dtype=torch.int64, device=device)
    gate_hist = torch.zeros(GATE_BINS, dtype=torch.int64, device=device)
    gate_count = torch.zeros((), dtype=torch.int64, device=device)
    gsrc_acc = _new_gsrc_device_acc(device)
    gsrc_active = False

    if origin_views is not None:
        origin_any = origin_views.any(-1)
    elif original_mask is not None:
        origin_any = original_mask
    else:
        origin_any = torch.ones(num_origin, dtype=torch.bool, device=device)

    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"test frame is missing fragment_list: {frame.get('name')}")

    gpu_start = gpu_end = None
    if device_stats and device.type == "cuda":
        gpu_start = torch.cuda.Event(enable_timing=True)
        gpu_end = torch.cuda.Event(enable_timing=True)
        gpu_start.record()

    with torch.inference_mode():
        for fragment in fragments:
            # CPU-side pre-validation of the fragment index (no GPU sync): a bad index must
            # raise a clear ValueError before any index_add_ can hit an out-of-bounds crash.
            raw_index = fragment.get("index") if hasattr(fragment, "get") else None
            if raw_index is not None:
                raw_np = (raw_index.detach().cpu().numpy() if hasattr(raw_index, "detach")
                          else np.asarray(raw_index)).reshape(-1)
                if raw_np.size == 0:
                    raise ValueError(f"empty fragment index (index_and_views_valid): {frame.get('name')}")
                if raw_np.dtype.kind == "f":
                    if not np.all(np.isfinite(raw_np)) or not np.all(raw_np == np.floor(raw_np)):
                        raise ValueError(f"non-integer fragment index (index_and_views_valid): {frame.get('name')}")
                raw_int = raw_np.astype(np.int64)
                if (raw_int.min() < 0 or raw_int.max() >= num_frame
                        or len(np.unique(raw_int)) != len(raw_int)):
                    raise ValueError(
                        f"fragment index out of range or duplicated (index_and_views_valid): "
                        f"{frame.get('name')}")
            collated = collate_fn([fragment])
            data = {key: (value.to(device, non_blocking=True) if hasattr(value, "to") else value)
                    for key, value in collated.items()}
            output = model.forward_point_only(data) if skip_vision else model(data)
            logits_fused = output["seg_logits"].float()
            logits_point = output["point_logits"].float()
            index = data["index"].long().reshape(-1)
            nrows = int(index.numel())
            if nrows == 0:
                raise ValueError(f"empty fragment: {frame.get('name')}")
            if logits_fused.shape[0] != nrows or logits_point.shape[0] != nrows:
                raise ValueError(f"fragment logits rows do not match index count: {frame.get('name')}")

            # ---- device-side index validation without a Python scalar sync -------------
            sorted_index = torch.sort(index).values
            bad_index = (index < 0).any() | (index >= num_frame).any()
            if nrows > 1:
                bad_index = bad_index | (sorted_index[1:] == sorted_index[:-1]).any()
            violation = violation | bad_index

            fused_probability = logits_fused.softmax(-1)
            point_probability = logits_point.softmax(-1)
            prob_fused.index_add_(0, index, fused_probability)
            prob_point.index_add_(0, index, point_probability)
            correction = output["correction_mask"].to(device).bool().reshape(-1)
            if int(correction.numel()) != nrows:
                raise ValueError(f"correction_mask rows do not match index count: {frame.get('name')}")
            mask_count.index_add_(0, index, correction.to(torch.int32))
            covered.index_add_(0, index, torch.ones_like(index, dtype=torch.int32))

            reported = None
            if "correction_views" in output:
                reported = output["correction_views"].to(device).bool()
                if reported.dim() != 2 or reported.shape[1] != 6 or int(reported.shape[0]) != nrows:
                    raise ValueError(f"correction_views has invalid shape: {tuple(reported.shape)}")
                violation = violation | (reported.any(-1) != correction).any()
                if view_order is not None and view_order != list(range(reported.shape[1])):
                    reported = reported[:, view_order]

            # ---- per-ticket accumulation (exact F05a semantics, vectorized) ------------
            order = torch.argsort(index)
            ordered_index = index[order]
            positions = torch.searchsorted(ordered_index, inverse).clamp(max=nrows - 1)
            found = ordered_index[positions] == inverse
            rows = torch.where(found, order[positions], torch.full_like(positions, -1))
            origins = torch.nonzero(rows >= 0, as_tuple=True)[0]
            rep_index = rows[origins]
            rep_writable = correction[rep_index]
            rep_views = reported[rep_index] if reported is not None else None
            eligible = ticket_eligible(
                origin_views[origins] if origin_views is not None else None,
                rep_views, rep_writable,
                original_mask[origins] if original_mask is not None else None)
            fused_ticket = fused_probability[rep_index]
            point_ticket = point_probability[rep_index]
            chosen_ticket = torch.where(eligible.unsqueeze(-1), fused_ticket, point_ticket)
            selected_fused.index_add_(0, origins, chosen_ticket)
            selected_point.index_add_(0, origins, point_ticket)
            selected_fused_mass.index_add_(0, origins, chosen_ticket.sum(-1))
            selected_point_mass.index_add_(0, origins, point_ticket.sum(-1))
            origin_any_accepted[origins] |= eligible
            native_accept = rep_writable & origin_any[origins]
            ticket_counts[0] += int(origins.numel())
            ticket_counts[1] += rep_writable.sum()
            ticket_counts[2] += eligible.sum()
            ticket_counts[3] += (rep_writable & ~eligible).sum()
            ticket_counts[4] += (~rep_writable).sum()
            ticket_counts[5] += native_accept.sum()
            ticket_counts[6] += (native_accept & ~eligible).sum()

            # ---- F05a mechanism statistics (device accumulators) -----------------------
            if collect_stats and "correction_gate" in output:
                gate = output["correction_gate"].detach().float().reshape(-1)
                if int(gate.numel()) == nrows:
                    gate_own = gate[correction]
                else:
                    gate_own = gate
                if int(gate_own.numel()):
                    gate_hist += torch.histc(gate_own.clamp(0.0, 1.0), bins=GATE_BINS,
                                             min=0.0, max=1.0).to(torch.int64)
                    gate_count += int(gate_own.numel())
                for position, name in enumerate(LEVEL_NAMES):
                    layer_rows[position] += torch.as_tensor(
                        output[f"lab_layer_rows_{name}"]).detach().to(device=device).to(torch.int64)
                    layer_valid[position] += torch.as_tensor(
                        output[f"lab_layer_valid_{name}"]).detach().to(device=device).to(torch.int64)

            # ---- GSRC diagnostics --------------------------------------------------------
            if collect_stats and any(key in output for key in
                                     ("gsrc_diagnostics", "gsrc_offsets", "gsrc_legal",
                                      "gsrc_supported_rows")):
                gsrc_active = True
                _accumulate_gsrc_output(gsrc_acc, output, device)

    if gpu_end is not None:
        gpu_end.record()

    # ---- normalization, final checks and predictions (all still on device) ------------
    masses = prob_fused.sum(-1, keepdim=True)
    fused_mass_ok = (masses > 0).all()
    prob_fused = prob_fused / masses
    point_masses = prob_point.sum(-1, keepdim=True)
    point_mass_ok = (point_masses > 0).all()
    prob_point = prob_point / point_masses
    selected_fused_mass_ok = (selected_fused_mass > 0).all()
    selected_point_mass_ok = (selected_point_mass > 0).all()
    fused_origin = selected_fused / selected_fused_mass.unsqueeze(-1)
    point_origin = selected_point / selected_point_mass.unsqueeze(-1)
    mask_origin = origin_any_accepted
    if original_mask is not None:
        mask_origin = mask_origin & original_mask
    mask_transformed = mask_count > 0
    checks = torch.stack([
        (covered > 0).all(), fused_mass_ok, point_mass_ok,
        selected_fused_mass_ok, selected_point_mass_ok, ~violation,
    ]).to(torch.int64)
    fused_argmax = fused_origin.argmax(-1)
    point_argmax = point_origin.argmax(-1)
    changed = fused_argmax != point_argmax
    changes_dev = torch.stack([
        (changed & mask_origin).sum(), (changed & ~mask_origin).sum(),
        mask_origin.sum(), (~mask_origin).sum(),
    ]).to(torch.int64)

    # ---- single packed D2H transfer ----------------------------------------------------
    parts = [
        fused_argmax.to(torch.float64).reshape(-1),
        point_argmax.to(torch.float64).reshape(-1),
        mask_origin.to(torch.float64).reshape(-1),
        ticket_counts.to(torch.float64),
        layer_rows.to(torch.float64),
        layer_valid.to(torch.float64),
        gate_hist.to(torch.float64),
        gate_count.to(torch.float64).reshape(1),
        changes_dev.to(torch.float64),
        checks.to(torch.float64),
    ]
    for name in GSRC_ARRAY_NAMES:
        parts.append(gsrc_acc[name].to(torch.float64).reshape(-1))
    if return_probabilities:
        parts.extend([
            prob_fused.to(torch.float64).reshape(-1),
            prob_point.to(torch.float64).reshape(-1),
            fused_origin.to(torch.float64).reshape(-1),
            point_origin.to(torch.float64).reshape(-1),
            mask_transformed.to(torch.float64).reshape(-1),
        ])
    host = torch.cat(parts).cpu().numpy()
    gpu_forward_ms = None
    if gpu_start is not None:
        gpu_forward_ms = float(gpu_start.elapsed_time(gpu_end))

    cursor = 0

    def take(count, dtype=np.float64, shape=None):
        nonlocal cursor
        chunk = host[cursor:cursor + count]
        cursor += count
        if shape is None:
            return chunk.astype(dtype, copy=True)
        return chunk.reshape(shape).astype(dtype, copy=True)

    fused_argmax_np = take(num_origin, np.int64)
    point_argmax_np = take(num_origin, np.int64)
    mask_np = take(num_origin, np.bool_)
    ticket_np = take(len(TICKET_STAT_KEYS), np.int64)
    layer_rows_np = take(len(LEVEL_NAMES), np.int64)
    layer_valid_np = take(len(LEVEL_NAMES), np.int64)
    gate_hist_np = take(GATE_BINS, np.int64)
    gate_count_np = int(take(1)[0])
    changes_np = take(len(CHANGE_KEYS), np.int64)
    checks_np = take(len(CHECK_NAMES)) > 0.5
    gsrc_arrays = {}
    for name, shape, dtype in GSRC_ARRAY_SPEC:
        count = int(np.prod(shape)) if shape else 1
        if shape:
            gsrc_arrays[name] = take(count, dtype, shape)
        else:
            gsrc_arrays[name] = np.array(take(1, dtype)[0], dtype=dtype)
    probability_outputs = {}
    if return_probabilities:
        fused_transformed_host = take(num_frame * classes, np.float32, (num_frame, classes))
        point_transformed_host = take(num_frame * classes, np.float32, (num_frame, classes))
        fused_origin_host = take(num_origin * classes, np.float32, (num_origin, classes))
        point_origin_host = take(num_origin * classes, np.float32, (num_origin, classes))
        mask_transformed_host = take(num_frame, np.bool_)

        def _tensor(array):
            return torch.from_numpy(np.ascontiguousarray(array)).to(device)

        point_tensor = _tensor(point_origin_host)
        probability_outputs = {
            "fused": _tensor(fused_origin_host),
            "point": point_tensor,
            "closed": point_tensor,
            "fused_transformed": _tensor(fused_transformed_host),
            "point_transformed": _tensor(point_transformed_host),
            "mask_transformed": _tensor(mask_transformed_host),
        }
    if cursor != host.size:
        raise RuntimeError(f"internal transfer layout mismatch: consumed {cursor}/{host.size}")

    if not checks_np.all():
        failed = [name for name, ok in zip(CHECK_NAMES, checks_np) if not ok]
        raise ValueError(f"frame evaluation hard checks failed ({', '.join(failed)}): "
                         f"{frame.get('name')}")

    if "origin_segment" in frame:
        labels = origin_labels_raw
    else:
        labels = segment
    labels = check_labels(np.asarray(labels).reshape(-1))
    if len(labels) != num_origin:
        raise ValueError(f"origin labels ({len(labels)}) and origin probabilities ({num_origin}) disagree: "
                         f"{frame.get('name')}")

    result = {
        "fused_argmax": fused_argmax_np,
        "point_argmax": point_argmax_np,
        "mask": mask_np,
        "ticket_stats": {key: int(value) for key, value in zip(TICKET_STAT_KEYS, ticket_np)},
        "layer_rows": layer_rows_np,
        "layer_valid": layer_valid_np,
        "gate_hist": gate_hist_np,
        "gate_count": gate_count_np,
        "changes": {key: int(value) for key, value in zip(CHANGE_KEYS, changes_np)},
        "gsrc": gsrc_arrays if gsrc_active else None,
        "gsrc_active": bool(gsrc_active),
        "labels": labels,
        "checks": {name: bool(ok) for name, ok in zip(CHECK_NAMES, checks_np)},
        "gpu_forward_ms": gpu_forward_ms,
        "device_stats": bool(device_stats),
        "frame_name": frame.get("name"),
    }
    result.update(probability_outputs)
    return result


# =========================================================================== accumulators
def accumulator_spec(num_scenes):
    """Ordered accumulator layout: {name: (shape, dtype, reducer)}."""
    S = int(num_scenes)
    K = len(STRATA_NAMES)
    C = CLASSES
    spec = {
        "matrix_fused": ((C, C), np.int64, "sum"),
        "matrix_point": ((C, C), np.int64, "sum"),
        "scene_fused": ((S, C * C), np.int64, "sum"),
        "scene_point": ((S, C * C), np.int64, "sum"),
        "regions_fused": ((len(REGION_NAMES), C, C), np.int64, "sum"),
        "regions_point": ((len(REGION_NAMES), C, C), np.int64, "sum"),
        "strata_fused": ((K, C, C), np.int64, "sum"),
        "strata_point": ((K, C, C), np.int64, "sum"),
        "transitions": ((len(TRANSITION_KEYS),), np.int64, "sum"),
        "changes": ((len(CHANGE_KEYS),), np.int64, "sum"),
        "tickets": ((len(TICKET_STAT_KEYS),), np.int64, "sum"),
        "layer_rows": ((len(LEVEL_NAMES),), np.int64, "sum"),
        "layer_valid": ((len(LEVEL_NAMES),), np.int64, "sum"),
        "gate_hist": ((GATE_BINS,), np.int64, "sum"),
        "gate_count": ((), np.int64, "sum"),
        "frames": ((), np.int64, "sum"),
    }
    for name, shape, dtype in GSRC_ARRAY_SPEC:
        reducer = "min" if name in GSRC_MIN_NAMES else ("max" if name in GSRC_MAX_NAMES else "sum")
        spec[name] = (shape, dtype, reducer)
    return spec


def accumulator_reducers():
    return {name: reducer for name, (_shape, _dtype, reducer) in accumulator_spec(1).items()
            if reducer != "sum"}


def new_accumulators(num_scenes):
    """Fresh zero / +inf(min) / -inf(max) accumulator dict for one block."""
    accumulators = {}
    for name, (shape, dtype, reducer) in accumulator_spec(num_scenes).items():
        if reducer == "min":
            accumulators[name] = np.full(shape, np.inf, dtype=dtype)
        elif reducer == "max":
            accumulators[name] = np.full(shape, -np.inf, dtype=dtype)
        else:
            accumulators[name] = np.zeros(shape, dtype=dtype)
    return accumulators


def accumulate_frame(acc, outputs, masks, *, scene_row, num_classes=CLASSES):
    """Merge one frame's outputs into a block accumulator (CPU NumPy, integer exact)."""
    labels = check_labels(np.asarray(outputs["labels"]).reshape(-1), classes=num_classes)
    fused = np.asarray(outputs["fused_argmax"], dtype=np.int64).reshape(-1)
    point = np.asarray(outputs["point_argmax"], dtype=np.int64).reshape(-1)
    mask = np.asarray(outputs["mask"], dtype=bool).reshape(-1)
    if not (len(labels) == len(fused) == len(point) == len(mask)):
        raise ValueError("frame outputs have inconsistent origin-level lengths")
    kept = (labels >= 0) & (labels < num_classes)
    for key in ("changes",):
        if key not in outputs:
            raise ValueError("frame outputs missing changes")
    # ---- confusion matrices ------------------------------------------------------------
    matrix_fused = matrix_from(fused, labels, classes=num_classes)
    matrix_point = matrix_from(point, labels, classes=num_classes)
    acc["matrix_fused"] += matrix_fused
    acc["matrix_point"] += matrix_point
    row = int(scene_row)
    acc["scene_fused"][row] += matrix_fused.reshape(-1)
    acc["scene_point"][row] += matrix_point.reshape(-1)
    # ---- strata + regions --------------------------------------------------------------
    for position, name in enumerate(STRATA_NAMES):
        if name not in masks:
            raise ValueError(f"strata mask {name!r} is missing")
        stratum = np.asarray(masks[name], dtype=bool).reshape(-1)
        if len(stratum) != len(labels):
            raise ValueError(f"strata mask {name!r} length {len(stratum)} != {len(labels)}")
        keep = stratum & kept
        if not keep.any():
            continue
        if name == "all":
            region_matrix_fused, region_matrix_point = matrix_fused, matrix_point
        else:
            region_matrix_fused = matrix_from(fused[keep], labels[keep], classes=num_classes)
            region_matrix_point = matrix_from(point[keep], labels[keep], classes=num_classes)
        acc["strata_fused"][position] += region_matrix_fused
        acc["strata_point"][position] += region_matrix_point
        if name in _REGION_INDEX:
            region = _REGION_INDEX[name]
            acc["regions_fused"][region] += region_matrix_fused
            acc["regions_point"][region] += region_matrix_point
    # ---- transitions -------------------------------------------------------------------
    point_ok = point == labels
    fused_ok = fused == labels
    changed = fused != point
    wrong_to_right = kept & ~point_ok & fused_ok
    right_to_wrong = kept & point_ok & ~fused_ok
    wrong_to_other = kept & ~point_ok & ~fused_ok & changed
    wrong_stays = kept & ~point_ok & ~fused_ok & ~changed
    acc["transitions"] += np.array([
        int(kept.sum()), int((changed & kept).sum()),
        int(wrong_to_right.sum()), int(right_to_wrong.sum()),
        int(wrong_to_other.sum()), int(wrong_stays.sum()),
        int(wrong_to_right.sum()) - int(right_to_wrong.sum()),
    ], dtype=np.int64)
    # ---- fused-vs-point changes (hard outside-zero check) ------------------------------
    local_changes = change_counts(fused, point, mask)
    reported_changes = outputs.get("changes")
    if reported_changes is not None:
        for key in CHANGE_KEYS:
            if int(reported_changes[key]) != int(local_changes[key]):
                raise RuntimeError(
                    f"device/CPU change-count mismatch for {key}: device={reported_changes[key]} "
                    f"cpu={local_changes[key]} ({outputs.get('frame_name')})")
    acc["changes"] += np.array([int(local_changes[key]) for key in CHANGE_KEYS], dtype=np.int64)
    if int(local_changes["changed_outside"]) != 0:
        raise RuntimeError(
            f"outside changes = {local_changes['changed_outside']} (argmax changed on points with "
            f"mask=False), violating the m=0 hard constraint ({outputs.get('frame_name')})")
    # ---- tickets / layers / gate -------------------------------------------------------
    ticket_stats = outputs.get("ticket_stats") or {}
    acc["tickets"] += np.array([int(ticket_stats.get(key, 0)) for key in TICKET_STAT_KEYS],
                               dtype=np.int64)
    acc["layer_rows"] += np.asarray(outputs.get("layer_rows", np.zeros(len(LEVEL_NAMES))),
                                    dtype=np.int64)
    acc["layer_valid"] += np.asarray(outputs.get("layer_valid", np.zeros(len(LEVEL_NAMES))),
                                     dtype=np.int64)
    acc["gate_hist"] += np.asarray(outputs.get("gate_hist", np.zeros(GATE_BINS)), dtype=np.int64)
    acc["gate_count"] += int(outputs.get("gate_count", 0))
    acc["frames"] += 1
    # ---- GSRC statistics (sum/min/max merge) -------------------------------------------
    gsrc = outputs.get("gsrc")
    if gsrc is not None:
        for name in GSRC_ARRAY_NAMES:
            if name not in gsrc:
                raise ValueError(f"frame GSRC statistics missing {name!r}")
            value = np.asarray(gsrc[name])
            if name in GSRC_MIN_NAMES:
                np.minimum(acc[name], value, out=acc[name])
            elif name in GSRC_MAX_NAMES:
                np.maximum(acc[name], value, out=acc[name])
            else:
                acc[name] += value
    return acc


# =========================================================================== summary construction
TIMING_SCOPE = (
    "wall_ms per frame = waiting for the next prepared frame (data/prefetch) + consumer "
    "work (fragment forwards, one packed D2H, CPU metrics, stats accumulation); block "
    "commit time excluded. Only frames evaluated in THIS invocation are timed; resumed "
    "runs time only recomputed frames. Block shard metadata keeps prior per-block wall "
    "seconds for provenance."
)
STAT_DEFINITIONS = {
    "mean": "arithmetic mean over supported (own/m=1) fragment rows; each fragment occurrence is one row (overlapping fragments therefore contribute repeated votes, consistent with ticket accounting)",
    "std": "population standard deviation (unbiased=False, sqrt(max(E[x^2]-E[x]^2, 0)))",
    "lambda": "reliability gate lambda per supported row; 20-bin histogram over [0,1]; all zeros under --force-lambda-zero",
    "center_weight": "softmax weight of the centre candidate per supported row",
    "entropy": "normalised entropy of candidate weights per supported row",
    "depth_support_rate": "fraction of legal candidates with independent depth support per supported row",
    "depth_span": "max-min normalised depth difference over known legal candidates (>=2 known), clamped [0,32]",
    "valid_candidates": "number of legal candidates per supported row (centre included)",
    "candidate_validity_ratio": "legal candidate entries / (supported rows x candidates) over the whole run",
    "offset_abs": "Euclidean norm of moving candidate offsets in input pixels; centre zero excluded; includes fixed (F9/F5) and dynamic (D5/D5-MidKey) non-centre candidates; matches train scalar-diagnostics convention",
    "offset_abs_p90": "linear-interpolated 90th percentile of the 200-bin histogram over [0,20] px (bin width 0.1 px); histogram estimate",
    "offset_saturation_rate": "fraction of moving-candidate norms > 0.95*14 = 13.3 px (same threshold as train telemetry)",
    "pairwise_distance": "Euclidean distances between every unordered pair of moving candidates (centre excluded), upper triangle; mean/min/std over all supported rows and pairs; overlap_rate = fraction of pairs with distance < 1.0 px",
    "score_abs": "|S_sem|, |S_geo|, |S_pos| over supported-row x candidate entries (illegal entries are 0 -> *_mean); *_mean_legal restricts to legal candidate entries; labels semantic/geometry/position",
    "gate_increment": "zero-initialised reliability increment added to the F05a gate logit per supported row",
    "beta": "position prior scale softplus(beta_raw) of the GSRC network (model parameter, not a per-frame statistic)",
    "forced_lambda_zero": "whether the evaluator set model.lab_gsrc.force_lambda_zero=True after loading weights (same state_dict, no new parameters)",
}


def _condition_semantics(condition):
    spec = gsrc_protocol.CONDITION_SPECS.get(condition) or {}
    if condition == "clean":
        return "six cameras, original upstream raw masks and clean projection (identity geometry)"
    if condition == "only_front":
        return ("only CAM_FRONT kept; other camera image_mask columns closed; model structure and "
                "image forward unchanged; clean-geometry strata unchanged")
    if condition == "none":
        return ("all six camera image_mask columns closed; correction mask m is all False; fused "
                "equals point logits bitwise; ticket fallback sends every ticket to point head")
    stress = spec.get("stress")
    return (f"six cameras, original raw masks, clean-geometry perturbation {json.dumps(stress, ensure_ascii=False)}; "
            "projection/stress is applied to model input only; strata/regions use clean geometry")


def _build_gsrc_stats(acc, *, available, reason, beta, forced_lambda_zero):
    """Assemble the GSRC mechanism statistics block from integer/float accumulators."""
    counts = acc.get("gsrc_scalar_count")
    if counts is None:
        counts = np.zeros(len(GSRC_SCALAR_KEYS), dtype=np.int64)
    supported_rows = int(counts[0]) if len(counts) else 0
    scalar = {}
    for index, key in enumerate(GSRC_SCALAR_KEYS):
        total = float(acc["gsrc_scalar_sum"][index])
        sumsq = float(acc["gsrc_scalar_sumsq"][index])
        count = int(counts[index])
        mean, std = _mean_std_from_sums(total, sumsq, count)
        scalar[key] = {
            "mean": mean, "std": std,
            "min": _finite_or_none(acc["gsrc_scalar_min"][index]) if count > 0 else None,
            "max": _finite_or_none(acc["gsrc_scalar_max"][index]) if count > 0 else None,
            "count": count,
        }
    lambda_counts = [int(value) for value in np.asarray(acc["gsrc_lambda_hist"]).reshape(-1)]
    lambda_total = int(sum(lambda_counts))
    midpoints = (np.arange(GSRC_LAMBDA_BINS, dtype=np.float64) + 0.5) / GSRC_LAMBDA_BINS
    lambda_hist_mean = (float((np.asarray(lambda_counts, dtype=np.float64) * midpoints).sum() / lambda_total)
                        if lambda_total else None)

    off_count = int(acc["gsrc_offset_count"])
    off_mean, off_std = _mean_std_from_sums(float(acc["gsrc_offset_sum"]),
                                            float(acc["gsrc_offset_sumsq"]), off_count)
    off_p90 = histogram_p90(acc["gsrc_offset_hist"]) if off_count > 0 else None
    off_min = _finite_or_none(acc["gsrc_offset_min"]) if off_count > 0 else None
    off_max = _finite_or_none(acc["gsrc_offset_max"]) if off_count > 0 else None
    saturation_rate = (int(acc["gsrc_offset_sat_count"]) / off_count) if off_count else None

    pair_count = int(acc["gsrc_pair_count"])
    pair_mean, pair_std = _mean_std_from_sums(float(acc["gsrc_pair_sum"]),
                                              float(acc["gsrc_pair_sumsq"]), pair_count)
    pair_min = _finite_or_none(acc["gsrc_pair_min"]) if pair_count > 0 else None
    overlap_rate = (int(acc["gsrc_pair_overlap_count"]) / pair_count) if pair_count else None

    legal_count = int(acc["gsrc_legal_count"])
    legal_sum = int(acc["gsrc_legal_sum"])
    validity_ratio = (legal_sum / legal_count) if legal_count else None

    score_abs = {}
    for index, label in enumerate(GSRC_SCORE_LABELS):
        count_all = int(acc["gsrc_score_count_all"][index])
        mean_all, std_all = _mean_std_from_sums(float(acc["gsrc_score_sum_all"][index]),
                                                float(acc["gsrc_score_sumsq_all"][index]), count_all)
        count_legal = int(acc["gsrc_score_count_legal"][index])
        mean_legal, std_legal = _mean_std_from_sums(float(acc["gsrc_score_sum_legal"][index]),
                                                    float(acc["gsrc_score_sumsq_legal"][index]), count_legal)
        score_abs[label] = {
            "mean": mean_all, "std": std_all, "count": count_all,
            "mean_legal": mean_legal, "std_legal": std_legal, "count_legal": count_legal,
        }

    stats = {
        "available": bool(available),
        "unavailable_reason": reason,
        "supported_rows": supported_rows,
        "lambda": scalar["lambda"],
        "center_weight": scalar["center_weight"],
        "entropy": scalar["entropy"],
        "valid_candidates": scalar["valid_candidates"],
        "depth_support_rate": scalar["depth_support_rate"],
        "depth_span": scalar["depth_span"],
        "feature_diff": scalar["feature_diff"],
        "gap": scalar["gap"],
        "gate_increment": scalar["gate_increment"],
        "lambda_histogram": {
            "bins": GSRC_LAMBDA_BINS,
            "range": list(GSRC_LAMBDA_RANGE),
            "counts": lambda_counts,
            "normalized": ([(value / lambda_total) if lambda_total else None for value in lambda_counts]
                           if lambda_total else None),
            "mean_from_histogram": lambda_hist_mean,
            "note": ("20 uniform bins over [0,1]; lambda is a sigmoid output in (0,1) or exactly 0 "
                     "under --force-lambda-zero (all zeros fall in bin 0); histogram mean uses bin midpoints"),
        },
        "candidate_validity_ratio": validity_ratio,
        "legal_candidates": legal_sum,
        "candidate_slots": legal_count,
        "offset_abs": {
            "mean": off_mean, "std": off_std, "min": off_min, "max": off_max, "p90": off_p90,
            "p90_method": ("linear-interpolated 90th percentile from the 200-bin histogram over "
                           "[0,20] px (bin width 0.1 px); histogram estimate, not an exact order statistic"),
            "saturation_rate": saturation_rate,
            "saturation_threshold_px": GSRC_OFFSET_SATURATION_PX,
            "count": off_count,
            "histogram": {
                "bins": GSRC_OFFSET_HIST_BINS,
                "range": list(GSRC_OFFSET_HIST_RANGE),
                "counts": [int(value) for value in np.asarray(acc["gsrc_offset_hist"]).reshape(-1)],
                "truncation": GSRC_OFFSET_TRUNCATION,
            },
            "note": ("moving candidates only (centre zero excluded): fixed outer candidates for F9/F5 "
                     "and dynamic non-centre candidates for D5/D5-MidKey; same convention as train "
                     "scalar diagnostics"),
        },
        "pairwise_distance": {
            "mean": pair_mean, "std": pair_std, "min": pair_min, "count": pair_count,
            "overlap_rate": overlap_rate, "overlap_threshold_px": GSRC_PAIR_OVERLAP_PX,
            "note": ("Euclidean distances among moving candidates (centre excluded), unordered pairs "
                     "(upper triangle); overlap_rate = fraction of pairs with distance < 1.0 px"),
        },
        "score_abs": score_abs,
        "beta": beta,
        "forced_lambda_zero": bool(forced_lambda_zero),
        # ---- flat convenience aliases (all None / 0 when unavailable) ------------------
        "lambda_mean": scalar["lambda"]["mean"],
        "lambda_std": scalar["lambda"]["std"],
        "center_weight_mean": scalar["center_weight"]["mean"],
        "center_weight_std": scalar["center_weight"]["std"],
        "entropy_mean": scalar["entropy"]["mean"],
        "entropy_std": scalar["entropy"]["std"],
        "depth_support_rate_mean": scalar["depth_support_rate"]["mean"],
        "depth_support_rate_std": scalar["depth_support_rate"]["std"],
        "depth_span_mean": scalar["depth_span"]["mean"],
        "depth_span_std": scalar["depth_span"]["std"],
        "valid_candidates_mean": scalar["valid_candidates"]["mean"],
        "feature_diff_mean": scalar["feature_diff"]["mean"],
        "gap_mean": scalar["gap"]["mean"],
        "gate_increment_mean": scalar["gate_increment"]["mean"],
        "offset_abs_mean": off_mean,
        "offset_abs_std": off_std,
        "offset_abs_min": off_min,
        "offset_abs_max": off_max,
        "offset_abs_p90": off_p90,
        "offset_saturation_rate": saturation_rate,
        "pairwise_distance_mean": pair_mean,
        "pairwise_distance_min": pair_min,
        "pairwise_distance_std": pair_std,
        "overlap_rate": overlap_rate,
        "sem_abs_mean": score_abs["semantic"]["mean"],
        "geo_abs_mean": score_abs["geometry"]["mean"],
        "pos_abs_mean": score_abs["position"]["mean"],
        "sem_abs_mean_legal": score_abs["semantic"]["mean_legal"],
        "geo_abs_mean_legal": score_abs["geometry"]["mean_legal"],
        "pos_abs_mean_legal": score_abs["position"]["mean_legal"],
        "beta": beta,
        "forced_lambda_zero": bool(forced_lambda_zero),
    }
    if not available:
        # explicit guard: never fabricate mechanism values when the statistics were not collected
        stats["supported_rows"] = 0
        for key in ("lambda_mean", "lambda_std", "center_weight_mean", "center_weight_std",
                    "entropy_mean", "entropy_std", "depth_support_rate_mean",
                    "depth_support_rate_std", "depth_span_mean", "depth_span_std",
                    "valid_candidates_mean", "feature_diff_mean", "gap_mean",
                    "gate_increment_mean", "offset_abs_mean", "offset_abs_std",
                    "offset_abs_min", "offset_abs_max", "offset_abs_p90",
                    "offset_saturation_rate", "pairwise_distance_mean",
                    "pairwise_distance_min", "pairwise_distance_std", "overlap_rate",
                    "sem_abs_mean", "geo_abs_mean", "pos_abs_mean", "sem_abs_mean_legal",
                    "geo_abs_mean_legal", "pos_abs_mean_legal", "candidate_validity_ratio"):
            stats[key] = None
    return stats


def _default_gsrc_describe(gsrc_cfg, gsrc_parameters):
    cfg = gsrc_cfg or {}
    return {
        "variant": cfg.get("variant"), "enabled": bool(cfg.get("enabled", False)),
        "candidate_count": cfg.get("candidate_count", 1),
        "dynamic": cfg.get("variant") in ("D5", "D5-MidKey"),
        "midkey": cfg.get("variant") == "D5-MidKey",
        "force_lambda_zero": bool(cfg.get("force_lambda_zero", False)),
        "parameters": gsrc_parameters,
    }


def build_summary(acc, *, protocol, weight, weight_meta, condition, role, tta, frames,
                  tta_pipelines, skip_vision=False, forced_lambda_zero=False, scene_tokens,
                  blocks=None, gsrc_cfg=None, gsrc_describe=None, gsrc_parameters=None,
                  beta=None, cache=None, timing=None, peak_gpu_bytes=0, resume=None,
                  config_path=None, identity_digest=None, audit=None, provenance=None,
                  frozen=None, correction_parameters=0, trainable_total=0,
                  test_aug_count=None, focus_per_class=True):
    """Build the strict-JSON summary dictionary from merged accumulators + run context."""
    record = _record()
    weight_meta = weight_meta or {}
    protocol = protocol or {}
    protocol_body = protocol.get("protocol") or {}
    fusion_block = protocol.get("fusion") or {}
    run_id = ((protocol.get("v3") or {}).get("run_id") or weight_meta.get("run_id")
              or protocol.get("id"))
    metrics_fused = record.scores(np.asarray(acc["matrix_fused"]))
    metrics_point = record.scores(np.asarray(acc["matrix_point"]))
    strata_fused_scores = {name: record.scores(np.asarray(acc["strata_fused"][index]))
                           for index, name in enumerate(STRATA_NAMES)}
    strata_point_scores = {name: record.scores(np.asarray(acc["strata_point"][index]))
                           for index, name in enumerate(STRATA_NAMES)}
    strata_fused_sorted = {name: strata_fused_scores[name] for name in sorted(strata_fused_scores)}
    strata_point_sorted = {name: strata_point_scores[name] for name in sorted(strata_point_scores)}

    # ---- mechanism statistics ----------------------------------------------------------
    layer_rows = np.asarray(acc["layer_rows"], dtype=np.int64)
    layer_valid = np.asarray(acc["layer_valid"], dtype=np.int64)
    layers = {}
    for position, name in enumerate(LEVEL_NAMES):
        rows = int(layer_rows[position])
        valid = int(layer_valid[position])
        layers[name] = {"rows": rows, "valid_rows": valid,
                        "valid_row_ratio": (float(valid) / rows) if rows else None}
    gate_hist = np.asarray(acc["gate_hist"], dtype=np.int64).astype(np.float64)
    gate_count = int(acc["gate_count"])
    gate_midpoints = (np.arange(GATE_BINS, dtype=np.float64) + 0.5) / GATE_BINS
    gate = {
        "bins": GATE_BINS, "range": [0.0, 1.0], "count": gate_count,
        "histogram": [float(value) for value in gate_hist],
        "histogram_normalized": ([float(value) / gate_count for value in gate_hist]
                                 if gate_count else None),
        "mean": (float((gate_hist * gate_midpoints).sum()) / gate_count if gate_count else None),
        "filtered_to_own": True,
        "note": ("correction gate sigmoid values restricted to own rows (m=1); each fragment "
                 "occurrence is one row; each layer's row/valid counts are per-fragment sums"),
    }
    ticket_totals = {key: int(value) for key, value in zip(TICKET_STAT_KEYS, acc["tickets"])}
    total_tickets = ticket_totals["tickets_total"]
    fallback = {
        **ticket_totals,
        "accepted_coverage": (ticket_totals["accepted_tickets"] / total_tickets) if total_tickets else None,
        "native_write_coverage": ((ticket_totals["native_would_write_tickets"] / total_tickets)
                                  if total_tickets else None),
        "native_minus_ticket_write_tickets": (ticket_totals["native_would_write_tickets"]
                                               - ticket_totals["accepted_tickets"]),
        "per_ticket_fallback_changed_result": bool(
            ticket_totals["native_blocked_tickets"] > 0 or ticket_totals["fallback_illegal_tickets"] > 0),
        "note": ("V3 per-ticket fallback (TTA1: one vote per fragment occurrence): each origin is "
                 "linked to its representative frame row through the frame-level inverse. A ticket "
                 "accepts the representative row's fused probability only when (origin_legal_views "
                 "& reported_views).any(-1); otherwise that ticket uses the same ticket's point-head "
                 "probability on the same representative row, then totals are mass-normalised. "
                 "tickets_total = origin x ticket occurrences; rep_writable_tickets = representative "
                 "row own=True; accepted_tickets = eligible tickets; fallback_illegal_tickets = "
                 "representative writable but no shared legal view (blocked); native_fallback_tickets "
                 "= representative not writable; native_would_write_tickets/native_blocked_tickets = "
                 "old any-mask rule would write / among them blocked per ticket. Under --skip-vision "
                 "no correction_views are reported, so every ticket falls back to point head."),
    }
    transitions = {key: int(value) for key, value in zip(TRANSITION_KEYS, acc["transitions"])}
    changes = {key: int(value) for key, value in zip(CHANGE_KEYS, acc["changes"])}
    outside_changes_all_tta = int(changes["changed_outside"])
    outside_changes_zero = bool(outside_changes_all_tta == 0 and changes["changed_outside"] == 0)
    closed_equals_point = True  # closed_vision is the same tensor as point_head by construction

    gsrc_cfg = gsrc_cfg or {"enabled": False, "variant": "B0"}
    gsrc_enabled = bool(gsrc_cfg.get("enabled", False))
    if not gsrc_enabled:
        stats_reason = "baseline_no_gsrc"
    elif skip_vision:
        stats_reason = "skipped_vision"
    else:
        stats_reason = None
    stats_available = stats_reason is None
    gsrc_stats = _build_gsrc_stats(acc, available=stats_available, reason=stats_reason, beta=beta,
                                   forced_lambda_zero=bool(forced_lambda_zero))
    if gsrc_describe is None:
        gsrc_describe = _default_gsrc_describe(gsrc_cfg, gsrc_parameters)
    gsrc_block = {
        "enabled": gsrc_enabled,
        "variant": (gsrc_cfg.get("variant") if gsrc_cfg else None) or gsrc_describe.get("variant"),
        "config": gsrc_cfg,
        "describe": gsrc_describe,
        "parameters": (int(gsrc_parameters) if gsrc_parameters is not None else None),
        "beta": beta,
        "forced_lambda_zero": bool(forced_lambda_zero),
        "stats_available": stats_available,
        "stats_unavailable_reason": stats_reason,
        "stats": gsrc_stats,
        "stat_definitions": STAT_DEFINITIONS,
        "note": ("GSRC statistics are accumulated on the device from detached model outputs "
                 "correction_gate, lab_* and gsrc_diagnostics / gsrc_offsets / gsrc_legal; "
                 "skipped vision or baseline F05a has no GSRC statistics (null means / zero counts)"),
    }
    if cache is None:
        cache = {"enabled": False, "requested": False, "available": False,
                 "reason": "not_configured", "type": None, "stats": None}
    if timing is None:
        timing = {"frames": int(frames), "frames_timed_this_invocation": 0, "resumed": False,
                  "total_seconds": None, "mean_ms": None, "median_ms": None, "p50_ms": None,
                  "p95_ms": None, "device_stats": False, "gpu_forward_ms": None,
                  "scope": TIMING_SCOPE}
    if resume is None:
        resume = {"enabled": False, "resumed": False, "blocks_total": len(blocks or []),
                  "blocks_loaded_from_shards": 0, "blocks_computed_this_invocation": 0,
                  "frames_timed_this_invocation": 0}
    n_scenes = len(scene_tokens)
    scene_fused = np.asarray(acc["scene_fused"])
    scene_point = np.asarray(acc["scene_point"])
    if scene_fused.shape[0] != n_scenes or scene_point.shape[0] != n_scenes:
        raise ValueError(f"scene accumulator rows {scene_fused.shape[0]}/{scene_point.shape[0]} != "
                         f"{n_scenes} scene tokens")
    region_fused = np.asarray(acc["regions_fused"])
    region_point = np.asarray(acc["regions_point"])
    if region_fused.shape != (len(REGION_NAMES), CLASSES, CLASSES):
        raise ValueError(f"regions_fused shape {region_fused.shape} unexpected")

    point_level = ((fusion_block.get("eval") or {}).get("point_level")
                   or "original-point; fragments -> index accumulation -> mass normalisation -> origin segment/inverse")
    weight_meta_json = eval_state_mod.json_safe(weight_meta)
    summary = {
        "schema": "gsrc_eval_summary_v1",
        "evaluator_version": eval_state_mod.EVALUATOR_VERSION,
        "config_path": (str(config_path) if config_path is not None else None),
        "identity_digest": identity_digest,
        "condition": condition,
        "condition_spec": (gsrc_protocol.CONDITION_SPECS.get(condition)
                           if condition in gsrc_protocol.CONDITION_SPECS else None),
        "condition_semantics": _condition_semantics(condition),
        "weight": str(weight),
        "frames": int(frames),
        "test_aug_count": int(test_aug_count if test_aug_count is not None else len(tta_pipelines)),
        "tta": int(tta),
        "tta_pipelines": tta_pipelines,
        "skipped_vision": bool(skip_vision),
        "forced_lambda_zero": bool(forced_lambda_zero),
        "best_epoch": weight_meta.get("epoch"),
        "epoch": weight_meta.get("epoch"),
        "role": role,
        "weight_role": role,
        "v3_weight": weight_meta_json,
        "head": "fused",
        "best_validation_miou": (weight_meta.get("validation") or {}).get("miou_pct"),
        "run_id": run_id,
        "protocol_id": protocol.get("id"),
        "point_level": point_level,
        "focus_classes": list(FOCUS_CLASSES),
        "focus_per_class": ({name: metrics_fused["per_class"][name] for name in FOCUS_CLASSES}
                            if focus_per_class else None),
        "outputs": {
            "fused": {"overall": metrics_fused, "per_class": metrics_fused["per_class"],
                      "strata": strata_fused_sorted},
            "point_head": {"overall": metrics_point, "per_class": metrics_point["per_class"],
                           "strata": strata_point_sorted},
            "closed_vision": {
                "overall": metrics_point, "per_class": metrics_point["per_class"],
                "strata": strata_point_sorted,
                "note": ("vision-closed output is the same tensor as point_head by construction "
                         "(closed = point; no second forward); metrics identical"),
            },
        },
        "comparison": {
            "fused_minus_point_miou_pct": metrics_fused["miou_pct"] - metrics_point["miou_pct"],
            "fused_minus_point_macc_pct": metrics_fused["macc_pct"] - metrics_point["macc_pct"],
            "fused_minus_point_oa_pct": metrics_fused["oa_pct"] - metrics_point["oa_pct"],
            "fused_minus_point_strata_miou_pct": {
                name: strata_fused_scores[name]["miou_pct"] - strata_point_scores[name]["miou_pct"]
                for name in sorted(strata_fused_scores)},
            "transitions": transitions,
            "changes": {**changes, "changed_outside_all_tta": outside_changes_all_tta},
            "hard_checks": {
                "outside_changes_zero": outside_changes_zero,
                "outside_changes_all_tta": outside_changes_all_tta,
                "closed_equals_point": bool(closed_equals_point),
                "closed_vision_same_tensor": True,
                "skip_vision_full_forward_equivalence": {
                    "checked_in_this_run": False,
                    "status": ("not_applicable_full_forward" if not skip_vision
                               else "proven_by_construction_and_synthetic_tests"),
                    "note": ("forward_point_only runs the same point backbone + seg_head as the full "
                             "forward; with image_mask all closed the full forward's fused logits equal "
                             "point logits bitwise (model hard check). Synthetic CPU tests compare "
                             "full 'none' vs --skip-vision raw z; on real weights run both and compare "
                             "point_head predictions if exact GPU equality is required."),
                },
                "note": ("outside = origin-level mask False (no accepted ticket: origin own view "
                         "intersection with representative ticket view empty, or --skip-vision); "
                         "fused argmax must equal point argmax there. closed_vision is point_head."),
            },
            "table_map": {
                "fused_vs_point_head": "outputs.fused vs outputs.point_head: same weight, same forward; fused_minus_point_miou_pct in pp",
                "fused_vs_independent_point_reference": "outputs.point_head is only a system reference; strict attribution needs a separately trained pure-point model",
                "baseline_reuse": "GSRC-B0-s1 reuses E02 weights/config: this summary is written under the GSRC run root only",
            },
        },
        "layers": layers,
        "gate": gate,
        "fallback": fallback,
        "frustum": {
            "definition": ("m = origin-level write mask: at least one ticket eligible, intersected with "
                           "the conditioned/stressed original mask m_any = origin original[1]"),
            "inside_points": int(changes["inside_points"]),
            "outside_points": int(changes["outside_points"]),
            "note": ("not the raw-mask any(-1) region definition; used only for the outside-change hard "
                     "check and change counts; regions use clean_raw6"),
        },
        "strata_definition": strata_definition(),
        "scenes": n_scenes,
        "scene_tokens": [str(token) for token in scene_tokens],
        "scene_confusion": {str(token): scene_fused[row].tolist()
                            for row, token in enumerate(scene_tokens)},
        "scene_confusion_point_head": {str(token): scene_point[row].tolist()
                                       for row, token in enumerate(scene_tokens)},
        "regions": {name: region_fused[index].tolist() for index, name in enumerate(REGION_NAMES)},
        "regions_point_head": {name: region_point[index].tolist()
                               for index, name in enumerate(REGION_NAMES)},
        "timing": timing,
        "peak_gpu_bytes": int(peak_gpu_bytes),
        "initialization": {
            "initial_weight": ("empty (training); this evaluation loads the V3 "
                               f"{role} weight"),
            "dino": protocol_body.get("dino"),
            "dino_config_switch": (audit or {}).get("dinov2_frozen_config"),
            "frozen": frozen,
            "gsrc": {"enabled": gsrc_enabled, "variant": gsrc_block["variant"],
                     "install": ("gsrc" if gsrc_enabled else "f05a_baseline_untouched"),
                     "new_parameters": (int(gsrc_parameters) if gsrc_parameters is not None else 0)},
        },
        "fusion": fusion_block,
        "parameters": {
            "correction_head": int(correction_parameters),
            "trainable_total": int(trainable_total),
            "gsrc_network": (int(gsrc_parameters) if gsrc_parameters is not None else None),
        },
        "protocol": protocol,
        "config_audit": audit or {},
        "provenance": provenance or {},
        "gsrc": gsrc_block,
        "cache": cache,
        "resume": resume,
        "state": {
            "identity_digest": identity_digest,
            "blocks_total": len(blocks or []),
            "blocks": [{"ordinal": block["ordinal"], "scene_token": block["scene_token"],
                        "start": block["start"], "end": block["end"], "frames": block["frames"]}
                       for block in (blocks or [])],
            "evaluator_version": eval_state_mod.EVALUATOR_VERSION,
            "shard_layout": "_eval_state/<role>/tta1/<condition>/blocks/<ordinal:05d>_<hash>.npz",
            "identity_path": "_eval_state/<role>/tta1/<condition>/identity.json",
            "finalized_path": "_eval_state/<role>/tta1/<condition>/finalized.json",
        },
        "unimplemented": {
            "skip_vision_full_forward_equivalence": (
                "exact GPU bitwise equality of full none vs --skip-vision point head is verified on "
                "synthetic CPU models/tests, not re-run inside one formal evaluation; run both and "
                "compare predictions if required"),
            "transitions_tta_sum": ("TTA is fixed to 1 in the GSRC series; transitions/changes are "
                                    "computed on the single identity vote set"),
            "per_scene_transitions": ("transitions/changes are reported as totals and per stratum only; "
                                      "per-scene fused/point matrices are in scene_confusion / "
                                      "scene_confusion_point_head"),
        },
    }
    return summary


def derive_head_summary(summary, head):
    """F05a-style auxiliary head summary: copy of fused + overridden head view."""
    if head == "fused":
        return summary
    if head not in ("point_head", "closed_vision"):
        raise ValueError(f"unknown head {head!r}")
    output = dict(summary)
    output.update({
        "head": head,
        "overall": summary["outputs"][head]["overall"],
        "per_class": summary["outputs"][head]["per_class"],
        "strata": summary["outputs"][head]["strata"],
        "scene_confusion": summary["scene_confusion_point_head"],
        "regions": summary.get("regions_point_head"),
    })
    return output


def _write_json(path, payload):
    return eval_state_mod.write_json_atomic(path, payload)


def _head_artifact_complete(directory, head, digest):
    summary_path = Path(directory) / "summary.json"
    status_path = Path(directory) / "status.json"
    if not summary_path.is_file() or not status_path.is_file():
        return False
    try:
        status = eval_state_mod.read_json(status_path)
        summary = eval_state_mod.read_json(summary_path)
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(status, dict) or not isinstance(summary, dict):
        return False
    if status.get("status") != "completed":
        return False
    if status.get("identity_digest") != digest or summary.get("identity_digest") != digest:
        return False
    if status.get("head") != head or summary.get("head") != head:
        return False
    return True


def _all_artifacts_complete(head_dirs, digest):
    return all(_head_artifact_complete(head_dirs[head], head, digest) for head in OUTPUT_HEADS)


# =========================================================================== model / weight helpers
def load_eval_weight(weight, role, protocol, *, tta=1):
    """Validate a V3 weight for evaluation and return ``(payload, weight_meta)``."""
    from experiments.v3 import checkpoint as v3ck

    return v3ck.load_weight_for_eval_with_report(str(weight), role, protocol, tta=int(tta))


def build_eval_model(protocol, paths, output_dir, weight, *, weight_role, device,
                     preloaded_state=None, weight_meta=None, skip_vision=False,
                     force_lambda_zero=False, image_api=None, paths_module=None,
                     tta=1):
    """Build, freeze, install (GSRC or untouched F05a baseline) and load one eval model.

    ``paths`` must already be resolved and ``paths_module.enter_upstream(paths)`` must
    have been called by the caller.  Returns a context dict with the ready ``model``,
    ``device``, ``gsrc_cfg`` / ``gsrc_describe`` / ``beta``, parameter counts, audit and
    the validated ``weight_meta``.  Reusable by the probe / benchmark without the CLI.
    """
    import torch

    gsrc_model = _gsrc_module("model")
    from experiments.fusion._ditr_base import setup as setup_mod
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed

    output_dir = Path(output_dir)
    if preloaded_state is None or weight_meta is None:
        preloaded_state, weight_meta = load_eval_weight(weight, weight_role, protocol, tta=tta)
    if image_api is None:
        image_api = importlib.import_module(
            "pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
    gsrc_block = protocol.get("gsrc") or {"enabled": False, "variant": "B0"}
    gsrc_cfg = gsrc_model.normalize_gsrc_config(gsrc_block)
    gsrc_enabled = bool(gsrc_cfg.get("enabled", False))
    if force_lambda_zero and not gsrc_enabled:
        raise ValueError("--force-lambda-zero requires an enabled GSRC model")
    fusion = protocol.get("fusion") or {}
    cfg, audit = setup_mod.build_config(paths, protocol, output_dir, evaluate=True)
    cfg.data.test.test_cfg.aug_transform = [[]]          # TTA1 identity, as F05a
    cfg = default_setup(cfg)
    set_seed(int((protocol.get("protocol") or {}).get("seed", 0)))
    cfg.data.test.test_cfg.aug_transform = [[]]
    cfg.dump(str(output_dir / "eval_config.py"))

    model = build_model(cfg.model)
    frozen = gsrc_model.f05a.freeze_vision(model)
    correction = gsrc_model.install(
        model, image_api,
        loss_weight=float(fusion.get("point_loss_weight", 0.5)),
        gsrc=gsrc_block,
        width=int(fusion.get("projection_width", 32)),
        hidden=int(fusion.get("hidden_width", 64)))
    correction_parameters = int(sum(parameter.numel() for parameter in correction.parameters()))
    trainable_total = int(sum(parameter.numel() for parameter in model.parameters()
                              if parameter.requires_grad))
    gsrc_network = getattr(model, "lab_gsrc", None) if gsrc_enabled else None
    gsrc_parameters = (int(sum(parameter.numel() for parameter in gsrc_network.parameters()))
                       if gsrc_network is not None else None)
    before_load_keys = None
    if force_lambda_zero and gsrc_network is not None:
        before_load_keys = (list(gsrc_network.state_dict().keys()),
                            sum(parameter.numel() for parameter in gsrc_network.parameters()))
    stripped = {key.removeprefix("module."): value
                for key, value in preloaded_state["state_dict"].items()}
    model.load_state_dict(stripped, strict=True)
    if force_lambda_zero and gsrc_network is not None:
        # Attribute only: no parameters/buffers added, the state_dict stays byte-identical.
        gsrc_network.force_lambda_zero = True
        after_keys = (list(gsrc_network.state_dict().keys()),
                      sum(parameter.numel() for parameter in gsrc_network.parameters()))
        if before_load_keys != after_keys:
            raise RuntimeError("--force-lambda-zero changed the GSRC state_dict/parameter count")
    model.to(device).eval()
    model = model.module if hasattr(model, "module") else model
    if gsrc_network is not None:
        beta = float(gsrc_network.beta.detach().float().cpu().item())
        gsrc_describe = gsrc_network.describe()
    else:
        beta = None
        gsrc_describe = _default_gsrc_describe(gsrc_cfg, gsrc_parameters)
    gsrc_cfg = dict(gsrc_cfg)
    if force_lambda_zero:
        gsrc_cfg["force_lambda_zero"] = True
        gsrc_describe = dict(gsrc_describe)
        gsrc_describe["force_lambda_zero"] = True
    return {
        "model": model,
        "device": torch.device(device),
        "frozen": frozen,
        "correction": correction,
        "gsrc_network": gsrc_network,
        "gsrc_cfg": gsrc_cfg,
        "gsrc_describe": gsrc_describe,
        "gsrc_parameters": gsrc_parameters,
        "gsrc_enabled": gsrc_enabled,
        "beta": beta,
        "correction_parameters": correction_parameters,
        "trainable_total": trainable_total,
        "weight_meta": weight_meta,
        "state": preloaded_state,
        "audit": audit,
        "cfg": cfg,
        "force_lambda_zero": bool(force_lambda_zero),
        "image_api": image_api,
    }


def predict_frame(model, frame, device, *, skip_vision=False, camera_names=None):
    """Probe helper: origin-level fused/point/closed probabilities + labels/mask for one frame."""
    return frame_outputs(model, frame, device, skip_vision=skip_vision, collect_stats=not skip_vision,
                         camera_names=camera_names, return_probabilities=True)


# =========================================================================== iterator / timing helpers
def _make_prepared_iterator(gsrc_data, view, indices, *, raw_prefetch, prefetch_depth, token_fn, names):
    """Use ``data.iter_prepared`` when available; otherwise a serial ``view[index]`` fallback."""
    iter_prepared = getattr(gsrc_data, "iter_prepared", None)
    if iter_prepared is not None:
        return iter_prepared(view, indices, prefetch_depth=int(prefetch_depth),
                             raw_prefetch=raw_prefetch, token_fn=token_fn)

    def _fallback():
        reader = getattr(view, "reader", None)
        saved = getattr(reader, "raw_fetch", None) if reader is not None else None
        bound = False
        if reader is not None and raw_prefetch is not None:
            reader.raw_fetch = raw_prefetch
            bound = True
        try:
            for ordinal, index in enumerate(indices):
                started = time.perf_counter()
                frame = view[index]
                wait = time.perf_counter() - started
                meta = frame.get("gsrc_meta") if isinstance(frame, dict) else None
                token = token_fn(index, frame) if callable(token_fn) else names[index]
                yield {"index": int(index), "ordinal": int(ordinal), "token": str(token),
                       "frame": frame, "meta": meta, "data_wait_s": float(max(0.0, wait))}
        finally:
            if bound:
                reader.raw_fetch = saved

    return _fallback()


def _percentile_summary(values):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "total_seconds": None, "mean_ms": None, "median_ms": None,
                "p50_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
    return {
        "count": int(array.size),
        "total_seconds": float(array.sum()),
        "mean_ms": float(1000.0 * array.mean()),
        "median_ms": float(1000.0 * np.median(array)),
        "p50_ms": float(1000.0 * np.percentile(array, 50)),
        "p95_ms": float(1000.0 * np.percentile(array, 95)),
        "min_ms": float(1000.0 * array.min()),
        "max_ms": float(1000.0 * array.max()),
    }


def _summarize_timing(wall_seconds, consumer_seconds, wait_seconds, reported_wait_seconds,
                      gpu_forward_ms, *, total_frames, resumed, blocks_total, loaded_blocks,
                      computed_blocks, device_stats, stored_block_wall_seconds):
    wall = _percentile_summary(wall_seconds)
    consumer = _percentile_summary(consumer_seconds)
    wait = _percentile_summary(wait_seconds)
    reported = _percentile_summary(reported_wait_seconds)
    gpu = _percentile_summary(gpu_forward_ms) if gpu_forward_ms else None
    if gpu is not None:
        gpu["note"] = ("CUDA-event elapsed time between the first and last fragment forward of "
                       "each timed frame (includes GPU idle gaps between fragments); only "
                       "collected with --device-stats on CUDA")
    timed = int(wall["count"])
    return {
        "frames": int(total_frames),
        "frames_timed_this_invocation": timed,
        "resumed": bool(resumed),
        "blocks_total": int(blocks_total),
        "blocks_loaded_from_shards": int(loaded_blocks),
        "blocks_computed_this_invocation": int(computed_blocks),
        "device_stats": bool(device_stats),
        "total_seconds": wall["total_seconds"],
        "mean_ms": wall["mean_ms"],
        "median_ms": wall["median_ms"],
        "p50_ms": wall["p50_ms"],
        "p95_ms": wall["p95_ms"],
        "min_ms": wall["min_ms"],
        "max_ms": wall["max_ms"],
        "consumer_mean_ms": consumer["mean_ms"],
        "consumer_median_ms": consumer["median_ms"],
        "consumer_p95_ms": consumer["p95_ms"],
        "consumer_total_seconds": consumer["total_seconds"],
        "wait_mean_ms": wait["mean_ms"],
        "wait_total_seconds": wait["total_seconds"],
        "data_wait_reported_mean_ms": reported["mean_ms"],
        "data_wait_reported_total_seconds": reported["total_seconds"],
        "gpu_forward_ms": gpu,
        "stored_block_wall_seconds": float(stored_block_wall_seconds),
        "scope": TIMING_SCOPE,
        "note": ("On a resumed run only frames recomputed in this invocation are timed; "
                 "frames_timed_this_invocation may be 0 when all blocks were loaded from shards. "
                 "stored_block_wall_seconds is the sum of per-block wall times recorded in all "
                 "shard metadata (provenance only)."),
    }


def _resume_info(*, enabled, state, blocks, digest, state_dir, frames_timed, prior_finalized_valid):
    return {
        "enabled": bool(enabled),
        "resumed": bool(len(state.loaded_ordinals) > 0),
        "prior_finalized_valid_at_load": bool(prior_finalized_valid),
        "finalized_from_prior_invocation": bool(prior_finalized_valid),
        "finalized_this_invocation": bool(not prior_finalized_valid),
        "start_block": int(state.start_block),
        "blocks_total": len(blocks),
        "blocks_loaded_from_shards": len(state.loaded_ordinals),
        "blocks_computed_this_invocation": int(state.blocks_computed),
        "loaded_ordinals": list(state.loaded_ordinals),
        "frames_timed_this_invocation": int(frames_timed),
        "state_dir": str(state_dir),
        "identity_digest": digest,
        "note": ("valid shard prefix loaded; first missing/corrupt/invalid shard starts "
                 "recomputation; later stale shards are ignored and overwritten atomically"),
    }


def _status_payload(*, status, head, args, weight_meta, identity_digest, frames, blocks_total,
                    blocks_committed, frames_completed, outside_changes_zero=None,
                    forced_lambda_zero=False, resume=None, error=None, extra=None):
    payload = {
        "status": status,
        "head": head,
        "role": args.weight_role,
        "tta": 1,
        "condition": args.condition,
        "weight_hash": weight_meta.get("weight_hash"),
        "protocol_hash": weight_meta.get("protocol_hash"),
        "weight_epoch": weight_meta.get("epoch"),
        "frames": int(frames),
        "blocks_total": int(blocks_total),
        "blocks_committed": int(blocks_committed),
        "frames_completed": int(frames_completed),
        "test_aug_count": 1,
        "outside_changes_zero": outside_changes_zero,
        "skipped_vision": bool(args.skip_vision),
        "forced_lambda_zero": bool(forced_lambda_zero),
        "identity_digest": identity_digest,
        "resume": resume,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if error is not None:
        payload["error"] = str(error)
    if extra:
        payload.update(extra)
    return payload


# =========================================================================== formal evaluation run
def run_evaluation(args):
    """Execute one formal evaluation described by parsed CLI ``args``; returns summary."""
    config_path = absolute(args.config)
    weight = absolute(args.weight)
    output_root = absolute(args.out)
    paths_file = absolute(args.paths)
    if not config_path.is_file():
        raise SystemExit(f"config not found: {config_path}")
    if not weight.is_file():
        raise SystemExit(f"weight not found: {weight}")
    if output_root.name != "eval":
        raise SystemExit(f"GSRC evaluation --out must be <run_dir>/eval, got {output_root}")
    counterfactual_dir = (output_root.parent.name == "forced_lambda_zero"
                          and output_root.parent.parent.name == "counterfactual")
    if args.force_lambda_zero and not counterfactual_dir:
        raise SystemExit(
            "--force-lambda-zero is a counterfactual ablation and must not write formal eval outputs; "
            "use --out <run_dir>/counterfactual/forced_lambda_zero/eval")
    if counterfactual_dir and not args.force_lambda_zero:
        raise SystemExit(
            "counterfactual output directory requires --force-lambda-zero; "
            "formal evaluation must use --out <run_dir>/eval")
    if int(args.tta) != 1:
        raise SystemExit(f"GSRC series fixes --tta 1 (TTA10 is not part of the GSRC protocol); got {args.tta}")
    if args.condition not in gsrc_protocol.ALL_CONDITIONS:
        raise SystemExit(f"unknown condition {args.condition!r}; allowed {gsrc_protocol.ALL_CONDITIONS}")
    if args.skip_vision and args.condition != "none":
        raise SystemExit("--skip-vision is only valid with --condition none")
    if args.weight_role not in ("best", "last"):
        raise SystemExit("--weight-role best|last is required for V3/GSRC evaluation")
    if int(args.eval_io_workers) < 0 or int(args.eval_prefetch_depth) < 0:
        raise SystemExit("--eval-io-workers / --eval-prefetch-depth must be >= 0")
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    cond_spec = gsrc_protocol.CONDITION_SPECS[args.condition]
    gsrc_model = _gsrc_module("model")
    gsrc_data = _gsrc_module("data")
    record = _record()
    from experiments.v3 import checkpoint as v3ck
    from experiments.fusion._ditr_base import paths as paths_module
    from experiments.fusion._ditr_base import setup as setup_mod

    gsrc_cfg = gsrc_model.normalize_gsrc_config(protocol.get("gsrc") or {"enabled": False, "variant": "B0"})
    gsrc_enabled = bool(gsrc_cfg.get("enabled", False))
    if args.force_lambda_zero and not gsrc_enabled:
        raise SystemExit("--force-lambda-zero is only valid for enabled GSRC models (gsrc.enabled=true)")
    if not v3ck.is_v3_enabled(protocol):
        raise SystemExit("GSRC evaluator requires a V3 effective config (v3.enabled=true)")
    paths = paths_module.load(str(paths_file))
    try:
        preloaded_state, weight_meta = v3ck.load_weight_for_eval_with_report(
            str(weight), args.weight_role, protocol, tta=1)
    except v3ck.CheckpointError as error:
        raise SystemExit(f"weight validation failed: {error}") from error
    protocol_v3 = protocol.get("v3") or {}
    run_id = protocol_v3.get("run_id") or weight_meta.get("run_id") or protocol.get("id")
    try:
        head_dirs = {
            head: v3ck.evaluation_output_dir(
                output_root.parent, run_id=run_id, role=args.weight_role, tta=1,
                condition=args.condition, head=head, epoch=weight_meta["epoch"],
                protocol_hash=weight_meta["protocol_hash"],
                weight_hash=weight_meta["weight_hash"])
            for head in OUTPUT_HEADS
        }
    except v3ck.CheckpointError as error:
        raise SystemExit(f"evaluation output directory conflict: {error}") from error
    condition_out = head_dirs["fused"]

    # ---- upstream environment / data (identity needs frame names + scene mapping) ------
    provenance = paths_module.enter_upstream(paths)
    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model  # noqa: F401 - imported after sys.path setup
    from pointcept.utils.env import set_seed

    cfg, audit = setup_mod.build_config(paths, protocol, condition_out, evaluate=True)
    cfg.data.test.test_cfg.aug_transform = [[]]
    cfg = default_setup(cfg)
    set_seed(int((protocol.get("protocol") or {}).get("seed", 0)))
    cfg.data.test.test_cfg.aug_transform = [[]]
    pipelines = record.tta_pipelines(protocol, 1)
    if pipelines != [[]]:
        raise SystemExit(f"TTA1 identity pipeline mismatch: {pipelines!r}")
    dataset = build_dataset(cfg.data.test)
    frames = int(len(dataset))
    validation_frames = int(protocol.get("validation_frames") or gsrc_protocol.VALIDATION_FRAMES)
    if frames != validation_frames and not args.allow_subset:
        raise SystemExit(
            f"dataset has {frames} frames but protocol validation_frames={validation_frames}; "
            "pass --allow-subset only for debug subsets")
    raw_get_data = dataset.get_data          # original upstream reader, saved BEFORE configure
    view = gsrc_data.configure_dataset(dataset, condition=args.condition,
                                       stress=cond_spec["stress"], raw_fetch=None)
    try:
        names = [str(view.get_data_name(i)) for i in range(frames)]
    except AttributeError:
        names = [str(view.dataset.get_data_name(i)) for i in range(frames)]
    if len(set(names)) != frames:
        raise SystemExit("frame names/tokens are not unique; cannot build resume identity")
    scene_mapping = record.frame_scene_map(paths, names)
    scene_tokens, scene_rows = record.scene_layout(scene_mapping, names)
    blocks = eval_state_mod.build_block_specs(names, scene_rows, scene_tokens)
    if not args.allow_subset:
        expected_scenes = int(protocol.get("validation_scenes") or gsrc_protocol.VALIDATION_SCENES)
        if len(scene_tokens) != expected_scenes:
            raise SystemExit(
                f"scene layout has {len(scene_tokens)} scenes; expected {expected_scenes}")
        if len(blocks) != expected_scenes:
            print(f"[GSRC eval] note: {len(scene_tokens)} scenes form {len(blocks)} contiguous "
                  f"scene runs (expected {expected_scenes} when frames are grouped by scene); "
                  "resume blocks follow the actual contiguous runs and finalization still "
                  "requires all blocks and all frames")
    config_identity = {
        "protocol_id": protocol.get("id"),
        "family": protocol_v3.get("family"),
        "variant": gsrc_cfg.get("variant"),
        "gsrc_enabled": gsrc_enabled,
        "config_path": str(config_path),
        "config_sha256": eval_state_mod.sha256_hex(config_path.read_bytes()),
        "paths_file": paths.get("_file"),
        "data_root": paths.get("data_root"),
        "upstream_config": paths.get("config"),
        "info": paths.get("info"),
        "condition": args.condition,
        "stress": cond_spec["stress"],
        "test_aug": "TTA1 identity [[]] as F05a",
    }
    identity = eval_state_mod.compose_identity(
        run_id=weight_meta.get("run_id") or run_id,
        protocol_hash=weight_meta.get("protocol_hash"),
        weight_hash=weight_meta.get("weight_hash"),
        epoch=weight_meta.get("epoch"),
        role=args.weight_role,
        tta=1,
        condition=args.condition,
        skip_vision=bool(args.skip_vision),
        force_lambda_zero=bool(args.force_lambda_zero),
        config_data_identity=config_identity,
        frames=frames,
        frame_tokens=names,
        scene_tokens=scene_tokens,
        scene_rows=[int(row) for row in scene_rows])
    digest = eval_state_mod.identity_digest(identity)

    # ---- idempotent completed evaluation (do not overwrite artifacts or state) ---------
    if _all_artifacts_complete(head_dirs, digest):
        existing = eval_state_mod.read_json(head_dirs["fused"] / "summary.json")
        metrics = ((existing.get("outputs") or {}).get("fused") or {}).get("overall") or {}
        print(f"[GSRC eval] completed artifacts already exist for identity {digest[:16]} "
              f"({args.condition}/{args.weight_role}/tta1); idempotent exit, nothing overwritten "
              f"(F mIoU={metrics.get('miou_pct')})")
        return existing

    state_dir = output_root / "_eval_state" / args.weight_role / "tta1" / args.condition
    state = eval_state_mod.EvalState(state_dir, identity, resume=bool(args.resume),
                                     reducers=accumulator_reducers())
    try:
        state_status = state.start()
    except eval_state_mod.StateIdentityMismatch as error:
        raise SystemExit(f"eval state identity mismatch: {error}") from error
    except eval_state_mod.EvalStateError as error:
        raise SystemExit(f"eval state error: {error}") from error
    prior_finalized_valid = bool(state_status["finalized"])
    completed_heads = [head for head in OUTPUT_HEADS
                       if _head_artifact_complete(head_dirs[head], head, digest)]
    need_heads = [head for head in OUTPUT_HEADS if head not in completed_heads]
    frames_completed_loaded = int(sum(int(block["frames"]) for block in blocks[:state.next_ordinal]))
    loaded_prefix_resume = _resume_info(enabled=args.resume, state=state, blocks=blocks, digest=digest,
                                        state_dir=state_dir, frames_timed=0,
                                        prior_finalized_valid=prior_finalized_valid)
    if prior_finalized_valid and not need_heads:
        existing = eval_state_mod.read_json(head_dirs["fused"] / "summary.json")
        print(f"[GSRC eval] state already finalized and all head artifacts complete for {digest[:16]}; "
              "idempotent exit")
        return existing

    forced_flag = bool(args.force_lambda_zero and gsrc_enabled)
    skip_vision = bool(args.skip_vision)
    collect_stats = not skip_vision

    def make_status(status_value, head, *, blocks_committed=0, frames_completed=0,
                    outside_changes_zero=None, resume=None, error=None, extra=None):
        return _status_payload(status=status_value, head=head, args=args, weight_meta=weight_meta,
                               identity_digest=digest, frames=frames, blocks_total=len(blocks),
                               blocks_committed=blocks_committed, frames_completed=frames_completed,
                               outside_changes_zero=outside_changes_zero,
                               forced_lambda_zero=forced_flag, resume=resume, error=error, extra=extra)

    cache = None
    cache_info = {
        "requested": bool(args.dino_cache),
        "enabled": False,
        "available": False,
        "reason": "not_requested",
        "type": None,
        "module": None,
        "stats": None,
        "note": ("FrameImageCache wraps image_api.get_image_feat for one frame at a time "
                 "(begin_frame(token) once per frame); only exact-equal images of the same frame "
                 "are reused; restored after the run"),
    }
    original_get_image_feat = None
    raw_prefetch = None
    image_api = None
    invocation_wall = []
    invocation_consumer = []
    invocation_wait = []
    invocation_reported_wait = []
    invocation_gpu_ms = []
    peak_gpu = 0
    try:
        for head in need_heads:
            _write_json(head_dirs[head] / "status.json",
                        make_status("running", head, blocks_committed=state.next_ordinal,
                                    frames_completed=frames_completed_loaded,
                                    resume=loaded_prefix_resume))
        import torch

        selected_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
        if selected_gpu is not None and selected_gpu != str(args.gpu):
            raise SystemExit(f"evaluator must not override CUDA_VISIBLE_DEVICES: env={selected_gpu} "
                             f"arg={args.gpu}")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
            device = torch.device("cuda")
        else:
            print("[GSRC eval] warning: CUDA unavailable; running on CPU (debug only, not a formal GPU eval)")
            device = torch.device("cpu")
        image_api = importlib.import_module(
            "pointcept.models.point_transformer_v3.point_transformer_v3m1_image")

        # ---- optional DINO frame cache -------------------------------------------------
        variant = gsrc_cfg.get("variant")
        if args.dino_cache:
            if skip_vision:
                cache_info.update({"enabled": False, "available": False, "reason": "skipped_vision",
                                   "stats": None,
                                   "note": "skipped vision performs no DINO forward; no cache is used or fabricated"})
            elif variant == "D5-MidKey":
                cache_info.update({
                    "enabled": False, "available": False,
                    "reason": "midkey_intercepts_dino_encoder_directly",
                    "stats": None,
                    "note": ("D5-MidKey taps intermediate DINO layers with hooks and never calls "
                             "api.get_image_feat; caching only the final map would be wrong, so the "
                             "cache is unavailable and the model runs uncached"),
                })
            else:
                from pointcloud_lab.data_pipeline import FrameImageCache

                original_get_image_feat = image_api.get_image_feat
                cache = FrameImageCache(original_get_image_feat)
                image_api.get_image_feat = cache
                cache_info.update({"enabled": True, "available": True, "reason": None,
                                   "type": type(cache).__name__,
                                   "module": "pointcloud_lab.data_pipeline", "stats": None})
        elif not skip_vision and variant == "D5-MidKey":
            cache_info["reason"] = "not_requested"

        model_ctx = build_eval_model(
            protocol, paths, condition_out, str(weight), weight_role=args.weight_role,
            device=device, preloaded_state=preloaded_state, weight_meta=weight_meta,
            skip_vision=skip_vision, force_lambda_zero=bool(args.force_lambda_zero),
            image_api=image_api, paths_module=paths_module)
        eval_model = model_ctx["model"]
        print(f"[GSRC eval] condition={args.condition} role={args.weight_role} variant="
              f"{model_ctx['gsrc_cfg'].get('variant')} enabled={model_ctx['gsrc_enabled']} "
              f"frames={frames} blocks={len(blocks)} resume={bool(args.resume)} "
              f"loaded={len(state.loaded_ordinals)} start_block={state.start_block}")

        # ---- evaluate missing scene blocks ---------------------------------------------
        start_block = int(state.start_block) if args.resume else 0
        if start_block != int(state.next_ordinal):
            raise RuntimeError(f"state start_block {state.start_block} != next_ordinal {state.next_ordinal}")
        if start_block < len(blocks):
            start_frame = int(blocks[start_block]["start"])
            indices = list(range(start_frame, frames))
            raw_pf = None
            if int(args.eval_io_workers) > 0:
                make_pf = getattr(gsrc_data, "make_raw_prefetch", None)
                if make_pf is None:
                    print("[GSRC eval] warning: data module lacks make_raw_prefetch; "
                          "eval_io_workers ignored (0)")
                else:
                    raw_pf = make_pf(raw_get_data, indices, int(args.eval_io_workers))
                    raw_prefetch = raw_pf

            def _token(index, frame=None):
                return names[index]

            iterator = _make_prepared_iterator(
                gsrc_data, view, indices, raw_prefetch=raw_pf,
                prefetch_depth=int(args.eval_prefetch_depth), token_fn=_token, names=names)
            try:
                for block in blocks[start_block:]:
                    ordinal = int(block["ordinal"])
                    block_start = int(block["start"])
                    block_end = int(block["end"])
                    acc = new_accumulators(len(scene_tokens))
                    block_wall = block_consumer = block_wait = block_reported = 0.0
                    block_timed = 0
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    for frame_index in range(block_start, block_end):
                        wait_start = time.perf_counter()
                        try:
                            item = next(iterator)
                        except StopIteration as error:
                            raise RuntimeError(
                                f"prepared iterator ended before frame {frame_index} "
                                f"(block {ordinal}, frames {block_start}..{block_end})") from error
                        consume_start = time.perf_counter()
                        if int(item.get("index", -1)) != frame_index:
                            raise RuntimeError(f"prepared item index {item.get('index')} != expected {frame_index}")
                        token = str(item.get("token"))
                        if token != names[frame_index]:
                            raise RuntimeError(f"prepared item token {token!r} != expected frame token "
                                               f"{names[frame_index]!r}")
                        frame_raw = item["frame"]
                        meta = item.get("meta")
                        if meta is None:
                            meta = frame_raw.get("gsrc_meta")
                        if meta is None:
                            raise RuntimeError(f"frame {frame_index} carries no gsrc_meta")
                        frame = dict(frame_raw)
                        frame["original_views"] = meta["origin_legal_views"]
                        frame["original_mask"] = meta["original"][1]
                        frame["camera_names"] = meta["camera_names"]
                        if cache is not None:
                            cache.begin_frame(token)
                        outputs = frame_outputs(
                            eval_model, frame, device, skip_vision=skip_vision,
                            collect_stats=collect_stats, camera_names=meta["camera_names"],
                            return_probabilities=False, device_stats=bool(args.device_stats))
                        masks = build_frame_masks(meta, outputs["labels"])
                        accumulate_frame(acc, outputs, masks, scene_row=int(scene_rows[frame_index]))
                        consume_end = time.perf_counter()
                        wait_s = consume_start - wait_start
                        consumer_s = consume_end - consume_start
                        wall_s = wait_s + consumer_s
                        invocation_wall.append(wall_s)
                        invocation_consumer.append(consumer_s)
                        invocation_wait.append(wait_s)
                        if item.get("data_wait_s") is not None:
                            invocation_reported_wait.append(float(item["data_wait_s"]))
                        if outputs.get("gpu_forward_ms") is not None:
                            invocation_gpu_ms.append(float(outputs["gpu_forward_ms"]))
                        block_wall += wall_s
                        block_consumer += consumer_s
                        block_wait += wait_s
                        if item.get("data_wait_s") is not None:
                            block_reported += float(item["data_wait_s"])
                        block_timed += 1
                    block_peak = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
                    peak_gpu = max(peak_gpu, block_peak)
                    shard_path = state.commit(
                        ordinal, acc,
                        meta={"wall_seconds": float(block_wall),
                              "consumer_seconds": float(block_consumer),
                              "wait_seconds": float(block_wait),
                              "reported_data_wait_seconds": float(block_reported),
                              "frames_timed": int(block_timed),
                              "peak_gpu_bytes": int(block_peak),
                              "scene_token": block["scene_token"],
                              "start_frame": block_start, "end_frame": block_end})
                    progress_frames = int(sum(int(b["frames"])
                                              for b in blocks[:state.next_ordinal]))
                    progress_resume = _resume_info(
                        enabled=args.resume, state=state, blocks=blocks, digest=digest,
                        state_dir=state_dir, frames_timed=len(invocation_wall),
                        prior_finalized_valid=prior_finalized_valid)
                    _write_json(head_dirs["fused"] / "status.json",
                                make_status("running", "fused", blocks_committed=state.next_ordinal,
                                            frames_completed=progress_frames,
                                            resume=progress_resume,
                                            extra={"last_committed_block": ordinal,
                                                   "last_committed_shard": Path(shard_path).name}))
                try:
                    extra_item = next(iterator)
                except StopIteration:
                    extra_item = None
                if extra_item is not None:
                    raise RuntimeError(f"prepared iterator yielded unexpected frame {extra_item.get('index')}")
            finally:
                closer = getattr(iterator, "close", None)
                if callable(closer):
                    closer()

        # ---- finalize (token sequence verified) & publish summaries --------------------
        for meta_item in state.block_metas.values():
            peak_gpu = max(peak_gpu, int(meta_item.get("peak_gpu_bytes", 0) or 0))
        if prior_finalized_valid and state.finalized:
            finalized_marker = state.finalized_meta
        else:
            finalized_marker = state.finalize()
        stored_block_wall = float(sum(float(meta_item.get("wall_seconds", 0.0) or 0.0)
                                      for meta_item in state.block_metas.values()))
        timed = len(invocation_wall)
        resumed = bool(len(state.loaded_ordinals) > 0)
        timing = _summarize_timing(
            invocation_wall, invocation_consumer, invocation_wait, invocation_reported_wait,
            invocation_gpu_ms, total_frames=frames, resumed=resumed, blocks_total=len(blocks),
            loaded_blocks=len(state.loaded_ordinals), computed_blocks=int(state.blocks_computed),
            device_stats=bool(args.device_stats), stored_block_wall_seconds=stored_block_wall)
        resume_info = _resume_info(
            enabled=args.resume, state=state, blocks=blocks, digest=digest, state_dir=state_dir,
            frames_timed=timed, prior_finalized_valid=prior_finalized_valid)
        resume_info["frames"] = int(frames)
        resume_info["token_sequence_verified"] = True
        resume_info["finalized_marker_schema"] = finalized_marker.get("schema")
        if cache is not None:
            cache_info["stats"] = cache.stats()
        summary = build_summary(
            state.merged, protocol=protocol, weight=str(weight), weight_meta=weight_meta,
            condition=args.condition, role=args.weight_role, tta=1, frames=frames,
            tta_pipelines=pipelines, skip_vision=skip_vision, forced_lambda_zero=forced_flag,
            scene_tokens=scene_tokens, blocks=blocks, gsrc_cfg=model_ctx["gsrc_cfg"],
            gsrc_describe=model_ctx["gsrc_describe"], gsrc_parameters=model_ctx["gsrc_parameters"],
            beta=model_ctx["beta"], cache=cache_info, timing=timing, peak_gpu_bytes=peak_gpu,
            resume=resume_info, config_path=config_path, identity_digest=digest,
            audit=model_ctx["audit"], provenance=provenance, frozen=model_ctx["frozen"],
            correction_parameters=model_ctx["correction_parameters"],
            trainable_total=model_ctx["trainable_total"], test_aug_count=len(pipelines))
        # publish summaries first, then completed status markers (completion is last)
        for head in need_heads:
            _write_json(head_dirs[head] / "summary.json", derive_head_summary(summary, head))
        outside_zero = bool(summary["comparison"]["hard_checks"]["outside_changes_zero"])
        for head in need_heads:
            _write_json(head_dirs[head] / "status.json",
                        make_status("completed", head, blocks_committed=len(blocks),
                                    frames_completed=frames, outside_changes_zero=outside_zero,
                                    resume=resume_info,
                                    extra={"finalized": True, "timing_total_seconds": timing["total_seconds"],
                                           "frames_timed_this_invocation": timed}))
        metrics_fused = summary["outputs"]["fused"]["overall"]
        metrics_point = summary["outputs"]["point_head"]["overall"]
        print(f"[GSRC eval] {args.condition}/{args.weight_role}/tta1 frames={frames} "
              f"F mIoU={metrics_fused['miou_pct']:.2f} z mIoU={metrics_point['miou_pct']:.2f} "
              f"changed_in/out={summary['comparison']['changes']['changed_inside']}/"
              f"{summary['comparison']['changes']['changed_outside']} "
              f"timed={timed} resumed={resumed}")
        return summary
    except BaseException as error:
        failed_resume = _resume_info(
            enabled=args.resume, state=state, blocks=blocks, digest=digest, state_dir=state_dir,
            frames_timed=len(invocation_wall), prior_finalized_valid=prior_finalized_valid)
        for head in need_heads:
            try:
                _write_json(head_dirs[head] / "status.json",
                            make_status("failed", head, blocks_committed=state.next_ordinal,
                                        frames_completed=int(sum(int(b["frames"]) for b in blocks[:state.next_ordinal])),
                                        outside_changes_zero=False, resume=failed_resume,
                                        error=f"{type(error).__name__}: {error}"))
            except Exception:  # noqa: BLE001 - status write failure must not mask the original error
                pass
        raise
    finally:
        if cache is not None and original_get_image_feat is not None and image_api is not None:
            try:
                image_api.get_image_feat = original_get_image_feat
            except Exception:  # noqa: BLE001
                pass
        if raw_prefetch is not None:
            try:
                raw_prefetch.close()
            except Exception:  # noqa: BLE001
                pass


# =========================================================================== CLI
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="GSRC formal evaluator (F05a-compatible fused / point_head / closed_vision "
                    "evaluation with scene-block atomic resume and GSRC mechanism statistics)",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", help="paths.local.json")
    parser.add_argument("--config", help="effective V3/GSRC config JSON")
    parser.add_argument("--weight", help="weight file (model_best.pth / model_last.pth)")
    parser.add_argument("--weight-role", choices=("best", "last"), default=None,
                        help="V3 weight role; required (must match the weight payload role)")
    parser.add_argument("--out", help="evaluation root; formal runs must be <run_dir>/eval; "
                                      "--force-lambda-zero requires <run_dir>/counterfactual/forced_lambda_zero/eval")
    parser.add_argument("--condition", choices=tuple(gsrc_protocol.ALL_CONDITIONS), default=None,
                        help="camera / stress condition from protocol.CONDITION_SPECS")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="TTA groups; GSRC series accepts only 1 (10 is rejected)")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--head", choices=("fused", "point_head", "closed_vision", "all"),
                        default="fused",
                        help="accepted for plan-command compatibility; all three heads are always computed/written")
    parser.add_argument("--skip-vision", action="store_true",
                        help="only with --condition none: bypass visual path via model.forward_point_only; "
                             "reported=None so every ticket falls back to point probabilities")
    parser.add_argument("--force-lambda-zero", action="store_true",
                        help="only enabled GSRC: set model.lab_gsrc.force_lambda_zero=True after loading "
                             "(attribute only; same weights, no new parameters); counterfactual output must use "
                             "--out <run_dir>/counterfactual/forced_lambda_zero/eval, never formal eval/")
    parser.add_argument("--allow-subset", action="store_true",
                        help="allow a debug subset (< validation frames / scenes); never for formal runs")
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", dest="resume", action="store_true", default=True,
                              help="load valid scene-block shard prefix and recompute from the first "
                                   "missing/corrupt block (default)")
    resume_group.add_argument("--no-resume", dest="resume", action="store_false",
                              help="ignore existing shards and recompute all blocks (identity is still validated)")
    parser.add_argument("--eval-io-workers", type=int, default=int(gsrc_protocol.PERF_DEFAULTS["eval_io_workers"]),
                        help="raw I/O threads for make_raw_prefetch (default 0)")
    parser.add_argument("--eval-prefetch-depth", type=int,
                        default=int(gsrc_protocol.PERF_DEFAULTS["eval_prefetch_depth"]),
                        help="CPU frame prefetch depth (default 0 = synchronous)")
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument("--dino-cache", dest="dino_cache", action="store_true", default=False,
                             help="wrap image_api.get_image_feat with FrameImageCache (off by default; "
                                  "unavailable for D5-MidKey / --skip-vision and recorded as such)")
    cache_group.add_argument("--no-dino-cache", dest="dino_cache", action="store_false",
                             help="disable DINO frame cache (default)")
    stats_group = parser.add_mutually_exclusive_group()
    stats_group.add_argument("--device-stats", dest="device_stats", action="store_true", default=False,
                             help="collect CUDA-event GPU forward timing / peak memory stats (off by default)")
    stats_group.add_argument("--no-device-stats", dest="device_stats", action="store_false",
                             help="disable optional GPU event timing (default)")
    parser.add_argument("--self-check", action="store_true",
                        help="no data/GPU: pure helpers, F05a reference parity, strata, eval_state resume, "
                             "summary checks; prints passed checks")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.self_check:
        passed = self_check()
        print("GSRC evaluator self-check passed:")
        for name in passed:
            print(f"  - {name}")
        return 0
    missing = [name for name in ("paths", "config", "weight", "weight_role", "out", "condition")
               if getattr(args, name) is None]
    if missing:
        raise SystemExit("evaluation requires --" + ", --".join(item.replace("_", "-") for item in missing)
                         + " (or --self-check)")
    run_evaluation(args)
    return 0


# =========================================================================== self-check (no data / GPU / DINO)
class _SelfCheckModel:
    """Deterministic fake model with F05a outputs + optional GSRC diagnostics."""

    FUSED = {0: 0, 1: 1, 2: 2, 3: 1, 4: 0, 5: 2}
    POINT = {0: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 0}
    OWN = {0: True, 1: False, 2: True, 3: True, 4: False, 5: True}

    def __init__(self, n_rows=6, *, gsrc=False, none=False, forced_lambda_zero=False):
        self.n_rows = int(n_rows)
        self.gsrc = bool(gsrc)
        self.none = bool(none)
        self.forced_lambda_zero = bool(forced_lambda_zero)

    def _logits(self, index, mapping):
        import torch

        logits = torch.zeros(len(index), CLASSES)
        for row, point in enumerate(index.tolist()):
            logits[row, mapping[int(point) % len(mapping)]] = 5.0
        return logits

    def _own_mask(self, index):
        import torch

        if self.none:
            return torch.zeros(len(index), dtype=torch.bool)
        return torch.tensor([self.OWN[int(point) % len(self.OWN)] for point in index.tolist()],
                            dtype=torch.bool)

    def __call__(self, data):
        import torch

        index = data["index"].long()
        n = int(index.numel())
        point_logits = self._logits(index, self.POINT)
        own = self._own_mask(index)
        if self.none:
            fused_logits = point_logits.clone()
        else:
            fused_logits = self._logits(index, self.FUSED)
        views = torch.zeros(n, 6, dtype=torch.bool)
        views[:, 0] = own
        if self.gsrc:
            views[own, 1] = True
        gate = torch.full((n, 1), 0.6)
        output = {
            "seg_logits": fused_logits,
            "point_logits": point_logits,
            "correction_mask": own,
            "correction_views": views,
            "correction_gate": gate,
            "lab_layer_rows_40cm": torch.tensor(8.0), "lab_layer_rows_20cm": torch.tensor(6.0),
            "lab_layer_rows_10cm": torch.tensor(4.0), "lab_layer_rows_5cm": torch.tensor(8.0),
            "lab_layer_valid_40cm": torch.tensor(7.0), "lab_layer_valid_20cm": torch.tensor(5.0),
            "lab_layer_valid_10cm": torch.tensor(3.0), "lab_layer_valid_5cm": torch.tensor(7.0),
        }
        if self.gsrc:
            supported = own.nonzero(as_tuple=True)[0]
            m = int(supported.numel())
            k = torch.arange(m, dtype=torch.float32)
            lam = torch.zeros(m) if self.forced_lambda_zero else (0.10 + 0.05 * k)
            offsets = torch.zeros(m, 5, 2)
            offsets[:, 1:, :] = torch.tensor([[-7.0, 0.0], [7.0, 0.0], [0.0, -7.0], [0.0, 7.0]])
            offsets[:, 1, 0] += 0.5 * k                       # moving candidate 1 slightly grows
            legal = torch.ones(m, 5, dtype=torch.bool)
            if m:
                legal[:, 4] = False
            zero2 = torch.zeros(m, 5)
            diag = {
                "lambda": lam, "center_weight": 0.30 + 0.01 * k, "entropy": 0.20 + 0.02 * k,
                "valid_candidates": legal.sum(-1).float(), "depth_support_rate": 0.50 + 0.01 * k,
                "depth_span": 0.25 * k, "feature_diff": 0.10 + 0.0 * k, "gap": k,
                "gate_increment": -0.05 + 0.0 * k,
                "sem_scale": zero2 + 0.5, "geo_scale": zero2 + 0.25, "pos_scale": zero2 + 0.1,
                "offsets": offsets, "legal": legal,
            }
            output.update({
                "gsrc_diagnostics": {key: value.detach() for key, value in diag.items()},
                "gsrc_supported_rows": supported.detach(),
                "gsrc_offsets": offsets.detach(),
                "gsrc_legal": legal.detach(),
            })
        elif self.none is False and self.gsrc is False:
            pass
        return output

    def forward_point_only(self, data):
        import torch

        index = data["index"].long()
        point_logits = self._logits(index, self.POINT)
        return {"seg_logits": point_logits, "point_logits": point_logits,
                "correction_mask": torch.zeros(len(index), dtype=torch.bool)}


def _patched_collate_identity():
    """Context manager: temporarily make pointcept collate_fn([fragment]) = fragment."""
    import contextlib

    @contextlib.contextmanager
    def _context():
        created = []
        utils = None
        original = None
        existed = False
        try:
            try:
                utils = importlib.import_module("pointcept.datasets.utils")
            except Exception:  # noqa: BLE001 - no pointcept on this machine
                for name in ("pointcept.datasets.utils", "pointcept.datasets", "pointcept"):
                    if name in sys.modules:
                        continue
                    module = type(sys)(name)
                    sys.modules[name] = module
                    created.append(name)
                sys.modules["pointcept"].datasets = sys.modules["pointcept.datasets"]
                sys.modules["pointcept.datasets"].utils = sys.modules["pointcept.datasets.utils"]
                utils = sys.modules["pointcept.datasets.utils"]
            existed = hasattr(utils, "collate_fn")
            original = getattr(utils, "collate_fn", None)
            utils.collate_fn = lambda batch: batch[0]
            yield
        finally:
            if utils is not None:
                if original is not None:
                    utils.collate_fn = original
                elif existed and hasattr(utils, "collate_fn"):
                    delattr(utils, "collate_fn")
            for name in created:
                sys.modules.pop(name, None)

    return _context()


def _self_check_synthetic_frame():
    import torch

    return {
        "name": "self-check-synthetic-frame",
        "segment": np.array([0, 1, 2, 3, 4, 5]),
        "origin_segment": np.array([0, 1, 1, 2, 3, 4, 5, -1]),
        "inverse": np.array([0, 0, 1, 2, 3, 4, 5, 5]),
        "original_views": np.array([
            [1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=bool),
        "original_mask": np.array([True, True, True, True, True, True, True, False]),
        "camera_names": ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK",
                         "CAM_BACK_LEFT", "CAM_FRONT_LEFT"),
        "fragment_list": [
            {"index": torch.tensor([0, 1, 2]), "segment": torch.tensor([0, 1, 2])},
            {"index": torch.tensor([2, 3, 4]), "segment": torch.tensor([2, 3, 4])},
            {"index": torch.tensor([1, 5]), "segment": torch.tensor([1, 5])},
        ],
    }


def _self_check_synthetic_meta():
    """Tiny clean-geometry meta: p0/p1 share a pixel and 1 m voxel with different labels."""
    depth_min = np.full((1, VIEWS, 2, IMAGE_H, IMAGE_W), np.inf, dtype=np.float32)
    depth_src = np.full((1, VIEWS, 2, IMAGE_H, IMAGE_W), -1, dtype=np.int64)
    depth_min[0, 0, 0, 100, 100] = 10.0
    depth_src[0, 0, 0, 100, 100] = 0
    depth_min[0, 0, 1, 100, 100] = 12.0
    depth_src[0, 0, 1, 100, 100] = 1
    uv = np.zeros((3, VIEWS, 2), dtype=np.float64)
    uv[0, 0] = (100.5, 100.5)
    uv[1, 0] = (100.5, 100.5)
    z = np.zeros((3, VIEWS), dtype=np.float32)
    z[0, 0] = 10.0
    z[1, 0] = 12.0
    raw6 = np.zeros((3, VIEWS), dtype=bool)
    raw6[0, 0] = raw6[1, 0] = True
    return {
        "condition": "clean", "stress": None,
        "camera_names": tuple(CAMERA_ORDER),
        "origin_coord": np.array([[1.0, 0.0, 0.0], [1.2, 0.0, 0.0], [30.0, 0.0, 0.0]]),
        "origin_labels": np.array([0, 1, 2]),
        "origin_index": np.arange(3, dtype=np.int64),
        "original": (np.array([[1.0, 0.0, 0.0], [1.2, 0.0, 0.0], [30.0, 0.0, 0.0]]),
                     np.array([True, True, False]), np.array([0, 1, 2])),
        "raw6": raw6.copy(), "clean_raw6": raw6.copy(),
        "origin_legal_views": raw6.copy(), "origin_available": raw6.copy(),
        "clean_uv": uv, "clean_cam_z": z, "clean_depth_min": depth_min,
        "clean_depth_src": depth_src,
        "clean_intrinsics": np.zeros((VIEWS, 4), dtype=np.float32),
    }


def _g8_accumulators():
    """Shared 2-frame accumulation for self-check summary tests (GSRC stats + skip-vision)."""
    import torch

    meta = _self_check_synthetic_meta()
    frame = _self_check_synthetic_frame()
    acc = new_accumulators(1)
    masks = _self_check_uniform_masks(len(frame["origin_segment"]))
    model = _SelfCheckModel(gsrc=True)
    with _patched_collate_identity():
        for _ in range(2):
            for key in ("original_views", "original_mask", "camera_names"):
                frame.setdefault(key, frame.get(key))
            outputs = frame_outputs(model, frame, torch.device("cpu"), collect_stats=True,
                                    camera_names=frame["camera_names"], return_probabilities=True)
            accumulate_frame(acc, outputs, masks, scene_row=0)
    return acc, frame, meta


def _self_check_uniform_masks(n):
    """All-True strata masks for synthetic origin points that have no full clean meta."""
    masks = {name: np.zeros(int(n), dtype=bool) for name in STRATA_NAMES}
    for name in ("all", "dist_0_20", "boundary_3d_mixed", "depth_jump_2d", "mixed_patch",
                 "front", "overlap"):
        masks[name] = np.ones(int(n), dtype=bool)
    return masks


def self_check():
    """Run the CPU-only self-check suite; returns passed check names (raises on failure)."""
    import tempfile

    import torch

    passed = []

    def ok(name):
        passed.append(name)

    record = _record()
    reference = _load_f05a_evaluate()
    # 1) pure helpers vs reference ------------------------------------------------
    labels = np.array([0, 1, 2, 3, -1, 255, 5])
    predicted = np.array([0, 2, 2, 1, 3, 2, 5])
    reference_pred = np.array([1, 1, 2, 1, 3, 2, 0])
    assert np.array_equal(matrix_from(predicted, labels), record.matrix_from(predicted, labels))
    assert transition_counts(predicted, labels, reference_pred) == \
        reference.transition_counts(predicted, labels, reference_pred)
    assert change_counts(predicted, reference_pred, np.array([1, 0, 1, 1, 0, 0, 1], dtype=bool)) == \
        reference.change_counts(predicted, reference_pred, np.array([1, 0, 1, 1, 0, 0, 1], dtype=bool))
    scores = record.scores(matrix_from(predicted, labels))
    assert set(scores["per_class"]) == set(FOCUS_CLASSES) | set(CLASS_NAMES)
    assert all(name in scores["per_class"] for name in FOCUS_CLASSES)
    try:
        check_labels(np.array([16]))
    except ValueError:
        pass
    else:
        raise AssertionError("check_labels accepted class 16")
    ok("pure-helpers-vs-reference")

    # 2) strata masks & clean geometry --------------------------------------------
    meta = _self_check_synthetic_meta()
    masks = build_frame_masks(meta, meta["origin_labels"])
    assert set(masks) == set(DERIVED_STRATA)
    assert masks["all"].tolist() == [True, True, True]
    assert masks["dist_0_20"].tolist() == [True, True, False]
    assert masks["dist_20_40"].tolist() == [False, False, True]
    assert masks["boundary_3d_mixed"].tolist() == [True, True, False]
    assert masks["depth_jump_2d"].tolist() == [True, True, False]
    assert masks["depth_unknown_independent"].tolist() == [False, False, True]
    assert masks["mixed_patch"].tolist() == [True, True, False]
    assert masks["front"].tolist() == [True, True, False]
    assert masks["outside"].tolist() == [False, False, True]
    assert masks["overlap"].tolist() == [False, False, False]
    clean = _clean_canonical(meta)
    z_ind, known = gsrc_geometry.independent_depth_window(
        np.array([10.0, 12.0], dtype=np.float32), np.array([0, 1], dtype=np.int64),
        np.array([[[100.5, 100.5]], [[100.5, 100.5]]], dtype=np.float32),
        {"min1": clean["depth_min"][:, :, 0], "min2": clean["depth_min"][:, :, 1],
         "src1": clean["depth_src"][:, :, 0], "src2": clean["depth_src"][:, :, 1]},
        window=3, batch_index=np.zeros(2, dtype=np.int64), view_index=np.zeros(2, dtype=np.int64))
    assert z_ind[:, 0].tolist() == [12.0, 10.0] and known[:, 0].tolist() == [True, True]
    ok("strata-masks-and-clean-depth-geometry")

    # 3) frame_outputs parity vs untouched F05a reference --------------------------
    frame = _self_check_synthetic_frame()
    model = _SelfCheckModel(gsrc=False)
    raw_names = ("CAM_FRONT", "CAM_BACK", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
                 "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
    with _patched_collate_identity():
        ref = reference.frame_outputs(model, frame, torch.device("cpu"), collect_stats=True,
                                      camera_names=raw_names)
        fast = frame_outputs(model, frame, torch.device("cpu"), collect_stats=True,
                             camera_names=raw_names, return_probabilities=True)
    assert fast["mask"].tolist() == ref["mask"].tolist()
    for key in ("fused", "point", "closed"):
        assert torch.equal(ref[key], fast[key]), f"probability mismatch {key}"
    assert fast["closed"] is fast["point"]
    for key in ("fused_transformed", "point_transformed", "mask_transformed"):
        assert torch.equal(ref[key], fast[key]), f"transformed mismatch {key}"
    assert fast["ticket_stats"] == ref["ticket_stats"], (fast["ticket_stats"], ref["ticket_stats"])
    a = transition_counts(fast["fused_argmax"], fast["labels"], fast["point_argmax"])
    b = reference.transition_counts(ref["fused"].argmax(-1).numpy(), ref["labels"],
                                    ref["point"].argmax(-1).numpy())
    assert a == b
    assert fast["changes"] == change_counts(fast["fused_argmax"], fast["point_argmax"], fast["mask"])
    assert np.array_equal(fast["layer_rows"], ref["layer_rows"].numpy().astype(np.int64))
    assert np.array_equal(fast["layer_valid"], ref["layer_valid"].numpy().astype(np.int64))
    # gate histogram is restricted to own rows (spec); reference counts every row
    own_hist = torch.zeros(GATE_BINS, dtype=torch.float64)
    own_count = 0
    with _patched_collate_identity():
        for fragment in frame["fragment_list"]:
            output = model(fragment)
            own = output["correction_mask"].bool()
            gate = output["correction_gate"].float().reshape(-1)[own]
            own_hist += torch.histc(gate, bins=GATE_BINS, min=0.0, max=1.0).double()
            own_count += int(gate.numel())
    assert fast["gate_count"] == own_count
    assert np.array_equal(fast["gate_hist"], own_hist.numpy().astype(np.int64))
    ok("frame-outputs-parity-vs-f05a-reference")

    # 4) skip-vision none equivalence + GSRC statistics + forced-lambda-zero summary
    acc, frame, meta = _g8_accumulators()
    assert int(acc["frames"]) == 2
    assert int(acc["gate_count"]) > 0 and int(acc["gsrc_scalar_count"][0]) > 0
    none_model = _SelfCheckModel(gsrc=False, none=True)
    with _patched_collate_identity():
        full_none = frame_outputs(none_model, frame, torch.device("cpu"), collect_stats=True,
                                  camera_names=frame["camera_names"], return_probabilities=True)
        skip_none = frame_outputs(none_model, frame, torch.device("cpu"), collect_stats=False,
                                  skip_vision=True, camera_names=frame["camera_names"],
                                  return_probabilities=True)
    assert torch.equal(full_none["point"], skip_none["point"])
    assert torch.equal(full_none["fused"], skip_none["fused"])
    assert full_none["fused_argmax"].tolist() == skip_none["fused_argmax"].tolist() == \
        full_none["point_argmax"].tolist() == skip_none["point_argmax"].tolist()
    assert not full_none["mask"].any() and not skip_none["mask"].any()
    assert full_none["ticket_stats"] == skip_none["ticket_stats"]
    assert skip_none["ticket_stats"]["accepted_tickets"] == 0
    assert skip_none["ticket_stats"]["accepted_tickets"] == 0
    assert skip_none["ticket_stats"]["native_fallback_tickets"] == skip_none["ticket_stats"]["tickets_total"]
    assert skip_none["gsrc"] is None and skip_none["layer_rows"].sum() == 0 and skip_none["gate_count"] == 0
    ok("skip-vision-none-equals-full-forward-z-and-all-fallback")

    protocol_stub = {
        "id": "self-check", "validation_frames": len(frame["origin_segment"]),
        "protocol": {"dino": {"name": "fake"}}, "fusion": {"eval": {"point_level": "origin"}},
        "v3": {"enabled": True, "run_id": "self-check", "family": "gsrc"},
    }
    weight_meta = {"run_id": "self-check", "role": "last", "tta": 1, "epoch": 50,
                   "protocol_hash": "h" * 8, "weight_hash": "w" * 8,
                   "validation": {"miou_pct": 1.0}}
    tokens = ["f0", f"f1|fake"] + ["f2"] * 0
    tokens = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"]
    gsrc_cfg = {"enabled": True, "variant": "F5", "force_lambda_zero": False}
    summary = build_summary(
        acc, protocol=protocol_stub, weight="w.pth", weight_meta=weight_meta, condition="clean",
        role="last", tta=1, frames=2, tta_pipelines=[[]], scene_tokens=["s0"], blocks=None,
        gsrc_cfg=gsrc_cfg, gsrc_parameters=1234, beta=1.3, cache=None, timing=None,
        peak_gpu_bytes=0, resume=None, identity_digest="d" * 16, correction_parameters=7,
        trainable_total=11)
    gs = summary["gsrc"]["stats"]
    expected_rows = int(acc["gsrc_scalar_count"][0])
    assert gs["available"] is True and gs["supported_rows"] == expected_rows > 0
    assert gs["lambda_histogram"]["bins"] == GSRC_LAMBDA_BINS
    assert sum(gs["lambda_histogram"]["counts"]) == expected_rows
    assert abs(gs["lambda_mean"] - float(acc["gsrc_scalar_sum"][0] / expected_rows)) < 1e-12
    assert abs(gs["center_weight_mean"] - float(acc["gsrc_scalar_sum"][1] / expected_rows)) < 1e-12
    assert gs["offset_abs_p90"] is not None and gs["candidate_validity_ratio"] is not None
    assert summary["comparison"]["hard_checks"]["outside_changes_zero"] is True
    # skip-vision summary: statistics unavailable -> None / zero, not fabricated
    skip_acc = new_accumulators(1)
    with _patched_collate_identity():
        skip_out = frame_outputs(none_model, frame, torch.device("cpu"), collect_stats=False,
                                 skip_vision=True, camera_names=frame["camera_names"])
    accumulate_frame(skip_acc, skip_out, _self_check_uniform_masks(len(skip_out["labels"])), scene_row=0)
    skip_summary = build_summary(
        skip_acc, protocol=protocol_stub, weight="w.pth", weight_meta=weight_meta,
        condition="none", role="last", tta=1, frames=1, tta_pipelines=[[]],
        skip_vision=True, scene_tokens=["s0"], gsrc_cfg=gsrc_cfg, gsrc_parameters=1234,
        beta=1.3, identity_digest="e" * 16)
    assert skip_summary["skipped_vision"] is True
    assert skip_summary["gsrc"]["stats_available"] is False
    assert skip_summary["gsrc"]["stats_unavailable_reason"] == "skipped_vision"
    assert skip_summary["gsrc"]["stats"]["supported_rows"] == 0
    assert skip_summary["gsrc"]["stats"]["lambda_mean"] is None
    assert skip_summary["gsrc"]["stats"]["offset_abs_mean"] is None
    assert skip_summary["gate"]["count"] == 0 and skip_summary["gate"]["mean"] is None
    assert skip_summary["layers"]["5cm"] == {"rows": 0, "valid_rows": 0, "valid_row_ratio": None}
    # forced-lambda-zero: same weights, flag recorded, lambda histogram all in bin 0
    forced_model = _SelfCheckModel(gsrc=True, forced_lambda_zero=True)
    forced_acc = new_accumulators(1)
    with _patched_collate_identity():
        forced_out = frame_outputs(forced_model, frame, torch.device("cpu"), collect_stats=True,
                                   camera_names=frame["camera_names"])
    accumulate_frame(forced_acc, forced_out, _self_check_uniform_masks(len(forced_out["labels"])), scene_row=0)
    forced_summary = build_summary(
        forced_acc, protocol=protocol_stub, weight="w.pth", weight_meta=weight_meta,
        condition="none", role="last", tta=1, frames=1, tta_pipelines=[[]],
        forced_lambda_zero=True, scene_tokens=["s0"], gsrc_cfg=gsrc_cfg,
        gsrc_parameters=1234, beta=1.3, identity_digest="f" * 16)
    fs = forced_summary["gsrc"]["stats"]
    assert forced_summary["forced_lambda_zero"] is True
    assert forced_summary["gsrc"]["forced_lambda_zero"] is True and fs["forced_lambda_zero"] is True
    assert fs["lambda_mean"] == 0.0 and fs["lambda_std"] == 0.0
    assert fs["lambda_histogram"]["counts"][0] == fs["supported_rows"] and sum(fs["lambda_histogram"]["counts"][1:]) == 0
    json.dumps(eval_state_mod.json_safe(summary), allow_nan=False)
    json.dumps(eval_state_mod.json_safe(skip_summary), allow_nan=False)
    json.dumps(eval_state_mod.json_safe(forced_summary), allow_nan=False)
    ok("gsrc-stats-skip-vision-and-forced-lambda-zero-summary")

    # 5) eval_state: resume / corrupt / identity / finalized idempotence ----------
    with tempfile.TemporaryDirectory(prefix="gsrc-selfcheck-") as tmp:
        tokens = ["t0", "t1", "t2", "t3", "t4"]
        rows = [0, 0, 1, 1, 1]
        scenes = ["scene_a", "scene_b"]
        identity = eval_state_mod.compose_identity(
            run_id="self-check", protocol_hash="p" * 8, weight_hash="w" * 8, epoch=50,
            role="last", tta=1, condition="clean", skip_vision=False, force_lambda_zero=False,
            config_data_identity={"k": "v"}, frames=5, frame_tokens=tokens,
            scene_tokens=scenes, scene_rows=rows)
        blocks = identity["blocks"]
        reducers = {"vmin": "min", "vmax": "max"}

        def block_arrays(ordinal):
            base = ordinal * 10
            return {
                "matrix": np.array([[base + 1, base + 2], [base + 3, base + 4]], dtype=np.int64),
                "frames": np.array(blocks[ordinal]["frames"], dtype=np.int64),
                "vmin": np.array(float(5 - ordinal), dtype=np.float64),
                "vmax": np.array(float(5 + ordinal), dtype=np.float64),
            }

        full_dir = Path(tmp) / "full"
        full_state = eval_state_mod.EvalState(full_dir, identity, resume=True, reducers=reducers)
        status = full_state.start()
        assert status["start_block"] == 0 and not status["finalized"]
        full_state.commit(0, block_arrays(0))
        full_state.commit(1, block_arrays(1))
        full_state.finalize()
        full_merged = {key: value.copy() for key, value in full_state.merged_arrays().items()}

        split_dir = Path(tmp) / "split"
        first = eval_state_mod.EvalState(split_dir, identity, resume=True, reducers=reducers)
        assert first.start()["start_block"] == 0
        first.commit(0, block_arrays(0))
        second = eval_state_mod.EvalState(split_dir, identity, resume=True, reducers=reducers)
        status = second.start()
        assert status["start_block"] == 1 and status["resumed"] and not status["finalized"]
        second.commit(1, block_arrays(1))
        second.finalize()
        for key, value in full_merged.items():
            assert np.array_equal(second.merged_arrays()[key], value), key
        # corrupt/truncate block 0 -> recompute from block 0, later shard ignored
        shard0 = second.shard_path(0)
        shard0.write_bytes(shard0.read_bytes()[:12])
        third = eval_state_mod.EvalState(split_dir, identity, resume=True, reducers=reducers)
        status = third.start()
        assert status["start_block"] == 0 and status["loaded_blocks"] == 0
        third.commit(0, block_arrays(0))
        assert third.start_block == 0
        # identity mismatch is refused
        other = dict(identity)
        other["condition"] = "only_front"
        try:
            eval_state_mod.EvalState(split_dir, other, resume=True, reducers=reducers).start()
        except eval_state_mod.StateIdentityMismatch:
            pass
        else:
            raise AssertionError("identity mismatch was not refused")
        # missing block 1 -> resume starts at 1; finalized idempotent
        third.shard_path(1).unlink()
        third_fixed = eval_state_mod.EvalState(split_dir, identity, resume=True, reducers=reducers)
        status = third_fixed.start()
        assert status["start_block"] == 1 and status["loaded_blocks"] == 1
        third_fixed.commit(1, block_arrays(1))
        marker = third_fixed.finalize()
        assert marker["token_sequence_verified"] is True
        again = eval_state_mod.EvalState(split_dir, identity, resume=True, reducers=reducers)
        status = again.start()
        assert status["finalized"] and status["all_blocks_loaded"] and status["prior_finalized"]
        ok("eval-state-resume-corrupt-identity-and-finalized-idempotence")
    return passed


if __name__ == "__main__":
    sys.exit(main())
