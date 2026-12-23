"""Frozen GSRC protocol, matrix and path helpers (no torch / pointcept imports).

The scientific constants here are the single source of truth used by ``configgen``,
``train``, ``evaluate``, the probe, the analysis tables and the queue.  Effective
configs are derived from these values and bound by a canonical protocol hash.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]              # full_training/
PACKAGE = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
DEFAULT_RUN_ROOT = ROOT / "runs" / "gsrc"
DEFAULT_CONFIG_DIR = DEFAULT_RUN_ROOT / "configs"
BASE_CONFIG = PACKAGE / "configs" / "gsrc_base_50ep.json"
PROTOCOL_JSON = PACKAGE / "configs" / "gsrc_protocol.json"

SCHEMA = "gsrc_effective_config_v1"
PROTOCOL_SCHEMA = "gsrc_research_protocol_v1"
SERIES = "GSRC"

EPOCHS = 50
GLOBAL_BATCH = 12
SEEDS = {"s1": 24549500, "s2": 24549501}
PORT_BY_GPU = {"0": 29531, "1": 29532}
STATIC_MASTER_ADDR = "127.0.0.1"

CLASS_NAMES = (
    "barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
    "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
    "other_flat", "sidewalk", "terrain", "manmade", "vegetation",
)
CLASSES = len(CLASS_NAMES)
IGNORE_LABELS = (-1, 255)
FOCUS_CLASSES = ("pedestrian", "bicycle", "motorcycle", "traffic_cone",
                 "truck", "trailer", "construction_vehicle")
SPECIAL_SCENES = (
    "afd73f70ff7d46d6b772d341c08e31a5",
    "01452fbfbf4543af8acdfd3e8a1ee806",
)

VIEWS = 6
CAMERA_ORDER = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
                "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
FRONT_CAMERA = "CAM_FRONT"
IMAGE_H, IMAGE_W = 378, 672
PATCH_SIZE = 14
FEATURE_H, FEATURE_W = 27, 48
IMAGE_CHANNELS = 1024
VALIDATION_FRAMES = 6019
VALIDATION_SCENES = 150
BOOTSTRAP_REPEATS = 2000

# ------------------------------------------------------------------ camera conditions
STANDARD_CONDITIONS = ("clean", "only_front", "none", "yaw_p1", "yaw_m1")
STRESS_CONDITIONS = (
    "yaw_p3", "yaw_m3", "trans_p020", "trans_m020",
    "pixel_u_p7", "pixel_u_m7", "pixel_v_p7", "pixel_v_m7",
)
ALL_CONDITIONS = STANDARD_CONDITIONS + STRESS_CONDITIONS

#: condition -> (camera mask condition, geometry perturbation)
CONDITION_SPECS = {
    "clean": {"camera_condition": "clean", "stress": None},
    "only_front": {"camera_condition": "only_front", "stress": None},
    "none": {"camera_condition": "none", "stress": None},
    "yaw_p1": {"camera_condition": "clean", "stress": {"kind": "yaw", "degrees": 1.0}},
    "yaw_m1": {"camera_condition": "clean", "stress": {"kind": "yaw", "degrees": -1.0}},
    "yaw_p3": {"camera_condition": "clean", "stress": {"kind": "yaw", "degrees": 3.0}},
    "yaw_m3": {"camera_condition": "clean", "stress": {"kind": "yaw", "degrees": -3.0}},
    "trans_p020": {"camera_condition": "clean",
                   "stress": {"kind": "translation", "camera_x_m": 0.20}},
    "trans_m020": {"camera_condition": "clean",
                   "stress": {"kind": "translation", "camera_x_m": -0.20}},
    "pixel_u_p7": {"camera_condition": "clean",
                   "stress": {"kind": "pixel_shift", "du": 7.0, "dv": 0.0}},
    "pixel_u_m7": {"camera_condition": "clean",
                   "stress": {"kind": "pixel_shift", "du": -7.0, "dv": 0.0}},
    "pixel_v_p7": {"camera_condition": "clean",
                   "stress": {"kind": "pixel_shift", "du": 0.0, "dv": 7.0}},
    "pixel_v_m7": {"camera_condition": "clean",
                   "stress": {"kind": "pixel_shift", "du": 0.0, "dv": -7.0}},
}

# ------------------------------------------------------------------ models / matrix
VARIANTS = {
    "B0": {
        "model": "GSRC-B0", "architecture": "f05a_baseline", "candidates": 1,
        "new_modules": [], "j_training": False,
    },
    "F9": {
        "model": "GSRC-F9", "architecture": "gsrc", "candidates": 9,
        "fixed_offsets_px": "cartesian(-14,0,14) x (-14,0,14)", "new_modules": [
            "query", "key_value", "geo_mlp", "position_beta", "lambda_mlp",
            "gate_increment"], "j_training": False,
    },
    "F5": {
        "model": "GSRC-F5", "architecture": "gsrc", "candidates": 5,
        "fixed_offsets_px": "(0,0),(-7,0),(7,0),(0,-7),(0,7)", "new_modules": [
            "query", "key_value", "geo_mlp", "position_beta", "lambda_mlp",
            "gate_increment"], "j_training": False,
    },
    "D5": {
        "model": "GSRC-D5", "architecture": "gsrc", "candidates": 5,
        "fixed_offsets_px": "center + 4 dynamic anchors initialized at F5 outer offsets",
        "new_modules": ["query", "key_value", "geo_mlp", "position_beta",
                        "offset_predictor", "lambda_mlp", "gate_increment"],
        "j_training": False,
    },
    "D5-MidKey": {
        "model": "GSRC-D5-MidKey", "architecture": "gsrc", "candidates": 5,
        "fixed_offsets_px": "center + 4 dynamic anchors initialized at F5 outer offsets",
        "new_modules": ["query", "midkey_projections", "geo_mlp", "position_beta",
                        "offset_predictor", "lambda_mlp", "gate_increment"],
        "dino_layers": [12, 18, 24], "key_layout": [16, 16, 32],
        "j_training": False,
    },
    "B0-J": {
        "model": "GSRC-B0-J", "architecture": "f05a_baseline", "candidates": 1,
        "new_modules": [], "j_training": True,
    },
    "D5-J": {
        "model": "GSRC-D5-J", "architecture": "gsrc", "candidates": 5,
        "fixed_offsets_px": "center + 4 dynamic anchors initialized at F5 outer offsets",
        "new_modules": ["query", "key_value", "geo_mlp", "position_beta",
                        "offset_predictor", "lambda_mlp", "gate_increment"],
        "j_training": True,
    },
}

#: order is the priority order within each tier, not a result-dependent decision.
RUNS = (
    {"run_id": "GSRC-B0-s1", "variant": "B0", "seed_name": "s1",
     "role": "direct_baseline", "tier": "core", "j_training": False},
    {"run_id": "GSRC-F9-s1", "variant": "F9", "seed_name": "s1",
     "role": "core", "tier": "core", "j_training": False},
    {"run_id": "GSRC-D5-s1", "variant": "D5", "seed_name": "s1",
     "role": "core", "tier": "core", "j_training": False},
    {"run_id": "GSRC-B0-s2", "variant": "B0", "seed_name": "s2",
     "role": "second_seed", "tier": "core", "j_training": False},
    {"run_id": "GSRC-F9-s2", "variant": "F9", "seed_name": "s2",
     "role": "second_seed", "tier": "core", "j_training": False},
    {"run_id": "GSRC-D5-s2", "variant": "D5", "seed_name": "s2",
     "role": "second_seed", "tier": "core", "j_training": False},
    {"run_id": "GSRC-F5-s1", "variant": "F5", "seed_name": "s1",
     "role": "extension", "tier": "extension", "j_training": False},
    {"run_id": "GSRC-D5-MidKey-s1", "variant": "D5-MidKey", "seed_name": "s1",
     "role": "extension", "tier": "extension", "j_training": False},
    {"run_id": "GSRC-B0-J-s1", "variant": "B0-J", "seed_name": "s1",
     "role": "j_control", "tier": "extension", "j_training": True},
    {"run_id": "GSRC-D5-J-s1", "variant": "D5-J", "seed_name": "s1",
     "role": "j_treatment", "tier": "extension", "j_training": True},
)
RUN_BY_ID = {item["run_id"]: item for item in RUNS}
STRESS_RUNS = ("GSRC-B0-s1", "GSRC-F9-s1", "GSRC-D5-s1")

#: J-group training perturbation, independent per (frame, camera, epoch, seed).
J_CLEAN_PROB = 0.50
J_YAW_PROB = 0.35
J_TRANSLATION_PROB = 0.15
J_YAW_RANGE_DEG = 1.0
J_CAMERA_X_RANGE_M = 0.10

#: default P0/P1 switches.  Every acceleration is opt-in and has an original-path
#: fallback; defaults below are the conservative reference path.
PERF_DEFAULTS = {
    "val_io_workers": 0,
    "val_prefetch_depth": 0,
    "eval_io_workers": 0,
    "eval_prefetch_depth": 0,
    "dino_cache": False,
    "device_stats": False,
    "multi_condition_dino_reuse": False,
    "point_feature_reuse": False,
}

TTHA_TTA = (1, 10)
GSRC_TTA = 1                      # all 100 primary + 24 stress logical evals use TTA1


def run_dir(run_root, run_id):
    if run_id not in RUN_BY_ID:
        raise KeyError(f"unknown GSRC run_id: {run_id}")
    return Path(run_root) / run_id


def standard_eval_keys():
    """100 logical evaluations: 10 runs x 2 roles x 5 TTA1 conditions."""
    for run in RUNS:
        for role in ("last", "best"):
            for condition in STANDARD_CONDITIONS:
                yield run["run_id"], role, condition


def stress_eval_keys():
    """24 logical evaluations: B0/F9/D5 s1 last x 8 stress conditions."""
    for run_id in STRESS_RUNS:
        for condition in STRESS_CONDITIONS:
            yield run_id, "last", condition


def all_eval_keys():
    yield from standard_eval_keys()
    yield from stress_eval_keys()


EXPECTED_STANDARD_EVALS = len(RUNS) * 2 * len(STANDARD_CONDITIONS)      # 100
EXPECTED_STRESS_EVALS = len(STRESS_RUNS) * len(STRESS_CONDITIONS)       # 24


def variant_spec(variant):
    if variant not in VARIANTS:
        raise KeyError(f"unknown GSRC variant: {variant}")
    return dict(VARIANTS[variant])
