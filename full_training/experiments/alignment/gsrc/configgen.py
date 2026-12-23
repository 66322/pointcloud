"""GSRC configuration generator, dry-run planner, baseline discovery and matrix plan.

Pure standard library plus the stdlib-only protocol/hash helpers in
``experiments.v3.protocol`` (``protocol_hash`` / ``verify_config_protocol_hash`` /
``effective_identity``).  ``experiments.v3.checkpoint`` (torch) is imported lazily
only by :func:`discover_baseline` when weights are actually verified.

The GSRC series is *not* registered in the V3 slot registry.  Its effective
configs are nevertheless V3-compatible (``v3.enabled=true``, ``v3.family="gsrc"``)
so that ``experiments.v3.train_state.CheckpointLifecycle`` and
``experiments.v3.checkpoint.validate_weight_for_eval`` work unchanged.

Commands (cwd = ``full_training``)::

    python -B -m experiments.alignment.gsrc.configgen generate-configs \
        --run-root runs/gsrc [--run-id GSRC-D5-s1 ...] [--baseline-run <E02 run dir>]
    python -B -m experiments.alignment.gsrc.configgen plan \
        --run-root runs/gsrc --paths configs/paths.local.json --gpus 0,1 [--json]
    python -B -m experiments.alignment.gsrc.configgen dry-run \
        --run-id GSRC-D5-s1 --run-root runs/gsrc [--json]
    python -B -m experiments.alignment.gsrc.configgen show [--run-id GSRC-D5-s1]

No command launches, queues or submits anything.  ``generate-configs`` is the only
command that writes files, and it writes JSON only under the explicit run root
(``<run_root>/configs/<run_id>.json``).  ``plan`` / ``dry-run`` / ``discover_baseline``
are read-only.

Public API::

    MATRIX, RUN_BY_ID, STRESS_RUNS, BASELINE_RUN_ID, BASELINE_V3_RUN_ID, ...
    build_effective_config(run_id, *, seed=None, code_commit=None,
                           repository_commit=None, upstream_commit=None) -> dict
    generate_config(run_id, out_dir=None, ...) -> Path
    dry_run(run_id, *, run_root=..., ...) -> dict
    discover_baseline(run_root, *, explicit_run=None, explicit_config=None) -> dict
    matrix_plan(run_root, *, paths=..., gpus=("0","1"), baseline=None, ...) -> dict
    format_plan(plan) -> str ; format_matrix_plan(plan) -> str
    main(argv=None) -> int
"""
from __future__ import annotations

import argparse
import copy
import errno
import hashlib
import json
import os
import re
import shlex
import sys
from functools import lru_cache
from pathlib import Path

# --------------------------------------------------------------------------- import bootstrap
_PACKAGE_DIR = Path(__file__).resolve().parent                 # .../alignment/gsrc
_SOURCE_CONFIG_REL = "experiments/alignment/gsrc/configs/gsrc_base_50ep.json"
_PROTOCOL_REL = "experiments/alignment/gsrc/configs/gsrc_protocol.json"

from experiments.alignment.gsrc import protocol as gproto
from experiments.v3 import protocol as v3_protocol

# --------------------------------------------------------------------------- frozen constants
ROOT = gproto.ROOT                                             # full_training/
PACKAGE = gproto.PACKAGE
DEFAULT_RUN_ROOT = gproto.DEFAULT_RUN_ROOT
DEFAULT_CONFIG_DIR = gproto.DEFAULT_CONFIG_DIR
BASE_CONFIG = gproto.BASE_CONFIG
PROTOCOL_JSON = gproto.PROTOCOL_JSON
SOURCE_CONFIG_REL = _SOURCE_CONFIG_REL

SCHEMA = gproto.SCHEMA                                         # gsrc_effective_config_v1
BASE_SCHEMA = "gsrc_base_config_v1"
SERIES = gproto.SERIES
PROTOCOL_SCHEMA = gproto.PROTOCOL_SCHEMA

EPOCHS = gproto.EPOCHS
GLOBAL_BATCH = gproto.GLOBAL_BATCH
SEEDS = dict(gproto.SEEDS)
PORT_BY_GPU = dict(gproto.PORT_BY_GPU)
STATIC_MASTER_ADDR = gproto.STATIC_MASTER_ADDR
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

STANDARD_CONDITIONS = tuple(gproto.STANDARD_CONDITIONS)
STRESS_CONDITIONS = tuple(gproto.STRESS_CONDITIONS)
ALL_CONDITIONS = tuple(gproto.ALL_CONDITIONS)
STRESS_RUNS = tuple(gproto.STRESS_RUNS)
HEADS = ("fused", "point_head", "closed_vision")
PRIMARY_HEAD = "fused"
AUXILIARY_HEADS = ("point_head", "closed_vision")
ROLES = ("last", "best")
PRIMARY_ROLE = "last"
SECONDARY_ROLE = "best"
BEST_METRIC = "ordinary_sampled_val_miou"
TIE_POLICY = "earliest"
LAST_EPOCH = EPOCHS
TTA = gproto.GSRC_TTA                                          # 1
FINAL_TTA_DECLARED = 10                                        # declared only; not run
TTA10_ROLES: tuple[str, ...] = ()                              # empty: final TTA10 is not run
STRESS_ROLE = "last"

BASELINE_RUN_ID = "GSRC-B0-s1"
BASELINE_V3_RUN_ID = "E02_s1_f05a_v3_r01"

RESERVED_CONFIG_DIRS = (ROOT / "experiments",)

#: report strata (names are frozen here; operational masks live in the GSRC probe/analysis).
STRATA = (
    "all", "dist_0_20", "dist_20_40", "dist_40_plus",
    "boundary_3d_mixed", "depth_jump_2d", "boundary_intersect_depth_jump",
    "depth_unknown_independent", "mixed_patch",
    "front", "other", "outside", "overlap",
)
FOCUS_CLASSES = tuple(gproto.FOCUS_CLASSES)
SPECIAL_SCENES = tuple(gproto.SPECIAL_SCENES)
REGIONS = ("front", "other", "outside")

#: GSRC variant -> V3 treatment label (frozen; hash-bound through v3.treatment).
TREATMENTS = {
    "B0": "f05a_baseline",
    "B0-J": "f05a_baseline_j",
    "F9": "gsrc_f9",
    "F5": "gsrc_f5",
    "D5": "gsrc_d5",
    "D5-MidKey": "gsrc_d5_midkey",
    "D5-J": "gsrc_d5_j",
}
GROUPS = {variant: f"GSRC-{variant}" for variant in TREATMENTS}

#: J training distribution (mirrors protocol.py J_* constants and geometry.j_perturbation).
J_PARAMS = {
    "clean_prob": gproto.J_CLEAN_PROB,
    "yaw_prob": gproto.J_YAW_PROB,
    "translation_prob": gproto.J_TRANSLATION_PROB,
    "yaw_range_deg": gproto.J_YAW_RANGE_DEG,
    "camera_x_range_m": gproto.J_CAMERA_X_RANGE_M,
}

VALUE_SAMPLING = (
    "candidate values are bilinear-sampled from the final frozen DINOv2 value map at "
    "(u+0.5)/PATCH_SIZE-0.5 with border replication (align_corners=False convention); "
    "the centre candidate (offset 0,0) uses the exact upstream centre value"
)

#: nominal cost estimates ONLY (never measurements) - see protocol `unverified`.
NOMINAL_TRAIN_GPU_HOURS = 52.0
NOMINAL_TRAIN_RANGE = (48.0, 58.0)
NOMINAL_EVAL_GPU_HOURS = 1.6
NOMINAL_EVAL_RANGE = (1.3, 2.0)


class GSRCConfigError(ValueError):
    """GSRC configuration / plan / discovery validation error (CLI exit code 2)."""


# --------------------------------------------------------------------------- matrix
def _build_matrix():
    entries = []
    for index, run in enumerate(gproto.RUNS, start=1):
        variant = run["variant"]
        spec = gproto.variant_spec(variant)
        entries.append({
            "index": index,                        # 1-based matrix position
            "stage_index": index,                  # v3.stage_index (1..10)
            "run_id": run["run_id"],
            "variant": variant,
            "model": spec["model"],
            "group": GROUPS[variant],
            "family": "gsrc",
            "architecture": spec["architecture"],
            "treatment": TREATMENTS[variant],
            "candidates": int(spec["candidates"]),
            "seed_name": run["seed_name"],
            "seed": int(SEEDS[run["seed_name"]]),
            "role": run["role"],
            "tier": run["tier"],
            "j_training": bool(run["j_training"]),
            "stage": "gsrc",
            "batch": 1,
        })
    return tuple(entries)


#: The frozen 10-run GSRC matrix, in protocol.RUNS order (priority order within a tier).
MATRIX = _build_matrix()
RUN_BY_ID = {entry["run_id"]: entry for entry in MATRIX}
MATRIX_ORDER = tuple(entry["run_id"] for entry in MATRIX)
CORE_RUNS = tuple(entry["run_id"] for entry in MATRIX if entry["tier"] == "core")
EXTENSION_RUNS = tuple(entry["run_id"] for entry in MATRIX if entry["tier"] == "extension")
EXPECTED_STANDARD_EVALS = gproto.EXPECTED_STANDARD_EVALS          # 100
EXPECTED_STRESS_EVALS = gproto.EXPECTED_STRESS_EVALS              # 24
EXPECTED_TOTAL_EVALS = EXPECTED_STANDARD_EVALS + EXPECTED_STRESS_EVALS  # 124


def matrix_entry(run_id):
    """Return the matrix entry for ``run_id``; raise GSRCConfigError if unknown."""
    if not isinstance(run_id, str) or run_id not in RUN_BY_ID:
        raise GSRCConfigError(f"unknown GSRC run_id: {run_id!r} (known: {', '.join(MATRIX_ORDER)})")
    return copy.deepcopy(RUN_BY_ID[run_id])


def _validate_run_id(run_id):
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.match(run_id):
        raise GSRCConfigError(
            f"invalid run_id {run_id!r}: must match {RUN_ID_PATTERN.pattern} (<=128 chars, "
            "safe as a V3 slot/static_id and as a path segment)")
    return run_id


# --------------------------------------------------------------------------- frozen JSON loading
@lru_cache(maxsize=1)
def load_protocol_json():
    """Load and structurally check ``configs/gsrc_protocol.json`` (cached, read-only)."""
    try:
        raw = PROTOCOL_JSON.read_bytes()
    except FileNotFoundError as error:
        raise GSRCConfigError(f"frozen GSRC protocol JSON missing: {PROTOCOL_JSON}") from error
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GSRCConfigError(f"frozen GSRC protocol JSON is not valid UTF-8 JSON: {error}") from error
    if not isinstance(payload, dict) or payload.get("schema") != PROTOCOL_SCHEMA:
        raise GSRCConfigError(
            f"gsrc_protocol.json schema is {payload.get('schema') if isinstance(payload, dict) else None!r}, "
            f"expected {PROTOCOL_SCHEMA!r}")
    if payload.get("series") != SERIES:
        raise GSRCConfigError(f"gsrc_protocol.json series is not {SERIES!r}")
    return payload


def protocol_json_sha256():
    """Raw-byte sha256 of the frozen ``gsrc_protocol.json`` bound into every effective config."""
    try:
        return hashlib.sha256(PROTOCOL_JSON.read_bytes()).hexdigest()
    except FileNotFoundError as error:
        raise GSRCConfigError(f"frozen GSRC protocol JSON missing: {PROTOCOL_JSON}") from error


def _protocol_variants():
    gsrc = load_protocol_json().get("gsrc")
    variants = gsrc.get("variants") if isinstance(gsrc, dict) else None
    if not isinstance(variants, dict) or set(variants) != set(gproto.VARIANTS):
        raise GSRCConfigError(
            "gsrc_protocol.json['gsrc']['variants'] must cover exactly "
            f"{sorted(gproto.VARIANTS)}; got {sorted(variants) if isinstance(variants, dict) else variants!r}")
    return variants


@lru_cache(maxsize=1)
def _load_base_config():
    try:
        raw = BASE_CONFIG.read_bytes()
    except FileNotFoundError as error:
        raise GSRCConfigError(f"GSRC base config missing: {BASE_CONFIG}") from error
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GSRCConfigError(f"GSRC base config is not valid UTF-8 JSON: {error}") from error
    if not isinstance(payload, dict) or payload.get("schema") != BASE_SCHEMA:
        raise GSRCConfigError(f"GSRC base config schema must be {BASE_SCHEMA!r}: {BASE_CONFIG}")
    if payload.get("id") != "gsrc_base_50ep":
        raise GSRCConfigError(f"GSRC base config id must be 'gsrc_base_50ep': {BASE_CONFIG}")
    if not isinstance(payload.get("protocol"), dict) or not isinstance(payload.get("fusion"), dict):
        raise GSRCConfigError(f"GSRC base config must contain protocol and fusion blocks: {BASE_CONFIG}")
    return payload


# --------------------------------------------------------------------------- evaluation / role policy
def build_eval_block():
    """Frozen GSRC ``eval`` block (identical for every variant; derived from protocol.py)."""
    per_run = {entry["run_id"]: (18 if entry["run_id"] in STRESS_RUNS else 10)
               for entry in MATRIX}
    return {
        "conditions": list(STANDARD_CONDITIONS),
        "standard_conditions": list(STANDARD_CONDITIONS),
        "stress_conditions": list(STRESS_CONDITIONS),
        "stress_runs": list(STRESS_RUNS),
        "stress_role": STRESS_ROLE,
        "condition_specs": copy.deepcopy(gproto.CONDITION_SPECS),
        "roles": list(ROLES),
        "tta_values": [TTA],
        "tta": TTA,
        "tta_default": TTA,
        "all_tta": TTA,
        "primary": PRIMARY_ROLE,
        "secondary": SECONDARY_ROLE,
        "best_metric": BEST_METRIC,
        "tie": TIE_POLICY,
        "last_epoch": LAST_EPOCH,
        "final_tta": FINAL_TTA_DECLARED,
        "tta10_roles": list(TTA10_ROLES),
        "tta10_runs": [],
        "tta10_policy": (
            "final TTA10 is declared in role_policy (final_tta=10) but NOT run: tta10_roles is "
            "empty and no GSRC run/role/condition is scheduled for TTA10; every planned "
            "evaluation is TTA1"),
        "metric": "global_original_point_miou_16_pct",
        "units": "pp",
        "batch": 1,
        "heads": list(HEADS),
        "primary_head": PRIMARY_HEAD,
        "auxiliary_heads": list(AUXILIARY_HEADS),
        "head_commands_per_logical_eval": 1,
        "heads_per_forward": len(HEADS),
        "head_note": (
            "one evaluate.py invocation per logical evaluation (--head fused) performs one "
            "F05a-series forward and writes fused, point_head and closed_vision into "
            "<run_dir>/eval/<role>/tta1/<condition>/<head>/; auxiliary heads are never "
            "scheduled as separate commands"),
        "evals": {
            "standard": EXPECTED_STANDARD_EVALS,
            "stress": EXPECTED_STRESS_EVALS,
            "total": EXPECTED_TOTAL_EVALS,
            "per_standard_run": 2 * len(STANDARD_CONDITIONS),
            "per_stress_run": 2 * len(STANDARD_CONDITIONS) + len(STRESS_CONDITIONS),
            "per_run": per_run,
        },
        "standard_evals": EXPECTED_STANDARD_EVALS,
        "stress_evals": EXPECTED_STRESS_EVALS,
        "total_logical_evals": EXPECTED_TOTAL_EVALS,
        "output_layout": "<run_dir>/eval/<role>/tta1/<condition>/<head>/",
        "output_root": "<run_dir>/eval",
        "fused_head_dir": "<run_dir>/eval/<role>/tta1/<condition>/fused/",
        "receipts": (
            "evaluate.py writes status.json and summary.json into each head directory; a "
            "logical evaluation counts as complete only when all three heads report "
            "status=completed"),
        "weight_selection": (
            "primary metric is the epoch-50 last weight; the best weight is the secondary "
            "role; every run reports both roles on the five standard conditions; no "
            "cherry-picking across roles, conditions or seeds"),
        "best_rule": (
            "during training: ordinary validation (six-view clean input, identity "
            "augmentation, sampled points) mIoU; strict improvement only, earlier epoch "
            "wins ties; best=model/model_best.pth; last=model/model_last.pth written only "
            "at epoch 50; neither is copied from another epoch"),
        "point_level": (
            "original-point; forward on fragment_list; per-vote accumulation onto original "
            "points via index inverse; mass-normalized (per-origin totals divided by "
            "accumulated vote mass); per-vote common-camera eligibility fallback to the "
            "same ticket's point-head probability"),
        "point_level_rule": {
            "unit": "original point (nuScenes-lidarseg original points, 16 classes, ignore -1/255)",
            "forward_unit": "one ticket = one fragment forward (TTA1: one vote per fragment; no test-time augmentation)",
            "index_mapping": "fragment index maps fragment rows to frame points; fragment_list inverse maps frame points to original points; per-origin totals use the index inverse back to origin_segment",
            "accumulation": "each ticket accumulates its probabilities onto the original points of its representative frame rows; per-vote and never a single fragment's prediction",
            "normalization": "mass-normalized: per-origin accumulated probability divided by the accumulated ticket mass (sum over tickets)",
            "fallback": (
                "per-vote common-camera fallback: a ticket accepts the fused probability of its "
                "representative frame row only when (origin_legal_views & reported_views).any(-1), "
                "i.e. the ticket's reported views share at least one camera with the origin; "
                "otherwise that same ticket uses its point-head probability (closed_vision is "
                "identically the point head) on the same representative row; per-ticket fallback "
                "counters are recorded in the evaluation receipt"),
            "output": "global original-point mIoU over 16 classes (percent), plus per-class, per-stratum and per-scene matrices",
            "store_per_point": False,
        },
        "strata": list(STRATA),
        "strata_definitions": {
            "all": "every origin point with an observed label 0..15",
            "dist_0_20": "original-point sensor-coordinate Euclidean distance in [0, 20) m",
            "dist_20_40": "distance in [20, 40) m",
            "dist_40_plus": "distance >= 40 m",
            "boundary_3d_mixed": "1 m voxels floor(origin_coord[:3] / 1.0); among voxels with observed origin labels, max_label > min_label; all origin points in such mixed voxels",
            "depth_jump_2d": "clean geometry (no stress/condition): last valid clean raw view; independent depth z_excl = nearest depth of other raw returns in the 3x3 network-pixel window around floor(clean_uv), from clean top-2 depth maps (own raw-return id excluded); known iff another return exists; jump iff known and clean depth finite > 0 and |z_query - z_excl| >= 1.0 m",
            "boundary_intersect_depth_jump": "boundary_3d_mixed & depth_jump_2d",
            "depth_unknown_independent": "no valid clean raw view, or independent clean depth is not known for the last valid clean raw view (complement of known); never treated as agreement",
            "mixed_patch": "14x14 network feature cell (floor(clean_uv / 14), 27x48 grid) under the last valid clean raw view contains >1 observed class among all raw returns valid in that view",
            "front": "clean_raw6[:, CAM_FRONT] (canonical camera column 0); clean, condition-independent",
            "other": "any(clean_raw6) & ~front",
            "outside": "~any(clean_raw6)",
            "overlap": "sum(clean_raw6, axis=1) >= 2 (independent flag, not a fourth exclusive region)",
        },
        "strata_note": (
            "reported diagnostic strata, never used for selection. All spatial strata "
            "(regions front/other/outside, overlap, distance bins, 3-D boundary, 2-D depth "
            "jump, independent-depth unknown, mixed patch) are fixed by the clean raw "
            "geometry; camera conditions and stress perturbations change the model input "
            "only, never the strata or regions. front/other/outside are mutually exclusive; "
            "overlap is an additional flag. The GSRC evaluator writes the per-stratum "
            "matrices; the probe/analysis layer reuses the same definitions"),
        "focus_classes": list(FOCUS_CLASSES),
        "focus_classes_overall": True,
        "focus_class_overall_note": (
            "each focus class is additionally reported overall (all original points of that "
            "class across the validation set), independent of the spatial strata above"),
        "regions": list(REGIONS),
        "overlap_policy": (
            "a point belongs to exactly one region among front/other/outside; overlap is an "
            "additional flag for points reported in at least two cameras (clean_raw6 sum >= 2)"),
        "bootstrap": {
            "repeats": gproto.BOOTSTRAP_REPEATS,
            "unit": "scene",
            "scenes": gproto.VALIDATION_SCENES,
            "paired": True,
            "ci": [0.025, 0.975],
            "statistic": (
                "paired scene-level bootstrap of per-class and overall original-point mIoU "
                "differences (pp); resample scenes, never individual points"),
            "seed": None,
            "seed_note": (
                "the analysis script records the concrete RNG seed it used; repeats=2000 "
                "and 150 scenes are frozen here"),
        },
        "special_scenes": list(SPECIAL_SCENES),
        "special_scenes_note": (
            "two fixed special scenes reported individually (per-scene mIoU and per-head / "
            "per-condition behaviour) in addition to the aggregate; never used for selection"),
        "validation_frames": gproto.VALIDATION_FRAMES,
        "validation_scenes": gproto.VALIDATION_SCENES,
        "b0_s1_reuse": {
            "run_id": BASELINE_RUN_ID,
            "equivalent_baseline": f"{BASELINE_V3_RUN_ID} (F05a-V3, seed s1=24549500, 50 epochs, global batch 12, empty init)",
            "rationale": (
                "GSRC-B0-s1 is the direct F05a baseline control of the GSRC series; with GSRC "
                "disabled it is the same architecture, initialisation, data and optimiser as "
                "E02 at the same seed, so training it again would duplicate E02"),
            "training_reuse": (
                "GSRC-B0-s1 training is replaced by reuse of the E02 best/last weights iff "
                "discovery state == reusable: E02 run dir exists; completion.json "
                "status=completed, full_protocol=true, completed_epochs=50; "
                "model/model_best.pth and model/model_last.pth exist and their state_dict "
                "sha256 equals the completion role weight_hash; E02 effective config found "
                "with a valid v3.protocol_hash; validate_weight_for_eval passes for both "
                "roles with tta=1"),
            "non_reusable_states": {
                "running": "GSRC-B0-s1 train node is blocked/external (E02 status running/probing or controller lock held); other 9 runs independent",
                "incomplete": "GSRC-B0-s1 train node is blocked/external until E02 is completed; other 9 runs independent",
                "repair_needed": "GSRC-B0-s1 train node is blocked/external; E02 needs repair; other 9 runs independent",
                "weights_ready": "E02 weights exist but config is missing/invalid or weight validation failed; GSRC-B0-s1 blocked/external; other 9 runs independent",
                "absent": "no E02 baseline found: GSRC-B0-s1 is trained as an independent GSRC run in the GSRC run root with its own GSRC config",
            },
            "receipt_reuse": (
                "E02 eval receipts under <E02_run_dir>/eval/<role>/tta1/<condition>/<head>/ "
                "are reused per (role, condition) iff all three heads (fused, point_head, "
                "closed_vision) have status.json status=completed and summary.json v3_weight "
                "with run_id=E02 run id, role, tta=1, protocol_hash=E02 protocol_hash and "
                "weight_hash=completion.roles[role].weight_hash; reused pairs become "
                "'reuse_receipt' nodes"),
            "missing_conditions": (
                "each standard condition without a reusable E02 receipt runs evaluate.py "
                "with --config <E02 config> --weight <E02 model_<role>.pth> --out "
                "<GSRC_run_root>/GSRC-B0-s1/eval on the preferred card; output is written "
                "under <GSRC_run_root>/GSRC-B0-s1/eval/... and never into the E02 run dir"),
            "fresh_evals": (
                "all missing standard conditions and all 8 stress conditions (role last) "
                "run fresh under the GSRC run directory using the E02 config and weights"),
            "output_location": (
                "all GSRC-B0-s1 outputs (fresh evals and reuse records) live under "
                "<run_root>/GSRC-B0-s1/; the E02 run directory is read-only for GSRC"),
            "never": [
                "never copy or rename E02 weights into a GSRC run directory",
                "never write into the E02 run directory from GSRC",
                "never train a duplicate GSRC-B0-s1 while baseline state is running/incomplete/repair_needed/weights_ready",
            ],
        },
        "selection": (
            "no result-dependent selection: all 10 runs are reported; primary=last, "
            "secondary=best; stress only for B0/F9/D5 s1 last; GSRC-B0-s1 reuses E02 "
            "training iff the reuse rules hold"),
        "store_per_point": False,
        "skip_vision": (
            "not used: every condition including none runs the regular GSRC/F05a forward; "
            "the closed_vision head is the vision-closed diagnostic"),
    }


def build_role_policy():
    """``v3.role_policy`` (V3-compatible; read by checkpoint._policy)."""
    return {
        "primary": PRIMARY_ROLE,
        "secondary": SECONDARY_ROLE,
        "best_metric": BEST_METRIC,
        "tie": TIE_POLICY,
        "last_epoch": LAST_EPOCH,
        "roles": list(ROLES),
        "exploration_tta": TTA,
        "final_tta": FINAL_TTA_DECLARED,
        "tta10_roles": list(TTA10_ROLES),
        "tta10_runs": [],
        "retain_last_for_role_comparison": True,
        "exact_resume_new_slot": False,
        "rerun_from_scratch_new_slot": True,
        "weights": {
            "last": "model/model_last.pth",
            "best": "model/model_best.pth",
            "resume": "model/model_resume.pth",
        },
        "eval_output_layout": "eval/<role>/tta1/<condition>/<head>/",
        "note": (
            "primary metric is the epoch-50 last weight; best is the secondary role with "
            "the same metric; exploration TTA=1 for every planned evaluation; final TTA=10 "
            "is reserved (final_tta=10) but tta10_roles is empty, so no TTA10 evaluation is "
            "scheduled or allowed by validate_weight_for_eval"),
    }


def build_v3_eval_info():
    """``v3.eval`` info block.  Contains only run-independent strings (no run_id literal)."""
    return {
        "output_root": "runs/gsrc/<run_id>/eval",
        "out_flag": "--out",
        "output_layout": "<out>/<role>/tta<tta>/<condition>/<head>/",
        "full_layout": "runs/gsrc/<run_id>/eval/<role>/tta<tta>/<condition>/<head>/",
        "weight_flag": "--weight",
        "weight_files": {"last": "model/model_last.pth", "best": "model/model_best.pth"},
        "weight_role_flag": "--weight-role",
        "tta_flag": "--tta",
        "tta_values": [TTA],
        "tta_default": TTA,
        "condition_flag": "--condition",
        "head_flag": "--head",
        "default_head": PRIMARY_HEAD,
        "heads": list(HEADS),
        "auxiliary_heads": list(AUXILIARY_HEADS),
        "conditions": list(STANDARD_CONDITIONS),
        "stress_conditions": list(STRESS_CONDITIONS),
        "stress_runs": list(STRESS_RUNS),
        "stress_role": STRESS_ROLE,
        "roles": list(ROLES),
        "tta10_roles": list(TTA10_ROLES),
        "evals": {
            "standard": EXPECTED_STANDARD_EVALS,
            "stress": EXPECTED_STRESS_EVALS,
            "total": EXPECTED_TOTAL_EVALS,
            "heads_per_forward": len(HEADS),
        },
        "note": (
            "evaluate.py is called once per logical evaluation with explicit --weight-role "
            "{last,best}, --tta 1, --condition and --head fused; the single F05a-series "
            "forward writes fused, point_head and closed_vision under <out>/<role>/tta1/"
            "<condition>/<head>/; --out is <run_dir>/eval"),
    }


# --------------------------------------------------------------------------- effective config
def build_effective_config(run_id, *, seed=None, code_commit=None, repository_commit=None,
                           upstream_commit=None):
    """Return the GSRC effective config dict for one matrix run (does not write).

    The base template (``configs/gsrc_base_50ep.json``) is deep-copied; the run identity
    (``id``/``v3.run_id``...), ``protocol.seed``, the concrete ``gsrc`` block for the
    run's variant, the frozen ``eval`` block, and the V3 identity section are bound.
    ``v3.protocol_hash`` is ``experiments.v3.protocol.protocol_hash`` of the final
    config; run-scoped fields are excluded by that function (top-level ``id`` and the
    run-scoped v3 keys), so the hash is stable across run_id / code_commit and changes
    with seed, variant, J treatment, protocol JSON bytes or repository_commit.
    """
    entry = matrix_entry(run_id)
    _validate_run_id(run_id)
    protocol_json = load_protocol_json()
    base = _load_base_config()
    variants = _protocol_variants()
    variant = entry["variant"]

    if seed is None:
        seed_value = int(entry["seed"])
    else:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise GSRCConfigError(f"seed must be an int, got {seed!r}")
        seed_value = int(seed)

    block = copy.deepcopy(variants[variant])
    # The concrete block must be concrete for this variant and safe for model.normalize_gsrc_config.
    if block.get("variant") != variant:
        raise GSRCConfigError(f"gsrc_protocol.json variant block mismatch: {block.get('variant')!r} != {variant!r}")
    if bool(block.get("j_training")) != bool(entry["j_training"]):
        raise GSRCConfigError(
            f"gsrc block j_training={block.get('j_training')!r} conflicts with matrix run {run_id} "
            f"j_training={entry['j_training']!r}")
    if variant in ("B0", "B0-J"):
        if block.get("enabled") is not False or int(block.get("candidate_count", -1)) != 1:
            raise GSRCConfigError(f"{variant} must be disabled with candidate_count=1")
    else:
        if block.get("enabled") is not True or int(block.get("candidate_count", -1)) != int(entry["candidates"]):
            raise GSRCConfigError(f"{variant} must be enabled with candidate_count={entry['candidates']}")

    base_variants = base.get("gsrc_variants")
    if not isinstance(base_variants, dict) or set(base_variants) != set(variants):
        raise GSRCConfigError(
            "gsrc_base_50ep.json['gsrc_variants'] must cover exactly the frozen variants "
            f"{sorted(variants)}")
    if base_variants[variant] != block:
        raise GSRCConfigError(
            f"gsrc_base_50ep.json['gsrc_variants'][{variant!r}] differs from the frozen "
            "gsrc_protocol.json variant block; regenerate the base template from the protocol")

    config = copy.deepcopy(base)
    config.pop("gsrc_variants", None)
    config.pop("description", None)
    config["schema"] = SCHEMA
    config["id"] = run_id
    config["series"] = SERIES

    protocol = config["protocol"]
    protocol["seed"] = seed_value
    if int(protocol["epochs"]) != EPOCHS or int(protocol["global_batch_size"]) != GLOBAL_BATCH:
        raise GSRCConfigError("base protocol epochs/global_batch disagree with protocol.py")
    config["validation_frames"] = gproto.VALIDATION_FRAMES
    config["eval"] = build_eval_block()
    config["gsrc"] = block

    repo = protocol_json.get("repository_commit") if repository_commit is None else repository_commit
    v3 = {
        "enabled": True,
        "schema": SCHEMA,
        "slot": run_id,
        "static_id": run_id,
        "run_id": run_id,
        "stage": "gsrc",
        "stage_index": int(entry["stage_index"]),
        "batch": 1,
        "phase": entry["tier"],
        "seed": seed_value,
        "seed_name": entry["seed_name"],
        "model": entry["model"],
        "group": entry["group"],
        "family": "gsrc",
        "treatment": entry["treatment"],
        "train_view": "six",
        "input_strategy": "six_view",
        "conditions": [],
        "config_status": "gsrc",
        "plan_epochs": EPOCHS,
        "last_epoch": EPOCHS,
        "role_policy": build_role_policy(),
        "weights": {
            "last": "model/model_last.pth",
            "best": "model/model_best.pth",
            "resume": "model/model_resume.pth",
        },
        "eval": build_v3_eval_info(),
        "layout": {
            "world_size": 1,
            "per_gpu_batch": GLOBAL_BATCH,
            "global_batch": GLOBAL_BATCH,
            "launcher": "torchrun",
            "distributed": True,
            "allocation": f"1x{GLOBAL_BATCH}={GLOBAL_BATCH}",
        },
        "source_config": SOURCE_CONFIG_REL,
        "source_schema": BASE_SCHEMA,
        "protocol_json_sha256": protocol_json_sha256(),
        "repository_commit": repo,
        "code_commit": code_commit,
        "upstream_commit": upstream_commit,
        "data_manifest_hash": None,
        "protocol_hash": None,
        "notes": (
            "GSRC effective config generated by experiments.alignment.gsrc.configgen from "
            "configs/gsrc_base_50ep.json; gsrc_protocol.json is the frozen research "
            "protocol; this file is what train.py/evaluate.py actually read; V3 "
            "checkpoint identity/hash rules are unchanged (v3.enabled=true, family=gsrc)"),
    }
    config["v3"] = v3
    v3["protocol_hash"] = v3_protocol.protocol_hash(config)
    # Fail fast: hash must verify and the V3 identity must be extractable unchanged.
    v3_protocol.verify_config_protocol_hash(config)
    v3_protocol.effective_identity(config)
    return config


def render_config(config):
    """Render an effective config exactly as written to disk (UTF-8, LF, trailing newline)."""
    return json.dumps(config, ensure_ascii=False, indent=2) + "\n"


# --------------------------------------------------------------------------- config paths / writing
def _resolve_dir(value, default):
    if value is None:
        return Path(default).resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _resolve_existing_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _check_not_reserved(dest):
    for reserved in RESERVED_CONFIG_DIRS:
        try:
            dest.relative_to(reserved.resolve())
        except ValueError:
            continue
        raise GSRCConfigError(
            f"refusing to write {dest}: experiments/ is read-only for configs; GSRC effective "
            "configs are only generated under an explicit run root (e.g. runs/gsrc/configs)")
    return dest


def effective_config_path(run_id, out_dir=None, *, run_root=None):
    """Target path for a generated config; refuses experiments/ and unsafe run_ids."""
    _validate_run_id(run_id)
    if out_dir is not None:
        directory = _resolve_dir(out_dir, ROOT)
    elif run_root is not None:
        directory = (_resolve_dir(run_root, DEFAULT_RUN_ROOT) / "configs").resolve()
    else:
        directory = Path(DEFAULT_CONFIG_DIR).resolve()
    dest = (directory / f"{run_id}.json").resolve()
    return _check_not_reserved(dest)


def _write_config_text(text, dest):
    """Atomic idempotent write: same content -> no rewrite; different content -> refuse."""
    dest = Path(dest)
    if dest.exists():
        try:
            existing = dest.read_text(encoding="utf-8")
        except OSError as error:
            raise GSRCConfigError(f"existing config is unreadable, refusing overwrite: {dest}: {error}") from error
        if existing == text:
            return dest
        raise GSRCConfigError(
            f"target config already exists with different content, refusing overwrite: {dest} "
            "(use a new run_id or a new --run-root; existing run identities must not be overwritten)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, dest)
    finally:
        if temporary.exists():
            temporary.unlink()
    return dest


def generate_config(run_id, out_dir=None, *, seed=None, code_commit=None, repository_commit=None,
                    upstream_commit=None):
    """Build and write one effective config JSON; return the written ``Path``.

    Default ``out_dir`` is ``runs/gsrc/configs``.  Atomic (unique temp sibling +
    ``os.replace``), idempotent for identical content, and refuses to overwrite a
    different existing file.  Never writes inside ``experiments/``.
    """
    config = build_effective_config(run_id, seed=seed, code_commit=code_commit,
                                    repository_commit=repository_commit,
                                    upstream_commit=upstream_commit)
    dest = effective_config_path(run_id, out_dir)
    return _write_config_text(render_config(config), dest)


def generate_configs(run_root, *, run_ids=None, code_commit=None, repository_commit=None,
                     upstream_commit=None):
    """Write effective configs for ``run_ids`` (default: all 10) under ``<run_root>/configs``."""
    if run_root is None:
        raise GSRCConfigError("generate-configs requires an explicit run root")
    run_root_path = _resolve_dir(run_root, DEFAULT_RUN_ROOT)
    ids = list(MATRIX_ORDER) if run_ids is None else list(run_ids)
    for rid in ids:
        matrix_entry(rid)
    written = []
    for rid in ids:
        written.append(generate_config(rid, run_root_path / "configs", code_commit=code_commit,
                                       repository_commit=repository_commit,
                                       upstream_commit=upstream_commit))
    return written


# --------------------------------------------------------------------------- plan helpers
def _display_path(path):
    """Path as passed to commands: relative to full_training when inside it, else absolute."""
    absolute = os.path.abspath(str(path))
    root = str(ROOT.resolve())
    if absolute == root:
        return "."
    prefix = root + os.sep
    if absolute.startswith(prefix):
        return absolute[len(prefix):].replace(os.sep, "/")
    return absolute


def _normalize_gpu(gpu):
    if gpu is None:
        gpu = "0"
    if isinstance(gpu, bool) or not isinstance(gpu, (str, int)):
        raise GSRCConfigError(f"physical GPU must be '0' or '1', got {gpu!r}")
    text = str(gpu).strip()
    if text not in PORT_BY_GPU:
        raise GSRCConfigError(f"physical GPU must be one of {sorted(PORT_BY_GPU)} (two cards 0/1), got {gpu!r}")
    return text


def _resolve_port(gpu, port):
    expected = int(PORT_BY_GPU[gpu])
    if port is None:
        return expected
    if isinstance(port, bool):
        raise GSRCConfigError(f"port must be an int, got {port!r}")
    try:
        chosen = int(port)
    except (TypeError, ValueError) as error:
        raise GSRCConfigError(f"port must be an int, got {port!r}") from error
    if chosen != expected:
        raise GSRCConfigError(
            f"explicit static port {chosen} mismatches the frozen GPU->port mapping "
            f"{PORT_BY_GPU} (GPU {gpu} must use {expected}); do not mix static ports across cards")
    return chosen


def _build_env(gpu):
    return {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "PYTHONUNBUFFERED": "1",
    }


def _shell_line(env, command, cwd):
    env_line = " ".join(f"{key}={shlex.quote(str(value))}" for key, value in env.items())
    command_line = " ".join(shlex.quote(str(part)) for part in command)
    return f"cd {shlex.quote(str(cwd))} && {env_line} {command_line}".strip() if env_line else (
        f"cd {shlex.quote(str(cwd))} && {command_line}")


def _evaluate_run_dir(run_root_path, run_id):
    return (run_root_path / run_id).resolve()


def _empty_output_dirs(run_dir, config_path=None, weights=None):
    run_dir = Path(run_dir)
    return {
        "config_path": None if config_path is None else str(config_path),
        "run_dir": str(run_dir),
        "train_out": str(run_dir),
        "model_dir": str((run_dir / "model").resolve()),
        "eval_root": str((run_dir / "eval").resolve()),
        "eval_layout": "eval/<role>/tta1/<condition>/<head>/",
        "weights": weights or {
            "best": str((run_dir / "model" / "model_best.pth").resolve()),
            "last": str((run_dir / "model" / "model_last.pth").resolve()),
            "resume": str((run_dir / "model" / "model_resume.pth").resolve()),
        },
    }


DRY_RUN_NOTES = [
    "dry_run only returns/prints the plan; it never writes configs, never creates run or config directories, never launches, queues or submits anything, and never contacts a server.",
    "generate-configs is the only writer: it writes JSON only under <run_root>/configs/<run_id>.json.",
    "A real launch requires separate explicit user authorization; the commands below are argv for an authorized launcher/queue only.",
    "Static ports: GPU 0 -> 29531, GPU 1 -> 29532 (single-card torchrun DDP, nnodes=1, nproc_per_node=1, --standalone forbidden). CUDA_VISIBLE_DEVICES carries the physical card; the process sees logical GPU 0.",
    "Each logical evaluation is one evaluate.py command (--head fused) whose single F05a-series forward writes three heads: fused, point_head, closed_vision. All planned evaluations are TTA1.",
    "Primary role last, secondary role best; stress conditions only for B0-s1, F9-s1, D5-s1 with role last.",
    "Weight files are <run_dir>/model/model_last.pth|model_best.pth; --weight passes the real path and --weight-role is explicit.",
]

OVERRIDE_NOTES = [
    "config_override plan: training is NOT part of this plan (train_command is None); this is the reusable E02/F05a baseline used for GSRC-B0-s1.",
    "Evaluation commands pass the override (E02) config via --config and E02 weights via --weight, but write under the GSRC run directory via --out <run_dir>/eval.",
    "E02 run directory is read-only for GSRC: nothing is copied, renamed or written there.",
]


def _baseline_summary(baseline):
    """Compact JSON-safe baseline summary (drops the full config/completion bodies)."""
    if not isinstance(baseline, dict):
        return None
    keep = ("state", "reusable", "run_id", "run_dir", "config_path", "protocol_hash",
            "completion_status", "full_protocol", "completed_epochs", "weight_hashes",
            "existing_receipts", "missing_conditions", "reasons", "warnings",
            "searched_run_dirs", "lock")
    summary = {key: copy.deepcopy(baseline.get(key)) for key in keep}
    weights = baseline.get("weights") or {}
    summary["weights"] = {
        role: {k: (weights.get(role) or {}).get(k) for k in ("path", "exists", "weight_hash", "completion_weight_hash", "matches")}
        for role in ("best", "last")}
    return summary


def _blocked_plan(run_id, baseline, run_root_path, config_dir, paths, gpu, eval_gpu, resume,
                  code_commit, python_exe, torchrun_exe):
    entry = matrix_entry(run_id)
    run_dir = _evaluate_run_dir(run_root_path, run_id)
    config_path = (config_dir / f"{run_id}.json").resolve()
    state = baseline.get("state")
    reasons = list(baseline.get("reasons") or [])
    reason = (
        f"GSRC-B0-s1 baseline {BASELINE_V3_RUN_ID} is in state {state!r}; training is not "
        "planned here (external/blocked). Resolve the E02 baseline externally (or wait for "
        "the running job) and re-run the plan; the other 9 runs are independent.")
    if reasons:
        reason += " Reasons: " + "; ".join(str(item) for item in reasons[:4])
    output_dirs = _empty_output_dirs(run_dir, None, weights={
        "best": str((run_dir / "model" / "model_best.pth").resolve()),
        "last": str((run_dir / "model" / "model_last.pth").resolve()),
        "resume": str((run_dir / "model" / "model_resume.pth").resolve()),
    })
    layout = {"world_size": 1, "per_gpu_batch": GLOBAL_BATCH, "global_batch": GLOBAL_BATCH,
              "launcher": "torchrun", "distributed": True,
              "allocation": f"1x{GLOBAL_BATCH}={GLOBAL_BATCH}"}
    return {
        "mode": "dry_run",
        "launched": False,
        "auto_launch": False,
        "series": SERIES,
        "run_id": run_id,
        "variant": entry["variant"],
        "model": entry["model"],
        "group": entry["group"],
        "treatment": entry["treatment"],
        "architecture": entry["architecture"],
        "seed_name": entry["seed_name"],
        "seed": entry["seed"],
        "role": entry["role"],
        "tier": entry["tier"],
        "stage": "gsrc",
        "stage_index": entry["stage_index"],
        "j_training": entry["j_training"],
        "resume": bool(resume),
        "blocked": True,
        "block_state": state,
        "block_reason": reason,
        "config_source": "blocked_external",
        "run_root": str(run_root_path),
        "run_dir": str(run_dir),
        "config_path": None,
        "output_dirs": output_dirs,
        "protocol_hash": None,
        "protocol_json_sha256": None,
        "layout": layout,
        "physical_gpus": [],
        "logical_gpus": [],
        "cuda_visible_devices": None,
        "endpoint": None,
        "master_addr": None,
        "master_port": None,
        "env": {},
        "cwd": str(ROOT.resolve()),
        "paths": str(paths),
        "python_exe": python_exe,
        "torchrun_exe": torchrun_exe,
        "train_command": None,
        "train_shell": None,
        "resume_command": None,
        "train_shell_resume": None,
        "command": None,
        "shell": None,
        "eval_plans": [],
        "eval_count": 0,
        "baseline": _baseline_summary(baseline),
        "effective_config": None,
        "notes": list(DRY_RUN_NOTES) + [
            f"GSRC-B0-s1 is blocked/external: E02 baseline state={state!r}; no training or evaluation is planned for GSRC-B0-s1 in this plan.",
            "The other 9 GSRC runs do not depend on E02 and remain independent.",
        ],
    }


def dry_run(run_id, *, run_root=None, out_dir=None, paths="configs/paths.local.json", gpu="0",
            port=None, python_exe="python", torchrun_exe="torchrun", eval_gpu=None,
            code_commit=None, config_override=None, resume=False, write_config=False,
            baseline=None, override_config_path=None, override_weight_dir=None, seed=None,
            repository_commit=None, upstream_commit=None):
    """Return the full launch + evaluation plan for one GSRC run.  NEVER writes anything.

    ``write_config`` is accepted for signature compatibility only and is ignored: neither
    dry-run nor plan ever writes configs or run directories (use :func:`generate_config`
    or the ``generate-configs`` CLI).  See module docstring for the returned keys.

    ``config_override`` (dict or path to an E02 effective config) turns this into the
    reusable-baseline plan: no training command, weights read from ``override_weight_dir``
    (default inferred as ``<config dir>/../<v3.run_id>``), evaluation writes under this
    run's GSRC run directory.  ``baseline`` is an optional :func:`discover_baseline`
    result used by the CLI: ``absent`` -> normal plan, ``reusable`` -> override plan,
    anything else -> blocked/external plan with no train command and no eval plans.
    """
    del write_config  # dry-run is read-only by construction
    entry = matrix_entry(run_id)
    _validate_run_id(run_id)
    run_root_path = _resolve_dir(run_root, DEFAULT_RUN_ROOT)
    run_dir = _evaluate_run_dir(run_root_path, run_id)
    config_dir = Path(out_dir).expanduser() if out_dir is not None else None
    if config_dir is not None:
        config_dir = _resolve_dir(config_dir, ROOT)
    else:
        config_dir = (run_root_path / "configs").resolve()
    requested_config_path = _check_not_reserved((config_dir / f"{run_id}.json").resolve())
    cwd = str(ROOT.resolve())
    paths_arg = str(paths)
    assigned_gpu = _normalize_gpu(gpu)
    eval_card = _normalize_gpu(eval_gpu if eval_gpu is not None else assigned_gpu)

    # ---- baseline-driven mode selection -------------------------------------------------
    if config_override is None and isinstance(baseline, dict) and run_id == BASELINE_RUN_ID:
        state = baseline.get("state")
        if state == "reusable":
            config_override = baseline.get("config")
            if not isinstance(config_override, dict):
                raise GSRCConfigError("baseline state is reusable but carries no config dict")
            override_config_path = override_config_path or baseline.get("config_path")
            override_weight_dir = override_weight_dir or baseline.get("run_dir")
        elif state not in (None, "absent"):
            return _blocked_plan(run_id, baseline, run_root_path, config_dir, paths, assigned_gpu,
                                 eval_card, resume, code_commit, python_exe, torchrun_exe)

    override_mode = config_override is not None
    protocol_hash = None
    protocol_json_sha256_value = None
    if override_mode:
        if isinstance(config_override, (str, os.PathLike)):
            override_path = _resolve_existing_path(config_override)
            try:
                loaded = json.loads(override_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise GSRCConfigError(f"config_override is not a readable JSON config: {override_path}: {error}") from error
            if not isinstance(loaded, dict):
                raise GSRCConfigError(f"config_override must contain a JSON object: {override_path}")
            effective_config = loaded
            override_config_path = override_config_path or str(override_path)
        elif isinstance(config_override, dict):
            effective_config = copy.deepcopy(config_override)
        else:
            raise GSRCConfigError("config_override must be an effective-config dict or a path to one")
        if override_config_path is None:
            raise GSRCConfigError(
                "config_override given as a dict requires override_config_path (the readable "
                "config path passed to evaluate.py --config)")
        override_config_file = _resolve_existing_path(override_config_path)
        if not override_config_file.is_file():
            raise GSRCConfigError(f"override_config_path does not exist: {override_config_file}")
        v3 = effective_config.get("v3") if isinstance(effective_config.get("v3"), dict) else {}
        if v3.get("enabled") is not True or not v3.get("protocol_hash"):
            raise GSRCConfigError("config_override is not a V3-enabled effective config (v3.enabled/protocol_hash missing)")
        try:
            recomputed = v3_protocol.protocol_hash(effective_config)
        except Exception as error:  # noqa: BLE001
            raise GSRCConfigError(f"config_override protocol_hash cannot be recomputed: {error}") from error
        if recomputed != v3["protocol_hash"]:
            raise GSRCConfigError(
                f"config_override protocol_hash mismatch: stored {v3['protocol_hash']}, recomputed {recomputed}")
        config_source = "override"
        config_path = override_config_file
        config_arg = _display_path(config_path)
        protocol_hash = v3["protocol_hash"]
        protocol_json_sha256_value = v3.get("protocol_json_sha256")
        weight_run_id = v3.get("run_id") or effective_config.get("id")
        eval_protocol_hash = protocol_hash
        if override_weight_dir is not None:
            weight_base = _resolve_dir(override_weight_dir, ROOT)
        else:
            inferred = (override_config_file.parent.parent / str(weight_run_id)).resolve()
            weight_base = inferred if inferred.is_dir() else run_dir
        weights = {
            "best": str((weight_base / "model" / "model_best.pth").resolve()),
            "last": str((weight_base / "model" / "model_last.pth").resolve()),
            "resume": str((weight_base / "model" / "model_resume.pth").resolve()),
        }
    else:
        effective_config = build_effective_config(run_id, seed=seed, code_commit=code_commit,
                                                  repository_commit=repository_commit,
                                                  upstream_commit=upstream_commit)
        config_source = "generated"
        config_path = requested_config_path
        config_arg = _display_path(config_path)
        protocol_hash = effective_config["v3"]["protocol_hash"]
        protocol_json_sha256_value = effective_config["v3"]["protocol_json_sha256"]
        weight_run_id = run_id
        eval_protocol_hash = protocol_hash
        weights = {
            "best": str((run_dir / "model" / "model_best.pth").resolve()),
            "last": str((run_dir / "model" / "model_last.pth").resolve()),
            "resume": str((run_dir / "model" / "model_resume.pth").resolve()),
        }

    # ---- endpoint / env / commands ------------------------------------------------------
    layout = {"world_size": 1, "per_gpu_batch": GLOBAL_BATCH, "global_batch": GLOBAL_BATCH,
              "launcher": "torchrun", "distributed": True,
              "allocation": f"1x{GLOBAL_BATCH}={GLOBAL_BATCH}"}
    env = _build_env(assigned_gpu)
    eval_env = _build_env(eval_card)
    if override_mode:
        if port is not None:
            _resolve_port(assigned_gpu, port)  # validate mapping even though no train command
        endpoint = None
        master_port = None
        logical_gpus = []
        train_command = None
        train_shell = None
        resume_command = None
        train_shell_resume = None
    else:
        chosen_port = _resolve_port(assigned_gpu, port)
        endpoint = {
            "mode": "static",
            "master_addr": STATIC_MASTER_ADDR,
            "master_port": chosen_port,
            "shared_by_ranks": False,
            "nnodes": 1,
            "node_rank": 0,
            "nproc_per_node": 1,
            "standalone": False,
        }
        master_port = chosen_port
        logical_gpus = [0]
        run_arg = _display_path(run_dir)
        train_command = [
            torchrun_exe,
            "--nnodes=1",
            "--node_rank=0",
            "--nproc_per_node=1",
            f"--master_addr={STATIC_MASTER_ADDR}",
            "--master_port", str(chosen_port),
            "experiments/alignment/gsrc/train.py",
            "--paths", paths_arg,
            "--config", config_arg,
            "--out", run_arg,
        ]
        train_shell = _shell_line(env, train_command, cwd)
        resume_command = list(train_command) + ["--resume"]
        train_shell_resume = _shell_line(env, resume_command, cwd)
        if resume:
            # a resume invocation is the requested train command; keep resume_command identical
            train_command = list(resume_command)
            train_shell = train_shell_resume

    # ---- evaluation plans: one command per logical evaluation ---------------------------
    eval_root_abs = (run_dir / "eval").resolve()
    eval_out_arg = _display_path(eval_root_abs)
    eval_plans = []
    for (rid, role, condition) in gproto.all_eval_keys():
        if rid != run_id:
            continue
        weight_abs = Path(weights[role]).resolve()
        output_abs = (eval_root_abs / role / f"tta{TTA}" / condition / PRIMARY_HEAD).resolve()
        command = [
            python_exe,
            "experiments/alignment/gsrc/evaluate.py",
            "--paths", paths_arg,
            "--config", config_arg,
            "--weight", _display_path(weight_abs),
            "--weight-role", role,
            "--out", eval_out_arg,
            "--condition", condition,
            "--tta", str(TTA),
            "--gpu", eval_card,
            "--head", PRIMARY_HEAD,
        ]
        command_line = " ".join(shlex.quote(str(part)) for part in command)
        shell = _shell_line(eval_env, command, cwd)
        label = f"{role}/tta{TTA}/{condition}/{PRIMARY_HEAD}"
        eval_plans.append({
            "label": label,
            "node_id": f"eval:{run_id}:{role}:tta{TTA}:{condition}",
            "kind": "eval",
            "run_id": run_id,
            "weight_run_id": weight_run_id,
            "variant": entry["variant"],
            "model": entry["model"],
            "tier": entry["tier"],
            "role": role,
            "tta": TTA,
            "condition": condition,
            "head": PRIMARY_HEAD,
            "heads": list(HEADS),
            "weight": str(weight_abs),
            "weight_arg": _display_path(weight_abs),
            "weight_role": role,
            "config": config_arg,
            "config_path": str(config_path),
            "output_dir": str(output_abs),
            "out_root": str(eval_root_abs),
            "run_dir": str(run_dir),
            "gpu": eval_card,
            "cwd": cwd,
            "env": dict(eval_env),
            "command": command,
            "command_line": command_line,
            "shell": shell,
            "protocol_hash": eval_protocol_hash,
            "config_source": config_source,
        })

    output_dirs = _empty_output_dirs(run_dir, config_path, weights)
    notes = list(DRY_RUN_NOTES) + (list(OVERRIDE_NOTES) if override_mode else [])
    if baseline is not None and not override_mode and baseline.get("state") == "absent":
        notes.append(
            "E02 baseline absent: GSRC-B0-s1 is planned as an independent GSRC training run in "
            "the GSRC run root (it would duplicate E02 if E02 is later completed).")
    # read-only config staleness diagnostics (never writes)
    config_exists = config_path.is_file()
    config_stale = False
    if config_source == "generated" and config_exists:
        try:
            config_stale = config_path.read_text(encoding="utf-8") != render_config(effective_config)
        except OSError:
            config_stale = True
    if config_stale:
        notes.append(
            f"existing config {config_path} differs from the freshly built effective config; "
            "generate-configs will refuse to overwrite it and this plan's protocol_hash follows "
            "the freshly built config, not the file on disk")

    plan = {
        "mode": "dry_run",
        "launched": False,
        "auto_launch": False,
        "series": SERIES,
        "run_id": run_id,
        "variant": entry["variant"],
        "model": entry["model"],
        "group": entry["group"],
        "treatment": entry["treatment"],
        "architecture": entry["architecture"],
        "seed_name": entry["seed_name"],
        "seed": effective_config["protocol"]["seed"] if not override_mode else entry["seed"],
        "role": entry["role"],
        "tier": entry["tier"],
        "stage": "gsrc",
        "stage_index": entry["stage_index"],
        "j_training": entry["j_training"],
        "resume": bool(resume),
        "blocked": False,
        "config_source": config_source,
        "config_exists": bool(config_exists),
        "config_stale": bool(config_stale),
        "run_root": str(run_root_path),
        "config_dir": str(config_dir),
        "run_dir": str(run_dir),
        "config_path": str(config_path),
        "requested_config_path": str(requested_config_path),
        "output_dirs": output_dirs,
        "protocol_hash": protocol_hash,
        "protocol_json_sha256": protocol_json_sha256_value,
        "layout": layout,
        "physical_gpus": [assigned_gpu],
        "logical_gpus": logical_gpus,
        "cuda_visible_devices": assigned_gpu,
        "endpoint": endpoint,
        "master_addr": endpoint["master_addr"] if endpoint else None,
        "master_port": master_port,
        "env": env,
        "eval_env": eval_env,
        "cwd": cwd,
        "paths": paths_arg,
        "python_exe": python_exe,
        "torchrun_exe": torchrun_exe,
        "train_command": train_command,
        "train_shell": train_shell,
        "resume_command": resume_command,
        "train_shell_resume": train_shell_resume,
        "command": train_command,
        "shell": train_shell,
        "eval_plans": eval_plans,
        "eval_count": len(eval_plans),
        "expected_eval_count": 18 if run_id in STRESS_RUNS else 10,
        "weight_run_id": weight_run_id,
        "baseline": _baseline_summary(baseline) if baseline is not None else None,
        "effective_config": effective_config,
        "invocation": {
            "run_root": str(run_root_path),
            "out_dir": str(config_dir),
            "paths": paths_arg,
            "gpu": assigned_gpu,
            "eval_gpu": eval_card,
            "port": port,
            "python_exe": python_exe,
            "torchrun_exe": torchrun_exe,
            "resume": bool(resume),
            "code_commit": code_commit,
            "config_override": bool(override_mode),
        },
        "notes": notes,
    }
    return plan


# --------------------------------------------------------------------------- plan formatting
def format_plan(plan):
    """Human-readable text for a :func:`dry_run` / blocked plan (never executes anything)."""
    if not isinstance(plan, dict) or plan.get("mode") != "dry_run":
        raise GSRCConfigError("format_plan expects a dry_run() plan dict")
    lines = []
    if plan.get("blocked"):
        lines += [
            "GSRC dry-run (BLOCKED / external baseline; nothing is scheduled or launched)",
            f"run_id         : {plan['run_id']}    model: {plan['model']}    variant: {plan['variant']}",
            f"state          : {plan.get('block_state')!r}",
            f"reason         : {plan.get('block_reason')}",
            f"run_dir        : {plan['run_dir']} (NOT created)",
            f"cwd            : {plan['cwd']}",
            "train_command  : None (external/blocked)",
            "eval_plans     : 0 (blocked until the E02 baseline is reusable)",
            "notes:",
        ]
        lines += [f"  - {note}" for note in plan.get("notes") or []]
        return "\n".join(lines)
    lines += [
        "GSRC dry-run (plan only; does NOT write configs or run dirs, does NOT launch or queue anything)",
        f"run_id / model : {plan['run_id']} / {plan['model']}    variant: {plan['variant']}    treatment: {plan['treatment']}",
        f"role / tier    : {plan['role']} / {plan['tier']}    j_training: {plan['j_training']}    seed: {plan['seed']} ({plan['seed_name']})",
        f"config_source  : {plan['config_source']}    resume: {plan['resume']}    blocked: {plan.get('blocked')}",
        f"run_root       : {plan['run_root']}",
        f"run_dir        : {plan['run_dir']}  (NOT created by dry-run)",
        f"config_path    : {plan['config_path']}  (not written by dry-run; generate-configs writes it)",
        f"protocol_hash  : {plan['protocol_hash']}",
        f"protocol_json  : sha256={plan['protocol_json_sha256']}",
        f"layout         : {plan['layout']['allocation']}    launcher={plan['layout']['launcher']}    DDP world_size=1",
        f"physical_gpus  : {plan['physical_gpus']}    CUDA_VISIBLE_DEVICES={plan['cuda_visible_devices']}",
    ]
    endpoint = plan.get("endpoint")
    if endpoint:
        lines.append(f"endpoint       : {endpoint['master_addr']}:{endpoint['master_port']} (static, nproc_per_node={endpoint['nproc_per_node']})")
    else:
        lines.append("endpoint       : None (no GSRC training command in this plan)")
    lines += [
        "输出目录 / output dirs:",
        f"  train_out / run_dir : {plan['output_dirs']['train_out']}",
        f"  model_dir           : {plan['output_dirs']['model_dir']}",
        f"  eval_root           : {plan['output_dirs']['eval_root']}    ({plan['output_dirs']['eval_layout']})",
        f"  weights best        : {plan['output_dirs']['weights']['best']}",
        f"  weights last        : {plan['output_dirs']['weights']['last']}",
        f"  weights resume      : {plan['output_dirs']['weights']['resume']}",
        f"cwd            : {plan['cwd']}",
        "环境 / env:",
    ]
    lines += [f"  {key}={value}" for key, value in (plan.get("env") or {}).items()]
    if plan.get("train_command"):
        lines += [
            "train command (argv; NOT executed):",
            "  " + " ".join(shlex.quote(str(part)) for part in plan["train_command"]),
            "train shell (cwd=full_training; NOT executed):",
            "  " + str(plan["train_shell"]),
            "resume command (argv; NOT executed):",
            "  " + " ".join(shlex.quote(str(part)) for part in plan["resume_command"]),
            "resume shell (NOT executed):",
            "  " + str(plan["train_shell_resume"]),
        ]
    else:
        lines += [
            "train command  : None (external reusable baseline; no GSRC training in this plan)",
            f"weights source : best={plan['output_dirs']['weights']['best']}",
            f"                 last={plan['output_dirs']['weights']['last']}",
        ]
    eval_plans = plan.get("eval_plans") or []
    lines.append(f"评测计划 / eval plans (共 {len(eval_plans)} 条；每条逻辑评测 1 个命令、写 3 个 head；仅打印不执行):")
    lines.append(f"  --out 统一: {plan['output_dirs']['eval_root']}    布局: {plan['output_dirs']['eval_layout']}")
    for item in eval_plans:
        lines.append(
            f"  [{item['label']}]  gpu={item['gpu']}  heads={item['heads']}  weight={item['weight']}")
        lines.append(f"    output_dir: {item['output_dir']}")
        lines.append(f"    command   : {item['command_line']}")
        lines.append(f"    shell     : {item['shell']}")
    lines.append("说明 / notes:")
    lines += [f"  - {note}" for note in plan.get("notes") or []]
    return "\n".join(lines)


# --------------------------------------------------------------------------- baseline discovery
def _load_json_file(path):
    path = Path(path)
    if not path.is_file():
        return None, "missing"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        return None, str(error)


def _lock_held(lock_path):
    """Best-effort non-blocking check whether a controller lock is held by another process.

    Returns True/False, or None when the lock cannot be inspected on this platform.
    Linux: fcntl.flock(LOCK_EX|LOCK_NB).  Windows: msvcrt.locking(LK_NBLCK) on one byte.
    A missing lock file means nobody holds it (False).
    """
    lock_path = Path(lock_path)
    if not lock_path.is_file():
        return False
    try:
        if os.name == "nt":
            import msvcrt
            stream = lock_path.open("r+b")
            try:
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as error:
                    if error.errno in (errno.EACCES, errno.EDEADLK, errno.EAGAIN, 13, 36):
                        return True
                    return None
                else:
                    try:
                        stream.seek(0)
                        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
                    return False
            finally:
                stream.close()
        else:
            import fcntl
            with lock_path.open("rb") as stream:
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    return True
                else:
                    try:
                        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
                    return False
    except OSError:
        return None


def _find_baseline_config(run_dir, run_id, explicit_config=None):
    """Locate the E02 effective config; returns (path|None, payload|None, reason|None)."""
    candidates = []
    if explicit_config is not None:
        candidates.append(_resolve_existing_path(explicit_config))
    candidates.append((run_dir.parent / "configs" / f"{run_id}.json").resolve())
    candidates.append((run_dir / "config.json").resolve())
    for candidate in candidates:
        if candidate.is_file():
            payload, error = _load_json_file(candidate)
            if payload is None:
                return candidate, None, error
            if not isinstance(payload, dict):
                return candidate, None, "config JSON is not an object"
            return candidate, payload, None
    return None, None, "not found"


def _inspect_receipts(run_dir, config, completion, weights):
    """Validate existing E02 receipts for the 5 standard conditions x 2 roles x 3 heads."""
    eval_root = Path(run_dir) / "eval"
    protocol_hash = config["v3"]["protocol_hash"]
    baseline_run_id = config["v3"].get("run_id") or config.get("id")
    roles_info = completion.get("roles") if isinstance(completion.get("roles"), dict) else {}
    existing = {}
    details = {}
    missing = {"last": [], "best": []}
    problems = []
    for role in ROLES:
        info = roles_info.get(role) if isinstance(roles_info.get(role), dict) else {}
        expected_weight_hash = info.get("weight_hash") or completion.get(f"{role}_weight_hash") or (
            weights.get(role) or {}).get("weight_hash")
        expected_epoch = info.get("epoch")
        for condition in STANDARD_CONDITIONS:
            key = f"{role}/{condition}"
            # A condition with no receipt files at all is simply "not evaluated yet" (not a
            # warning); partial or invalid receipt files are reported as problems.
            condition_dir = eval_root / role / f"tta{TTA}" / condition
            any_present = bool(condition_dir.is_dir() and any(condition_dir.iterdir()))
            head_status = {}
            ok = True
            head_problems = []
            for head in HEADS:
                head_dir = eval_root / role / f"tta{TTA}" / condition / head
                status_path = head_dir / "status.json"
                summary_path = head_dir / "summary.json"
                status, status_err = _load_json_file(status_path)
                summary, summary_err = _load_json_file(summary_path)
                hp = []
                if status is None:
                    hp.append("status.json missing" if status_err == "missing" else f"status.json unreadable: {status_err}")
                elif not isinstance(status, dict):
                    hp.append("status.json is not an object")
                else:
                    if status.get("status") != "completed":
                        hp.append(f"status={status.get('status')!r} (need 'completed')")
                    for field, want in (("role", role), ("tta", TTA), ("condition", condition), ("head", head)):
                        if status.get(field) != want:
                            hp.append(f"status.{field}={status.get(field)!r} != {want!r}")
                if summary is None:
                    hp.append("summary.json missing" if summary_err == "missing" else f"summary.json unreadable: {summary_err}")
                elif not isinstance(summary, dict):
                    hp.append("summary.json is not an object")
                else:
                    v3_weight = summary.get("v3_weight")
                    if not isinstance(v3_weight, dict):
                        hp.append("summary.v3_weight missing")
                    else:
                        checks = (("run_id", baseline_run_id), ("role", role), ("tta", TTA),
                                  ("protocol_hash", protocol_hash), ("weight_hash", expected_weight_hash))
                        for field, want in checks:
                            if want is None:
                                hp.append(f"expected v3_weight.{field} unknown")
                            elif v3_weight.get(field) != want:
                                hp.append(f"v3_weight.{field}={v3_weight.get(field)!r} != {want!r}")
                        if expected_epoch is not None and v3_weight.get("epoch") is not None \
                                and v3_weight.get("epoch") != expected_epoch:
                            hp.append(f"v3_weight.epoch={v3_weight.get('epoch')!r} != completion epoch {expected_epoch!r}")
                head_status[head] = {
                    "dir": str(head_dir.resolve()),
                    "status": status.get("status") if isinstance(status, dict) else None,
                    "problems": hp,
                }
                if hp:
                    ok = False
                    head_problems.extend(f"{head}: {item}" for item in hp)
            if ok:
                fused_dir = (eval_root / role / f"tta{TTA}" / condition / "fused").resolve()
                existing[key] = str(fused_dir)
                details[key] = {
                    "role": role,
                    "condition": condition,
                    "tta": TTA,
                    "source_run_id": baseline_run_id,
                    "weight": str((weights.get(role) or {}).get("path")),
                    "weight_hash": expected_weight_hash,
                    "protocol_hash": protocol_hash,
                    "receipt_dir": str(fused_dir),
                    "summary": str(fused_dir / "summary.json"),
                    "status": str(fused_dir / "status.json"),
                    "files": {
                        head: {"summary": str((eval_root / role / f"tta{TTA}" / condition / head / "summary.json").resolve()),
                               "status": str((eval_root / role / f"tta{TTA}" / condition / head / "status.json").resolve())}
                        for head in HEADS
                    },
                    "heads": head_status,
                }
            else:
                missing[role].append(condition)
                if any_present:
                    problems.append(f"{key}: " + "; ".join(head_problems))
    return existing, details, missing, problems


def _baseline_identity_projection(config):
    """Behavioral identity/protocol fields that a reusable E02 baseline must match exactly."""
    config = config if isinstance(config, dict) else {}
    v3 = config.get("v3") if isinstance(config.get("v3"), dict) else {}
    body = config.get("protocol") if isinstance(config.get("protocol"), dict) else {}
    sched = body.get("scheduler") if isinstance(body.get("scheduler"), dict) else {}
    dino = body.get("dino") if isinstance(body.get("dino"), dict) else {}
    dist = body.get("distributed") if isinstance(body.get("distributed"), dict) else {}
    validation = body.get("validation") if isinstance(body.get("validation"), dict) else {}
    fusion = config.get("fusion") if isinstance(config.get("fusion"), dict) else {}
    ev = config.get("eval") if isinstance(config.get("eval"), dict) else {}
    return {
        "identity": {key: v3.get(key) for key in (
            "slot", "model", "family", "group", "treatment", "seed", "seed_name", "batch",
            "train_view", "input_strategy", "conditions", "plan_epochs", "last_epoch")},
        "training": {key: body.get(key) for key in (
            "epochs", "batch_size", "gpus", "global_batch_size", "seed", "initial_weight",
            "optimizer", "weight_decay", "max_lr", "block_lr", "param_group_keyword", "amp",
            "sync_bn", "mix_prob", "workers", "prefetch_factor")},
        "scheduler": {key: sched.get(key) for key in (
            "type", "anneal_strategy", "pct_start", "div_factor", "final_div_factor")},
        "dino": {"name": dino.get("name"), "frozen": dino.get("frozen")},
        "distributed": {key: dist.get(key) for key in ("broadcast_buffers", "find_unused_parameters")},
        "fusion": {key: fusion.get(key) for key in (
            "method", "levels_cm", "point_channels", "image_channels", "projection_width",
            "hidden_width", "classes", "views", "delta_last_layer_init", "gate_inputs",
            "gate_bias_init", "point_loss_weight")},
        "eval": {key: ev.get(key) for key in (
            "conditions", "batch", "tta_default", "tta", "exploration_tta", "final_tta",
            "roles", "primary", "secondary", "best_metric", "tie", "last_epoch", "metric",
            "units", "store_per_point", "tta_values")},
        "validation": {key: validation.get(key) for key in (
            "every_epoch", "batch_per_gpu", "best_metric", "tie", "last_epoch", "roles",
            "retain_last_for_role_comparison")},
        "validation_frames": config.get("validation_frames"),
    }


def _baseline_identity_problems(config, *, run_id):
    """Reject any legal-but-non-E02 run as a B0-s1 reuse baseline (not just self-consistent weights)."""
    problems = []
    if run_id != BASELINE_V3_RUN_ID:
        problems.append(f"baseline run id/directory {run_id!r} is not E02 {BASELINE_V3_RUN_ID!r}")
    if config.get("id") != BASELINE_V3_RUN_ID:
        problems.append(f"config id={config.get('id')!r} is not E02 {BASELINE_V3_RUN_ID!r}")
    v3 = config.get("v3") if isinstance(config.get("v3"), dict) else {}
    if v3.get("run_id") != run_id:
        problems.append(f"config v3.run_id={v3.get('run_id')!r} != baseline run dir {run_id!r}")
    try:
        from experiments.v3 import configgen as v3_configgen
        expected = v3_configgen.build_effective_config("E02", BASELINE_V3_RUN_ID)
    except Exception as error:  # noqa: BLE001
        problems.append(f"cannot construct canonical E02 protocol for identity check: {type(error).__name__}: {error}")
        return problems
    actual_proj = _baseline_identity_projection(config)
    expected_proj = _baseline_identity_projection(expected)
    for section, expected_fields in expected_proj.items():
        actual_fields = actual_proj.get(section)
        if not isinstance(expected_fields, dict):
            if actual_fields != expected_fields:
                problems.append(f"{section}={actual_fields!r} != E02 {expected_fields!r}")
            continue
        if not isinstance(actual_fields, dict):
            problems.append(f"{section} is not an object")
            continue
        for key, expected_value in expected_fields.items():
            actual_value = actual_fields.get(key)
            if actual_value != expected_value:
                problems.append(f"{section}.{key}={actual_value!r} != E02 {expected_value!r}")
    return problems


def discover_baseline(run_root, *, explicit_run=None, explicit_config=None, verify_weights=True):
    """Read-only detection of the reusable E02 / F05a-V3 baseline for GSRC-B0-s1.

    States: ``absent`` (no run dir) -> ``running`` (status.json running/probing, or the
    controller lock of the run's parent is held) -> ``incomplete`` (dir exists but no
    valid completion / not a full formal run / missing weights) -> ``repair_needed``
    (completion unreadable or repair_needed, or weights do not match the completion
    hashes) -> ``weights_ready`` (completion ok + best/last exist and match hashes, but
    config missing/invalid or weight validation failed) -> ``reusable``
    (weights_ready + config valid + ``validate_weight_for_eval`` passes for both roles
    at tta=1).  Existing E02 receipts are validated only for a reusable baseline.

    Never writes anything.  ``experiments.v3.checkpoint`` (torch) is imported lazily.
    """
    run_root_path = _resolve_dir(run_root, DEFAULT_RUN_ROOT)
    searched = []
    if explicit_run is not None:
        candidates = [_resolve_existing_path(explicit_run)]
    else:
        parent = run_root_path.parent
        candidates = [
            (parent / "v3" / BASELINE_V3_RUN_ID),
            (parent / "v3_stage1_20261221_r02" / BASELINE_V3_RUN_ID),
            (parent / "v3_stage1_20261221" / BASELINE_V3_RUN_ID),
        ]
    searched = [str(candidate.resolve()) for candidate in candidates]
    chosen = None
    for candidate in candidates:
        if candidate.is_dir():
            chosen = candidate
            break
    if chosen is None:
        reason = "no E02 baseline run directory found (searched: " + ", ".join(searched) + ")"
        return {
            "state": "absent",
            "reusable": False,
            "run_id": BASELINE_V3_RUN_ID,
            "run_dir": None,
            "config_path": None,
            "config": None,
            "protocol_hash": None,
            "completion": None,
            "completion_status": None,
            "full_protocol": None,
            "completed_epochs": None,
            "weights": {
                role: {"path": None, "exists": False, "weight_hash": None,
                       "completion_weight_hash": None, "matches": False, "role_registered": False}
                for role in ("best", "last")},
            "weight_hashes": {"best": None, "last": None},
            "existing_receipts": {},
            "receipt_details": {},
            "missing_conditions": {"last": list(STANDARD_CONDITIONS), "best": list(STANDARD_CONDITIONS)},
            "reasons": [reason],
            "warnings": [],
            "searched_run_dirs": searched,
            "lock": {"path": None, "held": None},
        }

    run_dir = chosen.resolve()
    run_id = run_dir.name
    reasons = []
    warnings = []

    from experiments.v3 import checkpoint as v3_checkpoint  # lazy: torch

    status_payload, status_err = _load_json_file(run_dir / "status.json")
    status = status_payload.get("status") if isinstance(status_payload, dict) else None
    lock_path = run_dir.parent / "controller.lock"
    lock_held = _lock_held(lock_path)

    completion = None
    completion_err = None
    try:
        completion = v3_checkpoint.read_completion(run_dir)
    except Exception as error:  # noqa: BLE001
        completion_err = str(error)
    completion_status = completion.get("status") if isinstance(completion, dict) else None
    full_protocol = completion.get("full_protocol") if isinstance(completion, dict) else None
    completed_epochs = completion.get("completed_epochs") if isinstance(completion, dict) else None

    config_path = None
    config = None
    weights = {
        role: {"path": str((run_dir / "model" / f"model_{role}.pth").resolve()), "exists": False,
               "weight_hash": None, "completion_weight_hash": None, "matches": False,
               "role_registered": False}
        for role in ("best", "last")}
    weight_hashes = {"best": None, "last": None}

    if completion_status != "completed" and status in ("running", "probing"):
        state = "running"
        reasons.append(f"status.json status={status!r}: E02 training/probing is active or was not finalized")
    elif completion_status != "completed" and lock_held is True:
        state = "running"
        reasons.append(f"controller lock is held by another process: {lock_path}")
    elif completion is None:
        if completion_err:
            state = "repair_needed"
            reasons.append(f"completion.json is unreadable: {completion_err}")
        else:
            state = "incomplete"
            resume_path = run_dir / "model" / "model_resume.pth"
            if resume_path.is_file():
                reasons.append("completion.json missing; model/model_resume.pth present (training started but not completed/finalized; resumable externally)")
            else:
                reasons.append("completion.json missing; no finalized E02 run in this directory")
            if status is not None:
                reasons.append(f"status.json status={status!r}")
    elif completion_status == "repair_needed":
        state = "repair_needed"
        problems = completion.get("problems") or []
        reasons.append("completion.json status=repair_needed" + (": " + "; ".join(str(p) for p in problems) if problems else ""))
    elif completion_status != "completed":
        state = "incomplete"
        reasons.append(f"completion.json status={completion_status!r} is not a complete formal run (need 'completed')")
    elif full_protocol is not True or completed_epochs != EPOCHS:
        state = "incomplete"
        reasons.append(
            f"completion.json status=completed but full_protocol={full_protocol!r}, "
            f"completed_epochs={completed_epochs!r} (need full_protocol=true and completed_epochs={EPOCHS})")
    else:
        # ---- completed full run: verify weights exist and match registered hashes --------
        roles_info = completion.get("roles") if isinstance(completion.get("roles"), dict) else {}
        missing_weight = False
        hash_failed = False
        for role in ("best", "last"):
            info = roles_info.get(role) if isinstance(roles_info.get(role), dict) else {}
            record_hash = info.get("weight_hash") or completion.get(f"{role}_weight_hash")
            weight_record = weights[role]
            weight_record["completion_weight_hash"] = record_hash
            weight_record["role_registered"] = bool(info)
            if not info:
                warnings.append(f"completion.json has no roles.{role} registration")
            weight_path = Path(weight_record["path"])
            weight_record["exists"] = weight_path.is_file()
            if not weight_path.is_file():
                missing_weight = True
                reasons.append(f"model/model_{role}.pth missing although completion.json reports completed")
                continue
            try:
                payload = v3_checkpoint.read_checkpoint(weight_path)
                state_dict = payload.get("state_dict") if isinstance(payload, dict) else None
                actual_hash = v3_checkpoint.state_dict_sha256(state_dict) if isinstance(state_dict, dict) and state_dict else None
            except Exception as error:  # noqa: BLE001
                actual_hash = None
                reasons.append(f"model/model_{role}.pth unreadable/corrupt: {error}")
            weight_record["weight_hash"] = actual_hash
            weight_hashes[role] = actual_hash
            weight_record["matches"] = bool(actual_hash and record_hash and actual_hash == record_hash)
            if not weight_record["matches"]:
                hash_failed = True
                reasons.append(
                    f"model/model_{role}.pth state_dict sha256 {actual_hash!r} != completion registered {record_hash!r}")
        if missing_weight:
            state = "incomplete"
        elif hash_failed or not all(weights[role]["matches"] for role in ("best", "last")):
            state = "repair_needed"
        else:
            state = "weights_ready"
            reasons.append(
                f"completion status=completed, full_protocol=true, completed_epochs={completed_epochs}; "
                "best and last weights exist and match the completion weight_hash")

    # ---- config + weight validation (only meaningful once weights are consistent) -------
    valid_hash = False
    if state == "weights_ready":
        config_path, config, config_reason = _find_baseline_config(run_dir, run_id, explicit_config)
        if config_path is None:
            reasons.append(f"E02 effective config not found ({config_reason})")
            config = None
        elif config is None:
            reasons.append(f"E02 effective config unreadable at {config_path}: {config_reason}")
        else:
            config_path = str(config_path)
            try:
                v3_protocol.verify_config_protocol_hash(config)
                valid_hash = True
            except Exception as error:  # noqa: BLE001
                reasons.append(f"E02 config protocol_hash invalid: {error}")
            if valid_hash:
                identity_problems = _baseline_identity_problems(config, run_id=run_id)
                if identity_problems:
                    state = "repair_needed"
                    reasons.append(
                        "baseline identity rejected for B0-s1 reuse (must be E02 F05a-V3 s1, empty init, "
                        "1x12 training and E02 evaluation protocol): " + "; ".join(identity_problems[:10]))
                elif verify_weights:
                    all_ok = True
                    for role in ("best", "last"):
                        try:
                            report = v3_checkpoint.validate_weight_for_eval(
                                weights[role]["path"], role, config, tta=TTA)
                        except Exception as error:  # noqa: BLE001
                            all_ok = False
                            reasons.append(f"validate_weight_for_eval(role={role}, tta={TTA}) failed: {error}")
                        else:
                            weights[role]["eval_report"] = report
                            reasons.append(
                                f"validate_weight_for_eval(role={role}, tta={TTA}) passed "
                                f"(epoch={report.get('epoch')}, weight_hash={report.get('weight_hash')})")
                    if all_ok:
                        state = "reusable"
                else:
                    reasons.append("verify_weights=False: weight validation skipped; state capped at weights_ready")

    protocol_hash = config["v3"]["protocol_hash"] if (config is not None and valid_hash) else None

    # ---- existing receipts (only reported/reused for a reusable baseline) ----------------
    if state == "reusable":
        existing_receipts, receipt_details, missing_conditions, receipt_problems = _inspect_receipts(
            run_dir, config, completion, weights)
        warnings.extend(f"E02 receipt not reusable: {item}" for item in receipt_problems)
        reused = sum(len(list(STANDARD_CONDITIONS)) - len(missing_conditions[role]) for role in ROLES)
        reasons.append(f"existing E02 receipts reused: {reused} of {2 * len(STANDARD_CONDITIONS)} standard (role, condition) pairs")
    else:
        existing_receipts, receipt_details = {}, {}
        missing_conditions = {"last": list(STANDARD_CONDITIONS), "best": list(STANDARD_CONDITIONS)}

    return {
        "state": state,
        "reusable": state == "reusable",
        "run_id": run_id,
        "run_dir": str(run_dir),
        "config_path": config_path,
        "config": config,
        "protocol_hash": protocol_hash,
        "completion": completion,
        "completion_path": str((run_dir / "completion.json").resolve()),
        "completion_status": completion_status,
        "full_protocol": full_protocol,
        "completed_epochs": completed_epochs,
        "weights": weights,
        "weight_hashes": weight_hashes,
        "existing_receipts": existing_receipts,
        "receipt_details": receipt_details,
        "missing_conditions": missing_conditions,
        "reasons": reasons,
        "warnings": warnings,
        "searched_run_dirs": searched,
        "lock": {"path": str(lock_path), "held": lock_held},
        "status": status,
    }


# --------------------------------------------------------------------------- matrix plan
def _parse_gpus(gpus):
    if isinstance(gpus, str):
        items = [part.strip() for part in gpus.split(",") if part.strip()]
    elif isinstance(gpus, (list, tuple)):
        items = [str(part).strip() for part in gpus]
    else:
        raise GSRCConfigError(f"gpus must be a sequence or comma string of physical GPU ids, got {gpus!r}")
    if not items:
        raise GSRCConfigError("gpus must not be empty")
    normalized = []
    for item in items:
        gpu = _normalize_gpu(item)
        if gpu in normalized:
            raise GSRCConfigError(f"duplicate GPU in gpus: {gpu}")
        normalized.append(gpu)
    return tuple(normalized)


def _node_priority_eval(stage_index, role, condition):
    cond_order = list(STANDARD_CONDITIONS) if condition in STANDARD_CONDITIONS else list(STRESS_CONDITIONS)
    idx = cond_order.index(condition)
    if condition in STANDARD_CONDITIONS:
        base = 1000 if role == "last" else 1050
    else:
        base = 2000
    return base + 100 * int(stage_index) + idx


def matrix_plan(run_root, *, paths="configs/paths.local.json", gpus=("0", "1"), baseline=None,
                code_commit=None, python_exe="python", torchrun_exe="torchrun", eval_gpu=None,
                resume=False, run_ids=None, baseline_run=None, seed=None,
                repository_commit=None, upstream_commit=None):
    """Read-only full 10-run plan: nodes, dependencies, GPU preferences and nominal estimates.

    Assigns run ``i`` (in :data:`MATRIX` order) to ``gpus[i % len(gpus)]`` for training;
    evaluations prefer ``eval_gpu`` when given, otherwise the run's training card.  A
    node's ``gpu_preferred`` is only a preference: the queue may reschedule to any free
    authorized card, but the static port always follows the card actually used.

    Baseline resolution for GSRC-B0-s1: ``baseline=None`` -> :func:`discover_baseline`;
    a path/str -> ``discover_baseline(run_root, explicit_run=...)``; a dict -> used as-is.
    Reusable baseline -> ``reuse_baseline`` train node + ``reuse_receipt`` nodes for valid
    E02 receipts + fresh ``eval`` nodes (E02 config/weights, GSRC output dir) for the
    rest.  Running/incomplete/repair_needed/weights_ready -> ``blocked_external`` train
    node, no B0-s1 evals, other 9 runs independent.  Absent -> normal independent run.

    Nothing is written or launched; ``write_configs`` is a separate command.
    """
    run_root_path = _resolve_dir(run_root, DEFAULT_RUN_ROOT)
    gpu_list = _parse_gpus(gpus)
    if eval_gpu is not None:
        eval_gpu = _normalize_gpu(eval_gpu)
    selected = list(MATRIX_ORDER) if run_ids is None else list(run_ids)
    for rid in selected:
        matrix_entry(rid)
    if len(set(selected)) != len(selected):
        raise GSRCConfigError("run_ids contains duplicates")
    cwd = str(ROOT.resolve())
    warnings = []
    notes = []

    # ---- baseline resolution -------------------------------------------------------------
    baseline_explicit_path = None
    if isinstance(baseline, dict):
        baseline_info = baseline
    elif baseline is not None:
        baseline_explicit_path = str(baseline)
        baseline_info = discover_baseline(run_root_path, explicit_run=baseline)
    elif baseline_run is not None:
        baseline_explicit_path = str(baseline_run)
        baseline_info = discover_baseline(run_root_path, explicit_run=baseline_run)
    else:
        baseline_info = discover_baseline(run_root_path)
    baseline_state = baseline_info.get("state")
    baseline_summary = _baseline_summary(baseline_info)

    # ---- per-run plans (dry_run never writes) -------------------------------------------
    plans = []
    assignments = []
    for index, run_id in enumerate(selected):
        entry = RUN_BY_ID[run_id]
        assigned_gpu = gpu_list[index % len(gpu_list)]
        card_for_eval = eval_gpu if eval_gpu is not None else assigned_gpu
        plan = dry_run(
            run_id, run_root=run_root_path, out_dir=run_root_path / "configs", paths=paths,
            gpu=assigned_gpu, eval_gpu=card_for_eval, python_exe=python_exe,
            torchrun_exe=torchrun_exe, code_commit=code_commit, resume=resume, baseline=baseline_info,
            seed=seed, repository_commit=repository_commit, upstream_commit=upstream_commit)
        plans.append(plan)
        assignments.append({
            "run_id": run_id,
            "index": index,
            "tier": entry["tier"],
            "gpu_preferred": None if plan.get("blocked") or plan.get("config_source") == "override" else assigned_gpu,
            "eval_gpu": None if plan.get("blocked") else card_for_eval,
            "master_port": plan.get("master_port"),
            "train_kind": ("blocked_external" if plan.get("blocked") else
                           ("reuse_baseline" if plan.get("config_source") == "override" else "train")),
        })

    # ---- nodes --------------------------------------------------------------------------
    nodes = []
    eval_ids_by_run = {}
    counts = {"train": 0, "reuse_baseline": 0, "blocked_external": 0, "eval": 0,
              "reuse_receipt": 0, "analysis": 0, "probe": 0}

    for plan in plans:
        run_id = plan["run_id"]
        entry = RUN_BY_ID[run_id]
        tier = plan["tier"]
        stage_index = int(plan["stage_index"])
        train_id = f"train:{run_id}"
        eval_ids_by_run[run_id] = []

        if plan.get("blocked"):
            node = {
                "id": train_id,
                "kind": "blocked_external",
                "state": plan.get("block_state"),
                "run_id": run_id,
                "variant": plan["variant"],
                "model": plan["model"],
                "group": plan["group"],
                "treatment": plan["treatment"],
                "tier": tier,
                "role": plan["role"],
                "j_training": plan["j_training"],
                "priority": stage_index,
                "dependencies": [],
                "depends_on": [],
                "gpu_preferred": None,
                "gpu": None,
                "physical_gpus": [],
                "cuda_visible_devices": None,
                "master_addr": None,
                "master_port": None,
                "command": None,
                "env": {},
                "cwd": cwd,
                "output_dir": plan["run_dir"],
                "run_dir": plan["run_dir"],
                "config_path": None,
                "protocol_hash": None,
                "blocked": True,
                "reason": plan.get("block_reason"),
                "baseline_run_id": baseline_info.get("run_id"),
                "baseline_run_dir": baseline_info.get("run_dir"),
                "baseline_config_path": baseline_info.get("config_path"),
                "notes": "external/blocked: the E02 baseline is not reusable; no GSRC training/eval is scheduled for this run",
            }
            counts["blocked_external"] += 1
            nodes.append(node)
            eval_ids_by_run[run_id] = []
            blocked_analysis = {
                "id": f"analysis:{run_id}",
                "kind": "analysis",
                "state": "blocked",
                "handler": "analysis:run",
                "run_id": run_id,
                "tier": tier,
                "priority": 5000 + stage_index,
                "dependencies": [train_id],
                "depends_on": [train_id],
                "gpu_preferred": None,
                "gpu": None,
                "command": None,
                "env": {},
                "cwd": cwd,
                "output_dir": str((Path(plan["run_dir"]) / "analysis").resolve()),
                "protocol_hash": None,
                "notes": "declarative analysis/tables node for this run; blocked until the external E02 baseline is reusable",
            }
            counts["analysis"] += 1
            nodes.append(blocked_analysis)
            continue

        if plan.get("config_source") == "override":
            weights = plan["output_dirs"]["weights"]
            completion = baseline_info.get("completion") if isinstance(baseline_info.get("completion"), dict) else {}
            roles_info = completion.get("roles") if isinstance(completion.get("roles"), dict) else {}
            node = {
                "id": train_id,
                "kind": "reuse_baseline",
                "state": "completed",
                "reused": True,
                "run_id": run_id,
                "variant": plan["variant"],
                "model": plan["model"],
                "group": plan["group"],
                "treatment": plan["treatment"],
                "tier": tier,
                "role": plan["role"],
                "j_training": plan["j_training"],
                "priority": stage_index,
                "dependencies": [],
                "depends_on": [],
                "gpu_preferred": None,
                "gpu": None,
                "physical_gpus": [],
                "cuda_visible_devices": None,
                "master_addr": None,
                "master_port": None,
                "command": None,
                "env": {},
                "cwd": cwd,
                "output_dir": plan["run_dir"],
                "run_dir": plan["run_dir"],
                "config_path": baseline_info.get("config_path"),
                "protocol_hash": baseline_info.get("protocol_hash"),
                "weights": {
                    "best": {"path": weights["best"], "weight_hash": baseline_info.get("weight_hashes", {}).get("best"),
                             "epoch": ((roles_info.get("best") or {}).get("epoch") if isinstance(roles_info.get("best"), dict) else None)},
                    "last": {"path": weights["last"], "weight_hash": baseline_info.get("weight_hashes", {}).get("last"),
                             "epoch": ((roles_info.get("last") or {}).get("epoch") if isinstance(roles_info.get("last"), dict) else None)},
                },
                "baseline_run_id": baseline_info.get("run_id"),
                "baseline_run_dir": baseline_info.get("run_dir"),
                "baseline_config_path": baseline_info.get("config_path"),
                "baseline_protocol_hash": baseline_info.get("protocol_hash"),
                "notes": "E02/F05a baseline weights reused for GSRC-B0-s1; no GSRC training is scheduled",
            }
            counts["reuse_baseline"] += 1
            nodes.append(node)
        else:
            node = {
                "id": train_id,
                "kind": "train",
                "state": "planned",
                "run_id": run_id,
                "variant": plan["variant"],
                "model": plan["model"],
                "group": plan["group"],
                "treatment": plan["treatment"],
                "tier": tier,
                "role": plan["role"],
                "j_training": plan["j_training"],
                "priority": stage_index,
                "dependencies": [],
                "depends_on": [],
                "gpu_preferred": plan["physical_gpus"][0],
                "gpu": plan["physical_gpus"][0],
                "physical_gpus": list(plan["physical_gpus"]),
                "cuda_visible_devices": plan["cuda_visible_devices"],
                "master_addr": plan["master_addr"],
                "master_port": plan["master_port"],
                "command": plan["train_command"],
                "env": plan["env"],
                "cwd": plan["cwd"],
                "output_dir": plan["run_dir"],
                "run_dir": plan["run_dir"],
                "config_path": plan["config_path"],
                "protocol_hash": plan["protocol_hash"],
                "protocol_json_sha256": plan["protocol_json_sha256"],
                "seed": plan["seed"],
                "seed_name": plan["seed_name"],
                "notes": "single-card torchrun DDP training (50 epochs, global batch 12); static port follows the card actually used",
            }
            counts["train"] += 1
            nodes.append(node)

        # ---- evaluation / receipt-reuse nodes -----------------------------------------
        reuse_map = {}
        if plan.get("config_source") == "override":
            reuse_map = baseline_info.get("existing_receipts") or {}
            details_map = baseline_info.get("receipt_details") or {}
            if baseline_info.get("state") != "reusable":
                raise GSRCConfigError("internal error: override plan without a reusable baseline")
        else:
            details_map = {}
        for ep in plan["eval_plans"]:
            role = ep["role"]
            condition = ep["condition"]
            key = f"{role}/{condition}"
            priority = _node_priority_eval(stage_index, role, condition)
            eval_id = f"eval:{run_id}:{role}:tta{TTA}:{condition}"
            if plan.get("config_source") == "override" and key in reuse_map and condition in STANDARD_CONDITIONS:
                detail = details_map.get(key) or {}
                reuse_id = f"reuse:{run_id}:{role}:tta{TTA}:{condition}"
                node = {
                    "id": reuse_id,
                    "kind": "reuse_receipt",
                    "state": "completed",
                    "reused": True,
                    "run_id": run_id,
                    "weight_run_id": ep["weight_run_id"],
                    "source_run_id": baseline_info.get("run_id"),
                    "variant": ep["variant"],
                    "model": ep["model"],
                    "tier": tier,
                    "role": role,
                    "tta": TTA,
                    "condition": condition,
                    "head": ep["head"],
                    "heads": list(HEADS),
                    "label": ep["label"],
                    "priority": priority,
                    "dependencies": [train_id],
                    "depends_on": [train_id],
                    "gpu_preferred": None,
                    "gpu": None,
                    "command": None,
                    "env": {},
                    "cwd": cwd,
                    "receipt_dir": reuse_map[key],
                    "receipt_paths": detail.get("files") or {
                        head: {"summary": str((Path(reuse_map[key]).parent / head / "summary.json").resolve()),
                               "status": str((Path(reuse_map[key]).parent / head / "status.json").resolve())}
                        for head in HEADS},
                    "output_dir": ep["output_dir"],
                    "out_root": ep["out_root"],
                    "run_dir": ep["run_dir"],
                    "weight": ep["weight"],
                    "weight_hash": (baseline_info.get("weight_hashes") or {}).get(role),
                    "protocol_hash": ep["protocol_hash"],
                    "config_path": ep["config_path"],
                    "notes": "existing E02 receipt validated (all 3 heads completed, identity/hash match); reused for GSRC-B0-s1, no command is run",
                }
                counts["reuse_receipt"] += 1
                nodes.append(node)
                eval_ids_by_run[run_id].append(reuse_id)
            else:
                node = {
                    "id": eval_id,
                    "kind": "eval",
                    "state": "planned",
                    "run_id": run_id,
                    "weight_run_id": ep["weight_run_id"],
                    "variant": ep["variant"],
                    "model": ep["model"],
                    "tier": tier,
                    "role": role,
                    "tta": TTA,
                    "condition": condition,
                    "head": ep["head"],
                    "heads": list(HEADS),
                    "label": ep["label"],
                    "priority": priority,
                    "dependencies": [train_id],
                    "depends_on": [train_id],
                    "gpu_preferred": ep["gpu"],
                    "gpu": ep["gpu"],
                    "cuda_visible_devices": ep["gpu"],
                    "command": ep["command"],
                    "command_line": ep["command_line"],
                    "shell": ep["shell"],
                    "env": ep["env"],
                    "cwd": ep["cwd"],
                    "output_dir": ep["output_dir"],
                    "fused_head_dir": ep["output_dir"],
                    "out_root": ep["out_root"],
                    "run_dir": ep["run_dir"],
                    "config_path": ep["config_path"],
                    "config_arg": ep["config"],
                    "weight": ep["weight"],
                    "weight_arg": ep["weight_arg"],
                    "weight_role": role,
                    "weight_hash": ((baseline_info.get("weight_hashes") or {}).get(role)
                                    if plan.get("config_source") == "override" else None),
                    "protocol_hash": ep["protocol_hash"],
                    "baseline_reused": bool(plan.get("config_source") == "override"),
                    "notes": ("E02 config + E02 weight, GSRC output dir" if plan.get("config_source") == "override"
                              else "one command; writes fused/point_head/closed_vision (TTA1)"),
                }
                counts["eval"] += 1
                nodes.append(node)
                eval_ids_by_run[run_id].append(eval_id)

        # ---- per-run analysis node (declarative; no command) ---------------------------
        deps = list(eval_ids_by_run[run_id])
        if not deps:
            deps = [train_id]
        analysis_node = {
            "id": f"analysis:{run_id}",
            "kind": "analysis",
            "state": "planned",
            "handler": "analysis:run",
            "run_id": run_id,
            "tier": tier,
            "priority": 5000 + stage_index,
            "dependencies": deps,
            "depends_on": deps,
            "gpu_preferred": None,
            "gpu": None,
            "command": None,
            "env": {},
            "cwd": cwd,
            "output_dir": str((Path(plan["run_dir"]) / "analysis").resolve()),
            "protocol_hash": plan.get("protocol_hash"),
            "notes": "declarative analysis/tables node (GSRC analysis layer); not a training/eval command in this plan",
        }
        counts["analysis"] += 1
        nodes.append(analysis_node)

    analysis_ids = [node["id"] for node in nodes if node["kind"] == "analysis" and node["run_id"] is not None]
    nodes.append({
        "id": "analysis:series",
        "kind": "analysis",
        "state": "planned",
        "handler": "analysis:series",
        "run_id": None,
        "tier": None,
        "priority": 6000,
        "dependencies": list(analysis_ids),
        "depends_on": list(analysis_ids),
        "gpu_preferred": None,
        "gpu": None,
        "command": None,
        "env": {},
        "cwd": cwd,
        "output_dir": str((run_root_path / "analysis").resolve()),
        "protocol_hash": None,
        "notes": "declarative cross-run analysis node (paired scene bootstrap, focus classes, tables); not a command in this plan",
    })
    counts["analysis"] += 1
    nodes.append({
        "id": "probe:gsrc_zero_training",
        "kind": "probe",
        "state": "planned",
        "handler": "probe:zero_training",
        "run_id": None,
        "tier": None,
        "priority": 0,
        "dependencies": [],
        "depends_on": [],
        "gpu_preferred": None,
        "gpu": None,
        "command": None,
        "env": {},
        "cwd": cwd,
        "output_dir": str((run_root_path / "probe").resolve()),
        "protocol_hash": None,
        "notes": "declarative zero-training GSRC diagnostic probe node; not a training/eval command in this plan",
    })
    counts["probe"] += 1
    counts["total"] = len(nodes)
    counts["runs"] = len(selected)
    counts["train_nodes"] = counts["train"] + counts["reuse_baseline"] + counts["blocked_external"]
    counts["train_planned"] = counts["train"]
    counts["logical_evals"] = counts["eval"] + counts["reuse_receipt"]
    counts["logical_evals_declared"] = EXPECTED_TOTAL_EVALS

    # ---- warnings -----------------------------------------------------------------------
    if baseline_state == "absent":
        warnings.append(
            "E02 baseline absent: GSRC-B0-s1 is planned as an independent GSRC training run in the "
            "GSRC run root (if E02 appears/completes later, prefer re-planning to reuse it)."
            + (" " + "; ".join(baseline_info.get("reasons") or []) if baseline_info.get("reasons") else ""))
    elif baseline_state == "reusable":
        reused = int(counts["reuse_receipt"])
        warnings.append(
            f"Reusing E02 baseline {baseline_info.get('run_id')} ({baseline_info.get('run_dir')}) for "
            f"GSRC-B0-s1 training: both weights pass validate_weight_for_eval(tta=1); no GSRC-B0-s1 training is planned.")
        warnings.append(
            f"Reusing {reused} validated E02 receipt(s); {18 - reused} GSRC-B0-s1 evaluation command(s) remain "
            "(missing standard conditions + 8 stress conditions, all with E02 config/weights writing under the GSRC run dir).")
        warnings.extend(baseline_info.get("warnings") or [])
    else:
        warnings.append(
            f"E02 baseline state={baseline_state!r}: GSRC-B0-s1 is blocked/external (no training or evaluation "
            "planned for it); the other runs are independent. Reasons: " + "; ".join(str(item) for item in (baseline_info.get("reasons") or [])[:5]))
        warnings.extend(baseline_info.get("warnings") or [])
    for plan in plans:
        run_id = plan["run_id"]
        if plan.get("config_stale"):
            warnings.append(
                f"{run_id}: existing config {plan['config_path']} differs from the freshly built effective "
                "config; generate-configs will refuse to overwrite it and the plan hash follows the fresh config.")
        existing_run_dir = Path(plan["run_dir"])
        if existing_run_dir.exists():
            warnings.append(
                f"{run_id}: run directory already exists ({existing_run_dir}); plan is declarative, the "
                "queue/controller must decide resume/skip via completion.json and receipts.")
        if plan.get("config_source") == "override" and existing_run_dir.exists():
            pass
    warnings.append(
        "GPU-hour figures in `resources` are NOMINAL ESTIMATES, not measurements; GSRC overhead has not "
        "been measured on the server.")
    warnings.append(
        "Static port mapping: GPU 0 -> 29531, GPU 1 -> 29532. When the queue reschedules a task to another "
        "card it must also switch the port, because dry-run plans default the port from the preferred GPU.")

    # ---- nominal resources --------------------------------------------------------------
    train_runs = int(counts["train"])
    evals_to_run = int(counts["eval"])
    t_lo, t_hi = NOMINAL_TRAIN_RANGE
    e_lo, e_hi = NOMINAL_EVAL_RANGE
    train_nom = train_runs * NOMINAL_TRAIN_GPU_HOURS
    eval_nom = evals_to_run * NOMINAL_EVAL_GPU_HOURS
    total_nom = train_nom + eval_nom
    total_lo = train_runs * t_lo + evals_to_run * e_lo
    total_hi = train_runs * t_hi + evals_to_run * e_hi
    resources = {
        "label": "NOMINAL_ESTIMATES_NOT_MEASUREMENTS",
        "units": "GPU-hours on one NVIDIA H800/H100-class card",
        "assumptions": {
            "training_gpu_hours_per_run": {"nominal": NOMINAL_TRAIN_GPU_HOURS, "range": list(NOMINAL_TRAIN_RANGE),
                                           "basis": "historical D0/F0 train+val wall ~46.7h (D0 train 20.66h + val ~26h); F05a slightly higher; GSRC candidate scoring adds unmeasured overhead"},
            "eval_gpu_hours_per_logical_eval": {"nominal": NOMINAL_EVAL_GPU_HOURS, "range": list(NOMINAL_EVAL_RANGE),
                                                "basis": "historical ~1.8h per F05a TTA1 condition; GSRC opt-in speedups target 1.3-2.0h; unverified"},
            "note": "one logical eval = one evaluate.py command = one F05a-series forward writing 3 heads; reused receipts cost 0 GPU-hours",
        },
        "gpu_hours": {
            "training": {"planned_train_runs": train_runs, "nominal": round(train_nom, 2),
                         "range": [round(train_runs * t_lo, 2), round(train_runs * t_hi, 2)]},
            "evaluation": {"logical_evals_to_run": evals_to_run, "nominal": round(eval_nom, 2),
                           "range": [round(evals_to_run * e_lo, 2), round(evals_to_run * e_hi, 2)]},
            "reused_receipts": {"count": int(counts["reuse_receipt"]), "gpu_hours": 0.0},
            "reused_baseline_training": {"count": int(counts["reuse_baseline"]), "gpu_hours_saved_nominal": round(counts["reuse_baseline"] * NOMINAL_TRAIN_GPU_HOURS, 2)},
            "total": {"nominal": round(total_nom, 2), "range": [round(total_lo, 2), round(total_hi, 2)]},
        },
        "wall_clock_hint": {
            "nominal_total_gpu_hours": round(total_nom, 2),
            "ideal_perfect_packing_hours": round(total_nom / max(1, len(gpu_list)), 2),
            "note": "ideal lower bound only: each run's evaluations depend on its training; actual wall time is longer and depends on queue order, card availability and I/O",
        },
    }

    # ---- write_configs command (separate; plan itself never writes) ---------------------
    write_command = [python_exe, "-m", "experiments.alignment.gsrc.configgen", "generate-configs",
                     "--run-root", str(run_root_path)]
    if run_ids is not None:
        for rid in selected:
            write_command += ["--run-id", rid]
    if baseline_explicit_path is not None:
        write_command += ["--baseline-run", baseline_explicit_path]
    if code_commit is not None:
        write_command += ["--code-commit", str(code_commit)]
    if repository_commit is not None:
        write_command += ["--repository-commit", str(repository_commit)]
    write_shell = _shell_line({}, write_command, cwd)
    write_configs = {
        "command": write_command,
        "shell": write_shell,
        "writes_only": "configs",
        "config_dir": str((run_root_path / "configs").resolve()),
        "targets": [str((run_root_path / "configs" / f"{rid}.json").resolve()) for rid in selected],
        "note": "separate, explicit step: plan/dry-run do not create these files; generate-configs refuses to overwrite different existing content and never writes outside the explicit run root",
    }

    notes.extend([
        "matrix_plan / dry_run are read-only: they never create run directories or config files, never launch, queue or submit, and never contact a server.",
        "generate-configs (see write_configs) is the only writer: it writes configs only under <run_root>/configs/<run_id>.json; a real launch requires separate explicit user authorization.",
        "Run i (MATRIX order) prefers gpus[i % len(gpus)]; evaluations prefer eval_gpu when given, otherwise the run's training card. Preferred GPUs/ports are advisory: the queue may move a task to a free authorized card and must then use that card's static port.",
        "Nodes with command=None are declarative (reuse_baseline, blocked_external, reuse_receipt, analysis, probe): a queue must not execute them. reuse_baseline/reuse_receipt records are materialised by the queue/analysis layer, not by a command.",
        "All planned evaluations are TTA1; each eval node is one evaluate.py command (--head fused) writing fused + point_head + closed_vision. TTA10 is declared in role_policy but not scheduled.",
        "GSRC-B0-s1 reuses E02 only when discovery state is 'reusable'; see protocol evaluation.b0_s1_reuse for the frozen rules.",
        "Nominal GPU-hour figures are estimates for planning only, not measurements.",
    ])

    return {
        "mode": "matrix_plan",
        "launched": False,
        "auto_launch": False,
        "series": SERIES,
        "run_root": str(run_root_path),
        "config_dir": str((run_root_path / "configs").resolve()),
        "paths": str(paths),
        "gpus": list(gpu_list),
        "python_exe": python_exe,
        "torchrun_exe": torchrun_exe,
        "eval_gpu": eval_gpu,
        "resume": bool(resume),
        "code_commit": code_commit,
        "cwd": cwd,
        "protocol_schema": PROTOCOL_SCHEMA,
        "protocol_json_sha256": protocol_json_sha256(),
        "selected_run_ids": selected,
        "baseline": baseline_summary,
        "plans": plans,
        "nodes": nodes,
        "counts": counts,
        "assignments": assignments,
        "warnings": warnings,
        "notes": notes,
        "resources": resources,
        "write_configs": write_configs,
    }


def format_matrix_plan(matrix):
    """Human-readable rendering of :func:`matrix_plan` (matrix, deps, resources, commands)."""
    if not isinstance(matrix, dict) or matrix.get("mode") != "matrix_plan":
        raise GSRCConfigError("format_matrix_plan expects a matrix_plan() dict")
    baseline = matrix.get("baseline") or {}
    counts = matrix.get("counts") or {}
    resources = matrix.get("resources") or {}
    lines = [
        "=" * 100,
        "GSRC matrix plan (READ-ONLY plan; nothing is launched, queued, written or contacted)",
        "=" * 100,
        f"run_root      : {matrix['run_root']}",
        f"config_dir    : {matrix['config_dir']}  (not created by plan; use write_configs)",
        f"paths         : {matrix['paths']}",
        f"gpus          : {matrix['gpus']}    eval_gpu override: {matrix.get('eval_gpu')}    resume: {matrix['resume']}",
        f"protocol_json : sha256={matrix['protocol_json_sha256']}",
        "",
        "-- Baseline resolution (E02 / F05a-V3 for GSRC-B0-s1) " + "-" * 45,
        f"state         : {baseline.get('state')}    reusable={baseline.get('reusable')}    run_id={baseline.get('run_id')}",
        f"run_dir       : {baseline.get('run_dir')}",
        f"config        : {baseline.get('config_path')}    protocol_hash={baseline.get('protocol_hash')}",
        f"weights       : best={((baseline.get('weights') or {}).get('best') or {}).get('weight_hash')}",
        f"                last={((baseline.get('weights') or {}).get('last') or {}).get('weight_hash')}",
    ]
    for reason in baseline.get("reasons") or []:
        lines.append(f"  reason: {reason}")
    reused_receipts = baseline.get("existing_receipts") or {}
    if baseline.get("state") == "reusable":
        lines.append(f"existing receipts reused: {len(reused_receipts)}")
        for key in sorted(reused_receipts):
            lines.append(f"  {key}: {reused_receipts[key]}")
        missing = baseline.get("missing_conditions") or {}
        lines.append("missing conditions: " + "; ".join(f"{role}={missing.get(role)}" for role in ROLES))
    lines.append("")
    lines.append("-- Matrix (10 runs; protocol.RUNS order = priority order within tier) " + "-" * 33)
    lines.append(f"{'#':>2}  {'run_id':<24} {'variant':<10} {'model':<16} {'seed':<10} {'seed_name':<9} {'role':<16} {'tier':<9} {'J':<3} {'gpu':<4} {'port':<6} treatment")
    for plan in matrix["plans"]:
        lines.append(
            f"{plan['stage_index']:>2}  {plan['run_id']:<24} {plan['variant']:<10} {plan['model']:<16} "
            f"{plan['seed']:<10} {plan['seed_name']:<9} {plan['role']:<16} {plan['tier']:<9} "
            f"{str(plan['j_training']):<3} {str((plan.get('physical_gpus') or [None])[0]):<4} "
            f"{str(plan.get('master_port')):<6} {plan['treatment']}  [{plan.get('config_source')}]")
    lines.append("")
    lines.append("-- Nodes (topological intent: lower priority number is earlier; dependencies list node ids) " + "-" * 12)
    for node in matrix["nodes"]:
        gpu_text = node.get("gpu_preferred") if node.get("gpu_preferred") is not None else "-"
        lines.append(
            f"[{node['kind']}] {node['id']}  gpu={gpu_text}  priority={node['priority']}  "
            f"deps={node['dependencies'] if len(node['dependencies']) <= 6 else str(len(node['dependencies'])) + ' nodes'}")
        if node.get("command"):
            lines.append("    cmd: " + " ".join(shlex.quote(str(part)) for part in node["command"]))
        elif node["kind"] == "reuse_receipt":
            lines.append(f"    receipt: {node.get('receipt_dir')}  ->  {node.get('output_dir')}")
        elif node["kind"] == "reuse_baseline":
            lines.append(f"    reused weights: {node.get('weights')}")
        elif node["kind"] == "blocked_external":
            lines.append(f"    blocked: state={node.get('state')!r}  reason={node.get('reason')}")
        elif node["kind"] in ("analysis", "probe"):
            lines.append(f"    handler={node.get('handler')}  output_dir={node.get('output_dir')}")
        if node["kind"] in ("eval", "reuse_receipt"):
            lines.append(f"    output_dir: {node.get('output_dir')}")
        elif node["kind"] == "train":
            lines.append(f"    output_dir: {node.get('output_dir')}  config: {node.get('config_path')}")
    lines.append("")
    lines.append("-- Counts " + "-" * 89)
    lines.append("  " + "  ".join(f"{key}={value}" for key, value in counts.items()))
    lines.append("")
    lines.append("-- Resources (NOMINAL ESTIMATES ONLY - NOT MEASUREMENTS) " + "-" * 48)
    hours = resources.get("gpu_hours") or {}
    lines.append(f"  training   : {hours.get('training')}")
    lines.append(f"  evaluation : {hours.get('evaluation')}")
    lines.append(f"  reused baseline training: {hours.get('reused_baseline_training')}    reused receipts: {hours.get('reused_receipts')}")
    lines.append(f"  total      : {hours.get('total')}    ideal perfect-packing wall (2+ cards): {resources.get('wall_clock_hint')}")
    for key, value in (resources.get("assumptions") or {}).items():
        lines.append(f"  assumption[{key}]: {value}")
    lines.append("")
    lines.append("-- write_configs (separate explicit step; plan itself writes nothing) " + "-" * 35)
    write_configs = matrix.get("write_configs") or {}
    lines.append("  " + " ".join(shlex.quote(str(part)) for part in (write_configs.get("command") or [])))
    lines.append("  shell: " + str(write_configs.get("shell")))
    lines.append(f"  targets: {write_configs.get('targets')}")
    lines.append("")
    lines.append("-- Warnings " + "-" * 88)
    for warning in matrix.get("warnings") or []:
        lines.append(f"  ! {warning}")
    lines.append("-- Notes " + "-" * 91)
    for note in matrix.get("notes") or []:
        lines.append(f"  - {note}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI
def _ensure_utf8_stdio():
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _print_json(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _split_ids(values):
    if not values:
        return None
    result = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part and part not in result:
                result.append(part)
    return result or None


def _matrix_table():
    lines = ["GSRC matrix (10 runs; protocol.RUNS order; s1=24549500, s2=24549501)",
             f"{'#':>2}  {'run_id':<24} {'variant':<10} {'model':<16} {'seed':<10} {'role':<16} {'tier':<9} {'J':<5} treatment"]
    for entry in MATRIX:
        lines.append(
            f"{entry['stage_index']:>2}  {entry['run_id']:<24} {entry['variant']:<10} {entry['model']:<16} "
            f"{entry['seed']:<10} {entry['role']:<16} {entry['tier']:<9} {str(entry['j_training']):<5} {entry['treatment']}")
    return "\n".join(lines)


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m experiments.alignment.gsrc.configgen",
        description="GSRC config generation, dry-run planning, baseline discovery and matrix plan. "
                    "Nothing is launched or queued; generate-configs only writes JSON under an explicit run root.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-configs", help="write effective configs under <run-root>/configs (the only writer)")
    gen.add_argument("--run-root", required=True, help="explicit run root, e.g. runs/gsrc")
    gen.add_argument("--run-id", action="append", default=None, help="run id(s) to generate (repeatable or comma-separated); default all 10")
    gen.add_argument("--baseline-run", default=None, help="explicit E02 baseline run dir (read-only; used to report reuse resolution)")
    gen.add_argument("--code-commit", default=None, help="actual run commit recorded as v3.code_commit (hash-excluded)")
    gen.add_argument("--repository-commit", default=None, help="override v3.repository_commit (hash-bound)")
    gen.add_argument("--json", action="store_true", help="print machine-readable JSON")
    gen.add_argument("--python", default="python", help="python executable shown in advice commands")

    plan_cmd = sub.add_parser("plan", help="read-only matrix plan: nodes, deps, resources, commands (writes nothing)")
    plan_cmd.add_argument("--run-root", required=True, help="explicit run root, e.g. runs/gsrc")
    plan_cmd.add_argument("--paths", default="configs/paths.local.json")
    plan_cmd.add_argument("--gpus", default="0,1", help="authorized physical GPUs in preference order, e.g. 0,1")
    plan_cmd.add_argument("--baseline-run", default=None, help="explicit E02 baseline run dir (default: auto-search)")
    plan_cmd.add_argument("--eval-gpu", default=None, help="force all evaluation preferences onto this card")
    plan_cmd.add_argument("--code-commit", default=None, help="actual run commit recorded as v3.code_commit")
    plan_cmd.add_argument("--python", default="python", help="python executable used in printed commands")
    plan_cmd.add_argument("--torchrun", default="torchrun", help="torchrun executable used in printed commands")
    plan_cmd.add_argument("--json", action="store_true", help="print the plan as JSON")

    dr = sub.add_parser("dry-run", help="read-only single-run plan (writes nothing, even with --write-configs nothing is written)")
    dr.add_argument("--run-id", required=True)
    dr.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    dr.add_argument("--paths", default="configs/paths.local.json")
    dr.add_argument("--gpu", default="0")
    dr.add_argument("--port", type=int, default=None, help="explicit static port; must match GPU->port mapping (0->29531, 1->29532)")
    dr.add_argument("--eval-gpu", default=None)
    dr.add_argument("--python", default="python")
    dr.add_argument("--torchrun", default="torchrun")
    dr.add_argument("--resume", action="store_true")
    dr.add_argument("--code-commit", default=None)
    dr.add_argument("--baseline-run", default=None, help="explicit E02 baseline run dir (auto-detected for GSRC-B0-s1)")
    dr.add_argument("--no-baseline", action="store_true", help="do not consult the E02 baseline even for GSRC-B0-s1")
    dr.add_argument("--json", action="store_true")

    show = sub.add_parser("show", help="show the matrix or one effective config summary (read-only)")
    show.add_argument("--run-id", default=None)
    show.add_argument("--code-commit", default=None)
    show.add_argument("--json", action="store_true")
    return parser


def _format_effective_summary(config):
    v3 = config["v3"]
    gsrc = config["gsrc"]
    lines = [
        f"id / run_id    : {config['id']} / {v3['run_id']}    schema: {config['schema']}",
        f"model / group  : {v3['model']} / {v3['group']}    family: {v3['family']}    treatment: {v3['treatment']}",
        f"stage / tier   : {v3['stage']} / {v3['phase']}    stage_index: {v3['stage_index']}    batch: {v3['batch']}",
        f"seed           : {v3['seed']} ({v3['seed_name']})",
        f"train_view     : {v3['train_view']}    input_strategy: {v3['input_strategy']}    conditions: {v3['conditions']}",
        f"plan_epochs / last_epoch : {v3['plan_epochs']} / {v3['last_epoch']}",
        f"protocol_hash  : {v3['protocol_hash']}",
        f"protocol_json_sha256 : {v3['protocol_json_sha256']}",
        f"repository_commit / code_commit / upstream_commit : {v3['repository_commit']} / {v3['code_commit']} / {v3['upstream_commit']}",
        f"source_config / source_schema : {v3['source_config']} / {v3['source_schema']}",
        f"layout         : {v3['layout']}",
        "role_policy    : " + json.dumps({k: v3["role_policy"][k] for k in (
            "primary", "secondary", "best_metric", "tie", "last_epoch", "roles", "exploration_tta",
            "final_tta", "tta10_roles", "weights", "eval_output_layout")}, ensure_ascii=False),
        f"eval counts    : standard={config['eval']['standard_evals']} stress={config['eval']['stress_evals']} total={config['eval']['total_logical_evals']} heads={config['eval']['heads']} tta_values={config['eval']['tta_values']}",
        f"protocol       : epochs={config['protocol']['epochs']} batch_size={config['protocol']['batch_size']} gpus={config['protocol']['gpus']} global={config['protocol']['global_batch_size']} seed={config['protocol']['seed']}",
        f"lr             : max={config['protocol']['max_lr']} block={config['protocol']['block_lr']} offset={config['protocol']['offset_lr']} wd={config['protocol']['weight_decay']} block_kw={config['protocol']['param_group_keyword']!r} offset_kw={config['protocol']['offset_param_keyword']!r}",
        f"dino           : {config['protocol']['dino']}",
        f"fusion         : point_loss_weight={config['fusion']['point_loss_weight']} projection_width={config['fusion']['projection_width']} hidden_width={config['fusion']['hidden_width']}",
        "gsrc block     : " + json.dumps(gsrc, ensure_ascii=False),
    ]
    return "\n".join(lines)


def main(argv=None):
    """CLI entry point.  Returns 0 on success, 2 on usage/validation errors."""
    parser = _build_parser()
    _ensure_utf8_stdio()
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:  # argparse usage/help -> exit code 0/2 as int
        return int(error.code or 0)
    try:
        if args.command == "generate-configs":
            run_root = _resolve_dir(args.run_root, DEFAULT_RUN_ROOT)
            run_ids = _split_ids(args.run_id)
            written = generate_configs(run_root, run_ids=run_ids, code_commit=args.code_commit,
                                       repository_commit=args.repository_commit)
            baseline = None
            if args.baseline_run is not None:
                baseline = _baseline_summary(discover_baseline(run_root, explicit_run=args.baseline_run))
            elif BASELINE_RUN_ID in (run_ids or MATRIX_ORDER):
                baseline = _baseline_summary(discover_baseline(run_root))
            payload = {
                "mode": "generate_configs",
                "launched": False,
                "run_root": str(run_root),
                "config_dir": str((run_root / "configs").resolve()),
                "written": [str(path) for path in written],
                "count": len(written),
                "baseline": baseline,
                "notes": [
                    "configs only: no run directory, weight, queue state or log was created; nothing was launched.",
                    "identical existing configs are left untouched; different existing content is refused (no overwrite).",
                ],
            }
            if args.json:
                _print_json(payload)
            else:
                print(f"generate-configs: wrote {len(written)} config(s) under {payload['config_dir']} (configs only; nothing launched)")
                for path in written:
                    print(f"  {path}")
                if baseline is not None:
                    print(f"baseline resolution: state={baseline.get('state')} reusable={baseline.get('reusable')} run_dir={baseline.get('run_dir')}")
                    if baseline.get("state") == "reusable":
                        reused = len(baseline.get("existing_receipts") or {})
                        print(f"  GSRC-B0-s1 will reuse E02 training ({reused} validated receipt(s) reusable); the GSRC-B0-s1 config is still written for the record.")
                        missing = baseline.get("missing_conditions") or {}
                        print("  missing standard conditions: " + "; ".join(f"{role}={missing.get(role)}" for role in ROLES))
                    elif baseline.get("state") != "absent":
                        print(f"  GSRC-B0-s1 is blocked/external until the E02 baseline is reusable: {'; '.join(str(r) for r in (baseline.get('reasons') or [])[:3])}")
                for note in payload["notes"]:
                    print(f"  note: {note}")
            return 0

        if args.command == "plan":
            matrix = matrix_plan(
                args.run_root, paths=args.paths, gpus=args.gpus,
                baseline=args.baseline_run, code_commit=args.code_commit,
                python_exe=args.python, torchrun_exe=args.torchrun,
                eval_gpu=args.eval_gpu, baseline_run=args.baseline_run)
            if args.json:
                _print_json(matrix)
            else:
                print(format_matrix_plan(matrix))
            return 0

        if args.command == "dry-run":
            run_root = _resolve_dir(args.run_root, DEFAULT_RUN_ROOT)
            baseline = None
            if not args.no_baseline:
                if args.baseline_run is not None:
                    baseline = discover_baseline(run_root, explicit_run=args.baseline_run)
                elif args.run_id == BASELINE_RUN_ID:
                    baseline = discover_baseline(run_root)
            plan = dry_run(
                args.run_id, run_root=run_root, paths=args.paths, gpu=args.gpu, port=args.port,
                python_exe=args.python, torchrun_exe=args.torchrun, eval_gpu=args.eval_gpu,
                code_commit=args.code_commit, resume=args.resume, baseline=baseline)
            if args.json:
                _print_json(plan)
            else:
                print(format_plan(plan))
            return 0

        if args.command == "show":
            if args.run_id is None:
                if args.json:
                    _print_json({"mode": "show_matrix", "series": SERIES, "runs": list(MATRIX),
                                 "protocol_schema": PROTOCOL_SCHEMA,
                                 "protocol_json_sha256": protocol_json_sha256()})
                else:
                    print(_matrix_table())
                    print(f"\nprotocol: {PROTOCOL_JSON} (schema {PROTOCOL_SCHEMA}, raw sha256 {protocol_json_sha256()})")
                    print(f"template: {BASE_CONFIG}")
                return 0
            config = build_effective_config(args.run_id, code_commit=args.code_commit)
            if args.json:
                _print_json(config)
            else:
                print(_format_effective_summary(config))
            return 0

        raise GSRCConfigError(f"unknown command: {args.command}")
    except (GSRCConfigError, KeyError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


__all__ = [
    "MATRIX", "MATRIX_ORDER", "RUN_BY_ID", "CORE_RUNS", "EXTENSION_RUNS", "STRESS_RUNS",
    "MATRIX_ORDER", "TREATMENTS", "GROUPS", "J_PARAMS", "BASELINE_RUN_ID", "BASELINE_V3_RUN_ID",
    "STRATA", "FOCUS_CLASSES", "SPECIAL_SCENES", "HEADS", "ROLES", "TTA", "TTA10_ROLES",
    "EXPECTED_STANDARD_EVALS", "EXPECTED_STRESS_EVALS", "EXPECTED_TOTAL_EVALS",
    "GSRCConfigError", "matrix_entry", "load_protocol_json", "protocol_json_sha256",
    "build_eval_block", "build_role_policy", "build_v3_eval_info",
    "build_effective_config", "render_config", "effective_config_path", "generate_config",
    "generate_configs", "dry_run", "format_plan", "discover_baseline", "matrix_plan",
    "format_matrix_plan", "main",
]


if __name__ == "__main__":
    sys.exit(main())
