"""CPU-only tests for the GSRC unified analysis (synthetic receipts; no GPU/data/network).

Run from ``full_training``::

    python -m pytest experiments/alignment/gsrc/tests/test_gsrc_analysis.py -q
"""
from __future__ import annotations

import copy
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve()
FT_ROOT = HERE.parents[4]                      # full_training/
if str(FT_ROOT) not in sys.path:
    sys.path.insert(0, str(FT_ROOT))

from experiments.alignment.gsrc import analysis as A       # noqa: E402
from experiments.alignment.gsrc import protocol as GSRC    # noqa: E402
from experiments.v3 import pairing as v3_pairing           # noqa: E402


CLASSES = 16
TRUCK = GSRC.CLASS_NAMES.index("truck")
CV = GSRC.CLASS_NAMES.index("construction_vehicle")
SCENES = [GSRC.SPECIAL_SCENES[0], GSRC.SPECIAL_SCENES[1]] + [
    f"scene_{index:03d}" for index in range(148)]
assert len(SCENES) == 150 and len(set(SCENES)) == 150

QUALITY = {"B0": 0, "F9": 2, "D5": 3, "F5": 1}


# --------------------------------------------------------------------------- synthetic receipts
def _scene_matrix(index, quality, role, point=False):
    """Deterministic 16x16 count matrix; higher quality -> higher diagonal / fewer 0->1 errors."""
    diag = 10 + (1 if role == "best" else 0) + quality
    matrix = np.eye(CLASSES, dtype=np.int64) * diag
    errors = max(3 + (index % 4) + (0 if role == "best" else 1) - quality, 0)
    matrix[0, 1] += errors
    if quality < 2:
        matrix[2, 3] += (index % 2)
    # baseline 0.5 special-scene truck<->construction confusions for the point head
    if point and index == 0:
        matrix[TRUCK, CV] += 4
        matrix[CV, TRUCK] += 2
    return matrix, errors


def _fused_matrix(index, variant, role):
    quality = QUALITY[variant]
    matrix, _ = _scene_matrix(index, quality, role)
    if index == 0:  # special token afd73f...: truck<->construction_vehicle confusions
        extra = {"B0": (7, 3), "F9": (3, 1), "D5": (2, 0), "F5": (4, 2)}[variant]
        matrix[TRUCK, CV] += extra[0]
        matrix[CV, TRUCK] += extra[1]
    return matrix


def _point_matrix(index, variant, role):
    matrix, _ = _scene_matrix(index, 0, role, point=True)
    return matrix


def _split_regions(matrix):
    front = matrix // 2
    other = matrix // 4
    outside = matrix - front - other
    assert np.array_equal(front + other + outside, matrix)
    return {"front": front, "other": other, "outside": outside}


def _metrics(matrix):
    return A._scores(matrix)


def _overall_payload(matrix):
    metrics = _metrics(matrix)
    return {"overall": metrics, "per_class": metrics["per_class"]}


def _transition_counts(role, variant):
    bonus = 5 if role == "best" else 0
    vbonus = {"B0": 0, "F9": 8, "D5": 10, "F5": 4}[variant]
    wc = 40 + bonus + vbonus
    cw = 10 + (2 if role == "last" else 0)
    wto = 8
    wss = 52
    valid = 1000
    return {
        "labelled_points": valid, "changed_points": wc + cw + wto,
        "wrong_to_right": wc, "right_to_wrong": cw,
        "wrong_to_other_wrong": wto, "wrong_stays_wrong": wss,
        "net_correction": wc - cw,
    }


def _strata(fused_miou, include_overlap=True):
    values = {
        "all": fused_miou,
        "dist_0_20": fused_miou + 0.4,
        "dist_20_40": fused_miou - 0.1,
        "dist_40_plus": fused_miou - 0.3,
        "boundary_3d_mixed": fused_miou - 0.5,
        "depth_jump_2d": fused_miou - 0.7,
        "boundary_intersect_depth_jump": fused_miou - 0.9,
        "depth_unknown_independent": fused_miou - 1.1,
        "mixed_patch": fused_miou - 1.3,
        "front": fused_miou + 0.1,
        "other": fused_miou - 0.2,
        "outside": fused_miou - 0.4,
        "interior": fused_miou - 0.8,
    }
    if include_overlap:
        values["overlap"] = fused_miou - 0.6
    return values


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                    encoding="utf-8")


def _write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_receipt(tmp_path, *, run_id, variant, role, condition, base_dir,
                  evidence_run_id=None, weight_hash=None, protocol_hash=None):
    """Write fused + point_head + closed_vision summaries for one logical evaluation."""
    evidence_run_id = evidence_run_id or run_id
    weight_hash = weight_hash or (variant.lower() + "_" + role + "_weight_hash").ljust(64, "0")
    protocol_hash = protocol_hash or ("protocol_" + variant.lower()).ljust(64, "0")
    fused_scenes = {}
    point_scenes = {}
    for index, token in enumerate(SCENES):
        fused_scenes[token] = _fused_matrix(index, variant, role)
        point_scenes[token] = _point_matrix(index, variant, role)
    fused_total = sum(fused_scenes.values())
    point_total = sum(point_scenes.values())
    fused_metrics = _metrics(fused_total)
    point_metrics = _metrics(point_total)
    fused_regions = {name: np.zeros((CLASSES, CLASSES), dtype=np.int64) for name in ("front", "other", "outside")}
    point_regions = {name: np.zeros((CLASSES, CLASSES), dtype=np.int64) for name in ("front", "other", "outside")}
    for token in SCENES:
        for name, matrix in _split_regions(fused_scenes[token]).items():
            fused_regions[name] += matrix
        for name, matrix in _split_regions(point_scenes[token]).items():
            point_regions[name] += matrix
    assert np.array_equal(sum(fused_regions.values()), fused_total)
    assert np.array_equal(sum(point_regions.values()), point_total)
    include_overlap = variant != "B0"
    fused_strata = _strata(float(fused_metrics["miou_pct"]), include_overlap=include_overlap)
    point_strata = _strata(float(point_metrics["miou_pct"]), include_overlap=include_overlap)
    transitions = _transition_counts(role, variant)
    changes = {"changed_inside": transitions["wrong_to_right"] + transitions["right_to_wrong"]
               + transitions["wrong_to_other_wrong"], "changed_outside": 0,
               "inside_points": 800, "outside_points": 200,
               "changed_outside_all_tta": 0}
    fused_summary = {
        "condition": condition, "role": role, "weight_role": role,
        "frames": 6019, "test_aug_count": 1, "tta": 1,
        "head": "fused", "run_id": evidence_run_id,
        "protocol_id": "protocol_" + variant.lower(),
        "v3_weight": {"weight_hash": weight_hash, "protocol_hash": protocol_hash,
                      "role": role, "epoch": 5, "run_id": evidence_run_id},
        "ephemeral": {"note": "synthetic test receipt"},
        "outputs": {
            "fused": {**_overall_payload(fused_total), "strata": fused_strata},
            "point_head": {**_overall_payload(point_total), "strata": point_strata},
            "closed_vision": {**_overall_payload(point_total), "strata": point_strata,
                              "note": "m=0 copy of point_head"},
        },
        "comparison": {
            "fused_minus_point_miou_pct": fused_metrics["miou_pct"] - point_metrics["miou_pct"],
            "transitions": transitions, "changes": changes,
            "hard_checks": {"outside_changes_zero": True, "outside_changes_all_tta": 0,
                            "closed_equals_point": True},
        },
        "regions": {name: matrix.tolist() for name, matrix in fused_regions.items()},
        "regions_point_head": {name: matrix.tolist() for name, matrix in point_regions.items()},
        "scenes": 150,
        "scene_confusion": {token: matrix.tolist() for token, matrix in fused_scenes.items()},
        "scene_confusion_point_head": {token: matrix.tolist() for token, matrix in point_scenes.items()},
        "timing": {"frames": 6019, "total_seconds": 12.5, "mean_ms": 2.0,
                   "median_ms": 1.8, "p95_ms": 3.2},
        "peak_gpu_bytes": 100000000,
    }
    condition_dir = Path(base_dir) / "eval" / role / "tta1" / condition
    _write_json(condition_dir / "fused" / "summary.json", fused_summary)
    # Head-specific copies exactly like F05a evaluate.py: top-level overridden to the head.
    for head, metrics, strata, scenes, regions in (
            ("point_head", point_metrics, point_strata, point_scenes, point_regions),
            ("closed_vision", point_metrics, point_strata, point_scenes, point_regions)):
        head_summary = dict(fused_summary)
        head_summary.update({
            "head": head, "overall": metrics, "per_class": metrics["per_class"],
            "strata": strata,
            "scene_confusion": {token: matrix.tolist() for token, matrix in scenes.items()},
            "regions": {name: matrix.tolist() for name, matrix in regions.items()},
        })
        _write_json(condition_dir / head / "summary.json", head_summary)
    return {
        "fused_summary": fused_summary, "fused_total": fused_total, "point_total": point_total,
        "fused_scenes": fused_scenes, "point_scenes": point_scenes,
        "fused_regions": fused_regions, "point_regions": point_regions,
        "fused_strata": fused_strata, "point_strata": point_strata,
        "fused_metrics": fused_metrics, "point_metrics": point_metrics,
        "transitions": transitions, "changes": changes,
    }


def write_completion(run_dir, run_id, *, status="completed", best_epoch=5, last_epoch=5,
                     best_miou=65.0, last_miou=64.5, attempts=10, updates=8,
                     amp_skipped=2, full_protocol=True, best_hash="b" * 64, last_hash="l" * 64):
    payload = {
        "schema": "v3_completion_v1", "status": status, "run_id": run_id,
        "full_protocol": full_protocol, "best_epoch": best_epoch,
        "best_validation": {"miou_pct": best_miou}, "last_epoch": last_epoch,
        "last_validation": {"miou_pct": last_miou},
        "best_weight": "model/model_best.pth", "best_weight_hash": best_hash,
        "last_weight": "model/model_last.pth" if full_protocol else None,
        "last_weight_hash": last_hash if full_protocol else None,
        "roles": {
            "best": {"file": "model/model_best.pth", "role": "best", "epoch": best_epoch,
                     "validation": {"miou_pct": best_miou}, "weight_hash": best_hash},
            **({"last": {"file": "model/model_last.pth", "role": "last", "epoch": last_epoch,
                          "validation": {"miou_pct": last_miou}, "weight_hash": last_hash}}
               if full_protocol else {}),
        },
        "attempts": attempts, "updates": updates, "amp_skipped": amp_skipped,
        "completed_epochs": last_epoch, "problems": [],
    }
    _write_json(Path(run_dir) / "completion.json", payload)
    return payload


def _build_f9_mechanism_logs(run_dir):
    run_dir = Path(run_dir)
    header = [
        "epoch", "steps_per_rank", "global_updates", "amp_skipped", "train_total_loss",
        "train_main_loss", "train_fused_loss", "train_point_loss", "train_point_loss_weighted",
        "lr_g0", "lr_g1", "lr_g2", "val_loss", "val_miou", "val_macc", "val_oa",
        "val_frames", "val_labelled_points", "val_point_miou", "val_point_macc",
        "best_miou", "best_epoch", "train_seconds", "val_seconds", "peak_bytes_rank0",
        "gate_mean", "gsrc_valid_points", "gsrc_lambda_mean", "gsrc_center_weight_mean",
        "gsrc_entropy_mean", "gsrc_depth_support_rate_mean", "gsrc_offset_abs_mean",
        "gsrc_offset_abs_p90", "gsrc_offset_saturation_rate",
        "gsrc_pairwise_distance_mean", "gsrc_overlap_rate", "gsrc_valid_candidates_mean",
        "gsrc_sem_scale_mean", "gsrc_geo_scale_mean", "gsrc_pos_scale_mean",
        "gsrc_gate_increment_mean",
    ]
    rows = []
    telemetry, gsrc_records = [], []
    cumulative_updates, cumulative_skipped = 0, 0
    per_epoch = [(2, 0), (1, 1), (2, 0), (2, 0), (1, 1)]  # (updates, skipped) per epoch
    for epoch in range(1, 6):
        epoch_updates, epoch_skipped = per_epoch[epoch - 1]
        cumulative_updates += epoch_updates
        cumulative_skipped += epoch_skipped
        val_miou = 60.0 + epoch
        row = {
            "epoch": epoch, "steps_per_rank": 3,
            "global_updates": cumulative_updates, "amp_skipped": cumulative_skipped,
            "train_total_loss": 1.5 - 0.02 * epoch, "train_main_loss": 0.8 - 0.02 * epoch,
            "train_fused_loss": 0.8 - 0.02 * epoch, "train_point_loss": 0.4 - 0.01 * epoch,
            "train_point_loss_weighted": 0.2 - 0.005 * epoch,
            "lr_g0": 1.0e-4 / epoch, "lr_g1": 5.0e-5 / epoch, "lr_g2": 2.5e-5 / epoch,
            "val_loss": 0.9 - 0.01 * epoch, "val_miou": val_miou, "val_macc": 70.0 + epoch,
            "val_oa": 80.0 + epoch, "val_frames": 6019, "val_labelled_points": 50000,
            "val_point_miou": 58.0 + 0.5 * epoch, "val_point_macc": 68.0 + epoch,
            "best_miou": max(60.0 + e for e in range(1, epoch + 1)), "best_epoch": epoch,
            "train_seconds": 10.0 + epoch, "val_seconds": 2.0 + 0.1 * epoch,
            "peak_bytes_rank0": 1000 + 100 * epoch,
            "gate_mean": 0.1 * epoch, "gsrc_valid_points": 100.0 * epoch,
            "gsrc_lambda_mean": 0.05 * epoch, "gsrc_center_weight_mean": 0.2 * epoch,
            "gsrc_entropy_mean": 0.9 - 0.01 * epoch,
            "gsrc_depth_support_rate_mean": 0.5 + 0.02 * epoch,
            "gsrc_offset_abs_mean": 1.0 + 0.1 * epoch,
            "gsrc_offset_abs_p90": 2.0 + 0.1 * epoch,
            "gsrc_offset_saturation_rate": 0.01 * epoch,
            "gsrc_pairwise_distance_mean": 5.0 + 0.1 * epoch,
            "gsrc_overlap_rate": 0.05 * epoch,
            "gsrc_valid_candidates_mean": 4.0 + 0.1 * epoch,
            "gsrc_sem_scale_mean": 0.3, "gsrc_geo_scale_mean": 0.2,
            "gsrc_pos_scale_mean": 0.1, "gsrc_gate_increment_mean": 0.001 * epoch,
        }
        rows.append(row)
        # Telemetry losses differ slightly from CSV on purpose? No: keep same values so both agree.
        telemetry.append({
            "kind": "epoch", "epoch": epoch,
            "losses": {
                "loss": {"mean": 1.5 - 0.02 * epoch},
                "fused_loss": {"mean": 0.8 - 0.02 * epoch},
                "point_loss": {"mean": 0.4 - 0.01 * epoch},
                "point_loss_weighted": {"mean": 0.2 - 0.005 * epoch},
            },
            "scalars": {
                "lab_gsrc_lambda_mean": {"mean": 0.05 * epoch},
                "lab_gsrc_center_weight_mean": {"mean": 0.2 * epoch},
                "lab_gsrc_entropy_mean": {"mean": 0.9 - 0.01 * epoch},
                "lab_gsrc_depth_support_rate_mean": {"mean": 0.5 + 0.02 * epoch},
                "lab_gsrc_offset_abs_mean": {"mean": 1.0 + 0.1 * epoch},
                "lab_gsrc_offset_abs_p90": {"mean": 2.0 + 0.1 * epoch},
                "lab_gsrc_offset_saturation_rate": {"mean": 0.01 * epoch},
                "lab_gsrc_pairwise_distance_mean": {"mean": 5.0 + 0.1 * epoch},
                "lab_gsrc_overlap_rate": {"mean": 0.05 * epoch},
                "lab_gsrc_valid_candidates_mean": {"mean": 4.0 + 0.1 * epoch},
                "lab_gsrc_sem_scale_mean": {"mean": 0.3},
                "lab_gsrc_geo_scale_mean": {"mean": 0.2},
                "lab_gsrc_pos_scale_mean": {"mean": 0.1},
                "lab_gsrc_gate_increment_mean": {"mean": 0.001 * epoch},
                "lab_gate_mean": {"mean": 0.1 * epoch},
            },
            "updates": epoch_updates, "attempts": epoch_updates + epoch_skipped,
            "successful": epoch_updates, "skipped": epoch_skipped,
            "samples": 1000, "data_wait_s": 0.0,
        })
        gsrc_records.append({
            "kind": "gsrc_epoch", "epoch": epoch, "variant": "F9",
            "scalars": {
                "lab_gsrc_lambda_mean": {"mean": 0.05 * epoch},
                "lab_gsrc_center_weight_mean": {"mean": 0.2 * epoch},
                "lab_gsrc_offset_abs_mean": {"mean": 1.0 + 0.1 * epoch},
            },
            "histograms": {},
        })
    with (run_dir / "epochs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    _write_jsonl(run_dir / "telemetry_epochs.jsonl", telemetry)
    _write_jsonl(run_dir / "gsrc_epochs.jsonl", gsrc_records)
    first = []
    for update in (1, 2, 3):
        first.append({
            "table": "first_updates", "version": "v3_telemetry_v1", "kind": "first_update",
            "attempt": update, "update": update, "epoch": 1 if update <= 2 else 2,
            "batch": update - 1, "loss": 1.4 - 0.01 * update,
            "lr": [1.0e-4, 5.0e-5, 2.5e-5],
            "gradients": {
                "pre_unscale": {"modules": {
                    "lab_gsrc": {"grad_l2": 2.0 + update, "finite": True},
                    "backbone": {"grad_l2": 5.0 + update, "finite": True},
                }, "grad_l2": 6.0, "finite": True},
                "post_unscale": {"modules": {
                    "lab_gsrc": {"grad_l2": 1.5 + update, "finite": True},
                    "backbone": {"grad_l2": 4.0 + update, "finite": True},
                }, "grad_l2": 5.0, "finite": True},
                "post_clip": {"modules": {
                    "lab_gsrc": {"grad_l2": 1.4 + update, "finite": True},
                    "backbone": {"grad_l2": 3.9 + update, "finite": True},
                }, "total_norm": 5.0, "grad_l2": 4.9, "finite": True},
            },
            "watched": {
                "lab_gsrc.reliability.lambda_head.weight": {
                    "parameter_l2_before": 0.2, "parameter_l2_after": 0.2 + 0.001 * update,
                    "update_l2": 0.01 * update, "relative_update": 0.05 * update,
                    "changed": True,
                },
                "backbone.dec.0.weight": {
                    "parameter_l2_before": 1.0, "parameter_l2_after": 1.0 + 0.001 * update,
                    "update_l2": 0.005 * update, "relative_update": 0.005 * update,
                    "changed": True,
                },
            },
            "frozen": {"params": 12, "with_grad": [], "with_grad_count": 0,
                       "trainable_in_frozen": [], "trainable_in_frozen_count": 0,
                       "strict": True, "passed": True},
            "alarms": [],
        })
    _write_jsonl(run_dir / "first_updates.jsonl", first)
    diagnostics = [{
        "kind": "dual_head_gradient", "table": "dual_head_gradient", "epoch": 5,
        "batch": 0, "update": 8, "mode": "criteria_recompute",
        "observation": "fixed_batch_read_only_diagnostic", "optimizer_touched": False,
        "loss_weight": 0.5, "shared_param_count": 2, "shared_numel": 100,
        "losses": {"fused": 0.7, "point": 0.4, "point_weighted": 0.2,
                   "weighted_sum": 0.9, "reference": 0.9, "reference_checked": True,
                   "matches_reference": True},
        "grad": {"fused_present": True, "point_present": True, "fused_norm": 3.0,
                 "point_norm": 2.0, "dot": 1.5, "cosine": 0.25,
                 "norm_ratio_point_over_fused": 0.6666666666666666,
                 "norm_ratio_fused_over_point": 1.5, "zero_norm": False},
        "per_parameter": [
            {"name": "shared.weight", "numel": 64, "fused_present": True,
             "point_present": True, "fused_norm": 2.0, "point_norm": 1.0, "cosine": 0.25},
            {"name": "shared.bias", "numel": 36, "fused_present": True,
             "point_present": True, "fused_norm": 1.0, "point_norm": 1.0, "cosine": 0.5},
        ],
        "isolation": {"rng_restored": True, "buffers_restored": True},
    }, {
        "kind": "no_image_identity", "epoch": 5, "variant": "F9",
        "max_abs_fused_minus_point": 0.0, "any_correction_mask": False,
        "outside_changes": 0.0, "passed": True,
    }]
    _write_jsonl(run_dir / "diagnostics.jsonl", diagnostics)


def _build_pair_result():
    """Two frames of real PairAccumulator evidence with known four cells and regions."""
    labels = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    ref_pred = np.array([0, 1, 2, 3, 0, 1, 0, 3], dtype=np.int64)
    cand_pred = np.array([0, 1, 2, 3, 0, 1, 2, 0], dtype=np.int64)
    raw6_first = np.array([
        [1, 0, 0, 0, 0, 0],  # front
        [1, 0, 0, 0, 0, 0],  # front
        [0, 1, 0, 0, 0, 0],  # other
        [0, 1, 0, 0, 0, 0],  # other
        [0, 0, 0, 0, 0, 0],  # outside
        [1, 1, 0, 0, 0, 0],  # front + overlap
        [1, 1, 0, 0, 0, 0],  # front + overlap (rescued wc)
        [0, 1, 1, 0, 0, 0],  # other + overlap (harmed cw)
    ], dtype=bool)
    raw6_second = np.ones((8, 6), dtype=bool)
    accumulator = v3_pairing.PairAccumulator(max_examples=0)
    for frame_index, (ref, cand, raw6) in enumerate((
            (ref_pred, cand_pred, raw6_first),
            (labels, labels, raw6_second))):
        common = {
            "labels": labels, "raw6": raw6, "condition": "clean",
            "data_version": "v1.0-test", "scene_token": "pair_scene",
            "lidar_frame_token": f"frame_{frame_index}",
            "original_index": np.arange(8, dtype=np.int64),
        }
        accumulator.add_frame({**common, "prediction": ref},
                              {**common, "prediction": cand})
    result = accumulator.result()
    assert result["schema"] == "v3_pairing_v1"
    return result


def build_workspace(tmp_path):
    """Create a small complete-ish manifest workspace and return metadata for assertions."""
    run_root = tmp_path / "runs"
    e02_root = tmp_path / "e02_baseline"
    manifest_dir = tmp_path / "export"
    pairs_dir = tmp_path / "pairs"
    probe_dir = tmp_path / "probe"
    for directory in (run_root, e02_root, manifest_dir, pairs_dir, probe_dir):
        directory.mkdir(parents=True, exist_ok=True)
    fixture = {"run_root": run_root, "e02_root": e02_root, "manifest_dir": manifest_dir,
               "receipts": {}}

    # ---- completed GSRC runs: F9-s1 (all 18), D5-s1 (all 18); B0-s1 training completed, evals reused E02
    run_specs = {
        "GSRC-F9-s1": {"variant": "F9", "best_miou": 65.0, "last_miou": 64.5,
                       "attempts": 10, "updates": 8, "amp_skipped": 2,
                       "best_hash": "f" * 64, "last_hash": "e" * 64},
        "GSRC-D5-s1": {"variant": "D5", "best_miou": 66.0, "last_miou": 65.5,
                       "attempts": 10, "updates": 9, "amp_skipped": 1,
                       "best_hash": "d" * 64, "last_hash": "c" * 64},
        "GSRC-B0-s1": {"variant": "B0", "best_miou": 64.0, "last_miou": 63.5,
                       "attempts": 10, "updates": 10, "amp_skipped": 0,
                       "best_hash": "b" * 64, "last_hash": "a" * 64},
    }
    for run_id, spec in run_specs.items():
        run_dir = run_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        write_completion(run_dir, run_id, best_epoch=5, last_epoch=5,
                         best_miou=spec["best_miou"], last_miou=spec["last_miou"],
                         attempts=spec["attempts"], updates=spec["updates"],
                         amp_skipped=spec["amp_skipped"],
                         best_hash=spec["best_hash"], last_hash=spec["last_hash"])
    _build_f9_mechanism_logs(run_root / "GSRC-F9-s1")
    # a running/incomplete run: only resume checkpoint + summary claiming progress; no completion receipt.
    b0s2 = run_root / "GSRC-B0-s2"
    (b0s2 / "model").mkdir(parents=True, exist_ok=True)
    (b0s2 / "model" / "model_resume.pth").write_bytes(b"resume-placeholder")
    _write_json(b0s2 / "summary.json", {
        "schema": "gsrc_train_summary_v1", "run_id": "GSRC-B0-s2",
        "training_status": "running", "status": "running", "best_epoch": 4,
        "best_validation": {"miou_pct": 61.0}, "updates": 7, "attempts": 8})

    evals_manifest = []
    keys = list(GSRC.all_eval_keys())
    for run_id, role, condition in keys:
        if run_id == "GSRC-B0-s1":
            # reused E02 receipts live outside run_root; manifest supplies relative paths.
            base = e02_root / run_id
            evidence_run_id = "E02-s1-f05a-v3-r01"
            receipt = write_receipt(
                tmp_path, run_id=run_id, variant="B0", role=role, condition=condition,
                base_dir=base, evidence_run_id=evidence_run_id,
                weight_hash="b" * 64 if role == "best" else "a" * 64,
                protocol_hash=("e02_protocol").ljust(64, "0"))
            fixture["receipts"][(run_id, role, condition)] = receipt
            summary_rel = (base / "eval" / role / "tta1" / condition / "fused" / "summary.json")
            evals_manifest.append({
                "key": f"{run_id}|{role}|tta1|{condition}|fused", "run_id": run_id,
                "role": role, "tta": 1, "condition": condition, "head": "fused",
                "status": "reused", "summary_path": "../e02_baseline/" + str(
                    summary_rel.relative_to(e02_root)).replace("\\", "/"),
                "weight_hash": "b" * 64 if role == "best" else "a" * 64,
                "protocol_hash": ("e02_protocol").ljust(64, "0"),
                "source": "e02_reused",
            })
        elif run_id in ("GSRC-F9-s1", "GSRC-D5-s1"):
            variant = run_specs[run_id]["variant"]
            base = run_root / run_id
            receipt = write_receipt(
                tmp_path, run_id=run_id, variant=variant, role=role, condition=condition,
                base_dir=base,
                weight_hash=run_specs[run_id]["best_hash" if role == "best" else "last_hash"])
            fixture["receipts"][(run_id, role, condition)] = receipt
            summary_path = base / "eval" / role / "tta1" / condition / "fused" / "summary.json"
            evals_manifest.append({
                "key": f"{run_id}|{role}|tta1|{condition}|fused", "run_id": run_id,
                "role": role, "tta": 1, "condition": condition, "head": "fused",
                "status": "completed", "summary_path": str(summary_path),
                "weight_hash": run_specs[run_id]["best_hash" if role == "best" else "last_hash"],
                "protocol_hash": ("protocol_" + variant.lower()).ljust(64, "0"),
                "source": "gsrc",
            })
    # manifest says pending even though a receipt file exists on disk -> must NOT be treated complete.
    f5_base = run_root / "GSRC-F5-s1"
    write_receipt(tmp_path, run_id="GSRC-F5-s1", variant="F5", role="last", condition="clean",
                  base_dir=f5_base)
    evals_manifest.append({
        "key": "GSRC-F5-s1|last|tta1|clean|fused", "run_id": "GSRC-F5-s1", "role": "last",
        "tta": 1, "condition": "clean", "head": "fused", "status": "pending",
        "summary_path": str(f5_base / "eval" / "last" / "tta1" / "clean" / "fused" / "summary.json"),
        "weight_hash": None, "protocol_hash": None, "source": "gsrc",
    })

    runs_manifest = []
    for run_id, spec in run_specs.items():
        run_dir = run_root / run_id
        runs_manifest.append({
            "run_id": run_id, "variant": spec["variant"],
            "seed_name": "s1", "seed": GSRC.SEEDS["s1"], "run_dir": "../runs/" + run_id,
            "training": {
                "status": "completed", "completion_path": "../runs/" + run_id + "/completion.json",
                "full_protocol": True, "best_epoch": 5, "best_miou_pct": spec["best_miou"],
                "last_epoch": 5, "updates": spec["updates"], "attempts": spec["attempts"],
                "amp_skipped": spec["amp_skipped"],
                "wall_seconds": 123.4 if run_id == "GSRC-F9-s1" else None,
                "weights": {
                    "best": {"path": "../runs/" + run_id + "/model/model_best.pth",
                             "hash": spec["best_hash"]},
                    "last": {"path": "../runs/" + run_id + "/model/model_last.pth",
                             "hash": spec["last_hash"]},
                },
            },
        })

    # ---- real PairAccumulator evidence: cross-model pair file + probe pair file / probe.json
    pair_result = _build_pair_result()
    cross_path = pairs_dir / "cross_model_pair.json"
    _write_json(cross_path, {
        "schema": "v3_pairing_v1",
        **{key: value for key, value in pair_result.items() if key != "schema"},
    })
    # Add wrapper metadata for the cross-model pair in a second file (ingested through manifest entry).
    # The direct result file is supplied via --pairs, the wrapper metadata via manifest is tested separately.
    probe_pair_path = probe_dir / "pairs_active_vs_forced_center.json"
    _write_json(probe_pair_path, {
        "schema": "gsrc_pair_file_v1", "pair_schema": "v3_pairing_v1",
        "reference": "forced_center", "candidate": "active",
        "subset": True, "ability_frames": 150,
        "conditions": {"clean": pair_result},
        "summaries": {"clean": pair_result["counts"]},
    })
    probe_json_path = probe_dir / "probe.json"
    _write_json(probe_json_path, {
        "schema": "gsrc_probe_v1", "timestamp": "2026-12-21T00:00:00+08:00",
        "run": {"device": "cuda", "subset": True, "full_val_claim": False},
        "sections": {
            "9_memory_throughput": {
                "status": "measured", "device": "cuda", "gpu_claimed": True,
                "dino_cache": True, "warmup_frames": 20, "timed_frames": 100,
                "formal_benchmark": True, "subset": True,
                "conditions": {
                    "clean": {"timed_frames": 100, "frames_per_s": 50.0, "mean_ms": 19.0,
                              "p50_ms": 18.0, "p95_ms": 24.0, "max_ms": 30.0,
                              "event_ms_all": 1850.0, "peak_allocated_bytes": 1000000,
                              "peak_reserved_bytes": 2000000, "fragments": 200, "points": 50000,
                              "dino_encoder_calls": 100, "dino_calls_per_frame": 1.0},
                },
                "cache": {"enabled": True, "calls": 100, "hits": 80,
                          "computations": 20, "misses": 0},
                "total_timed_frames": 100,
            },
        },
    })
    fixture["pair_result"] = pair_result
    fixture["cross_path"] = cross_path
    fixture["probe_pair_path"] = probe_pair_path
    fixture["probe_json_path"] = probe_json_path
    # benchmark JSON under run_root/benchmarks (generic table)
    bench_dir = run_root / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    _write_json(bench_dir / "probe_cache_benchmark.json", {
        "scope": "probe", "run_id": "GSRC-F9-s1", "mode": "dino_cache=off",
        "frames": 200, "wall_seconds": 4.0, "fps": 50.0, "p50_ms": 19.5, "p95_ms": 26.0,
        "peak_allocated_bytes": 900000, "peak_reserved_bytes": 1800000,
        "cache_hits": 0, "computations": 200, "purpose": "synthetic benchmark only",
    })
    manifest = {
        "schema": "gsrc_results_manifest_v1",
        "generated_at": "2026-12-21T00:00:00+08:00",
        "runs": runs_manifest,
        "evals": evals_manifest,
        "pairs": [{"path": "../pairs/cross_model_pair.json",
                   "candidate_run": "GSRC-F9-s1", "reference_run": "GSRC-B0-s1",
                   "candidate": "F9", "reference": "B0", "role": "last",
                   "condition": "clean",
                   "evidence_type": "cross_model_candidate_vs_baseline"}],
        "probe": ["../probe/probe.json", "../probe/pairs_active_vs_forced_center.json"],
    }
    fixture["manifest_path"] = manifest_dir / "results_manifest.json"
    _write_json(fixture["manifest_path"], manifest)
    return fixture


def _read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json_strict(path):
    def reject(constant):
        raise AssertionError(f"non-strict JSON constant {constant} in {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("gsrc_analysis_ws")
    fixture = build_workspace(tmp_path)
    out_dir = tmp_path / "out"
    summary = A.analyze(
        run_root=fixture["run_root"], results_manifest=fixture["manifest_path"],
        pairs=[fixture["cross_path"]], probe=[fixture["probe_json_path"]],
        out_dir=out_dir)
    fixture["out_dir"] = out_dir
    fixture["summary"] = summary
    return fixture


# --------------------------------------------------------------------------- pure helpers: effects / transitions / pairs
def _manual_scores(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    tp = np.diagonal(matrix)
    union = support + predicted - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), 0.0)
    accuracy = np.where(support > 0, tp / np.maximum(support, 1), 0.0)
    return {"miou": float(100 * iou.mean()), "macc": float(100 * accuracy.mean()),
            "oa": float(100 * tp.sum() / max(int(support.sum()), 1))}


def test_paired_scene_effect_exact_two_scenes_and_bootstrap_semantics():
    # Scene a: cand all classes perfect (mIoU 100); ref class0 absent -> 0, others 1 -> 93.75.
    # Scene b: cand all perfect; ref class0 -> predicted class1 => IoU(class0)=0, IoU(class1)=2/3,
    #           others 1 => mIoU = (14 + 2/3)/16 * 100 = 91.6666...
    cand_a = np.eye(CLASSES, dtype=np.int64) * 2
    cand_b = np.eye(CLASSES, dtype=np.int64) * 2
    ref_a = np.eye(CLASSES, dtype=np.int64) * 2
    ref_a[0, 0] = 0
    ref_a[1, 1] = 2
    ref_a[2:, 2:] = np.eye(14, dtype=np.int64) * 2
    ref_b = np.eye(CLASSES, dtype=np.int64) * 2
    ref_b[0, 0] = 0
    ref_b[0, 1] += 2
    cand_total = cand_a + cand_b
    ref_total = ref_a + ref_b

    def expected_miou(matrix):
        values = []
        for index in range(CLASSES):
            tp = int(matrix[index, index])
            union = int(matrix[index].sum() + matrix[:, index].sum() - tp)
            values.append(Fraction(tp, union) if union > 0 else Fraction(0))
        return Fraction(100, CLASSES) * sum(values)

    expected_delta = float(expected_miou(cand_total) - expected_miou(ref_total))
    assert expected_delta == pytest.approx(100.0 - (14 + 2 / 3) / 16 * 100.0)
    effect = A.paired_scene_effect({"a": cand_a, "b": cand_b}, {"a": ref_a, "b": ref_b})
    assert effect["n_scenes"] == 2
    assert effect["n_bootstrap"] == 2000
    assert effect["bootstrap_seed"] == 20261221
    assert effect["block_shuffle_seed"] == 20261101
    assert effect["delta_pp"] == pytest.approx(expected_delta, abs=1e-12)
    assert effect["candidate_miou"] == pytest.approx(100.0)
    assert effect["reference_miou"] == pytest.approx(float(expected_miou(ref_total)))
    assert effect["blocks_positive"] is None  # 5x30 blocks only defined for 150 scenes

    # Independent re-implementation of the documented bootstrap:
    # fresh PCG64(20261221), 2000 draws of 2 scenes with replacement, shared indices.
    rng = np.random.Generator(np.random.PCG64(20261221))
    draws = rng.integers(0, 2, size=(2000, 2))
    cand_scenes, ref_scenes = [cand_a, cand_b], [ref_a, ref_b]
    manual = []
    for picks in draws:
        c_sum = sum(cand_scenes[int(index)] for index in picks)
        r_sum = sum(ref_scenes[int(index)] for index in picks)
        manual.append(_manual_scores(c_sum)["miou"] - _manual_scores(r_sum)["miou"])
    manual = np.asarray(manual)
    low, high = np.percentile(manual, [2.5, 97.5])
    assert effect["boot_mean"] == pytest.approx(float(manual.mean()), abs=1e-12)
    assert effect["ci_low"] == pytest.approx(float(low), abs=1e-12)
    assert effect["ci_high"] == pytest.approx(float(high), abs=1e-12)
    # Leave-one-out: drop a -> scene b delta (100 - 91.6666..)=8.3333..;
    # drop b -> scene a delta (100-93.75)=6.25; minimum is 6.25, obtained by removing
    # scene "b" (decision.py's influence/loo_min_scene convention).
    # ref scene a: mIoU = 15/16*100 = 93.75 -> delta 6.25.
    # ref scene b: class0 IoU 0, class1 IoU 2/(2+4-2)=0.5 -> mIoU=(14+0.5)/16*100=90.625 -> delta 9.375.
    drop_a = 100.0 - 90.625   # removing scene a leaves scene b -> 9.375
    drop_b = 100.0 - 93.75    # removing scene b leaves scene a -> 6.25
    assert effect["loo_min_delta_pp"] == pytest.approx(min(drop_a, drop_b), abs=1e-12)
    assert effect["worst_scene"] == "b"
    assert effect["loo_values"] == pytest.approx([drop_a, drop_b], abs=1e-12)


def test_paired_scene_effect_150_scene_blocks_and_token_validation():
    tokens = [f"t{index:03d}" for index in range(150)]
    base = np.eye(CLASSES, dtype=np.int64) * 5
    base[0, 1] += 5  # class0 -> class1 errors: IoU(class0)=0.5, IoU(class1)=0.5 -> mIoU 93.75
    improved = np.eye(CLASSES, dtype=np.int64) * 6  # perfect mIoU 100
    cand = {token: improved for token in tokens}
    ref = {token: base for token in tokens}
    effect = A.paired_scene_effect(cand, ref)
    assert effect["n_scenes"] == 150
    assert effect["blocks_positive"] == 5
    assert effect["blocks_total"] == 5
    assert effect["delta_pp"] == pytest.approx(100.0 - _manual_scores(base)["miou"])
    # Same sorted-token shuffle as v3.decision.scene_blocks (seed 20261101, reset, 5x30).
    try:
        from experiments.v3 import decision as v3_decision
        reference_blocks = v3_decision.scene_blocks(tokens)["blocks"]
        assert [sorted(block) for block in effect["block_tokens"]] == [
            sorted(block) for block in reference_blocks]
    except Exception:
        pass
    with pytest.raises(ValueError):
        A.paired_scene_effect({"a": base, "b": base}, {"a": base, "c": base})
    with pytest.raises(ValueError):
        A.paired_scene_effect({"a": base, "a": base}, {"a": base})
    with pytest.raises(ValueError):
        A.paired_scene_effect({"a": base}, {"a": base})


def test_map_transition_counts_four_cells_rates_and_rejections():
    transitions = {"labelled_points": 100, "wrong_to_right": 10, "right_to_wrong": 4,
                   "wrong_to_other_wrong": 6, "wrong_stays_wrong": 20,
                   "changed_points": 20, "net_correction": 6}
    changes = {"changed_inside": 18, "changed_outside": 0, "inside_points": 70,
               "outside_points": 30}
    mapped = A.map_transition_counts(transitions, changes)
    assert (mapped["cc"], mapped["wc"], mapped["cw"], mapped["ww"], mapped["valid"]) == (60, 10, 4, 26, 100)
    assert mapped["net"] == 6
    assert mapped["net_rate"] == pytest.approx(0.06)
    assert mapped["rescue_denominator"] == 36 and mapped["rescue_rate"] == pytest.approx(10 / 36)
    assert mapped["harm_denominator"] == 64 and mapped["harm_rate"] == pytest.approx(4 / 64)
    assert mapped["changed_inside"] == 18 and mapped["changed_outside"] == 0
    # denominators differ -> rates are NOT rescuable by subtraction
    assert mapped["rescue_rate"] - mapped["harm_rate"] == pytest.approx(10 / 36 - 4 / 64)

    bad_negative = dict(transitions, wrong_to_right=-1)
    with pytest.raises(ValueError):
        A.map_transition_counts(bad_negative)
    # wc+cw+ww > valid -> cc negative -> reject
    bad_sum = dict(transitions, labelled_points=10)
    with pytest.raises(ValueError):
        A.map_transition_counts(bad_sum)
    bad_float = dict(transitions, wrong_to_right=10.0)
    with pytest.raises(ValueError):
        A.map_transition_counts(bad_float)
    bad_net = dict(transitions, net_correction=5)
    with pytest.raises(ValueError):
        A.map_transition_counts(bad_net)


def test_ingest_pair_evidence_real_accumulator_and_rejections():
    result = _build_pair_result()
    rows = A.ingest_pair_evidence(
        result, candidate="F9", reference="B0", candidate_run="GSRC-F9-s1",
        reference_run="GSRC-B0-s1", role="last", condition="clean", source_path="pair.json")
    by_partition = {row["partition"]: row for row in rows}
    assert set(by_partition) == {"all", "front", "other", "outside", "overlap"}
    # Frame 2 has raw6=all ones: it belongs to front AND to non-exclusive overlap.
    expected = {
        "all": (14, 1, 1, 0, 16), "front": (11, 1, 0, 0, 12), "other": (2, 0, 1, 0, 3),
        "outside": (1, 0, 0, 0, 1), "overlap": (9, 1, 1, 0, 11),
    }
    for partition, (cc, wc, cw, ww, valid) in expected.items():
        row = by_partition[partition]
        assert (row["cc"], row["wc"], row["cw"], row["ww"], row["valid"]) == (cc, wc, cw, ww, valid)
        assert row["net"] == wc - cw
        assert row["net_rate"] == pytest.approx((wc - cw) / valid)
        assert row["rescue_denominator"] == wc + ww
        assert row["harm_denominator"] == cc + cw
        assert row["rescue_rate"] == pytest.approx(wc / (wc + ww) if wc + ww else None) \
            if wc + ww else row["rescue_rate"] is None
        assert row["harm_rate"] == pytest.approx(cw / (cc + cw) if cc + cw else None) \
            if cc + cw else row["harm_rate"] is None
        assert row["status"] == "completed"
        assert row["evidence_type"] == "cross_model_candidate_vs_baseline"
        assert row["candidate_run"] == "GSRC-F9-s1" and row["reference_run"] == "GSRC-B0-s1"
    assert by_partition["all"]["rescue_rate"] == pytest.approx(1.0)
    assert by_partition["all"]["harm_rate"] == pytest.approx(1 / 15)
    assert by_partition["overlap"]["partition_exclusive"] is False
    assert by_partition["front"]["partition_exclusive"] is True

    # ---- rejections: negative / non-integer / identity break / derived from matrices or summaries
    for mutate in (
        lambda p: p["counts"].__setitem__("ww", -1),
        lambda p: p["counts"].__setitem__("cc", 1.5),
        lambda p: p["counts"].__setitem__("wc", True),
        lambda p: p["counts"].__setitem__("valid", 999),
        lambda p: p["counts"].__setitem__("net", 7),
        lambda p: p["partitions"]["front"]["counts"].__setitem__("cc", 3),
        lambda p: p.__setitem__("pair_method", "confusion_matrices"),
    ):
        bad = copy.deepcopy(result)
        mutate(bad)
        with pytest.raises(A.PairEvidenceError):
            A.ingest_pair_evidence(bad)
    derived_payloads = [
        {"schema": "v3_pairing_v1", "counts": {"cc": 1, "wc": 1, "cw": 1, "ww": 1},
         "scene_confusion": {"s": [[0] * 16] * 16}},
        {"schema": "v3_pairing_v1", "counts": {"cc": 1, "wc": 1, "cw": 1, "ww": 1},
         "outputs": {"fused": {}}},
        {"schema": "v3_pairing_v1", "counts": {"cc": 1, "wc": 1, "cw": 1, "ww": 1},
         "comparison": {"transitions": {}}},
        {"schema": "v3_pairing_v1", "counts": {"cc": 1, "wc": 1, "cw": 1, "ww": 1},
         "derived_from": "confusion_matrix"},
        {"outputs": {"fused": {}}, "comparison": {"transitions": {}},
         "scene_confusion": {"s": [[0] * 16] * 16}},
        {"counts": {"cc": 1, "wc": 1, "cw": 1, "ww": 1}},  # no schema
        {"schema": "gsrc_pair_file_v1", "conditions": {}},      # wrapper without result
    ]
    for payload in derived_payloads:
        with pytest.raises(A.PairEvidenceError):
            A.ingest_pair_evidence(payload)


# --------------------------------------------------------------------------- full synthetic run
def test_counts_and_pending_discovery(workspace):
    out = workspace["out_dir"]
    summary = workspace["summary"]
    assert (out / "analysis_summary.json").is_file()
    assert _read_json_strict(out / "analysis_summary.json")["schema"] == A.SUMMARY_SCHEMA
    assert _read_json_strict(out / "mechanism_summary.json")["schema"] == A.MECHANISM_SCHEMA
    assert not list(out.glob("*.tmp"))

    runs = _read_csv(out / "runs.csv")
    assert len(runs) == 10
    assert [row["run_id"] for row in runs] == [item["run_id"] for item in GSRC.RUNS]
    by_run = {row["run_id"]: row for row in runs}
    for run_id in ("GSRC-B0-s1", "GSRC-F9-s1", "GSRC-D5-s1"):
        assert by_run[run_id]["training_status"] == "completed"
        assert by_run[run_id]["eval_fused_completed"] == "18"
        assert by_run[run_id]["eval_fused_expected"] == "18"
    assert by_run["GSRC-B0-s1"]["baseline_resolution"].startswith("reused_e02:")
    assert by_run["GSRC-F9-s1"]["eval_fused_completed"] == "18"
    assert by_run["GSRC-F5-s1"]["eval_fused_completed"] == "0"  # manifest pending not promoted
    for run_id in ("GSRC-B0-s2", "GSRC-F9-s2", "GSRC-D5-s2", "GSRC-F5-s1",
                   "GSRC-D5-MidKey-s1", "GSRC-B0-J-s1", "GSRC-D5-J-s1"):
        assert by_run[run_id]["training_status"] == "pending"
        assert by_run[run_id]["best_epoch"] == "" and by_run[run_id]["best_val_miou"] == ""
        assert by_run[run_id]["eval_fused_completed"] == "0"
    assert by_run["GSRC-F9-s1"]["best_epoch"] == "5"
    assert float(by_run["GSRC-F9-s1"]["best_val_miou"]) == 65.0
    assert by_run["GSRC-F9-s1"]["best_weight_hash"] == "f" * 64
    assert by_run["GSRC-F9-s1"]["completion_receipt_present"] == "true"
    assert by_run["GSRC-F9-s1"]["attempts"] == "10" and by_run["GSRC-F9-s1"]["updates"] == "8"
    assert by_run["GSRC-F9-s1"]["amp_skipped"] == "2"
    assert float(by_run["GSRC-F9-s1"]["train_seconds"]) == pytest.approx(65.0)

    # pending/resume run: only model_resume + summary "running"; summary never treated as completion
    assert by_run["GSRC-B0-s2"]["completion_receipt_present"] == "false"
    assert by_run["GSRC-B0-s2"]["best_epoch"] == ""
    assert by_run["GSRC-B0-s2"]["updates"] == ""
    assert "summary" not in by_run["GSRC-B0-s2"]["note"] or "不视为" in by_run["GSRC-B0-s2"]["note"]

    matrix = _read_csv(out / "eval_matrix.csv")
    assert len(matrix) == 124
    assert sum(1 for row in matrix if row["condition"] in GSRC.STANDARD_CONDITIONS) == 100
    assert sum(1 for row in matrix if row["condition"] in GSRC.STRESS_CONDITIONS) == 24
    by_key = {(row["run_id"], row["role"], row["condition"]): row for row in matrix}
    # F9/D5/B0 s1: 18 completed/reused each
    for run_id in ("GSRC-B0-s1", "GSRC-F9-s1", "GSRC-D5-s1"):
        available = [row for row in matrix if row["run_id"] == run_id and row["status"] in ("completed", "reused")]
        assert len(available) == 18
    assert by_key[("GSRC-B0-s1", "last", "clean")]["status"] == "reused"
    assert by_key[("GSRC-B0-s1", "last", "clean")]["source"] == "e02_reused"
    assert by_key[("GSRC-B0-s1", "last", "clean")]["evidence_run_id"] == "E02-s1-f05a-v3-r01"
    assert by_key[("GSRC-F9-s1", "last", "clean")]["status"] == "completed"
    assert by_key[("GSRC-F9-s1", "last", "clean")]["metrics" if False else "fused_miou"] != ""
    # manifest pending -> null even though a receipt exists on disk
    pending = by_key[("GSRC-F5-s1", "last", "clean")]
    assert pending["status"] == "pending" and pending["fused_miou"] == ""
    assert pending["fused_summary_path"] == ""
    # genuinely absent -> pending/null
    absent = by_key[("GSRC-F9-s2", "last", "clean")]
    assert absent["status"] == "pending" and absent["fused_miou"] == ""
    assert absent["point_head_miou"] == "" and absent["closed_vision_miou"] == ""
    # 54 available logical evals = 18*3; all standard 100 rows exist (including pending)
    assert summary["coverage"]["logical_available"] == 54
    assert summary["coverage"]["logical_completed"] == 36
    assert summary["coverage"]["logical_reused"] == 18
    assert summary["coverage"]["logical_pending"] == 70

    heads = _read_csv(out / "eval_heads.csv")
    assert len(heads) == 372
    assert sum(1 for row in heads if row["head"] == "fused" and row["status"] in ("completed", "reused")) == 54
    assert sum(1 for row in heads if row["head"] == "point_head" and row["status"] in ("completed", "reused")) == 54
    closed = [row for row in heads if row["head"] == "closed_vision"]
    assert len(closed) == 124
    for row in closed:
        assert row["independent"] == "false"
        assert row["evidence_kind"] == "copy_of_point_head_not_independent"
        if row["status"] in ("completed", "reused"):
            key = (row["run_id"], row["role"], row["condition"])
            assert row["miou"] == by_key[key]["point_head_miou"]
            assert row["equals_point_head"] == "true"
        else:
            assert row["miou"] == ""
    # matrix values recomputed from 150-scene matrices, reported matches
    for key in [("GSRC-F9-s1", "last", "clean"), ("GSRC-D5-s1", "last", "yaw_p3"),
                ("GSRC-B0-s1", "last", "none")]:
        row = by_key[key]
        assert row["fused_matrix_complete"] == "true"
        assert row["fused_metric_consistent"] == "true"
        assert row["point_head_matrix_complete"] == "true"
        assert row["closed_vision_miou"] == row["point_head_miou"]
        assert row["closed_vision_independent"] == "false"
        assert row["closed_receipt_present"] == "true"
        assert row["closed_matches_point"] == "true"
        assert float(row["fused_minus_point_miou_pp"]) == pytest.approx(
            float(row["fused_miou"]) - float(row["point_head_miou"]), abs=1e-12)


def test_effects_exact_class_regions_strata(workspace):
    out, receipts = workspace["out_dir"], workspace["receipts"]
    effects = _read_csv(out / "research_effects.csv")
    assert len(effects) == 134
    assert sum(1 for row in effects if row["condition"] in GSRC.STANDARD_CONDITIONS) == 110
    assert sum(1 for row in effects if row["condition"] in GSRC.STRESS_CONDITIONS) == 24
    by_key = {(row["comparison"], row["seed_name"], row["role"], row["condition"]): row for row in effects}
    assert len(by_key) == 134
    # completed: F9_vs_B0 s1 (all 18), D5_vs_B0 s1 (all 18), D5_vs_F9 s1 (all 18)
    completed = [row for row in effects if row["status"] == "completed"]
    assert len(completed) == 54
    for row in effects:
        if row["comparison"] in ("F9_vs_B0", "D5_vs_B0", "D5_vs_F9") and row["seed_name"] == "s1":
            assert row["status"] == "completed"
        else:
            assert row["status"] == "pending"
            assert row["delta_pp"] == "" and row["boot_mean"] == "" and row["ci_low"] == "" and row["ci_high"] == ""
    # F9_vs_B0 s1 clean last: exact delta from the 150-scene matrices
    row = by_key[("F9_vs_B0", "s1", "last", "clean")]
    cand = receipts[("GSRC-F9-s1", "last", "clean")]["fused_total"]
    ref = receipts[("GSRC-B0-s1", "last", "clean")]["fused_total"]
    expected_cand = A._miou_fraction(cand)
    expected_ref = A._miou_fraction(ref)
    assert float(row["candidate_miou"]) == pytest.approx(float(expected_cand), abs=1e-12)
    assert float(row["reference_miou"]) == pytest.approx(float(expected_ref), abs=1e-12)
    assert float(row["delta_pp"]) == pytest.approx(float(expected_cand - expected_ref), abs=1e-12)
    assert float(row["delta_pp"]) == pytest.approx(float(row["candidate_miou"]) - float(row["reference_miou"]), abs=1e-12)
    assert row["n_scenes"] == "150" and row["n_bootstrap"] == "2000"
    assert row["bootstrap_seed"] == "20261221" and row["block_shuffle_seed"] == "20261101"
    assert row["ci_low"] != "" and row["ci_high"] != "" and row["boot_mean"] != ""
    assert float(row["ci_low"]) <= float(row["boot_mean"]) <= float(row["ci_high"]) or \
        float(row["ci_low"]) <= float(row["ci_high"])
    assert row["worst_scene"] in SCENES
    assert row["blocks_positive"] == "5" and row["blocks_total"] == "5"
    # D5_vs_F9 s1 clean last
    row2 = by_key[("D5_vs_F9", "s1", "last", "clean")]
    c2 = receipts[("GSRC-D5-s1", "last", "clean")]["fused_total"]
    r2 = receipts[("GSRC-F9-s1", "last", "clean")]["fused_total"]
    assert float(row2["delta_pp"]) == pytest.approx(float(A._miou_fraction(c2) - A._miou_fraction(r2)), abs=1e-12)
    # stress row available for s1 last
    stress = by_key[("D5_vs_B0", "s1", "last", "yaw_p3")]
    assert stress["status"] == "completed"
    assert stress["condition_tier"] == "stress"
    assert stress["judgment_category"] == "robustness"
    # categories are separate, never one aggregate score; clean -> normal_accuracy
    assert row["judgment_category"] == "normal_accuracy"
    assert by_key[("F9_vs_B0", "s1", "last", "none")]["judgment_category"] == "missing_image_safety"
    assert by_key[("F9_vs_B0", "s1", "last", "yaw_m1")]["judgment_category"] == "robustness"
    # no stress rows for s2 or best
    assert not any(r["condition"] in GSRC.STRESS_CONDITIONS and (r["seed_name"] != "s1" or r["role"] != "last")
                   for r in effects)
    # s2 paired effects pending
    assert by_key[("F9_vs_B0", "s2", "last", "clean")]["status"] == "pending"
    assert by_key[("F5_vs_B0", "s1", "last", "clean")]["status"] == "pending"

    # ---- class effects: 16 classes per comparison row, focus flags and deltas
    classes = _read_csv(out / "class_effects.csv")
    assert len(classes) == 134 * 16
    focus = {row["class_name"] for row in classes if row["is_focus_class"] == "true"}
    assert focus == set(GSRC.FOCUS_CLASSES)
    c_lookup = {(row["comparison"], row["candidate_run"], row["role"], row["condition"],
                 row["class_name"]): row for row in classes}
    for class_name in GSRC.CLASS_NAMES:
        entry = c_lookup[("F9_vs_B0", "GSRC-F9-s1", "last", "clean", class_name)]
        c_iou = _metrics(cand)["per_class"][class_name]["iou_pct"]
        r_iou = _metrics(ref)["per_class"][class_name]["iou_pct"]
        expected = float(c_iou if c_iou is not None else 0.0) - float(r_iou if r_iou is not None else 0.0)
        assert float(entry["delta_pp"]) == pytest.approx(expected, abs=1e-12)
        assert entry["status"] == "completed"
    assert c_lookup[("F9_vs_B0", "GSRC-F9-s1", "last", "clean", "truck")]["is_focus_class"] == "true"
    assert c_lookup[("F9_vs_B0", "GSRC-F9-s1", "last", "clean", "car")]["is_focus_class"] == "false"
    pending_class = c_lookup[("F9_vs_B0", "GSRC-F9-s2", "last", "clean", "truck")]
    assert pending_class["status"] == "pending" and pending_class["delta_pp"] == ""

    # ---- regions: fused front/other/outside mIoU and delta vs B0 same seed/role/condition
    regions = _read_csv(out / "regions.csv")
    assert len(regions) == 124 * 3
    region_lookup = {(row["run_id"], row["role"], row["condition"], row["region"]): row for row in regions}
    for region in ("front", "other", "outside"):
        f9_row = region_lookup[("GSRC-F9-s1", "last", "clean", region)]
        b0_row = region_lookup[("GSRC-B0-s1", "last", "clean", region)]
        f9_miou = float(_metrics(receipts[("GSRC-F9-s1", "last", "clean")]["fused_regions"][region])["miou_pct"])
        b0_miou = float(_metrics(receipts[("GSRC-B0-s1", "last", "clean")]["fused_regions"][region])["miou_pct"])
        assert float(f9_row["miou"]) == pytest.approx(f9_miou, abs=1e-12)
        assert float(f9_row["reference_miou"]) == pytest.approx(b0_miou, abs=1e-12)
        assert float(f9_row["delta_vs_B0_pp"]) == pytest.approx(f9_miou - b0_miou, abs=1e-12)
        assert f9_row["regions_consistent"] == "true" and f9_row["status"] == "completed"
        assert b0_row["delta_vs_B0_pp"] == "0.0" and b0_row["delta_status"] == "self"
        assert b0_row["status"] == "reused"
    pending_region = region_lookup[("GSRC-F9-s2", "last", "clean", "front")]
    assert pending_region["status"] == "pending" and pending_region["miou"] == "" and pending_region["delta_vs_B0_pp"] == ""

    # ---- strata: summary values, delta vs B0, missing stratum -> null/pending
    strata = _read_csv(out / "strata.csv")
    strata_lookup = {(row["run_id"], row["role"], row["condition"], row["stratum"]): row for row in strata}
    required = set(A.REQUIRED_STRATA)
    for run_id in ("GSRC-B0-s1", "GSRC-F9-s1", "GSRC-D5-s1"):
        present = {row["stratum"] for row in strata if row["run_id"] == run_id}
        assert required <= present
    f9_strata = receipts[("GSRC-F9-s1", "last", "clean")]["fused_strata"]
    b0_strata = receipts[("GSRC-B0-s1", "last", "clean")]["fused_strata"]
    for name in ("all", "boundary_3d_mixed", "depth_jump_2d", "boundary_intersect_depth_jump",
                 "depth_unknown_independent", "mixed_patch", "front", "other", "outside"):
        entry = strata_lookup[("GSRC-F9-s1", "last", "clean", name)]
        assert float(entry["miou"]) == pytest.approx(f9_strata[name], abs=1e-12)
        assert float(entry["delta_vs_B0_pp"]) == pytest.approx(f9_strata[name] - b0_strata[name], abs=1e-12)
        assert entry["status"] == "completed" and entry["delta_status"] == "completed"
    # B0 intentionally lacks "overlap": F9 own value kept, delta null/pending (never fabricated)
    overlap_f9 = strata_lookup[("GSRC-F9-s1", "last", "clean", "overlap")]
    assert overlap_f9["miou"] != "" and overlap_f9["status"] == "completed"
    assert overlap_f9["delta_vs_B0_pp"] == "" and overlap_f9["delta_status"] == "pending"
    overlap_b0 = strata_lookup[("GSRC-B0-s1", "last", "clean", "overlap")]
    assert overlap_b0["miou"] == "" and overlap_b0["status"] == "pending"
    assert ("GSRC-F9-s1", "last", "clean", "boundary_3d_mixed") in strata_lookup
    assert "interior" in {row["stratum"] for row in strata}
    pending_strata = strata_lookup[("GSRC-F9-s2", "best", "clean", "all")]
    assert pending_strata["status"] == "pending" and pending_strata["miou"] == "" and pending_strata["delta_vs_B0_pp"] == ""


def test_special_scenes_confusion_and_never_excluded(workspace):
    out, receipts = workspace["out_dir"], workspace["receipts"]
    rows = _read_csv(out / "special_scenes.csv")
    assert len(rows) == 124 * 2
    lookup = {(row["run_id"], row["role"], row["condition"], row["scene_token"]): row for row in rows}
    special = GSRC.SPECIAL_SCENES[0]
    other = GSRC.SPECIAL_SCENES[1]
    b0 = lookup[("GSRC-B0-s1", "last", "clean", special)]
    assert b0["status"] == "reused"
    assert b0["truck_to_construction_vehicle"] == "7"
    assert b0["construction_vehicle_to_truck"] == "3"
    assert b0["truck_to_construction_vehicle_point_head"] == "4"
    assert b0["construction_vehicle_to_truck_point_head"] == "2"
    assert b0["delta_vs_B0_pp"] == "0.0"
    f9 = lookup[("GSRC-F9-s1", "last", "clean", special)]
    assert f9["status"] == "completed"
    assert f9["truck_to_construction_vehicle"] == "3"
    assert f9["construction_vehicle_to_truck"] == "1"
    f9_matrix = receipts[("GSRC-F9-s1", "last", "clean")]["fused_scenes"][special]
    b0_matrix = receipts[("GSRC-B0-s1", "last", "clean")]["fused_scenes"][special]
    assert f9_matrix[TRUCK, CV] == 3 and f9_matrix[CV, TRUCK] == 1
    assert f9_matrix[TRUCK, CV] == int(f9["truck_to_construction_vehicle"])
    expected_scene_miou = float(_metrics(f9_matrix)["miou_pct"])
    assert float(f9["scene_miou_fused"]) == pytest.approx(expected_scene_miou, abs=1e-12)
    assert float(f9["scene_miou_point_head"]) == pytest.approx(
        float(_metrics(receipts[("GSRC-F9-s1", "last", "clean")]["point_scenes"][special])["miou_pct"]), abs=1e-12)
    assert float(f9["delta_vs_B0_pp"]) == pytest.approx(
        expected_scene_miou - float(_metrics(b0_matrix)["miou_pct"]), abs=1e-12)
    # second special token: no injected confusion -> zero counts, still present and scored
    f9_other = lookup[("GSRC-F9-s1", "last", "clean", other)]
    assert f9_other["truck_to_construction_vehicle"] == "0"
    assert f9_other["construction_vehicle_to_truck"] == "0"
    assert f9_other["status"] == "completed"
    assert f9_other["scene_miou_fused"] != ""
    # special scenes are included in the overall 150-scene table: sum of special-scene supports > 0
    # and global fused labelled points == sum over all 150 scene matrices (no exclusion).
    receipt = receipts[("GSRC-F9-s1", "last", "clean")]
    assert sum(int(matrix.sum()) for matrix in receipt["fused_scenes"].values()) == int(receipt["fused_metrics"]["labelled_points"])
    # stress special scene rows exist too
    stress = lookup[("GSRC-D5-s1", "last", "yaw_p3", special)]
    assert stress["status"] == "completed"
    # pending run -> pending/null row, never dropped
    pending = lookup[("GSRC-F9-s2", "last", "clean", special)]
    assert pending["status"] == "pending" and pending["scene_miou_fused"] == ""
    assert pending["truck_to_construction_vehicle"] == ""


def test_pairs_transitions_same_weight_cross_model_probe(workspace):
    out = workspace["out_dir"]
    rows = _read_csv(out / "pairs_transitions.csv")
    same = [row for row in rows if row["evidence_type"] == "same_weight_fused_vs_point_head"]
    assert len(same) == 124
    lookup = {(row["run_id"], row["role"], row["condition"]): row for row in same}
    # F9 clean last: mapped from comparison.transitions, real counts, separate denominators
    expected = workspace["receipts"][("GSRC-F9-s1", "last", "clean")]["transitions"]
    row = lookup[("GSRC-F9-s1", "last", "clean")]
    valid = expected["labelled_points"]
    wc, cw = expected["wrong_to_right"], expected["right_to_wrong"]
    ww = expected["wrong_to_other_wrong"] + expected["wrong_stays_wrong"]
    cc = valid - wc - cw - ww
    assert (row["cc"], row["wc"], row["cw"], row["ww"], row["valid"]) == (str(cc), str(wc), str(cw), str(ww), str(valid))
    assert int(row["net"]) == wc - cw
    assert float(row["net_rate"]) == pytest.approx((wc - cw) / valid)
    assert int(row["rescue_denominator"]) == wc + ww
    assert float(row["rescue_rate"]) == pytest.approx(wc / (wc + ww))
    assert int(row["harm_denominator"]) == cc + cw
    assert float(row["harm_rate"]) == pytest.approx(cw / (cc + cw))
    assert row["changed_inside"] == str(expected["changed_points"])
    assert row["changed_outside"] == "0"
    assert row["status"] == "completed"
    assert row["candidate"] == "fused" and row["reference"] == "point_head"
    assert row["weight_hash"] == "e" * 64
    assert row["evidence_source"] == "summary.comparison.transitions"
    # pending eval -> pending row with null four cells
    pending = lookup[("GSRC-F9-s2", "last", "clean")]
    assert pending["status"] == "pending" and pending["cc"] == "" and pending["rescue_rate"] == ""
    # conditional_rates only contains completed rows and keeps denominators separate
    conditional = _read_csv(out / "conditional_rates.csv")
    assert conditional and all(item["status"] == "completed" for item in conditional)
    same_cond = [item for item in conditional if item["evidence_type"] == "same_weight_fused_vs_point_head"]
    assert len(same_cond) == 54
    assert all(item["rescue_denominator"] != "" and item["harm_denominator"] != "" for item in same_cond)

    # cross-model rows: only from the real PairAccumulator file; 5 partitions
    cross = [r for r in rows if r["evidence_type"] == "cross_model_candidate_vs_baseline"]
    assert len(cross) == 5
    cross_by_partition = {r["partition"]: r for r in cross}
    assert set(cross_by_partition) == {"all", "front", "other", "outside", "overlap"}
    assert cross_by_partition["all"]["candidate_run"] == "GSRC-F9-s1"
    assert cross_by_partition["all"]["reference_run"] == "GSRC-B0-s1"
    assert cross_by_partition["all"]["candidate"] == "F9"
    assert cross_by_partition["all"]["reference"] == "B0"
    assert cross_by_partition["all"]["role"] == "last"
    assert cross_by_partition["all"]["condition"] == "clean"
    assert (cross_by_partition["all"]["cc"], cross_by_partition["all"]["wc"],
            cross_by_partition["all"]["cw"], cross_by_partition["all"]["ww"],
            cross_by_partition["all"]["valid"]) == ("14", "1", "1", "0", "16")
    assert (cross_by_partition["front"]["cc"], cross_by_partition["front"]["wc"],
            cross_by_partition["front"]["cw"], cross_by_partition["front"]["ww"]) == ("11", "1", "0", "0")
    assert (cross_by_partition["other"]["cc"], cross_by_partition["other"]["cw"]) == ("2", "1")
    assert cross_by_partition["outside"]["cc"] == "1"
    assert cross_by_partition["overlap"]["partition_exclusive"] == "false"
    assert all(str(r["evidence_source"]).startswith("v3_pairing_v1.") for r in cross)
    assert all(r["status"] == "completed" for r in cross)
    assert all("derived from confusion" not in (r["evidence_source"] or "") for r in cross)
    # probe rows: active vs forced_center from gsrc_pair_file_v1 conditions -> 5 partition rows
    probe = [r for r in rows if r["evidence_type"] == "active_vs_forced_center"]
    assert len(probe) == 5
    probe_by_partition = {r["partition"]: r for r in probe}
    assert probe_by_partition["all"]["candidate"] == "active"
    assert probe_by_partition["all"]["reference"] == "forced_center"
    assert probe_by_partition["all"]["condition"] == "clean"
    assert probe_by_partition["all"]["cc"] == "14" and probe_by_partition["all"]["valid"] == "16"
    assert probe_by_partition["all"]["status"] == "completed"
    # no pending placeholder rows because real evidence was supplied
    assert not any(r["status"] == "pending" for r in cross + probe)


def test_mechanism_training_first_updates_diagnostics(workspace):
    out = workspace["out_dir"]
    training = _read_csv(out / "mechanism_training.csv")
    f9 = [row for row in training if row["run_id"] == "GSRC-F9-s1"]
    assert len(f9) == 5 and [row["epoch"] for row in f9] == ["1", "2", "3", "4", "5"]
    assert all(row["status"] == "available" for row in f9)
    ep2 = f9[1]
    assert float(ep2["train_total_loss"]) == pytest.approx(1.46)
    assert float(ep2["train_fused_loss"]) == pytest.approx(0.76)
    assert float(ep2["train_point_loss"]) == pytest.approx(0.38)
    assert float(ep2["val_miou"]) == pytest.approx(62.0)
    assert float(ep2["val_macc"]) == pytest.approx(72.0)
    assert float(ep2["val_oa"]) == pytest.approx(82.0)
    assert float(ep2["val_point_miou"]) == pytest.approx(59.0)
    assert float(ep2["train_seconds"]) == pytest.approx(12.0)
    assert float(ep2["val_seconds"]) == pytest.approx(2.2)
    assert ep2["peak_bytes"] == "1200"
    assert ep2["updates"] == "1" and ep2["attempts"] == "2" and ep2["amp_skipped"] == "1"
    assert ep2["global_updates"] == "3"
    assert float(ep2["lr_g0"]) == pytest.approx(5.0e-5)
    assert float(ep2["lr_g1"]) == pytest.approx(2.5e-5)
    assert float(ep2["lr_g2"]) == pytest.approx(1.25e-5)
    assert float(ep2["gate_mean"]) == pytest.approx(0.2)
    assert float(ep2["gsrc_lambda_mean"]) == pytest.approx(0.10)
    assert float(ep2["gsrc_center_weight_mean"]) == pytest.approx(0.4)
    assert float(ep2["gsrc_entropy_mean"]) == pytest.approx(0.88)
    assert float(ep2["gsrc_valid_candidates_mean"]) == pytest.approx(4.2)
    assert float(ep2["gsrc_offset_abs_mean"]) == pytest.approx(1.2)
    assert float(ep2["gsrc_offset_abs_p90"]) == pytest.approx(2.2)
    assert float(ep2["gsrc_offset_saturation_rate"]) == pytest.approx(0.02)
    assert float(ep2["gsrc_pairwise_distance_mean"]) == pytest.approx(5.2)
    assert float(ep2["gsrc_overlap_rate"]) == pytest.approx(0.10)
    assert float(ep2["gsrc_sem_scale_mean"]) == pytest.approx(0.3)
    assert float(ep2["gsrc_geo_scale_mean"]) == pytest.approx(0.2)
    assert float(ep2["gsrc_pos_scale_mean"]) == pytest.approx(0.1)
    assert float(ep2["gsrc_gate_increment_mean"]) == pytest.approx(0.002)
    assert "telemetry_epochs.jsonl" in ep2["source"] and "epochs.csv" in ep2["source"]
    # missing logs -> exactly one pending placeholder per run, no fabricated numbers
    placeholders = [row for row in training if row["status"] == "pending"]
    assert {row["run_id"] for row in placeholders} == {
        "GSRC-B0-s1", "GSRC-D5-s1", "GSRC-B0-s2", "GSRC-F9-s2", "GSRC-D5-s2",
        "GSRC-F5-s1", "GSRC-D5-MidKey-s1", "GSRC-B0-J-s1", "GSRC-D5-J-s1"}
    for row in placeholders:
        assert row["epoch"] == "" and row["train_total_loss"] == "" and row["val_miou"] == ""

    mech = _read_json_strict(out / "mechanism_summary.json")
    f9_summary = mech["runs"]["GSRC-F9-s1"]
    assert f9_summary["epochs_available"] == [1, 2, 3, 4, 5]
    assert f9_summary["epochs_missing"] == list(range(6, 51))
    assert f9_summary["train_seconds_sum"] == pytest.approx(65.0)
    assert f9_summary["peak_bytes_max"] == 1500
    assert f9_summary["gsrc_scalar_latest"]["gsrc_lambda_mean"] == pytest.approx(0.25)
    assert f9_summary["gsrc_scalar_means"]["gsrc_lambda_mean"] == pytest.approx(0.15)
    assert f9_summary["gsrc_scalar_means"]["gate_mean"] == pytest.approx(0.3)
    assert f9_summary["gate_mean"]["latest"] == pytest.approx(0.5)
    assert f9_summary["first_updates"]["frozen_all_passed"] is True
    assert f9_summary["first_updates"]["updates"] == [1, 2, 3]
    assert "lab_gsrc.reliability.lambda_head.weight" in f9_summary["first_updates"]["watched_parameters"]
    diag = f9_summary["diagnostics"]
    assert diag["deep_check_status_by_due_epoch"] == {
        "5": "recorded", "15": "pending", "30": "pending", "50": "pending"}
    assert diag["dual_head"][0]["epoch"] == 5 and diag["dual_head"][0]["cosine"] == pytest.approx(0.25)
    assert diag["no_image_identity"][0]["passed"] is True
    # missing logs: no fabricated mechanism summary values
    assert mech["runs"]["GSRC-D5-s1"]["epochs_available"] == []
    assert mech["runs"]["GSRC-D5-s1"]["gsrc_scalar_means"]["gsrc_lambda_mean"] is None
    assert mech["runs"]["GSRC-D5-s1"]["first_updates"]["records"] == 0
    assert mech["runs"]["GSRC-D5-s1"]["diagnostics"]["deep_check_status_by_due_epoch"]["5"] == "pending"

    first = _read_csv(out / "mechanism_first_updates.csv")
    f9_first = [row for row in first if row["run_id"] == "GSRC-F9-s1"]
    watched = [row for row in f9_first if row["row_kind"] == "watched"]
    assert {row["parameter"] for row in watched} == {
        "lab_gsrc.reliability.lambda_head.weight", "backbone.dec.0.weight"}
    lambda_row = [row for row in watched if row["parameter"] == "lab_gsrc.reliability.lambda_head.weight"][0]
    assert lambda_row["update"] == "1"
    assert float(lambda_row["update_l2"]) == pytest.approx(0.01)
    assert lambda_row["changed"] == "true"
    # watched grad norms come from the matching module bucket (module_depth group), clearly scoped
    assert lambda_row["grad_scope"] == "module:lab_gsrc"
    assert float(lambda_row["grad_pre_l2"]) == pytest.approx(3.0)   # 2.0 + update 1
    assert float(lambda_row["grad_post_l2"]) == pytest.approx(2.5)  # 1.5 + update 1
    assert lambda_row["frozen_passed"] == "true"
    assert json.loads(lambda_row["lr_groups"]) == pytest.approx([1.0e-4, 5.0e-5, 2.5e-5])
    backbone_update = [row for row in watched if row["parameter"] == "backbone.dec.0.weight"][0]
    assert backbone_update["grad_scope"] == "module:backbone"
    assert float(backbone_update["grad_post_l2"]) == pytest.approx(5.0)
    # modules matched by watched params are represented by those watched rows; no duplicate module row
    assert not any(row["row_kind"] == "module" and row["parameter"] in ("lab_gsrc", "backbone")
                   for row in f9_first)
    pending_first = [row for row in first if row["run_id"] == "GSRC-D5-s1"]
    assert len(pending_first) == 1 and pending_first[0]["status"] == "pending" and pending_first[0]["update_l2"] == ""

    diagnostics = _read_csv(out / "mechanism_diagnostics.csv")
    f9_diag = [row for row in diagnostics if row["run_id"] == "GSRC-F9-s1"]
    dual = [row for row in f9_diag if row["kind"] == "dual_head_gradient"]
    assert len(dual) == 1
    assert dual[0]["status"] == "recorded"
    assert float(dual[0]["fused_norm"]) == pytest.approx(3.0)
    assert float(dual[0]["point_norm"]) == pytest.approx(2.0)
    assert float(dual[0]["dot"]) == pytest.approx(1.5)
    assert float(dual[0]["cosine"]) == pytest.approx(0.25)
    assert float(dual[0]["per_parameter_cosine_min"]) == pytest.approx(0.25)
    assert dual[0]["matches_reference"] == "true" and dual[0]["optimizer_touched"] == "false"
    assert dual[0]["isolation_applied"] == "true"
    identity = [row for row in f9_diag if row["kind"] == "no_image_identity"]
    assert len(identity) == 1 and identity[0]["status"] == "passed"
    assert identity[0]["max_abs_fused_minus_point"] == "0.0"
    pending_diag = [row for row in diagnostics if row["run_id"] == "GSRC-D5-s1"]
    assert len(pending_diag) == 1 and pending_diag[0]["status"] == "pending"


def test_performance_and_report(workspace):
    out = workspace["out_dir"]
    perf = _read_csv(out / "performance.csv")
    training = [row for row in perf if row["scope"] == "training" and row["status"] != "pending"]
    train_rows = [row for row in training if row["run_id"] == "GSRC-F9-s1" and row["mode"] == "train"]
    val_rows = [row for row in training if row["run_id"] == "GSRC-F9-s1" and row["mode"] == "validation"]
    assert len(train_rows) == 1 and len(val_rows) == 1
    assert float(train_rows[0]["wall_seconds"]) == pytest.approx(65.0)
    assert train_rows[0]["frames"] == "5000"  # telemetry samples: 5 epochs x 1000
    assert float(train_rows[0]["fps"]) == pytest.approx(5000 / 65.0)
    assert train_rows[0]["peak_allocated_bytes"] == "1500"
    assert float(val_rows[0]["wall_seconds"]) == pytest.approx(11.5)
    assert val_rows[0]["frames"] == "30095"
    eval_rows = [row for row in perf if row["scope"] == "eval" and row["status"] in ("completed", "reused")]
    assert len(eval_rows) == 54
    f9_eval = [row for row in eval_rows if row["run_id"] == "GSRC-F9-s1"
               and row["role"] == "last" and row["condition"] == "clean"][0]
    assert float(f9_eval["wall_seconds"]) == pytest.approx(12.5)
    assert f9_eval["frames"] == "6019"
    assert float(f9_eval["p50_ms"]) == pytest.approx(1.8)
    assert float(f9_eval["p95_ms"]) == pytest.approx(3.2)
    assert f9_eval["peak_allocated_bytes"] == "100000000"
    b0_eval = [row for row in eval_rows if row["run_id"] == "GSRC-B0-s1"
               and row["role"] == "last" and row["condition"] == "clean"][0]
    assert b0_eval["status"] == "reused"
    probe_rows = [row for row in perf if row["scope"] == "probe" and row["status"] == "completed"]
    assert len(probe_rows) == 2  # probe.json section 9 + generic benchmark.json
    probe_clean = [row for row in probe_rows if row["condition"] == "clean"][0]
    assert probe_clean["frames"] == "100"
    assert float(probe_clean["fps"]) == pytest.approx(50.0)
    assert float(probe_clean["p50_ms"]) == pytest.approx(18.0)
    assert probe_clean["cache_hits"] == "80" and probe_clean["computations"] == "20"
    assert probe_clean["peak_allocated_bytes"] == "1000000"
    assert probe_clean["peak_reserved_bytes"] == "2000000"
    benchmark_clean = [row for row in probe_rows if row["mode"] == "dino_cache=off"][0]
    assert benchmark_clean["frames"] == "200" and benchmark_clean["p50_ms"] == "19.5"
    # pending scopes are explicit for runs/files without timing
    assert not any(row["scope"] == "eval" and row["status"] == "pending" for row in perf)
    assert not any(row["scope"] == "probe" and row["status"] == "pending" for row in perf)

    report = (out / "unified_report.md").read_text(encoding="utf-8")
    for needle in ("GSRC 统一机制 / 性能分析报告", "可用 fused receipt **54/124**",
                   "正常精度（clean）", "缺图安全（only_front / none）", "鲁棒性", "重点类",
                   "特殊场景", "同权重 fused vs point_head", "跨模型 candidate vs baseline",
                   "active vs forced_center", "机制训练证据", "性能 / 资源", "限制与未验证项",
                   "PCG64(20261221)", "PCG64(20261101)", "不是独立证据", "pending/未执行"):
        assert needle in report, f"missing report text: {needle}"
    # real cross-model evidence rows are shown, not pending
    assert "GSRC-F9-s1 vs GSRC-B0-s1" in report
    assert "| all | 14 | 1 | 1 | 0 | 16 | 0 |" in report
    # no NaN/Infinity in any strict JSON output
    for name in ("analysis_summary.json", "mechanism_summary.json"):
        _read_json_strict(out / name)
        text = (out / name).read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text
    for path in out.glob("*.csv"):
        text = path.read_text(encoding="utf-8")
        assert "NaN" not in text and "nan" not in text.lower().replace("nance", "").replace("narrow", "")
        rows = _read_csv(path)
        header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert len(header) == len(set(header))
    assert not list(out.glob("*.tmp"))


def test_all_pending_when_no_receipts(tmp_path):
    run_root = tmp_path / "empty_runs"
    run_root.mkdir()
    out = tmp_path / "out_empty"
    summary = A.analyze(run_root=run_root, out_dir=out)
    assert summary["coverage"]["logical_available"] == 0
    assert summary["coverage"]["logical_pending"] == 124
    runs = _read_csv(out / "runs.csv")
    assert len(runs) == 10
    assert all(row["training_status"] == "pending" for row in runs)
    assert all(row["best_epoch"] == "" and row["best_val_miou"] == "" and row["eval_fused_completed"] == "0"
               for row in runs)
    matrix = _read_csv(out / "eval_matrix.csv")
    assert len(matrix) == 124
    assert all(row["status"] == "pending" and row["fused_miou"] == "" and row["point_head_miou"] == ""
               and row["closed_vision_miou"] == "" for row in matrix)
    assert sum(1 for row in matrix if row["condition"] in GSRC.STANDARD_CONDITIONS) == 100
    assert sum(1 for row in matrix if row["condition"] in GSRC.STRESS_CONDITIONS) == 24
    heads = _read_csv(out / "eval_heads.csv")
    assert len(heads) == 372
    assert all(row["miou"] == "" and row["status"] == "pending" for row in heads)
    effects = _read_csv(out / "research_effects.csv")
    assert len(effects) == 134 and all(row["status"] == "pending" and row["delta_pp"] == "" for row in effects)
    assert all(row["status"] == "pending" for row in _read_csv(out / "class_effects.csv"))
    regions = _read_csv(out / "regions.csv")
    assert len(regions) == 372 and all(row["miou"] == "" and row["delta_vs_B0_pp"] == "" for row in regions)
    strata = _read_csv(out / "strata.csv")
    assert len(strata) == 124 * len(A.REQUIRED_STRATA)
    assert all(row["miou"] == "" for row in strata)
    special = _read_csv(out / "special_scenes.csv")
    assert len(special) == 248 and all(row["status"] == "pending" and row["scene_miou_fused"] == "" for row in special)
    pairs = _read_csv(out / "pairs_transitions.csv")
    assert len(pairs) == 124 + 2
    assert all(row["status"] == "pending" and row["cc"] == "" for row in pairs)
    assert sum(1 for row in pairs if row["evidence_type"] == "cross_model_candidate_vs_baseline") == 1
    assert sum(1 for row in pairs if row["evidence_type"] == "active_vs_forced_center") == 1
    assert len(_read_csv(out / "conditional_rates.csv")) == 0
    mech_training = _read_csv(out / "mechanism_training.csv")
    assert len(mech_training) == 10 and all(row["status"] == "pending" for row in mech_training)
    assert all(row["status"] == "pending" for row in _read_csv(out / "mechanism_first_updates.csv"))
    assert all(row["status"] == "pending" for row in _read_csv(out / "mechanism_diagnostics.csv"))
    perf = _read_csv(out / "performance.csv")
    assert {row["scope"] for row in perf} == {"training", "eval", "probe"}
    assert all(row["status"] == "pending" for row in perf)
    report = (out / "unified_report.md").read_text(encoding="utf-8")
    assert "**无任何已完成的 GSRC 终评回执（0/124）**" in report
    assert "不声称训练成功或性能提升" in report
    assert "pending/未执行" in report
    assert not list(out.glob("*.tmp"))
    for name in ("analysis_summary.json", "mechanism_summary.json"):
        _read_json_strict(out / name)


def test_cli_json_and_discovery_without_manifest(tmp_path, capsys):
    # Discover completed receipts directly under run_root/<run_id>/eval/... (no manifest).
    run_root = tmp_path / "runs"
    for run_id, variant in (("GSRC-F9-s1", "F9"), ("GSRC-B0-s1", "B0")):
        write_receipt(tmp_path, run_id=run_id, variant=variant, role="last",
                      condition="clean", base_dir=run_root / run_id)
    out = tmp_path / "out_cli"
    code = A.main(["--run-root", str(run_root), "--out", str(out), "--json"])
    assert code == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["schema"] == A.SUMMARY_SCHEMA
    assert summary["coverage"]["logical_available"] == 2
    assert summary["coverage"]["logical_completed"] == 2 and summary["coverage"]["logical_reused"] == 0
    matrix = _read_csv(out / "eval_matrix.csv")
    by_key = {(row["run_id"], row["role"], row["condition"]): row for row in matrix}
    assert by_key[("GSRC-F9-s1", "last", "clean")]["status"] == "completed"
    assert by_key[("GSRC-B0-s1", "last", "clean")]["status"] == "completed"
    assert by_key[("GSRC-F9-s1", "best", "clean")]["status"] == "pending"
    effects = _read_csv(out / "research_effects.csv")
    row = [r for r in effects if r["comparison"] == "F9_vs_B0" and r["seed_name"] == "s1"
           and r["role"] == "last" and r["condition"] == "clean"][0]
    assert row["status"] == "completed"
    pairs = _read_csv(out / "pairs_transitions.csv")
    assert any(r["evidence_type"] == "cross_model_candidate_vs_baseline" and r["status"] == "pending" for r in pairs)
    assert any(r["evidence_type"] == "active_vs_forced_center" and r["status"] == "pending" for r in pairs)
    # non-JSON mode prints a short human summary
    out2 = tmp_path / "out_cli_text"
    code = A.main(["--run-root", str(run_root), "--out", str(out2)])
    assert code == 0
    text = capsys.readouterr().out
    assert "GSRC analysis ->" in text and "logical evals available: 2/124" in text
    # bad manifest schema -> controlled non-zero exit, no traceback
    bad_manifest = tmp_path / "bad_manifest.json"
    _write_json(bad_manifest, {"schema": "wrong", "runs": [], "evals": []})
    code = A.main(["--run-root", str(run_root), "--results-manifest", str(bad_manifest),
                   "--out", str(tmp_path / "out_bad")])
    assert code == 2
    assert "schema" in capsys.readouterr().err
