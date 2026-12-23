"""CPU-only tests for GSRC-Probe (``experiments/alignment/gsrc/probe.py``).

Everything here runs on synthetic inputs: no dataset, pointcept, CUDA, network or weight
files are required.  The real-data / GPU paths (frozen DINO extraction, same-weight
counterfactual forwards, CUDA-event benchmark) are covered only by the graceful
pending / not_applicable tests at the bottom; their numerical execution is an
unverified server item and is never fabricated.

Run from the repository root or ``full_training/``::

    python -m pytest full_training/experiments/alignment/gsrc/tests/test_gsrc_probe.py -q
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
GSRC_DIR = HERE.parent
FULL_TRAINING = GSRC_DIR.parents[2]
if str(FULL_TRAINING) not in sys.path:
    sys.path.insert(0, str(FULL_TRAINING))

from experiments.alignment.gsrc import probe  # noqa: E402
from experiments.alignment.gsrc import protocol as GSRC  # noqa: E402


# ============================================================================ helpers
def _permute_camera_columns(meta, raw_names):
    """Return a copy of a synthetic meta with raw camera columns in ``raw_names`` order.

    ``raw6`` stays canonical CAMERA_ORDER; only the raw-order camera-indexed arrays move.
    """
    canon = list(GSRC.CAMERA_ORDER)
    order = [canon.index(str(name)) for name in raw_names]
    out = dict(meta)
    out["camera_names"] = tuple(str(name) for name in raw_names)
    out["raw6"] = np.asarray(meta["raw6"]).copy()
    uv = np.asarray(meta["clean_uv"])
    out["clean_uv"] = uv[:, order, :].copy()
    out["clean_cam_z"] = np.asarray(meta["clean_cam_z"])[:, order].copy()
    out["clean_intrinsics"] = np.asarray(meta["clean_intrinsics"])[order].copy()
    if "clean_depth_min" in meta:
        out["clean_depth_min"] = np.asarray(meta["clean_depth_min"])[:, order].copy()
        out["clean_depth_src"] = np.asarray(meta["clean_depth_src"])[:, order].copy()
    return out


def _all_pending_probe():
    rgb = probe.rgb_head_precheck()
    sections = probe._missing_environment_sections("synthetic pending test")
    sections["rgb_head"] = rgb
    return {
        "schema": probe.SCHEMA, "timestamp": "2026-01-01T00:00:00+00:00",
        "config": {"path": "missing.json", "id": None, "variant": None, "gsrc_enabled": False, "v3_enabled": False},
        "protocol": {"class_names": list(GSRC.CLASS_NAMES)}, "weight": {"path": None, "loaded": False},
        "baseline": {"requested": False, "status": "not_applicable"}, "rgb_head": rgb,
        "run": {"device": "cpu", "cuda_available": False, "gpu_claimed": False, "dataset_frames": None,
                "limit": 10, "ability_frames": 150, "benchmark_frames": 500, "subset": True,
                "subset_flags": {"sections_1_5": True, "ability": True, "benchmark": True},
                "full_val_claim": False},
        "frames_processed": {"sections_1_5": 0, "ability": 0, "benchmark": 0},
        "sections": sections,
        "coordinate_conventions": {}, "methodology_notes": ["synthetic pending test"],
    }


# ============================================================================ self-check / CLI
def test_self_check_passes_and_is_substantial():
    passed = probe.run_self_check(verbose=False)
    assert isinstance(passed, list) and len(passed) >= 100
    assert len(set(passed)) == len(passed)


def test_cli_self_check_returns_zero(capsys):
    assert probe.main(["--self-check"]) == 0
    captured = capsys.readouterr()
    assert "self-check passed" in captured.out


# ============================================================================ section 1 helpers
def test_feature_difference_known_values():
    center = np.zeros(1024, dtype=np.float32)
    center[:4] = [3.0, 4.0, 0.0, 0.0]
    shifted = np.zeros(1024, dtype=np.float32)
    shifted[:4] = [0.0, 0.0, 3.0, 4.0]
    l2, cosine, ok = probe.feature_difference(center, shifted)
    assert bool(ok)
    assert float(l2) == pytest.approx(math.sqrt(50.0), rel=1e-6)
    assert float(cosine) == pytest.approx(1.0, abs=1e-6)          # orthogonal -> cosine distance 1
    aligned = (center * 2.0).astype(np.float32)
    l2_aligned, cosine_aligned, ok_aligned = probe.feature_difference(center, aligned)
    assert bool(ok_aligned)
    assert float(l2_aligned) == pytest.approx(5.0, rel=1e-6)
    assert abs(float(cosine_aligned)) < 1e-6
    opposite = (-center).astype(np.float32)
    _l2, cosine_opposite, _ok = probe.feature_difference(center, opposite)
    assert float(cosine_opposite) == pytest.approx(2.0, abs=1e-6)
    # output dtype of the differences is FP32
    assert l2.dtype == np.float32 and cosine.dtype == np.float32


def test_feature_difference_rejects_bad_inputs_and_nonfinite():
    with pytest.raises(ValueError):
        probe.feature_difference(np.zeros(16, dtype=np.float32), np.zeros(16, dtype=np.float32))
    with pytest.raises(ValueError):
        probe.feature_difference(np.zeros((2, 1024), np.float32), np.zeros((3, 1024), np.float32))
    bad = np.zeros(1024, dtype=np.float32)
    bad[7] = np.nan
    l2, cosine, ok = probe.feature_difference(bad, np.ones(1024, dtype=np.float32))
    assert not bool(ok) and np.isnan(l2) and np.isnan(cosine)
    _l2, _cos, zero_ok = probe.feature_difference(np.zeros(1024, np.float32), np.ones(1024, np.float32))
    assert not bool(zero_ok)


def test_shifted_uv_boundary_is_half_open():
    uv = np.array([[100.0, 100.0], [664.99, 20.0], [665.0, 20.0], [665.01, 20.0],
                   [50.0, 370.99], [50.0, 371.0]], dtype=np.float64)
    shifted, ok = probe.shifted_uv_in_bounds(uv, 7.0, 0.0)
    assert shifted[0].tolist() == [107.0, 100.0]
    assert ok.tolist() == [True, True, False, False, True, True]   # u=671.99 legal, u=672.0 illegal
    _shifted, ok_neg = probe.shifted_uv_in_bounds(np.array([[-0.01, 10.0], [0.0, 10.0], [10.0, 377.99],
                                                             [10.0, 378.0]]), 0.0, 0.0)
    assert ok_neg.tolist() == [False, True, True, False]


def test_feature_accumulator_counts_and_bounded_quantiles():
    accumulator = probe.FeatureDiffAccumulator(radii=(2, 7, 28))
    rng = np.random.default_rng(3)
    base = rng.normal(size=(400, 1024)).astype(np.float32)
    moved = (base + rng.normal(scale=0.1, size=base.shape)).astype(np.float32)
    l2, cosine, _ok = probe.feature_difference(base, moved)
    for i in range(len(base)):
        accumulator.add(7, "dv_minus", l2[i:i + 1], cosine[i:i + 1])
    accumulator.note_excluded(28, "du_plus", 11)
    accumulator.note_points(50, 42)
    result = accumulator.result(dino_only=True, weight_used=False)
    assert result["status"] == "measured" and result["dino_only"] is True
    assert result["feature_map"]["cell_size_px"] == 14 and result["feature_map"]["shape"] == [1024, 27, 48]
    assert result["radii_px"] == [2, 7, 28]
    entry = result["radii"]["7"]["dv_minus"]
    assert entry["count"] == 400 and result["radii"]["7"]["combined"]["count"] == 400
    values = l2.astype(np.float64)
    assert entry["l2"]["mean"] == pytest.approx(float(values.mean()), abs=1e-9)
    assert entry["l2"]["std"] == pytest.approx(float(values.std()), abs=1e-9)
    assert abs(entry["l2"]["median"] - float(np.median(values))) <= entry["l2"]["bin_width"] + 1e-9
    assert abs(entry["l2"]["p90"] - float(np.percentile(values, 90.0))) <= entry["l2"]["bin_width"] + 1e-9
    assert result["radii"]["28"]["excluded_out_of_bounds"]["du_plus"] == 11
    assert result["radii"]["28"]["du_plus"]["count"] == 0 and result["radii"]["2"]["du_plus"]["count"] == 0
    empty = result["radii"]["2"]["du_plus"]["l2"]
    assert empty["count"] == 0 and empty["mean"] is None and empty["median"] is None and empty["p90"] is None
    assert result["points_total"] == 50 and result["points_sampled_with_valid_view"] == 42


# ============================================================================ sections 2-5 on synthetic metas
def test_depth_support_expected_counts():
    accumulator = probe.DepthSupportAccumulator()
    accumulator.add_frame(probe.synthetic_depth_meta())
    result = accumulator.result()
    assert result["status"] == "measured"
    overall = result["overall"]
    assert (overall["points"], overall["evaluated"], overall["supported"], overall["unknown"]) == (8, 7, 6, 1)
    assert overall["support_rate"] == pytest.approx(6.0 / 7.0)
    assert result["unknown_rate_overall"] == pytest.approx(1.0 / 7.0)
    assert overall["unevaluated"] == 1 and overall["unevaluated_rate"] == pytest.approx(1.0 / 8.0)
    front = result["strata"]["front"]
    assert (front["points"], front["evaluated"], front["supported"]) == (5, 5, 4)
    other = result["strata"]["other"]
    assert (other["points"], other["evaluated"], other["supported"]) == (2, 2, 2)
    outside = result["strata"]["outside"]
    assert outside["points"] == 1 and outside["evaluated"] == 0 and outside["supported"] == 0
    assert outside["support_rate"] is None and outside["unknown_rate"] is None and outside["unevaluated"] == 1
    assert "undefined" in outside["note"]
    # unlabelled raw returns are part of the query universe AND the depth maps
    assert result["strata"]["unlabelled_or_ignored"]["points"] == 3
    assert result["strata"]["unlabelled_or_ignored"]["evaluated"] == 3
    assert result["strata"]["unlabelled_or_ignored"]["supported"] == 3
    assert result["strata"]["labelled"]["points"] == 5
    assert result["strata"]["labelled"]["evaluated"] == 4
    assert result["strata"]["labelled"]["supported"] == 3
    # focus classes: pedestrian (row 2, unsupported), traffic_cone (row 4, supported), truck (row 6, supported)
    assert result["strata"]["focus"]["evaluated"] == 3 and result["strata"]["focus"]["supported"] == 2
    assert result["by_focus_class"]["pedestrian"]["support_rate"] == 0.0
    assert result["by_focus_class"]["traffic_cone"]["support_rate"] == 1.0
    assert result["by_focus_class"]["truck"]["support_rate"] == 1.0
    assert result["by_focus_class"]["bicycle"]["evaluated"] == 0 and result["by_focus_class"]["bicycle"]["support_rate"] is None
    # per-camera: chosen last valid clean raw view
    cameras = result["by_used_camera"]
    assert (cameras["CAM_FRONT"]["evaluated"], cameras["CAM_FRONT"]["supported"]) == (5, 4)
    assert (cameras["CAM_BACK_RIGHT"]["evaluated"], cameras["CAM_BACK_RIGHT"]["supported"]) == (2, 2)
    assert cameras["CAM_FRONT"]["support_rate"] == pytest.approx(4.0 / 5.0)
    for name in GSRC.CAMERA_ORDER:
        if name not in ("CAM_FRONT", "CAM_BACK_RIGHT"):
            assert cameras[name]["evaluated"] == 0 and cameras[name]["support_rate"] is None


def test_depth_support_requires_depth_maps():
    meta = probe.synthetic_depth_meta()
    meta.pop("clean_depth_min")
    meta.pop("clean_depth_src")
    with pytest.raises(KeyError):
        probe.DepthSupportAccumulator().add_frame(meta)


def test_camera_order_permutation_raw_vs_canonical():
    meta = probe.synthetic_depth_meta()
    arrays = probe.clean_meta_arrays(meta)
    raw6_before = arrays["raw6_raw"].copy()
    raw_names = ("CAM_BACK", "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_BACK_RIGHT",
                 "CAM_FRONT_RIGHT", "CAM_BACK_LEFT")
    permuted = _permute_camera_columns(meta, raw_names)
    assert permuted["camera_names"] == raw_names
    assert np.array_equal(permuted["raw6"], meta["raw6"])                  # canonical mask unchanged
    arrays_after = probe.clean_meta_arrays(permuted)
    canonical = list(GSRC.CAMERA_ORDER)
    order = [canonical.index(name) for name in raw_names]
    assert np.array_equal(arrays_after["raw6_raw"], raw6_before[:, order])
    assert arrays_after["camera_names"] == raw_names
    # the core depth-support answer is invariant to raw column order (same camera names/geometry)
    first = probe.DepthSupportAccumulator()
    first.add_frame(meta)
    second = probe.DepthSupportAccumulator()
    second.add_frame(permuted)
    a, b = first.result(), second.result()
    assert a["overall"] == b["overall"] and a["strata"] == b["strata"]
    assert a["by_used_camera"] == b["by_used_camera"]
    # direct helper: canonical_to_raw / raw_to_canonical are inverse permutations
    mask = np.arange(6, dtype=np.int64)[None, :].repeat(2, axis=0)
    raw = probe.canonical_to_raw(mask, raw_names)
    assert raw[0].tolist() == order
    assert np.array_equal(probe.raw_to_canonical(raw, raw_names), mask)
    with pytest.raises(ValueError):
        probe.raw_order_indices(("CAM_FRONT",) * 6)


def test_oracle_counts_and_oracle_flags():
    accumulator = probe.CellOracleAccumulator()
    accumulator.add_frame(probe.synthetic_oracle_meta())
    result = accumulator.result()
    assert result["status"] == "measured" and result["oracle"] is True
    assert result["offline_only"] is True and result["inference_use"] == "forbidden"
    assert "OFFLINE ORACLE ONLY" in result["note"]
    overall = result["overall"]
    assert result["evaluated_points"] == 17 and overall["evaluated"] == 17
    assert overall["centre_correct"]["count"] == 13
    assert overall["centre_correct"]["rate"] == pytest.approx(13.0 / 17.0)
    assert overall["centre_wrong"]["count"] == 4
    # wrong-centre points: q_ok (adjacent cell), q_truck (label never a majority -> absent),
    # q_moto (far cell only), q_edge (car at u=670; car majority only far away)
    wrong = overall["among_wrong_centre"]
    assert wrong["denominator"] == 4
    assert wrong["contains_label_radius_1_cells_3x3"]["count"] == 1
    assert wrong["contains_label_radius_1_cells_3x3"]["rate"] == pytest.approx(0.25)
    assert wrong["contains_label_radius_2_cells_5x5"]["count"] == 1
    assert overall["neighbourhood_contains_label"]["radius_1_cells_3x3"]["count"] == 14
    assert overall["neighbourhood_contains_label"]["radius_2_cells_5x5"]["count"] == 14
    assert result["by_stratum"]["front"]["evaluated"] == 17
    assert result["by_stratum"]["front"]["centre_correct"]["count"] == 13
    # synthetic oracle points sit at 15 m from the sensor origin -> all in dist_0_20
    assert result["by_stratum"]["dist_0_20"]["evaluated"] == 17
    assert result["by_stratum"]["dist_0_20"]["centre_correct"]["count"] == 13
    assert result["by_stratum"]["dist_20_40"]["evaluated"] == 0
    assert result["by_stratum"]["dist_20_40"]["centre_correct"]["rate"] is None
    assert result["by_stratum"]["dist_40_plus"]["evaluated"] == 0
    assert result["by_class"]["car"]["evaluated"] == 4
    assert result["by_class"]["car"]["centre_correct"]["count"] == 2
    assert result["by_class"]["bus"]["evaluated"] == 6
    assert result["by_class"]["bus"]["centre_correct"]["count"] == 6
    assert result["by_class"]["truck"]["centre_correct"]["count"] == 0


def test_cell_majority_tie_smallest_and_unknown():
    uv = np.zeros((3, 6, 2), dtype=np.float64)
    valid = np.zeros((3, 6), dtype=bool)
    valid[:, 0] = True
    uv[0, 0] = (10.3, 10.7)
    uv[1, 0] = (11.2, 11.4)       # same cell (0,0)
    uv[2, 0] = (20.0, 20.0)       # cell (1,1)
    maps, counts = probe.build_cell_majority_maps(uv, valid, np.array([7, 4, 255]))
    assert int(maps[0, 0, 0]) == 4                       # tie 7 vs 4 -> smallest label 4
    assert int(counts[0, 0, 0, 7]) == 1 and int(counts[0, 0, 0, 4]) == 1
    assert int(maps[0, 1, 1]) == -1                      # only ignored 255 -> unknown
    assert int(maps[0, 5, 5]) == -1 and int(maps[1, 0, 0]) == -1
    # majority beats a single other label
    uv2 = np.zeros((3, 6, 2), dtype=np.float64)
    valid2 = np.zeros((3, 6), dtype=bool)
    valid2[:, 0] = True
    uv2[0, 0] = (10.0, 10.0)
    uv2[1, 0] = (11.0, 11.0)
    uv2[2, 0] = (12.0, 12.0)
    maps2, _ = probe.build_cell_majority_maps(uv2, valid2, np.array([9, 4, 4]))
    assert int(maps2[0, 0, 0]) == 4
    # out-of-image / invalid-view points do not enter the map
    uv3 = np.zeros((1, 6, 2), dtype=np.float64)
    uv3[0, 0] = (700.0, 10.0)
    valid3 = np.zeros((1, 6), dtype=bool)
    valid3[0, 0] = True
    maps3, _ = probe.build_cell_majority_maps(uv3, valid3, np.array([3]))
    assert bool((maps3 == -1).all())


def test_oracle_without_labels_is_pending_in_observation(monkeypatch):
    """If every origin label is ignored, sections 3/5 must become pending, not measured zeros."""
    meta = probe.synthetic_oracle_meta()
    meta["origin_labels"] = np.full(len(meta["origin_labels"]), -1, dtype=np.int64)
    meta["original"] = (meta["original"][0], meta["original"][1], meta["origin_labels"])
    oracle = probe.CellOracleAccumulator()
    oracle.add_frame(meta)
    result = oracle.result()
    assert result["evaluated_points"] == 0 and result["labelled_origin_points_total"] == 0
    assert result["overall"]["centre_correct"]["rate"] is None
    search = probe.SearchWindowAccumulator()
    search.add_frame(meta)
    s5 = search.result()
    assert s5["evaluated_points"] == 0 and s5["labelled_origin_points_total"] == 0
    assert s5["conditions"]["clean"]["primary_f9_search_window"]["overall"]["categories"]["centre_correct"]["pct_of_evaluated"] is None
    # the real runner turns a zero labelled-point total into pending sections 3 and 5 (see run_observation_sections)


def test_yaw_zero_restore_and_displacement_accumulator():
    meta = probe.synthetic_yaw_meta()
    rotations, translations, intrinsics = probe.synthetic_extrinsics()
    points = probe.clean_meta_arrays(meta)["coord"]
    frame = probe.yaw_reprojection_frame(points, rotations, translations, intrinsics, meta=meta,
                                         camera_names=GSRC.CAMERA_ORDER)
    zero = frame["zero_restore"]
    assert zero["internal"]["exact"] is True
    assert zero["internal"]["uv_exact"] and zero["internal"]["valid_exact"]
    assert zero["internal"]["depth_exact"] and zero["internal"]["camera_xyz_exact"]
    assert zero["meta"]["available"] and zero["meta_exact"] is True
    assert zero["meta"]["valid_mask_bitwise_exact"] and zero["meta"]["depth_float32_bitwise_exact"]
    assert zero["meta"]["uv_bitwise_exact"] and zero["meta"]["uv_close_within_tolerance"]
    assert zero["exact"] is True
    accumulator = probe.YawDisplacementAccumulator()
    accumulator.add_frame(points, rotations, translations, intrinsics, meta=meta)
    result = accumulator.result()
    assert result["status"] == "measured" and result["frames_processed"] == 1 and result["points_total"] == 6
    assert result["zero_restore"]["internal"]["exact"] and result["zero_restore"]["meta_exact"]
    assert result["zero_restore"]["exact"] is True
    assert result["zero_restore"]["meta"]["per_camera"] is None        # accumulator stores aggregate flags
    for condition in ("yaw_p1", "yaw_m1", "yaw_p3", "yaw_m3"):
        overall = result["conditions"][condition]["overall"]
        assert overall["clean_valid"] == 6 and overall["valid_both"] == 6
        assert overall["lost"] == 0 and overall["gained"] == 0
        assert overall["displacement"]["valid_both"] == 6
        for key in ("du", "dv", "magnitude"):
            summary = overall["displacement"][key]
            assert summary["count"] == 6 and summary["mean"] is not None
            assert summary["median"] is not None and summary["p95"] is not None and summary["max"] is not None
        assert "camera-point tickets" in result["count_unit"]
    p1 = result["conditions"]["yaw_p1"]["overall"]["displacement"]
    m1 = result["conditions"]["yaw_m1"]["overall"]["displacement"]
    p3 = result["conditions"]["yaw_p3"]["overall"]["displacement"]
    assert p1["du"]["mean"] > 5.0 and m1["du"]["mean"] < -5.0
    assert p3["magnitude"]["mean"] > p1["magnitude"]["mean"] > 5.0
    # positive yaw: fixed scene points move toward +u in every camera (CAM_FRONT here)
    direct = frame["conditions"]["yaw_p1"]["per_camera"]["CAM_FRONT"]
    assert float(direct["du"].mean()) > 0.0 and float(direct["du"].mean()) == pytest.approx(p1["du"]["mean"], abs=1e-9)
    direct_mag = np.hypot(direct["du"], direct["dv"])
    assert p1["magnitude"]["max"] == pytest.approx(float(direct_mag.max()), abs=1e-9)
    assert p1["du"]["mean"] == pytest.approx(float(direct["du"].mean()), abs=1e-9)
    # other cameras are invalid (behind the synthetic camera) -> clean_valid 0
    for name in GSRC.CAMERA_ORDER[1:]:
        row = result["conditions"]["yaw_p1"]["per_camera"][name]
        assert row["clean_valid"] == 0 and row["yaw_valid"] == 0
        assert row["displacement"]["valid_both"] == 0 and row["displacement"]["du"]["mean"] is None
    assert "V3" in result["coordinate_convention"]["yaw"] or "ego +z" in result["coordinate_convention"]["yaw"]


def test_yaw_zero_restore_mismatch_is_reported_not_hidden():
    meta = probe.synthetic_yaw_meta()
    rotations, translations, intrinsics = probe.synthetic_extrinsics()
    points = probe.clean_meta_arrays(meta)["coord"]
    bad_meta = dict(meta)
    bad_meta["raw6"] = np.zeros_like(np.asarray(meta["raw6"]))
    bad = probe.yaw_reprojection_frame(points, rotations, translations, intrinsics, meta=bad_meta)
    assert bad["zero_restore"]["internal"]["exact"] is True
    assert bad["zero_restore"]["meta"]["valid_mask_bitwise_exact"] is False
    assert bad["zero_restore"]["meta_exact"] is False
    assert bad["zero_restore"]["exact"] is False
    # perturbed UV: compare zero-degree meta UV against a shifted clean_uv -> close check fails
    shifted_meta = dict(meta)
    shifted_meta["clean_uv"] = np.asarray(meta["clean_uv"]).copy()
    shifted_meta["clean_uv"][:, 0, 0] += 0.5
    bad_uv = probe.yaw_reprojection_frame(points, rotations, translations, intrinsics, meta=shifted_meta)
    assert bad_uv["zero_restore"]["meta"]["valid_mask_bitwise_exact"] is True
    assert bad_uv["zero_restore"]["meta"]["uv_close_within_tolerance"] is False
    assert bad_uv["zero_restore"]["meta"]["max_abs_uv_diff_px"] == pytest.approx(0.5)
    assert bad_uv["zero_restore"]["exact"] is False


def test_search_window_f9_and_d5_categories():
    meta = probe.synthetic_oracle_meta()
    rotations, translations, _intrinsics = probe.synthetic_extrinsics()
    accumulator = probe.SearchWindowAccumulator()
    accumulator.add_frame(meta, rotations=rotations, translations=translations)
    result = accumulator.result()
    assert result["status"] == "measured" and result["oracle"] is True
    assert result["inference_use"] == "forbidden" and result["offline_only"] is True
    assert result["evaluated_points"] == 17 and result["labelled_origin_points_total"] == 17
    assert result["conditions_evaluated"] == list(probe.SEARCH_CONDITIONS)
    expected_f9 = {
        "clean": (13, 1, 2, 1, 0, 1),
        "pixel_u_p7": (13, 1, 1, 2, 1, 1),
        "pixel_u_m7": (13, 0, 3, 1, 0, 1),
        "pixel_v_p7": (13, 1, 2, 1, 0, 1),
        "pixel_v_m7": (13, 1, 2, 1, 0, 1),
        "yaw_p1": (13, 1, 1, 2, 1, 1),
        "yaw_m1": (13, 0, 3, 1, 0, 1),
    }
    for condition, (correct, inside, outside, out_total, invalid, absent) in expected_f9.items():
        block = result["conditions"][condition]["primary_f9_search_window"]["overall"]
        cats = block["categories"]
        assert block["evaluated"] == 17
        assert cats["centre_correct"]["count"] == correct
        assert cats["inside_search_window"]["count"] == inside
        assert cats["outside_search_window"]["count"] == outside
        assert cats["out_of_image_or_absent"]["count"] == out_total
        assert cats["out_of_image_or_absent"]["projection_invalid"] == invalid
        assert cats["out_of_image_or_absent"]["no_correct_cell_in_image"] == absent
        assert correct + inside + outside + out_total == 17
        assert cats["centre_correct"]["pct_of_evaluated"] == pytest.approx(100.0 * correct / 17.0)
        assert cats["out_of_image_or_absent"]["pct_of_evaluated"] == pytest.approx(100.0 * out_total / 17.0)
        wrong = block["among_centre_wrong"]
        assert wrong["denominator"] == 4 and wrong["inside_search_window"]["count"] == inside
        assert wrong["outside_search_window"]["count"] == outside
        assert wrong["out_of_image_or_absent"]["count"] == out_total
        assert block["explicit_denominators"]["evaluated_labelled_points_with_clean_view"] == 17
        assert block["explicit_denominators"]["centre_wrong"] == 4
        # percentages among centre-wrong use denominator 4
        assert wrong["inside_search_window"]["pct_of_centre_wrong"] == pytest.approx(100.0 * inside / 4.0)
    # pixel_u_p7: the boundary point (u=670) leaves the image (+7 -> 677) -> projection_invalid, NOT outside-window
    block = result["conditions"]["pixel_u_p7"]["primary_f9_search_window"]["overall"]
    assert block["categories"]["out_of_image_or_absent"]["projection_invalid"] == 1
    assert block["among_centre_wrong"]["out_of_image_or_absent"]["projection_invalid"] == 1
    # pixel_u_m7: q_ok's car majority at cell (2,6) is no longer reachable from shifted cell (2,4) -> outside window
    left = result["conditions"]["pixel_u_m7"]["primary_f9_search_window"]["overall"]
    assert left["categories"]["inside_search_window"]["count"] == 0
    assert left["categories"]["outside_search_window"]["count"] == 3
    # secondary D5 initial anchors (+/-7 px, 5 candidates)
    expected_d5 = {
        "clean": (13, 0, 3, 1, 0, 1),
        "pixel_u_p7": (13, 1, 1, 2, 1, 1),
        "pixel_u_m7": (13, 0, 3, 1, 0, 1),
        "pixel_v_p7": (13, 0, 3, 1, 0, 1),
        "pixel_v_m7": (13, 0, 3, 1, 0, 1),
        "yaw_p1": (13, 1, 1, 2, 1, 1),
        "yaw_m1": (13, 0, 3, 1, 0, 1),
    }
    for condition, (correct, inside, outside, out_total, invalid, absent) in expected_d5.items():
        block5 = result["conditions"][condition]["secondary_d5_initial_anchors"]["overall"]
        cats5 = block5["categories"]
        assert cats5["centre_correct"]["count"] == correct
        assert cats5["inside_anchor_window"]["count"] == inside
        assert cats5["outside_anchor_window"]["count"] == outside
        assert cats5["out_of_image_or_absent"]["count"] == out_total
        assert cats5["out_of_image_or_absent"]["projection_invalid"] == invalid
        assert cats5["out_of_image_or_absent"]["no_correct_cell_in_image"] == absent
    # region / camera breakdowns: all 17 points are evaluated in CAM_FRONT / front
    f9 = result["conditions"]["pixel_u_p7"]["primary_f9_search_window"]
    assert f9["by_camera"]["CAM_FRONT"]["evaluated"] == 17
    assert f9["by_camera"]["CAM_FRONT"]["categories"]["inside_search_window"]["count"] == 1
    for name in GSRC.CAMERA_ORDER[1:]:
        assert f9["by_camera"][name]["evaluated"] == 0
        assert f9["by_camera"][name]["categories"]["centre_correct"]["pct_of_evaluated"] is None
    assert f9["by_region"]["front"]["evaluated"] == 17
    assert f9["by_region"]["other"]["evaluated"] == 0 and f9["by_region"]["other"]["n_labelled_origin_points"] == 0
    assert f9["by_region"]["outside"]["evaluated"] == 0 and f9["by_region"]["outside"]["n_labelled_origin_points"] == 0
    assert "not evaluable" in f9["by_region"]["outside"]["note"]


def test_search_requires_extrinsics_for_yaw():
    accumulator = probe.SearchWindowAccumulator(conditions=("yaw_p1",))
    with pytest.raises(ValueError):
        accumulator.add_frame(probe.synthetic_oracle_meta())


def test_search_invariance_under_camera_order_permutation():
    meta = probe.synthetic_oracle_meta()
    raw_names = ("CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_RIGHT", "CAM_FRONT_RIGHT", "CAM_FRONT", "CAM_BACK_LEFT")
    permuted = _permute_camera_columns(meta, raw_names)
    canonical = list(GSRC.CAMERA_ORDER)
    order = [canonical.index(name) for name in raw_names]
    base_rotations, base_translations, _intr = probe.synthetic_extrinsics()
    rotations = base_rotations[order]
    translations = base_translations[order]
    first = probe.SearchWindowAccumulator()
    first.add_frame(meta, rotations=base_rotations, translations=base_translations)
    second = probe.SearchWindowAccumulator()
    second.add_frame(permuted, rotations=rotations, translations=translations)
    a, b = first.result(), second.result()
    for condition in probe.SEARCH_CONDITIONS:
        for scheme in ("primary_f9_search_window", "secondary_d5_initial_anchors"):
            for key in ("centre_correct", "inside_search_window", "outside_search_window",
                        "inside_anchor_window", "outside_anchor_window", "out_of_image_or_absent"):
                assert a["conditions"][condition][scheme]["overall"]["categories"].get(key) == \
                    b["conditions"][condition][scheme]["overall"]["categories"].get(key)
            assert a["conditions"][condition][scheme]["by_camera"] == b["conditions"][condition][scheme]["by_camera"]


# ============================================================================ sections 6/7/8 helpers
def test_pair_four_cell_rates_and_concentration():
    from v3 import pairing as v3_pairing

    def frame(scene, token, reference, candidate, raw6, condition="clean"):
        return ({"data_version": "test_v1", "scene_token": scene, "lidar_frame_token": token,
                 "original_index": np.arange(4, dtype=np.int64),
                 "labels": np.full(4, 3, dtype=np.int64),
                 "prediction": np.asarray(reference, dtype=np.int64),
                 "raw6": np.asarray(raw6, dtype=bool), "condition": condition},
                {"data_version": "test_v1", "scene_token": scene, "lidar_frame_token": token,
                 "original_index": np.arange(4, dtype=np.int64),
                 "labels": np.full(4, 3, dtype=np.int64),
                 "prediction": np.asarray(candidate, dtype=np.int64),
                 "raw6": np.asarray(raw6, dtype=bool), "condition": condition})

    car, bus, truck = 3, 4, 9
    front = np.zeros((4, 6), dtype=bool)
    front[:, 0] = True
    other = np.zeros((4, 6), dtype=bool)
    other[:, 1] = True
    outside = np.zeros((4, 6), dtype=bool)
    a2 = np.zeros((4, 6), dtype=bool)
    a2[0, 1] = a2[1, 1] = a2[3, 0] = True            # rows 0,1 other; row 3 front; row 2 outside
    b = np.zeros((4, 6), dtype=bool)
    b[0, 0] = b[1, 0] = True
    b[2, 2] = True
    b[3, 1] = True
    cases = [
        frame("sceneA", "A1", [car, bus, car, bus], [car, car, bus, bus], front),
        frame("sceneA", "A2", [truck, truck, truck, car], [car, car, car, car], a2),
        frame("sceneB", "B1", [car, car, truck, truck], [truck, car, truck, car], b),
        frame("sceneC", "C1", [car, truck, truck, truck], [truck, truck, truck, truck], front),
    ]
    accumulator = v3_pairing.PairAccumulator(max_examples=0)
    for reference, candidate in cases:
        accumulator.add_frame(reference, candidate)
    raw = accumulator.result()
    rates = probe.pair_counts_rates(raw["counts"])
    assert (rates["cc"], rates["wc"], rates["cw"], rates["ww"]) == (3, 5, 3, 5)
    assert rates["valid"] == 16 and rates["net"] == 2
    assert rates["net_rate"] == pytest.approx(2.0 / 16.0)
    assert rates["rescue_rate"] == pytest.approx(5.0 / 10.0)
    assert rates["harm_rate"] == pytest.approx(3.0 / 6.0)
    assert rates["reference_correct"] == 6 and rates["candidate_correct"] == 8
    summary = probe.compact_pair_result(raw, reference="forced_center", candidate="active", condition="pixel_u_p7")
    assert summary["cc"] == 3 and summary["wc"] == 5 and summary["net"] == 2 and summary["n_frames"] == 4
    assert summary["regions"]["all"]["valid"] == 16
    assert summary["regions"]["front"]["net"] == -2
    assert summary["regions"]["other"]["net"] == 3
    assert summary["regions"]["outside"]["net"] == 1
    assert summary["overlap"]["valid"] == 0
    assert sum(summary["regions"][name]["valid"] for name in ("front", "other", "outside")) == 16
    assert sum(summary["regions"][name]["net"] for name in ("front", "other", "outside")) == 2
    with pytest.raises(ValueError):
        probe.compact_pair_result({"not": "a pair"}, reference="x", candidate="y", condition="clean")
    concentration = probe.error_concentration(raw)
    assert concentration["status"] == "measured"
    assert concentration["total_net"] == 2 and concentration["n_scenes"] == 3 and concentration["n_frames"] == 4
    assert concentration["top1_net"] == 3 and concentration["top1_share_of_total_net"] == pytest.approx(1.5)
    assert concentration["top1_abs_net_share"] == pytest.approx(0.75)
    assert concentration["top5_net"] == 2 and concentration["top5_share_of_total_net"] == pytest.approx(1.0)
    assert concentration["top5_abs_net_share"] == pytest.approx(1.0)
    assert concentration["hhi_net_share"] == pytest.approx(2.5)
    assert concentration["effective_scene_count"] == pytest.approx(0.4)
    assert concentration["positive_net_scenes"] == 1 and concentration["negative_net_scenes"] == 1
    assert concentration["zero_net_scenes"] == 1
    top = concentration["top_scenes"][0]
    assert top["scene_token"] == "sceneA" and top["net"] == 3 and top["n_frames"] == 2
    assert top["rescue_rate"] == pytest.approx(4.0 / 5.0) and top["harm_rate"] == pytest.approx(1.0 / 3.0)
    assert concentration["top_scene_rescue_rate"] == pytest.approx(4.0 / 5.0)
    assert concentration["top_scene_harm_rate"] == pytest.approx(1.0 / 3.0)
    assert len(concentration["top_scenes"]) == 3
    assert concentration["regions"]["other"]["net"] == 3
    assert concentration["regions"]["other"]["share_of_total_net"] == pytest.approx(1.5)
    assert concentration["regions"]["front"]["share_of_total_net"] == pytest.approx(-1.0)
    assert concentration["distance"]["status"] == "not_available"
    assert "confusion matrices" in concentration["distance"]["reason"]
    # empty accumulator cannot produce a result
    with pytest.raises(v3_pairing.PairingError):
        v3_pairing.PairAccumulator(max_examples=0).result()
    with pytest.raises(ValueError):
        probe.error_concentration({"not": "a pair"})


def test_pair_negative_or_zero_net_leaves_shares_null():
    from v3 import pairing as v3_pairing

    labels = np.full(4, 3, dtype=np.int64)
    raw6 = np.zeros((4, 6), dtype=bool)
    raw6[:, 0] = True
    base = {"data_version": "t", "scene_token": "s", "lidar_frame_token": "f", "original_index": np.arange(4, dtype=np.int64),
            "labels": labels, "raw6": raw6, "condition": "pixel_u_p7"}
    reference = dict(base, prediction=np.array([3, 3, 9, 9]))
    candidate = dict(base, prediction=np.array([9, 9, 9, 9]))
    accumulator = v3_pairing.PairAccumulator(max_examples=0)
    accumulator.add_frame(reference, candidate)
    result = accumulator.result()
    assert result["counts"]["net"] == -2
    concentration = probe.error_concentration(result)
    assert concentration["total_net"] == -2
    assert concentration["top1_share_of_total_net"] is None and concentration["top5_share_of_total_net"] is None
    assert concentration["hhi_net_share"] is None and concentration["effective_scene_count"] is None
    assert concentration["top1_abs_net_share"] == pytest.approx(1.0)
    assert concentration["regions"]["all"]["net"] == -2
    assert concentration["regions"]["all"]["share_of_total_net"] is None


def test_pair_requires_declared_condition_change():
    from v3 import pairing as v3_pairing

    labels = np.full(2, 3, dtype=np.int64)
    raw6 = np.zeros((2, 6), dtype=bool)
    raw6[:, 0] = True
    base = {"data_version": "t", "scene_token": "s", "lidar_frame_token": "f", "original_index": np.arange(2, dtype=np.int64),
            "labels": labels, "raw6": raw6}
    reference = dict(base, prediction=np.array([3, 4]), condition="clean")
    candidate = dict(base, prediction=np.array([3, 3]), condition="pixel_u_p7")
    with pytest.raises(v3_pairing.PairingError):
        v3_pairing.PairAccumulator(max_examples=0).add_frame(reference, candidate)
    declared = v3_pairing.PairAccumulator(declared_condition_change=("clean", "pixel_u_p7"), max_examples=0)
    declared.add_frame(reference, candidate)
    result = declared.result()
    assert result["declared_condition_change"] == ["clean", "pixel_u_p7"]
    assert result["counts"]["wc"] == 1 and result["counts"]["net"] == 1


# ============================================================================ RGB precheck
def test_rgb_precheck_missing_and_real_config_are_pending():
    missing = probe.rgb_head_precheck()
    assert missing["status"] == "pending" and missing["executable"] is False
    assert missing["claimed_metrics"] is None and missing["unverified"] is True
    assert "missing" in missing["reason"]
    real_config = FULL_TRAINING / "experiments" / "image" / "rgb_feature_variants" / "configs" / "rgb_feature_variants_50ep.json"
    if real_config.is_file():
        checked = probe.rgb_head_precheck(rgb_weight=str(HERE / "does_not_exist.pth"), rgb_config=str(real_config))
        assert checked["status"] == "pending" and checked["executable"] is False
        assert checked["compatible_precheck"] is False
        assert any("weight" in reason for reason in checked["reasons"])
        assert any("class names" in reason for reason in checked["reasons"])
        assert checked["claimed_metrics"] is None


def test_rgb_config_precheck_strictness():
    good = {"schema": "image_rgb_feature_variants_v1",
            "model": {"classes": 16, "name": "vit_large_patch14_dinov2", "class_names": list(GSRC.CLASS_NAMES)},
            "data": {"camera": "CAM_FRONT", "input_hw": [378, 672]},
            "labels": {"ignore": "no label -> -1; 255 ignored too"},
            "protocol": {"loss": {"ignore_index": -1}}}
    result = probe.rgb_config_precheck(good)
    assert result["compatible"] is True and result["reasons"] == []
    assert result["checks"]["class_names_order"]["equal_to_protocol"] is True
    for mutate, needle in (
        (lambda c: c["model"].update({"class_names": list(reversed(GSRC.CLASS_NAMES))}), "class order"),
        (lambda c: c["model"].update({"classes": 15}), "model.classes"),
        (lambda c: c["data"].update({"camera": "CAM_BACK"}), "camera"),
        (lambda c: c["data"].update({"input_hw": [900, 1600]}), "input_hw"),
        (lambda c: c["protocol"]["loss"].update({"ignore_index": 255}), "ignore_index"),
        (lambda c: c["labels"].update({"ignore": "no ignore"}), "does not declare -1"),
        (lambda c: c["labels"].update({"ignore": "-1 only"}), "255"),
        (lambda c: c["model"].update({"name": "resnet50"}), "DINOv2"),
    ):
        mutated = json.loads(json.dumps(good))
        mutate(mutated)
        checked = probe.rgb_config_precheck(mutated)
        assert checked["compatible"] is False
        assert any(needle in reason for reason in checked["reasons"]), (needle, checked["reasons"])
    undeclared = json.loads(json.dumps(good))
    undeclared["model"].pop("class_names")
    checked = probe.rgb_config_precheck(undeclared)
    assert checked["compatible"] is False and checked["checks"]["class_names_order"] == "not_declared_in_config"


# ============================================================================ report / JSON strictness
def test_strict_json_converts_nonfinite_and_numpy():
    payload = {"nan": float("nan"), "inf": float("inf"), "ninf": float("-inf"),
               "np_f": np.float32(np.nan), "np_i": np.int64(7), "np_b": np.bool_(True),
               "path": Path("probe.json"), "array": np.array([1.5, np.nan]), "tuple": (1, 2)}
    text = probe.strict_json_dumps(payload)
    assert "NaN" not in text and "Infinity" not in text
    reloaded = json.loads(text)
    assert reloaded["nan"] is None and reloaded["inf"] is None and reloaded["ninf"] is None
    assert reloaded["np_f"] is None and reloaded["np_i"] == 7 and reloaded["np_b"] is True
    assert reloaded["path"] == "probe.json" and reloaded["array"] == [1.5, None] and reloaded["tuple"] == [1, 2]
    with pytest.raises(TypeError):
        probe._to_builtin(object())


def test_report_all_pending_has_no_measured_label():
    payload = _all_pending_probe()
    report = probe.build_probe_report(payload)
    for heading in ("## 1. DINO", "## 2. 独立深度支持率", "## 3. 单元多数图", "## 4. 真实 yaw",
                    "## 5. 搜索窗", "## 6. 人工水平", "## 7. 同权重强制", "## 8. 错误场景集中度",
                    "## 9. GPU 显存与吞吐", "## RGB-head"):
        assert heading in report
    assert "测量 measured" not in report
    assert report.count("待定 pending") >= 10
    assert "full_val_claim=False" in report
    assert report.count("**待定 pending**") >= 10
    # rendered JSON is strict and round-trips
    json.loads(probe.strict_json_dumps(payload))


def test_report_measured_sections_render_tables():
    # assemble a measured payload from the same synthetic accumulators used by self-check
    depth = probe.DepthSupportAccumulator()
    depth.add_frame(probe.synthetic_depth_meta())
    oracle = probe.CellOracleAccumulator()
    oracle.add_frame(probe.synthetic_oracle_meta())
    rotations, translations, intrinsics = probe.synthetic_extrinsics()
    yaw_meta = probe.synthetic_yaw_meta()
    yaw = probe.YawDisplacementAccumulator()
    yaw.add_frame(probe.clean_meta_arrays(yaw_meta)["coord"], rotations, translations, intrinsics, meta=yaw_meta)
    search = probe.SearchWindowAccumulator()
    search.add_frame(probe.synthetic_oracle_meta(), rotations=rotations, translations=translations)
    feature = probe.FeatureDiffAccumulator(radii=(2, 14))
    l2, cosine, _ok = probe.feature_difference(np.ones((2, 1024), np.float32), np.zeros((2, 1024), np.float32))
    feature.add(2, "du_plus", l2, cosine)
    feature.note_points(2, 2)
    payload = _all_pending_probe()
    payload["sections"].update({
        "1_feature_neighborhood": feature.result(dino_only=True),
        "2_independent_depth_support": depth.result(),
        "3_cell_oracle": oracle.result(),
        "4_yaw_displacement": yaw.result(),
        "5_search_window": search.result(),
    })
    report = probe.build_probe_report(payload)
    assert "测量 measured" in report and "待定 pending" in report
    assert "85.71%" in report                    # 6/7 independent depth support rate
    assert "76.47%" in report                    # 13/17 centre correct
    assert "25.00%" in report                    # 1/4 wrong-centre inside F9 window
    assert "OFFLINE ORACLE ONLY" in oracle.result()["note"] or "离线 oracle" in report
    # strict JSON roundtrip including measured + pending mix
    reloaded = json.loads(probe.strict_json_dumps(payload))
    assert reloaded["sections"]["2_independent_depth_support"]["overall"]["support_rate"] == pytest.approx(6.0 / 7.0)
    assert reloaded["sections"]["3_cell_oracle"]["oracle"] is True
    assert reloaded["sections"]["6_correction_ability"]["status"] == "pending"


# ============================================================================ pending / not_applicable / subset logic
def test_ability_missing_weight_is_pending_without_forward():
    args = SimpleNamespace(weight=None, ability_frames=150)
    sections, extra = probe.run_ability_sections(args, {}, None, 0, {}, "dv", Path("."))
    for key in ("6", "7", "8"):
        assert sections[key]["status"] == "pending"
        assert "no --weight" in sections[key]["reason"]
        assert sections[key].get("subset") is True
    assert sections["6"]["ability_frames"] == 0
    assert extra["pairs"] is None and sections["pair_files"] == {}


def test_ability_b0_config_is_not_applicable():
    args = SimpleNamespace(weight="model_last.pth", ability_frames=150)
    model_ctx = {"gsrc_enabled": False, "device": "cpu"}
    sections, _extra = probe.run_ability_sections(args, {}, model_ctx, 6019, {}, "dv", Path("."))
    for key in ("6", "7", "8"):
        assert sections[key]["status"] == "not_applicable"
        assert "B0" in sections[key]["reason"]
    assert sections["pair_files"] == {}


def test_ability_cpu_only_is_pending():
    torch = pytest.importorskip("torch")
    args = SimpleNamespace(weight="model_last.pth", ability_frames=150)
    model_ctx = {"gsrc_enabled": True, "device": torch.device("cpu"), "model": object(), "gsrc_network": object()}
    sections, _extra = probe.run_ability_sections(args, {}, model_ctx, 100, {}, "dv", Path("."))
    for key in ("6", "7", "8"):
        assert sections[key]["status"] == "pending"
        assert "CUDA unavailable" in sections[key]["reason"]


def test_benchmark_cpu_is_pending_with_gpu_claimed_false():
    torch = pytest.importorskip("torch")
    args = SimpleNamespace(benchmark_warmup=50, benchmark_frames=500, dino_cache=False,
                           baseline_weight=None, baseline_config=None, weight=None, limit=None)
    runtime = {"device": torch.device("cpu"), "cuda_available": False}
    section = probe.run_benchmark_section(args, runtime, None, None, 100,
                                          {"enabled": False}, {"frames_total": 100})
    assert section["status"] == "pending"
    assert section["device"] == "cpu" and section["gpu_claimed"] is False and section["cuda_available"] is False
    assert section["conditions"] == {}
    assert "CUDA unavailable" in section["reason"]
    assert section["baseline"]["status"] == "not_applicable"


def test_benchmark_no_weight_on_cuda_is_pending_not_fabricated():
    torch = pytest.importorskip("torch")
    args = SimpleNamespace(benchmark_warmup=50, benchmark_frames=500, dino_cache=False,
                           baseline_weight=None, baseline_config=None, weight=None, limit=None)
    runtime = {"device": torch.device("cuda"), "cuda_available": True}
    section = probe.run_benchmark_section(args, runtime, None, None, 100,
                                          {"enabled": False}, {"frames_total": 100})
    assert section["status"] == "pending" and "no --weight" in section["reason"]
    assert section["conditions"] == {} and section["device"] == "cuda" and section["gpu_claimed"] is True


def test_pending_helpers_have_reason_and_status():
    item = probe.pending("because", extra=1)
    assert item == {"status": "pending", "reason": "because", "extra": 1}
    item = probe.not_applicable("n/a")
    assert item["status"] == "not_applicable" and item["reason"] == "n/a"
    assert probe.rate(1, 0) is None and probe.rate(1, 4) == 0.25
    assert probe.percent(1, 0) is None and probe.percent(1, 4) == 25.0


# ============================================================================ CLI real-path pending handling
def test_cli_real_run_with_missing_paths_is_all_pending_and_strict(tmp_path, capsys):
    out_dir = tmp_path / "probe_out"
    code = probe.main(["--paths", str(tmp_path / "no_paths.json"),
                       "--config", str(GSRC_DIR / "configs" / "gsrc_base_50ep.json"),
                       "--out", str(out_dir), "--limit", "10", "--ability-frames", "4",
                       "--benchmark-frames", "3"])
    assert code == 0
    probe_path = out_dir / "probe.json"
    report_path = out_dir / "probe_report.md"
    assert probe_path.is_file() and report_path.is_file()
    text = probe_path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    payload = json.loads(text)
    assert payload["schema"] == "gsrc_probe_v1"
    assert set(payload["sections"]) == {
        "1_feature_neighborhood", "2_independent_depth_support", "3_cell_oracle", "4_yaw_displacement",
        "5_search_window", "6_correction_ability", "7_forced_lambda_zero", "8_error_concentration",
        "9_memory_throughput", "rgb_head"}
    for name, section in payload["sections"].items():
        assert section["status"] == "pending", name
        assert section["reason"], name
    assert payload["sections"]["6_correction_ability"]["subset"] is True
    assert payload["sections"]["9_memory_throughput"]["gpu_claimed"] is False
    assert payload["sections"]["9_memory_throughput"]["conditions"] == {}
    assert payload["sections"]["9_memory_throughput"]["device"] == "cpu"
    assert payload["run"]["subset"] is True
    assert payload["run"]["subset_flags"]["sections_1_5"] is True
    assert payload["run"]["subset_flags"]["ability"] is True
    assert payload["run"]["full_val_claim"] is False
    assert payload["run"]["gpu_claimed"] is False
    assert payload["weight"]["loaded"] is False
    assert payload["rgb_head"]["status"] == "pending"
    report = report_path.read_text(encoding="utf-8")
    assert "待定 pending" in report and "测量 measured" not in report
    assert "待定 pending" in report and "full_val_claim=False" in report
    assert not (out_dir / "pairs_active_vs_forced_center.json").exists()
    assert not (out_dir / "pairs_active_vs_point_head.json").exists()
    assert "schema=gsrc_probe_v1" in capsys.readouterr().out


def test_cli_refuses_to_overwrite_existing_output(tmp_path):
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    (out_dir / "probe.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        probe.main(["--paths", "x.json", "--config", "y.json", "--out", str(out_dir)])


def test_cli_argument_validation():
    with pytest.raises(SystemExit, match="--weight requires"):
        probe.main(["--paths", "p.json", "--config", "c.json", "--out", "o", "--weight", "w.pth"])
    with pytest.raises(SystemExit, match="--weight-role requires"):
        probe.main(["--paths", "p.json", "--config", "c.json", "--out", "o", "--weight-role", "last"])
    with pytest.raises(SystemExit, match="must be given together"):
        probe.main(["--paths", "p.json", "--config", "c.json", "--out", "o", "--baseline-weight", "b.pth"])
    with pytest.raises(SystemExit, match="--limit must be"):
        probe.main(["--paths", "p.json", "--config", "c.json", "--out", "o", "--limit", "0"])


def test_parse_args_defaults():
    args = probe.parse_args(["--paths", "p", "--config", "c", "--out", "o"])
    assert args.gpu == "0" and args.ability_frames == 150 and args.benchmark_warmup == 50
    assert args.benchmark_frames == 500 and args.limit is None
    assert args.weight is None and args.baseline_weight is None and args.rgb_weight is None
    assert args.dino_cache is False and args.self_check is False and args.allow_subset is False
    args = probe.parse_args(["--paths", "p", "--config", "c", "--out", "o", "--gpu", "1", "--weight", "w",
                             "--weight-role", "last", "--baseline-weight", "b", "--baseline-config", "bc",
                             "--rgb-weight", "rw", "--rgb-config", "rc", "--limit", "5", "--ability-frames", "7",
                             "--benchmark-warmup", "2", "--benchmark-frames", "3", "--dino-cache", "--allow-subset"])
    assert (args.gpu, args.weight_role, args.limit, args.ability_frames, args.benchmark_warmup, args.benchmark_frames) == (
        "1", "last", 5, 7, 2, 3)
    assert args.dino_cache is True and args.allow_subset is True
    with pytest.raises(SystemExit):
        probe.parse_args(["--gpu", "2"])
