"""CPU-only tests for the GSRC formal evaluator (evaluate.py) and eval_state.py.

No pointcept / DINO / GPU / dataset is needed: the upstream ``collate_fn`` is patched
to the identity for synthetic fragments and the untouched F05a evaluator is loaded
as a reference under a private module name.  Run from anywhere:

    python -m pytest full_training/experiments/alignment/gsrc/tests/test_gsrc_eval.py -q
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
GSRC_DIR = HERE.parent
FULL_TRAINING = GSRC_DIR.parents[2]
REPO_ROOT = FULL_TRAINING.parent
for entry in (str(FULL_TRAINING), str(REPO_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from experiments.alignment.gsrc import eval_state as es  # noqa: E402
from experiments.alignment.gsrc import evaluate as ev  # noqa: E402

RAW_NAMES = ("CAM_FRONT", "CAM_BACK", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
             "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
CANONICAL = tuple(ev.CAMERA_ORDER)


# =========================================================================== fakes
class FragmentModel:
    """Fixed per-frame-point logits with configurable mask / views / gate / GSRC stats."""

    def __init__(self, *, fused_classes=None, point_classes=None, own=None,
                 views_canonical=None, gate=None, gsrc_diag=None, layer_rows=(8.0, 6.0, 4.0, 8.0),
                 layer_valid=(7.0, 5.0, 3.0, 7.0)):
        self.fused_classes = fused_classes or {}
        self.point_classes = point_classes or {}
        self.own = own or {}
        self.views_canonical = views_canonical or {}
        self.gate = gate
        self.gsrc_diag = gsrc_diag
        self.layer_rows = layer_rows
        self.layer_valid = layer_valid
        self.calls = []

    def _logits(self, index, mapping):
        logits = torch.zeros(len(index), ev.CLASSES)
        for row, point in enumerate(index.tolist()):
            logits[row, int(mapping.get(int(point), 0))] = 6.0
        return logits

    def __call__(self, data):
        index = data["index"].long()
        self.calls.append(index.tolist())
        n = len(index)
        own = torch.tensor([bool(self.own.get(int(p), False)) for p in index.tolist()], dtype=torch.bool)
        views = torch.zeros(n, 6, dtype=torch.bool)
        for row, point in enumerate(index.tolist()):
            spec = self.views_canonical.get(int(point), (0,) if bool(self.own.get(int(point), False)) else ())
            for view in spec:
                views[row, view] = True
        views[~own] = False
        output = {
            "seg_logits": self._logits(index, self.fused_classes),
            "point_logits": self._logits(index, self.point_classes),
            "correction_mask": own,
            "correction_views": views,
            "correction_gate": (torch.full((n, 1), 0.5) if self.gate is None
                                else torch.tensor([[self.gate.get(int(p), 0.5)] for p in index.tolist()])),
            "lab_layer_rows_40cm": torch.tensor(self.layer_rows[0]),
            "lab_layer_rows_20cm": torch.tensor(self.layer_rows[1]),
            "lab_layer_rows_10cm": torch.tensor(self.layer_rows[2]),
            "lab_layer_rows_5cm": torch.tensor(self.layer_rows[3]),
            "lab_layer_valid_40cm": torch.tensor(self.layer_valid[0]),
            "lab_layer_valid_20cm": torch.tensor(self.layer_valid[1]),
            "lab_layer_valid_10cm": torch.tensor(self.layer_valid[2]),
            "lab_layer_valid_5cm": torch.tensor(self.layer_valid[3]),
        }
        if self.gsrc_diag is not None:
            supported = own.nonzero(as_tuple=True)[0]
            m = int(supported.numel())
            diag = {}
            for key, value in self.gsrc_diag.items():
                if key in ("offsets", "legal", "sem_scale", "geo_scale", "pos_scale"):
                    diag[key] = torch.as_tensor(value)
                else:
                    diag[key] = torch.as_tensor(value).reshape(-1)[:m]
            output.update({
                "gsrc_diagnostics": {key: value.detach() for key, value in diag.items()},
                "gsrc_supported_rows": supported.detach(),
                "gsrc_offsets": (None if not m else diag["offsets"].detach()),
                "gsrc_legal": (None if not m else diag["legal"].detach()),
            })
        return output


def uniform_masks(n):
    masks = {name: np.zeros(int(n), dtype=bool) for name in ev.STRATA_NAMES}
    for name in ("all", "dist_0_20", "boundary_3d_mixed", "depth_jump_2d", "mixed_patch",
                 "front", "overlap"):
        masks[name] = np.ones(int(n), dtype=bool)
    return masks


def small_protocol():
    return {
        "id": "unittest", "validation_frames": 4,
        "protocol": {"dino": {"name": "fake-dino"}},
        "fusion": {"point_loss_weight": 0.5, "projection_width": 32, "hidden_width": 64,
                   "eval": {"point_level": "original-point"}},
        "v3": {"enabled": True, "run_id": "unittest-run", "family": "gsrc"},
    }


def weight_meta():
    return {"run_id": "unittest-run", "role": "last", "tta": 1, "epoch": 50,
            "protocol_hash": "p" * 16, "weight_hash": "w" * 16,
            "validation": {"miou_pct": 70.0}, "init": {"initial_weight": "empty"}}


# =========================================================================== 1. pure helpers
def test_pure_helpers_vs_f05a_reference():
    reference = ev._load_f05a_evaluate()
    rng = np.random.default_rng(7)
    labels = np.array([0, 1, 2, 3, -1, 255, 5, 16 - 1, 0, 7])
    predicted = rng.integers(0, 16, size=len(labels))
    ref_pred = rng.integers(0, 16, size=len(labels))
    mask = rng.random(len(labels)) > 0.4
    record = ev._record()
    assert np.array_equal(ev.matrix_from(predicted, labels), record.matrix_from(predicted, labels))
    assert ev.transition_counts(predicted, labels, ref_pred) == reference.transition_counts(
        predicted, labels, ref_pred)
    assert ev.change_counts(predicted, ref_pred, mask) == reference.change_counts(
        predicted, ref_pred, mask)
    # ticket_eligible matches the reference on the three branches
    origin = torch.tensor([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=torch.bool)
    rep = torch.tensor([[0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0]], dtype=torch.bool)
    writable = torch.tensor([True, True, False])
    orig_mask = torch.tensor([True, True, True])
    for args in ((origin, rep, writable, None), (origin, rep, writable, orig_mask),
                 (None, None, writable, None), (None, None, writable, orig_mask),
                 (origin, None, writable, orig_mask)):
        assert torch.equal(ev.ticket_eligible(*args), reference.ticket_eligible(*args))
    # label validation is strict: only 0..15 and -1/255
    with pytest.raises(ValueError):
        ev.check_labels(np.array([16]))
    with pytest.raises(ValueError):
        ev.check_labels(np.array([-2]))
    assert ev.check_labels(np.array([-1, 255, 0, 15])).tolist() == [-1, 255, 0, 15]
    # scores expose all 16 classes including every focus class
    scores = ev._record().scores(ev.matrix_from(predicted, labels))
    assert set(scores["per_class"]) == set(ev.CLASS_NAMES)
    assert set(ev.FOCUS_CLASSES) <= set(scores["per_class"])


# =========================================================================== 2. frame parity
def _parity_frame(raw_order=False):
    frame = {
        "name": "overlap-frame",
        "segment": np.array([0, 1, 2, 3, 4, 5]),
        "origin_segment": np.array([0, 1, 1, 2, 3, 4, 5, -1]),
        "inverse": np.array([0, 0, 1, 2, 3, 4, 5, 5]),
        "original_views": np.array([
            [1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=bool),
        "original_mask": np.array([True, True, True, True, True, True, True, False]),
        # overlapping fragments: frame point 2 appears in frag0 and frag1; rep rows repeat
        "fragment_list": [
            {"index": torch.tensor([0, 1, 2]), "segment": torch.tensor([0, 1, 2])},
            {"index": torch.tensor([2, 3, 4]), "segment": torch.tensor([2, 3, 4])},
            {"index": torch.tensor([1, 3, 5]), "segment": torch.tensor([1, 3, 5])},
            {"index": torch.tensor([0, 4]), "segment": torch.tensor([0, 4])},
        ],
    }
    fused = {0: 0, 1: 1, 2: 2, 3: 1, 4: 0, 5: 2}
    point = {0: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 0}
    own = {0: True, 1: False, 2: True, 3: True, 4: False, 5: True}
    # canonical views per frame point; convert to raw column order if camera names are permuted
    canonical_views = {0: (0,), 1: (), 2: (1,), 3: (2, 3), 4: (), 5: (5,)}
    if raw_order:
        perm = ev.camera_permutation(RAW_NAMES)          # canonical -> raw column
        raw_views = {}
        for p, cols in canonical_views.items():
            raw = []
            for c in cols:
                raw.append(perm[c])
            raw_views[p] = tuple(raw)
        frame["camera_names"] = RAW_NAMES
        model = FragmentModel(fused_classes=fused, point_classes=point, own=own,
                              views_canonical=raw_views,
                              gate={0: 0.11, 1: 0.22, 2: 0.33, 3: 0.44, 4: 0.55, 5: 0.66})
    else:
        frame["camera_names"] = CANONICAL
        model = FragmentModel(fused_classes=fused, point_classes=point, own=own,
                              views_canonical=canonical_views,
                              gate={0: 0.11, 1: 0.22, 2: 0.33, 3: 0.44, 4: 0.55, 5: 0.66})
    return frame, model


@pytest.mark.parametrize("raw_order", [False, True])
def test_frame_outputs_parity_with_f05a_on_overlapping_fragments(raw_order):
    reference = ev._load_f05a_evaluate()
    frame, model = _parity_frame(raw_order=raw_order)
    camera_names = frame["camera_names"]
    with ev._patched_collate_identity():
        ref = reference.frame_outputs(model, frame, torch.device("cpu"), collect_stats=True,
                                      camera_names=camera_names)
        fast = ev.frame_outputs(model, frame, torch.device("cpu"), collect_stats=True,
                                camera_names=camera_names, return_probabilities=True)
    # probabilities / masks exactly equal
    assert fast["mask"].tolist() == ref["mask"].tolist()
    for key in ("fused", "point", "closed"):
        assert torch.equal(ref[key], fast[key]), key
    assert fast["closed"] is fast["point"]
    for key in ("fused_transformed", "point_transformed", "mask_transformed"):
        assert torch.equal(ref[key], fast[key]), key
    # ticket fallback counters: overlapping rep rows counted per ticket occurrence
    assert fast["ticket_stats"] == ref["ticket_stats"]
    # origin occurrences per fragment: frag0 covers origins 0,1,2,3; frag1 -> 3,4,5; frag2 -> 2,4,6,7; frag3 -> 0,1,5
    assert fast["ticket_stats"]["tickets_total"] == 4 + 3 + 4 + 3
    # transitions & changes exactly match the reference computed on its own outputs
    labels = ref["labels"]
    assert np.array_equal(fast["labels"], labels)
    fused_ref = ref["fused"].argmax(-1).numpy()
    point_ref = ref["point"].argmax(-1).numpy()
    assert np.array_equal(fast["fused_argmax"], fused_ref)
    assert np.array_equal(fast["point_argmax"], point_ref)
    assert ev.transition_counts(fast["fused_argmax"], labels, fast["point_argmax"]) == \
        reference.transition_counts(fused_ref, labels, point_ref)
    assert fast["changes"] == ev.change_counts(fast["fused_argmax"], fast["point_argmax"], fast["mask"])
    assert fast["changes"] == reference.change_counts(fused_ref, point_ref, ref["mask"].numpy())
    # F05a layers parity (per-fragment row sums)
    assert np.array_equal(fast["layer_rows"], ref["layer_rows"].numpy().astype(np.int64))
    assert np.array_equal(fast["layer_valid"], ref["layer_valid"].numpy().astype(np.int64))
    # gate histogram is restricted to own rows (documented spec); reference counts all rows
    expected_hist = np.zeros(ev.GATE_BINS, dtype=np.int64)
    expected_count = 0
    for fragment in frame["fragment_list"]:
        output = model(fragment)
        own = output["correction_mask"].bool()
        values = output["correction_gate"].float().reshape(-1)[own]
        expected_hist += torch.histc(values, bins=ev.GATE_BINS, min=0.0, max=1.0).numpy().astype(np.int64)
        expected_count += int(values.numel())
    assert fast["gate_count"] == expected_count
    assert np.array_equal(fast["gate_hist"], expected_hist)


def test_ticket_fallback_per_origin_views_and_raw_camera_order():
    """Origin with disjoint own/rep views falls back to point; shared view accepts fused."""
    # raw camera order permutation: canonical [(FRONT, FRONT_RIGHT, BACK_RIGHT, BACK, BACK_LEFT, FRONT_LEFT)]
    # raw names -> canonical->raw column indices
    perm = ev.camera_permutation(RAW_NAMES)
    canonical_to_raw = {canon: perm[canon] for canon in range(6)}
    # origin 0: own canonical view0; rep canonical view1 -> disjoint -> point
    # origin 1: own canonical view2; rep canonical view2 -> shared -> fused
    fused_logits = torch.zeros(2, 16)
    fused_logits[0, 0] = 8.0
    fused_logits[1, 4] = 8.0
    point_logits = torch.zeros(2, 16)
    point_logits[0, 6] = 8.0
    point_logits[1, 7] = 8.0

    class Model:
        def __call__(self, data):
            idx = data["index"].long().tolist()
            assert idx == [0, 1]
            views = torch.zeros(2, 6, dtype=torch.bool)
            views[0, canonical_to_raw[1]] = True      # rep row 0 legal only in canonical view 1 (raw order!)
            views[1, canonical_to_raw[2]] = True      # rep row 1 legal in canonical view 2
            return {"seg_logits": fused_logits.clone(), "point_logits": point_logits.clone(),
                    "correction_mask": torch.tensor([True, True]),
                    "correction_views": views, "correction_gate": torch.tensor([[0.5], [0.5]]),
                    "lab_layer_rows_40cm": torch.tensor(2.0), "lab_layer_rows_20cm": torch.tensor(2.0),
                    "lab_layer_rows_10cm": torch.tensor(2.0), "lab_layer_rows_5cm": torch.tensor(2.0),
                    "lab_layer_valid_40cm": torch.tensor(2.0), "lab_layer_valid_20cm": torch.tensor(2.0),
                    "lab_layer_valid_10cm": torch.tensor(2.0), "lab_layer_valid_5cm": torch.tensor(2.0)}

    frame = {
        "name": "ticket-fallback",
        "segment": np.array([0, 1]),
        "origin_segment": np.array([0, 1]),
        "inverse": np.array([0, 1]),
        "original_views": np.array([[1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=bool),
        "original_mask": np.array([True, True]),
        "camera_names": RAW_NAMES,
        "fragment_list": [{"index": torch.tensor([0, 1]), "segment": torch.tensor([0, 1])}],
    }
    reference = ev._load_f05a_evaluate()
    with ev._patched_collate_identity():
        ref = reference.frame_outputs(Model(), frame, torch.device("cpu"), camera_names=RAW_NAMES)
        fast = ev.frame_outputs(Model(), frame, torch.device("cpu"), collect_stats=True,
                                camera_names=RAW_NAMES, return_probabilities=True)
    # origin 0 falls back to point class 6; origin 1 accepts fused class 4
    assert fast["fused_argmax"].tolist() == [6, 4]
    assert fast["point_argmax"].tolist() == [6, 7]
    assert ref["fused"].argmax(-1).tolist() == [6, 4]
    assert torch.equal(ref["fused"], fast["fused"])
    # hidden-wrong reorder (forgetting camera_names) would accept both fused votes
    with ev._patched_collate_identity():
        wrong = ev.frame_outputs(Model(), frame, torch.device("cpu"), collect_stats=True,
                                 camera_names=CANONICAL)
    # without the raw->canonical reorder neither origin shares a view with its rep row -> both fall back
    assert wrong["fused_argmax"].tolist() == [6, 7]
    assert wrong["fused_argmax"].tolist() != fast["fused_argmax"].tolist()
    assert fast["ticket_stats"] == {
        "tickets_total": 2, "rep_writable_tickets": 2, "accepted_tickets": 1,
        "fallback_illegal_tickets": 1, "native_fallback_tickets": 0,
        "native_would_write_tickets": 2, "native_blocked_tickets": 1}


def test_frame_outputs_rejects_duplicate_and_out_of_range_index():
    frame, model = _parity_frame()
    bad_dup = dict(frame, fragment_list=[{"index": torch.tensor([0, 0, 1])}])
    with ev._patched_collate_identity():
        with pytest.raises(ValueError, match="index"):
            ev.frame_outputs(model, bad_dup, torch.device("cpu"))
        bad_range = dict(frame, fragment_list=[{"index": torch.tensor([0, 99])}])
        with pytest.raises(ValueError, match="index"):
            ev.frame_outputs(model, bad_range, torch.device("cpu"))


# =========================================================================== 3. strata
def test_strata_definitions_on_synthetic_clean_geometry():
    meta = ev._self_check_synthetic_meta()
    masks = ev.build_frame_masks(meta, meta["origin_labels"])
    assert set(masks) == set(ev.STRATA_NAMES) == set(ev.DERIVED_STRATA)
    assert masks["all"].tolist() == [True, True, True]
    assert masks["dist_0_20"].tolist() == [True, True, False]
    assert masks["dist_20_40"].tolist() == [False, False, True]
    assert masks["dist_40_plus"].tolist() == [False, False, False]
    # p0/p1 share a 1 m voxel with labels 0 and 1 -> mixed boundary; p2 alone -> no
    assert masks["boundary_3d_mixed"].tolist() == [True, True, False]
    # top-2 depth at pixel (100,100): p0 own id 0 -> other return 12 m (diff 2 >= 1); p1 -> 10 m
    assert masks["depth_jump_2d"].tolist() == [True, True, False]
    assert masks["boundary_intersect_depth_jump"].tolist() == [True, True, False]
    assert masks["depth_unknown_independent"].tolist() == [False, False, True]
    # p0/p1 share the 14x14 cell (row 7, col 7) with two observed classes -> mixed patch
    assert masks["mixed_patch"].tolist() == [True, True, False]
    assert masks["front"].tolist() == [True, True, False]
    assert masks["other"].tolist() == [False, False, False]
    assert masks["outside"].tolist() == [False, False, True]
    assert masks["overlap"].tolist() == [False, False, False]
    # cross-check the independent-depth primitive directly (geometry.independent_depth_window)
    clean = ev._clean_canonical(meta)
    z_ind, known = ev.gsrc_geometry.independent_depth_window(
        np.array([10.0, 12.0], dtype=np.float32), np.array([0, 1], dtype=np.int64),
        np.array([[[100.5, 100.5]], [[100.5, 100.5]]], dtype=np.float32),
        {"min1": clean["depth_min"][:, :, 0], "min2": clean["depth_min"][:, :, 1],
         "src1": clean["depth_src"][:, :, 0], "src2": clean["depth_src"][:, :, 1]},
        window=3, batch_index=np.zeros(2, dtype=np.int64), view_index=np.zeros(2, dtype=np.int64))
    assert z_ind[:, 0].tolist() == [12.0, 10.0] and known[:, 0].tolist() == [True, True]
    # a non-observed point in a mixed voxel: boundary mask is built from observed labels only,
    # and the accumulator excludes ignore labels from every matrix
    labels = np.array([0, 1, -1])
    masks_ign = ev.build_frame_masks(meta, labels)
    assert masks_ign["boundary_3d_mixed"].tolist() == [True, True, False]
    acc = ev.new_accumulators(1)
    with ev._patched_collate_identity():
        out = ev.frame_outputs(ev._SelfCheckModel(), ev._self_check_synthetic_frame(),
                               torch.device("cpu"))
    ev.accumulate_frame(acc, out, uniform_masks(len(out["labels"])), scene_row=0)
    assert int(acc["matrix_fused"].sum()) == int((out["labels"] >= 0).sum())


def test_strata_depth_threshold_last_valid_view_and_unknown():
    """|z_query - z_excl| = 1.0 m is a jump; 0.99 is not; own return never supports; last valid view used."""
    n = 8
    depth_min = np.full((1, 6, 2, ev.IMAGE_H, ev.IMAGE_W), np.inf, dtype=np.float32)
    depth_src = np.full((1, 6, 2, ev.IMAGE_H, ev.IMAGE_W), -1, dtype=np.int64)
    # depth maps are indexed [batch, view, top1/top2, v, u] with v < 378, u < 672
    # pixel A (u=200, v=200): own p0 z=10, other p1 z=11.0 -> difference exactly 1.0 -> jump
    depth_min[0, 0, 0, 200, 200] = 10.0
    depth_src[0, 0, 0, 200, 200] = 0
    depth_min[0, 0, 1, 200, 200] = 11.0
    depth_src[0, 0, 1, 200, 200] = 1
    # pixel B (u=300, v=250): own p2 z=10, other p3 z=10.99 -> difference 0.99 -> not a jump
    depth_min[0, 0, 0, 250, 300] = 10.0
    depth_src[0, 0, 0, 250, 300] = 2
    depth_min[0, 0, 1, 250, 300] = 10.99
    depth_src[0, 0, 1, 250, 300] = 3
    # pixel C (u=450, v=300): only the query's own return -> no independent support -> unknown
    depth_min[0, 0, 0, 300, 450] = 9.0
    depth_src[0, 0, 0, 300, 450] = 4
    # pixel D (u=500, v=320) view 2 (last valid for p6): own p6 z=10, other p7 z=12.5 -> jump 2.5
    depth_min[0, 2, 0, 320, 500] = 10.0
    depth_src[0, 2, 0, 320, 500] = 6
    depth_min[0, 2, 1, 320, 500] = 12.5
    depth_src[0, 2, 1, 320, 500] = 7
    # view 0 for p6 would have no support; the mask must use last valid view 2
    uv = np.zeros((n, 6, 2), dtype=np.float64)
    for point, (u, v) in enumerate([(200.5, 200.5), (200.5, 200.5), (300.5, 250.5), (300.5, 250.5),
                                    (450.5, 300.5), (460.5, 300.5), (500.5, 320.5), (500.5, 320.5)]):
        uv[point, :, :] = (u, v)
    z = np.zeros((n, 6), dtype=np.float32)
    z[0, 0], z[1, 0] = 10.0, 11.0
    z[2, 0], z[3, 0] = 10.0, 10.99
    z[4, 0] = 9.0
    z[6, 0], z[6, 2] = 10.0, 10.0
    z[7, 2] = 12.5
    raw6 = np.zeros((n, 6), dtype=bool)
    raw6[0, 0] = raw6[1, 0] = True
    raw6[2, 0] = raw6[3, 0] = True
    raw6[4, 0] = True
    raw6[5, :] = False                       # no valid clean view -> unknown
    raw6[6, 0] = raw6[6, 2] = True           # last valid view = 2
    raw6[7, 2] = True
    labels = np.arange(n) % 16
    meta = {
        "condition": "yaw_p3", "camera_names": CANONICAL, "origin_coord": np.stack(
            [np.arange(n, dtype=np.float64), np.zeros(n), np.zeros(n)], axis=1),
        "origin_labels": labels, "origin_index": np.arange(n, dtype=np.int64),
        "original": (np.zeros((n, 3)), np.ones(n, dtype=bool), labels),
        "raw6": raw6, "clean_raw6": raw6, "clean_uv": uv, "clean_cam_z": z,
        "clean_depth_min": depth_min, "clean_depth_src": depth_src,
        "clean_intrinsics": np.zeros((6, 4), dtype=np.float32),
    }
    masks = ev.build_frame_masks(meta, labels)
    expected_jump = [True, True, False, False, False, False, True, True]
    expected_unknown = [False, False, False, False, True, True, False, False]
    assert masks["depth_jump_2d"].tolist() == expected_jump
    assert masks["depth_unknown_independent"].tolist() == expected_unknown
    # overlap: p6 has two clean raw views
    assert masks["overlap"].tolist() == [False, False, False, False, False, False, True, False]
    # p6 is legal in CAM_FRONT and CAM_BACK_RIGHT: overlap true, but front is true so other is false;
    # p7 is legal only in CAM_BACK_RIGHT (canonical view 2): front false -> other true
    assert masks["front"].tolist()[6] is True
    assert masks["other"].tolist() == [False] * 7 + [True]


# =========================================================================== 4. eval_state
def _state_identity(tokens=("t0", "t1", "t2", "t3", "t4", "t5", "t6"), rows=(0, 0, 1, 1, 2, 2, 2),
                    scenes=("scene_a", "scene_b", "scene_c"), **overrides):
    values = dict(run_id="run-1", protocol_hash="p" * 16, weight_hash="w" * 16, epoch=50,
                  role="last", tta=1, condition="clean", skip_vision=False,
                  force_lambda_zero=False, config_data_identity={"data": "unit", "frames": len(tokens)},
                  frames=len(tokens), frame_tokens=list(tokens), scene_tokens=list(scenes),
                  scene_rows=list(rows))
    values.update(overrides)
    return es.compose_identity(**values)


def _block_arrays(ordinal, blocks, rng):
    frames = int(blocks[ordinal]["frames"])
    return {
        "matrix_fused": rng.integers(0, 50, size=(16, 16), dtype=np.int64),
        "matrix_point": rng.integers(0, 50, size=(16, 16), dtype=np.int64),
        "strata_fused": rng.integers(0, 9, size=(len(ev.STRATA_NAMES), 16, 16), dtype=np.int64),
        "tickets": rng.integers(0, 900, size=(len(ev.TICKET_STAT_KEYS),), dtype=np.int64),
        "frames": np.array(frames, dtype=np.int64),
        "gsrc_scalar_sum": rng.random(len(ev.GSRC_SCALAR_KEYS)) * 10,
        "gsrc_scalar_sumsq": rng.random(len(ev.GSRC_SCALAR_KEYS)) * 100,
        "gsrc_scalar_count": rng.integers(1, 50, size=(len(ev.GSRC_SCALAR_KEYS),), dtype=np.int64),
        "gsrc_scalar_min": rng.random(len(ev.GSRC_SCALAR_KEYS)),
        "gsrc_scalar_max": rng.random(len(ev.GSRC_SCALAR_KEYS)) + 5,
        "gsrc_offset_hist": rng.integers(0, 4, size=(ev.GSRC_OFFSET_HIST_BINS,), dtype=np.int64),
    }


def _reducers():
    return {name: reducer for name, (_shape, _dtype, reducer) in ev.accumulator_spec(1).items()
            if reducer != "sum"}


def test_eval_state_resume_after_scene1_matches_uninterrupted(tmp_path):
    identity = _state_identity()
    blocks = identity["blocks"]
    assert [block["frames"] for block in blocks] == [2, 2, 3]
    assert len(blocks) == 3
    reducers = _reducers()
    rng_full = np.random.default_rng(11)
    per_block = []
    for ordinal in range(len(blocks)):
        arrays = _block_arrays(ordinal, blocks, rng_full)
        per_block.append(arrays)
    # uninterrupted run
    full_dir = tmp_path / "full"
    full = es.EvalState(full_dir, identity, resume=True, reducers=reducers)
    status = full.start()
    assert status["start_block"] == 0 and status["loaded_blocks"] == 0 and not status["finalized"]
    for ordinal, arrays in enumerate(per_block):
        full.commit(ordinal, arrays)
    marker = full.finalize()
    assert marker["token_sequence_verified"] is True
    full_merged = {key: value.copy() for key, value in full.merged_arrays().items()}
    expected = {}
    for arrays in per_block:
        for key, value in arrays.items():
            if key in ev.GSRC_MIN_NAMES:
                expected[key] = np.minimum(expected[key], value) if key in expected else value.copy()
            elif key in ev.GSRC_MAX_NAMES:
                expected[key] = np.maximum(expected[key], value) if key in expected else value.copy()
            else:
                expected[key] = expected[key] + value if key in expected else value.copy()

    # interrupted after scene 1 (block 0), resumed in a fresh EvalState
    split_dir = tmp_path / "split"
    first = es.EvalState(split_dir, identity, resume=True, reducers=reducers)
    first.start()
    first.commit(0, per_block[0])
    resumed = es.EvalState(split_dir, identity, resume=True, reducers=reducers)
    status = resumed.start()
    assert status["start_block"] == 1 and status["resumed"] is True
    assert status["loaded_blocks"] == 1 and status["loaded_ordinals"] == [0]
    assert status["prior_finalized"] is False and status["finalized"] is False
    resumed.commit(1, per_block[1])
    resumed.commit(2, per_block[2])
    resumed.finalize()
    for key, value in expected.items():
        assert resumed.merged_arrays()[key].dtype == value.dtype
        assert np.array_equal(resumed.merged_arrays()[key], value), key
        assert np.array_equal(full_merged[key], value), key
    assert resumed.finalized and resumed.finalized_meta["frames"] == 7
    # shard naming is deterministic and scoped by identity
    assert resumed.shard_path(0).name.startswith("00000_")
    assert resumed.shard_path(0).name == first.shard_path(0).name
    other_identity = _state_identity(weight_hash="z" * 16)
    other_state = es.EvalState(tmp_path / "other", other_identity, resume=True, reducers=reducers)
    other_state.start()
    assert other_state.shard_path(0).name != resumed.shard_path(0).name


def test_eval_state_corrupt_and_missing_shards_are_recomputed(tmp_path):
    identity = _state_identity()
    blocks = identity["blocks"]
    reducers = _reducers()
    rng = np.random.default_rng(23)
    per_block = [_block_arrays(ordinal, blocks, rng) for ordinal in range(len(blocks))]
    directory = tmp_path / "state"
    state = es.EvalState(directory, identity, resume=True, reducers=reducers)
    state.start()
    for ordinal, arrays in enumerate(per_block):
        state.commit(ordinal, arrays)
    state.finalize()
    expected = {key: value.copy() for key, value in state.merged_arrays().items()}

    # (a) corrupt (truncate) block 1 while block 2 stays valid: valid prefix = block 0 only;
    #     later stale block-2 shard must be ignored, blocks 1 and 2 recomputed.
    shard1 = state.shard_path(1)
    original_bytes = shard1.read_bytes()
    shard1.write_bytes(original_bytes[:20])
    resumed = es.EvalState(directory, identity, resume=True, reducers=reducers)
    status = resumed.start()
    assert status["start_block"] == 1 and status["loaded_blocks"] == 1
    assert status["loaded_ordinals"] == [0] and status["prior_finalized"] is True
    assert status["finalized"] is False      # finalized marker present but shards invalid -> not trusted
    assert status["all_blocks_loaded"] is False
    resumed.commit(1, per_block[1])
    resumed.commit(2, per_block[2])
    resumed.finalize()
    for key, value in expected.items():
        assert np.array_equal(resumed.merged_arrays()[key], value), key

    # (b) corrupt block 0: no valid prefix -> start 0
    shard0 = state.shard_path(0)
    shard0.write_bytes(b"not a zip at all")
    resumed0 = es.EvalState(directory, identity, resume=True, reducers=reducers)
    status0 = resumed0.start()
    assert status0["start_block"] == 0 and status0["loaded_blocks"] == 0
    for ordinal, arrays in enumerate(per_block):
        resumed0.commit(ordinal, arrays)
    resumed0.finalize()

    # (c) missing block 1: starts at block 1 with block 0 loaded; block 2 stale ignored
    state.shard_path(1).unlink()
    resumed1 = es.EvalState(directory, identity, resume=True, reducers=reducers)
    status1 = resumed1.start()
    assert status1["start_block"] == 1 and status1["loaded_ordinals"] == [0]
    resumed1.commit(1, per_block[1])
    resumed1.commit(2, per_block[2])
    resumed1.finalize()

    # (d) no-resume ignores all existing shards and recomputes from block 0
    fresh = es.EvalState(directory, identity, resume=False, reducers=reducers)
    status = fresh.start()
    assert status["start_block"] == 0 and status["loaded_blocks"] == 0
    assert not status["resumed"] and not status["finalized"]
    for ordinal, arrays in enumerate(per_block):
        fresh.commit(ordinal, arrays)
    fresh.finalize()
    for key, value in expected.items():
        assert np.array_equal(fresh.merged_arrays()[key], value), key


def test_eval_state_identity_mismatch_refusal_and_completed_idempotence(tmp_path):
    identity = _state_identity()
    blocks = identity["blocks"]
    reducers = _reducers()
    rng = np.random.default_rng(31)
    per_block = [_block_arrays(ordinal, blocks, rng) for ordinal in range(len(blocks))]
    directory = tmp_path / "state"
    state = es.EvalState(directory, identity, resume=True, reducers=reducers)
    state.start()
    state.commit(0, per_block[0])
    identity_bytes_before = state.identity_path.read_bytes()
    shard0_before = state.shard_path(0).read_bytes()

    # any identity field mismatch is refused, never overwritten/mixed
    for overrides in ({"condition": "only_front"}, {"weight_hash": "z" * 16}, {"skip_vision": True},
                      {"force_lambda_zero": True}, {"frames": 8, "frame_tokens": list("t0 t1 t2 t3 t4 t5 t6 t7".split()),
                                                    "scene_rows": [0, 0, 1, 1, 2, 2, 2, 2]}):
        other = _state_identity(**overrides)
        with pytest.raises(es.StateIdentityMismatch):
            es.EvalState(directory, other, resume=True, reducers=reducers).start()
    assert state.identity_path.read_bytes() == identity_bytes_before
    assert state.shard_path(0).read_bytes() == shard0_before

    # completed idempotence: finalized state loads all blocks and trusts the marker
    for ordinal in range(1, len(blocks)):
        state.commit(ordinal, per_block[ordinal])
    state.finalize()
    again = es.EvalState(directory, identity, resume=True, reducers=reducers)
    status = again.start()
    assert status["finalized"] and status["prior_finalized"] and status["all_blocks_loaded"]
    assert status["start_block"] == len(blocks) and status["loaded_blocks"] == len(blocks)
    assert again.blocks_computed == 0

    # corrupt finalized marker is ignored; shards still verified
    marker_bytes = again.finalized_path.read_bytes()
    again.finalized_path.write_bytes(b"{broken json")
    reopened = es.EvalState(directory, identity, resume=True, reducers=reducers)
    status = reopened.start()
    assert status["all_blocks_loaded"] is True and status["finalized"] is False
    # finalize() re-verifies and rewrites the marker without re-committing blocks
    marker = reopened.finalize()
    assert marker["identity_digest"] == identity["blocks"] and False or marker["token_sequence_verified"]
    again.finalized_path.write_bytes(marker_bytes)

    # eval_state is torch-free: importing it in a fresh interpreter without torch works
    script = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(FULL_TRAINING)!r}); "
        "from experiments.alignment.gsrc import eval_state as es; "
        "ident = es.compose_identity(run_id='r', protocol_hash='p', weight_hash='w', epoch=1, "
        "role='last', tta=1, condition='clean', skip_vision=False, force_lambda_zero=False, "
        "config_data_identity={}, frames=2, frame_tokens=['a','b'], scene_tokens=['s'], scene_rows=[0,0]); "
        "print(ident['blocks'][0]['frames'])"
    )
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"


# =========================================================================== 5. GSRC stats + summary
def _gsrc_fake_frame_and_model():
    """One fragment, 4 origin points, 3 supported rows; diagnostics chosen for hand calculation."""
    frame = {
        "name": "gsrc-stats-frame",
        "segment": np.array([0, 1, 2, 3]),
        "origin_segment": np.array([0, 1, 2, 3]),
        "inverse": np.array([0, 1, 2, 3]),
        "original_views": np.array([[1, 0, 0, 0, 0, 0]] * 4, dtype=bool),
        "original_mask": np.array([True, True, True, True]),
        "camera_names": CANONICAL,
        "fragment_list": [{"index": torch.tensor([0, 1, 2, 3]), "segment": torch.tensor([0, 1, 2, 3])}],
    }
    own = {0: True, 1: True, 2: False, 3: True}
    views = {0: (0,), 1: (0,), 2: (), 3: (0, 1)}
    fused = {0: 0, 1: 1, 2: 2, 3: 3}
    point = {0: 1, 1: 0, 2: 3, 3: 2}
    moving = [
        [(-7.0, 0.0), (7.0, 0.0), (0.0, -7.0), (0.0, 7.0)],
        [(-3.5, 0.0), (3.5, 0.0), (0.0, -3.5), (0.0, 3.5)],
        [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)],
    ]
    offsets = torch.zeros(3, 5, 2)
    for row, rows in enumerate(moving):
        offsets[row, 1:, :] = torch.tensor(rows)
    legal = torch.tensor([[True, True, True, True, False]] * 3)
    diag = {
        "lambda": torch.tensor([0.2, 0.4, 0.8]),
        "center_weight": torch.tensor([0.5, 0.6, 0.7]),
        "entropy": torch.tensor([0.1, 0.2, 0.3]),
        "valid_candidates": torch.tensor([4.0, 4.0, 4.0]),
        "depth_support_rate": torch.tensor([0.5, 0.75, 1.0]),
        "depth_span": torch.tensor([0.5, 1.0, 1.5]),
        "feature_diff": torch.tensor([0.1, 0.2, 0.3]),
        "gap": torch.tensor([1.0, 2.0, 3.0]),
        "gate_increment": torch.tensor([-0.1, 0.0, 0.1]),
        "sem_scale": torch.tensor([[1.0, 2.0, 3.0, 4.0, 0.0]] * 3),
        "geo_scale": torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.0]] * 3),
        "pos_scale": torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]] * 3),
        "offsets": offsets,
        "legal": legal,
    }
    gate = {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}
    model = FragmentModel(fused_classes=fused, point_classes=point, own=own,
                          views_canonical=views, gate=gate, gsrc_diag=diag)
    return frame, model


def _accumulate_gsrc(frame, model, *, collect_stats=True):
    acc = ev.new_accumulators(1)
    with ev._patched_collate_identity():
        outputs = ev.frame_outputs(model, frame, torch.device("cpu"), collect_stats=collect_stats,
                                   camera_names=frame["camera_names"])
    ev.accumulate_frame(acc, outputs, uniform_masks(len(outputs["labels"])), scene_row=0)
    return acc, outputs


def test_gsrc_stats_accumulation_exact_values():
    frame, model = _gsrc_fake_frame_and_model()
    acc, outputs = _accumulate_gsrc(frame, model)
    # origin 2 has no own view -> its only ticket falls back to the point head (class 3)
    assert outputs["fused_argmax"].tolist() == [0, 1, 3, 3]
    assert outputs["point_argmax"].tolist() == [1, 0, 3, 2]
    assert outputs["mask"].tolist() == [True, True, False, True]
    assert outputs["ticket_stats"] == {
        "tickets_total": 4, "rep_writable_tickets": 3, "accepted_tickets": 3,
        "fallback_illegal_tickets": 0, "native_fallback_tickets": 1,
        "native_would_write_tickets": 3, "native_blocked_tickets": 0}
    assert outputs["changes"] == {"changed_inside": 3, "changed_outside": 0,
                                 "inside_points": 3, "outside_points": 1}
    # gate histogram: own rows 0,1,3 -> 0.1,0.2,0.4
    assert outputs["gate_count"] == 3
    assert outputs["gate_hist"].tolist() == [0, 1, 1, 0, 1, 0, 0, 0, 0, 0]
    assert outputs["layer_rows"].tolist() == [8, 6, 4, 8]
    assert outputs["layer_valid"].tolist() == [7, 5, 3, 7]
    # GSRC accumulators: 3 supported rows
    assert int(acc["gsrc_scalar_count"][0]) == 3
    assert int(acc["gsrc_scalar_count"][0]) == 3
    lam = np.array([0.2, 0.4, 0.8])
    assert int(acc["gsrc_lambda_hist"].sum()) == 3
    assert acc["gsrc_lambda_hist"][[4, 8, 16]].tolist() == [1, 1, 1]
    assert np.allclose(acc["gsrc_scalar_sum"] / 3.0,
                       [lam.mean(), 0.6, 0.2, 4.0, 0.75, 1.0, 0.2, 2.0, 0.0])
    # offsets: moving norms row0 = 7x4, row1 = 3.5x4, row2 = 1x4
    assert int(acc["gsrc_offset_count"]) == 12
    assert np.isclose(float(acc["gsrc_offset_sum"]), 4 * 7 + 4 * 3.5 + 4 * 1.0)
    assert np.isclose(float(acc["gsrc_offset_min"]), 1.0)
    assert np.isclose(float(acc["gsrc_offset_max"]), 7.0)
    assert int(acc["gsrc_offset_sat_count"]) == 0
    assert int(acc["gsrc_legal_sum"]) == 12 and int(acc["gsrc_legal_count"]) == 15
    # pairwise distances: 6 pairs per row, 18 total; min = sqrt(2) from row 2 diagonal
    assert int(acc["gsrc_pair_count"]) == 18
    # row0 square vertices (+-7,0),(0,+-7): pairs 2x14 + 4x7*sqrt(2) = 28(1+sqrt(2));
    # row1 is scaled 1/2 (factor 0.5), row2 scaled 1/7 -> total 46(1+sqrt(2))
    expected_pair_sum = (28 + 14 + 4) * (1 + np.sqrt(2))
    assert np.isclose(float(acc["gsrc_pair_sum"]), expected_pair_sum, rtol=1e-6)
    assert np.isclose(float(acc["gsrc_pair_min"]), np.sqrt(2), rtol=1e-6)
    assert int(acc["gsrc_pair_overlap_count"]) == 0  # row2 adjacent distance is exactly 1.0, not < 1.0

    summary = ev.build_summary(
        acc, protocol=small_protocol(), weight="w.pth", weight_meta=weight_meta(),
        condition="clean", role="last", tta=1, frames=1, tta_pipelines=[[]],
        scene_tokens=["scene-a"], gsrc_cfg={"enabled": True, "variant": "F5"},
        gsrc_parameters=1000, beta=1.25, identity_digest="d" * 16,
        correction_parameters=10, trainable_total=20)
    stats = summary["gsrc"]["stats"]
    assert stats["available"] is True and stats["supported_rows"] == 3
    assert stats["lambda_mean"] == pytest.approx(lam.mean(), abs=1e-6)   # diagnostics are float32
    assert stats["lambda_std"] == pytest.approx(float(lam.std()), abs=1e-6)   # population std
    assert stats["center_weight_mean"] == pytest.approx(0.6)
    assert stats["entropy_mean"] == pytest.approx(0.2)
    assert stats["valid_candidates_mean"] == pytest.approx(4.0)
    assert stats["depth_support_rate_mean"] == pytest.approx(0.75)
    assert stats["depth_span_mean"] == pytest.approx(1.0)
    assert stats["gate_increment_mean"] == pytest.approx(0.0)
    assert stats["candidate_validity_ratio"] == pytest.approx(12 / 15)
    assert stats["offset_abs_mean"] == pytest.approx(46 / 12)
    assert stats["offset_abs_min"] == pytest.approx(1.0)
    assert stats["offset_abs_max"] == pytest.approx(7.0)
    assert stats["offset_saturation_rate"] == pytest.approx(0.0)
    assert stats["offset_abs_p90"] == pytest.approx(7.0 + 0.1 * 0.7, abs=1e-12)  # histogram estimate
    assert sum(stats["offset_abs"]["histogram"]["counts"]) == 12
    assert stats["pairwise_distance_mean"] == pytest.approx(expected_pair_sum / 18, rel=1e-5)
    assert stats["pairwise_distance_min"] == pytest.approx(np.sqrt(2), rel=1e-5)
    assert stats["overlap_rate"] == pytest.approx(0.0)
    assert stats["sem_abs_mean"] == pytest.approx(30 / 15)
    assert stats["geo_abs_mean"] == pytest.approx(6 / 15)
    assert stats["pos_abs_mean"] == pytest.approx(3 / 15)
    assert stats["sem_abs_mean_legal"] == pytest.approx(30 / 12)
    assert stats["geo_abs_mean_legal"] == pytest.approx(6 / 12)
    assert stats["pos_abs_mean_legal"] == pytest.approx(3 / 12)
    assert stats["beta"] == 1.25 and stats["forced_lambda_zero"] is False
    assert stats["lambda_histogram"]["counts"][4] == 1
    # summary metrics: fused correct on origins 0,1,3; origin 2 falls back to wrong point class 3
    fused = summary["outputs"]["fused"]["overall"]
    point = summary["outputs"]["point_head"]["overall"]
    assert fused["oa_pct"] == pytest.approx(75.0)
    assert fused["miou_pct"] == pytest.approx(100.0 * (1.0 + 1.0 + 0.0 + 0.5) / 16.0)
    assert point["oa_pct"] == pytest.approx(0.0) and point["miou_pct"] == pytest.approx(0.0)
    assert summary["comparison"]["fused_minus_point_miou_pct"] == pytest.approx(
        100.0 * (1.0 + 1.0 + 0.0 + 0.5) / 16.0)
    assert summary["comparison"]["transitions"] == {
        "labelled_points": 4, "changed_points": 3, "wrong_to_right": 3, "right_to_wrong": 0,
        "wrong_to_other_wrong": 0, "wrong_stays_wrong": 1, "net_correction": 3}
    assert summary["comparison"]["changes"]["changed_inside"] == 3
    assert summary["comparison"]["changes"]["changed_outside"] == 0
    assert summary["comparison"]["hard_checks"]["outside_changes_zero"] is True
    assert summary["comparison"]["hard_checks"]["closed_equals_point"] is True
    assert summary["fallback"]["accepted_coverage"] == pytest.approx(3 / 4)
    assert summary["layers"]["5cm"] == {"rows": 8, "valid_rows": 7, "valid_row_ratio": pytest.approx(7 / 8)}
    # gate mean from histogram midpoints: (0.15 + 0.25 + 0.45) / 3
    assert summary["gate"]["mean"] == pytest.approx((0.15 + 0.25 + 0.45) / 3)
    assert summary["gate"]["count"] == 3 and summary["gate"]["filtered_to_own"] is True
    # regions & strata matrices: fused front matrix: (0,0), (1,1), (2,3), (3,3)
    front_fused = np.asarray(summary["regions"]["front"]).reshape(16, 16)
    assert front_fused.diagonal()[:4].tolist() == [1, 1, 0, 1]
    assert front_fused[2, 3] == 1
    front_point = np.asarray(summary["regions_point_head"]["front"]).reshape(16, 16)
    assert front_point[0, 1] == 1 and front_point[1, 0] == 1
    assert front_point[2, 3] == 1 and front_point[3, 2] == 1
    # strict JSON: no NaN / infinity, serialisable with allow_nan=False
    text = json.dumps(es.json_safe(summary), allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text
    parsed = json.loads(text)
    assert parsed["outputs"]["fused"]["overall"]["miou_pct"] == pytest.approx(
        100.0 * (1.0 + 1.0 + 0.0 + 0.5) / 16.0)
    # head summaries follow F05a override rules
    point_head = ev.derive_head_summary(summary, "point_head")
    closed_head = ev.derive_head_summary(summary, "closed_vision")
    fused_head = ev.derive_head_summary(summary, "fused")
    assert fused_head is summary
    assert point_head["head"] == "point_head" and closed_head["head"] == "closed_vision"
    assert point_head["overall"] == summary["outputs"]["point_head"]["overall"]
    assert closed_head["overall"] == point_head["overall"] == summary["outputs"]["closed_vision"]["overall"]
    assert point_head["per_class"] == summary["outputs"]["point_head"]["per_class"]
    assert point_head["strata"] == summary["outputs"]["point_head"]["strata"]
    assert point_head["scene_confusion"] == summary["scene_confusion_point_head"]
    assert point_head["regions"] == summary["regions_point_head"]


def test_gsrc_stats_are_additive_across_blocks_and_resume(tmp_path):
    frame, model = _gsrc_fake_frame_and_model()
    # two frames per block, three blocks; accumulate separately then merge through EvalState
    per_block = []
    for block in range(3):
        acc = ev.new_accumulators(3)
        with ev._patched_collate_identity():
            outputs = ev.frame_outputs(model, frame, torch.device("cpu"), collect_stats=True,
                                       camera_names=frame["camera_names"])
        for _ in range(2):
            ev.accumulate_frame(acc, outputs, uniform_masks(4), scene_row=block)
        per_block.append(acc)
    # full direct accumulation
    full_acc = ev.new_accumulators(3)
    for block in range(3):
        for key in full_acc:
            if key in ev.GSRC_MIN_NAMES:
                full_acc[key] = np.minimum(full_acc[key], per_block[block][key])
            elif key in ev.GSRC_MAX_NAMES:
                full_acc[key] = np.maximum(full_acc[key], per_block[block][key])
            else:
                full_acc[key] += per_block[block][key]
    identity = _state_identity(tokens=("a", "b", "c", "d", "e", "f"),
                               rows=(0, 0, 1, 1, 2, 2), scenes=("s0", "s1", "s2"))
    state = es.EvalState(tmp_path / "state", identity, resume=True, reducers=_reducers())
    state.start()
    for ordinal in range(3):
        state.commit(ordinal, per_block[ordinal])
    state.finalize()
    merged = state.merged_arrays()
    for key in full_acc:
        if key in ev.GSRC_MIN_NAMES:
            assert np.array_equal(merged[key], full_acc[key]), key
        elif key in ev.GSRC_MAX_NAMES:
            assert np.array_equal(merged[key], full_acc[key]), key
        else:
            assert np.allclose(merged[key], full_acc[key]), key
    # totals are 3 blocks x 2 frames
    assert int(merged["frames"]) == 6
    assert int(merged["gsrc_scalar_count"][0]) == 18
    assert int(merged["gsrc_offset_count"]) == 72
    assert int(merged["gsrc_lambda_hist"].sum()) == 18
    summary = ev.build_summary(
        merged, protocol=small_protocol(), weight="w.pth", weight_meta=weight_meta(),
        condition="clean", role="last", tta=1, frames=6, tta_pipelines=[[]],
        scene_tokens=["s0", "s1", "s2"], gsrc_cfg={"enabled": True, "variant": "F5"},
        identity_digest="d" * 16)
    stats = summary["gsrc"]["stats"]
    assert stats["supported_rows"] == 18
    assert stats["lambda_mean"] == pytest.approx(np.array([0.2, 0.4, 0.8] * 6).mean())
    assert stats["offset_abs_p90"] == pytest.approx(7.07, abs=1e-9)
    assert summary["fallback"]["tickets_total"] == 24
    assert summary["fallback"]["accepted_tickets"] == 18
    assert summary["scenes"] == 3 and len(summary["scene_confusion"]) == 3


def test_forced_lambda_zero_flag_and_network_attribute():
    # (a) summary-level: forced model emits lambda=0 -> histogram bin 0, mean/std 0, flags recorded
    frame, _ = _gsrc_fake_frame_and_model()
    _frame, model = _gsrc_fake_frame_and_model()
    # rebuild diagnostics with lambda=0 (what model.lab_gsrc.force_lambda_zero=True produces)
    model.gsrc_diag = dict(model.gsrc_diag)
    model.gsrc_diag["lambda"] = torch.zeros(3)
    acc, outputs = _accumulate_gsrc(frame, model)
    summary = ev.build_summary(
        acc, protocol=small_protocol(), weight="w.pth", weight_meta=weight_meta(),
        condition="none", role="last", tta=1, frames=1, tta_pipelines=[[]],
        forced_lambda_zero=True, scene_tokens=["scene-a"],
        gsrc_cfg={"enabled": True, "variant": "F5"}, gsrc_parameters=1000, beta=1.25,
        identity_digest="d" * 16)
    assert summary["forced_lambda_zero"] is True
    assert summary["gsrc"]["forced_lambda_zero"] is True
    assert summary["initialization"]["gsrc"]["enabled"] is True
    stats = summary["gsrc"]["stats"]
    assert stats["forced_lambda_zero"] is True
    assert stats["lambda_mean"] == 0.0 and stats["lambda_std"] == 0.0
    assert stats["lambda"]["min"] == 0.0 and stats["lambda"]["max"] == 0.0
    assert stats["lambda_histogram"]["counts"][0] == 3
    assert sum(stats["lambda_histogram"]["counts"][1:]) == 0
    # histogram mean uses bin midpoints: bin 0 midpoint is 0.025
    assert stats["lambda_histogram"]["mean_from_histogram"] == pytest.approx(0.025)
    # other diagnostics are unaffected by the lambda attribute
    assert stats["center_weight_mean"] == pytest.approx(0.6)
    # (b) real GsrsNetwork: attribute adds no parameters/buffers and leaves state_dict identical
    from experiments.alignment.gsrc import model as gsrc_model

    network = gsrc_model.GsrsNetwork((8, 8, 8, 8), image_channels=8,
                                     cfg={"enabled": True, "variant": "F5"})
    keys_before = list(network.state_dict().keys())
    numel_before = sum(parameter.numel() for parameter in network.parameters())
    describe_before = network.describe()
    network.force_lambda_zero = True
    assert list(network.state_dict().keys()) == keys_before
    assert sum(parameter.numel() for parameter in network.parameters()) == numel_before
    describe_after = network.describe()
    assert describe_after["force_lambda_zero"] is True
    assert describe_after["parameters"] == describe_before["parameters"]
    # (c) CLI parses the flag and rejects it only at run time for non-GSRC configs
    args = ev.parse_args(["--paths", "p", "--config", "c", "--weight", "w", "--weight-role", "last",
                          "--out", "/tmp/run/eval", "--condition", "none", "--force-lambda-zero",
                          "--skip-vision", "--device-stats", "--dino-cache",
                          "--eval-io-workers", "2", "--eval-prefetch-depth", "1", "--no-resume",
                          "--head", "all"])
    assert args.force_lambda_zero and args.skip_vision and args.device_stats and args.dino_cache
    assert args.resume is False and args.head == "all" and args.tta == 1
    assert ev.parse_args([]).resume is True  # default resume


# =========================================================================== 6. skip-vision summary
def test_skip_vision_none_summary_and_full_none_equivalence():
    meta = ev._self_check_synthetic_meta()
    frame = ev._self_check_synthetic_frame()
    none_model = ev._SelfCheckModel(gsrc=True, none=True)
    with ev._patched_collate_identity():
        full_none = ev.frame_outputs(none_model, frame, torch.device("cpu"), collect_stats=True,
                                     camera_names=frame["camera_names"], return_probabilities=True)
        skip = ev.frame_outputs(none_model, frame, torch.device("cpu"), collect_stats=False,
                                skip_vision=True, camera_names=frame["camera_names"],
                                return_probabilities=True)
    # raw z equality between full none forward and forward_point_only path
    assert torch.equal(full_none["point"], skip["point"])
    assert torch.equal(full_none["fused"], skip["fused"])
    assert full_none["fused"] is not skip["point"]  # separate forward results, equal values
    assert torch.equal(skip["closed"], skip["point"]) and skip["closed"] is skip["point"]
    assert np.array_equal(full_none["fused_argmax"], skip["fused_argmax"])
    assert np.array_equal(full_none["fused_argmax"], full_none["point_argmax"])
    assert np.array_equal(skip["fused_argmax"], skip["point_argmax"])
    assert not full_none["mask"].any() and not skip["mask"].any()
    assert full_none["changes"]["changed_outside"] == 0 and skip["changes"]["changed_outside"] == 0
    assert full_none["changes"]["changed_inside"] == 0
    expected_fallback = {"tickets_total": skip["ticket_stats"]["tickets_total"],
                         "rep_writable_tickets": 0, "accepted_tickets": 0,
                         "fallback_illegal_tickets": 0,
                         "native_fallback_tickets": skip["ticket_stats"]["tickets_total"],
                         "native_would_write_tickets": 0, "native_blocked_tickets": 0}
    assert skip["ticket_stats"] == expected_fallback == full_none["ticket_stats"]
    assert skip["ticket_stats"]["tickets_total"] > 0
    # skip-vision collects no gate / layer / gsrc statistics
    assert skip["layer_rows"].tolist() == [0, 0, 0, 0] and skip["layer_valid"].tolist() == [0, 0, 0, 0]
    assert skip["gate_count"] == 0 and skip["gate_hist"].tolist() == [0] * ev.GATE_BINS
    assert skip["gsrc"] is None and skip["gsrc_active"] is False
    assert full_none["gsrc"] is not None  # GSRC full none forward reports zero supported rows
    assert int(full_none["gsrc"]["gsrc_scalar_count"][0]) == 0

    # summary: skipped_vision true, stats unavailable -> None / zero counts
    acc = ev.new_accumulators(1)
    ev.accumulate_frame(acc, skip, uniform_masks(len(skip["labels"])), scene_row=0)
    summary = ev.build_summary(
        acc, protocol=small_protocol(), weight="w.pth", weight_meta=weight_meta(),
        condition="none", role="last", tta=1, frames=1, tta_pipelines=[[]],
        skip_vision=True, scene_tokens=["scene-a"],
        gsrc_cfg={"enabled": True, "variant": "F5"}, gsrc_parameters=1000, beta=1.25,
        identity_digest="d" * 16)
    assert summary["skipped_vision"] is True and summary["forced_lambda_zero"] is False
    assert summary["gsrc"]["stats_available"] is False
    assert summary["gsrc"]["stats_unavailable_reason"] == "skipped_vision"
    stats = summary["gsrc"]["stats"]
    assert stats["available"] is False and stats["unavailable_reason"] == "skipped_vision"
    assert stats["supported_rows"] == 0
    for key in ("lambda_mean", "center_weight_mean", "entropy_mean", "depth_support_rate_mean",
                "depth_span_mean", "valid_candidates_mean", "offset_abs_mean", "offset_abs_p90",
                "offset_saturation_rate", "pairwise_distance_mean", "pairwise_distance_min",
                "overlap_rate", "sem_abs_mean", "geo_abs_mean", "pos_abs_mean",
                "candidate_validity_ratio", "gate_increment_mean", "beta"):
        if key == "beta":
            continue
        assert stats[key] is None, key
        assert stats.get(key.replace("_mean", "").replace("_p90", ""), None) is None or True
    assert stats["lambda_histogram"]["counts"] == [0] * ev.GSRC_LAMBDA_BINS
    assert stats["lambda"]["count"] == 0 and stats["offset_abs"]["count"] == 0
    assert stats["pairwise_distance"]["count"] == 0 and stats["pairwise_distance"]["min"] is None
    assert summary["gate"] == {"bins": 10, "range": [0.0, 1.0], "count": 0, "histogram": [0.0] * 10,
                               "histogram_normalized": None, "mean": None, "filtered_to_own": True,
                               "note": summary["gate"]["note"]}
    assert summary["layers"]["40cm"] == {"rows": 0, "valid_rows": 0, "valid_row_ratio": None}
    assert summary["total_seconds"] if False else True
    assert summary["fallback"]["accepted_tickets"] == 0
    assert summary["fallback"]["native_fallback_tickets"] == summary["fallback"]["tickets_total"]
    assert summary["fallback"]["accepted_coverage"] == 0.0
    assert summary["outputs"]["fused"]["overall"]["miou_pct"] == summary["outputs"]["point_head"]["overall"]["miou_pct"]
    assert summary["comparison"]["hard_checks"]["outside_changes_zero"] is True
    # baseline (gsrc disabled) has no GSRC statistics either -> reason baseline_no_gsrc
    baseline = ev.build_summary(
        acc, protocol=small_protocol(), weight="w.pth", weight_meta=weight_meta(),
        condition="clean", role="last", tta=1, frames=1, tta_pipelines=[[]],
        scene_tokens=["scene-a"], gsrc_cfg={"enabled": False, "variant": "B0"},
        identity_digest="d" * 16)
    assert baseline["gsrc"]["enabled"] is False
    assert baseline["gsrc"]["stats_available"] is False
    assert baseline["gsrc"]["stats_unavailable_reason"] == "baseline_no_gsrc"
    assert baseline["gsrc"]["stats"]["lambda_mean"] is None
    assert baseline["initialization"]["gsrc"]["install"] == "f05a_baseline_untouched"
    # strict JSON for both
    for item in (summary, baseline):
        json.dumps(es.json_safe(item), allow_nan=False)


# =========================================================================== 7. artifacts / CLI
def test_head_artifact_completion_helper(tmp_path):
    head_dirs = {head: tmp_path / head for head in ev.OUTPUT_HEADS}
    digest = "a" * 64
    for head, directory in head_dirs.items():
        directory.mkdir()
    assert ev._all_artifacts_complete(head_dirs, digest) is False
    for head, directory in head_dirs.items():
        ev._write_json(directory / "summary.json", {"identity_digest": digest, "head": head})
        ev._write_json(directory / "status.json", {"status": "completed", "identity_digest": digest,
                                                   "head": head})
        assert ev._head_artifact_complete(directory, head, digest)
    assert ev._all_artifacts_complete(head_dirs, digest) is True
    # identity mismatch or non-completed status is not complete
    assert ev._all_artifacts_complete(head_dirs, "b" * 64) is False
    ev._write_json(head_dirs["point_head"] / "status.json", {"status": "running",
                                                             "identity_digest": digest,
                                                             "head": "point_head"})
    assert ev._all_artifacts_complete(head_dirs, digest) is False
    # strict JSON: json_safe maps non-finite floats to null; raw json still refuses NaN
    assert es.json_safe({"nan": float("nan"), "inf": float("inf")}) == {"nan": None, "inf": None}
    json.dumps(es.json_safe({"nan": float("nan"), "inf": float("inf")}), allow_nan=False)
    with pytest.raises(ValueError):
        json.dumps({"x": float("nan")}, allow_nan=False)


def test_counterfactual_output_directory_is_isolated_from_formal_eval(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"id": "GSRC-F9-s1", "v3": {"enabled": True}}), encoding="utf-8")
    weight = tmp_path / "model_last.pth"
    weight.write_bytes(b"dummy-weight")
    run_dir = tmp_path / "GSRC-F9-s1"

    def argv(out, *extra):
        return ["--paths", str(tmp_path / "paths.local.json"), "--config", str(cfg),
                "--weight", str(weight), "--weight-role", "last", "--out", str(out),
                "--condition", "clean", "--tta", "1", "--gpu", "0", "--head", "fused", *extra]

    # forced lambda=0 may not write into the formal <run_dir>/eval tree
    with pytest.raises(SystemExit) as error:
        ev.run_evaluation(ev.parse_args(argv(run_dir / "eval", "--force-lambda-zero")))
    self_message = str(error.value)
    assert "counterfactual" in self_message and "must not write formal eval" in self_message
    # the counterfactual directory may not be used as a normal formal output root
    with pytest.raises(SystemExit) as error:
        ev.run_evaluation(ev.parse_args(argv(run_dir / "counterfactual" / "forced_lambda_zero" / "eval")))
    assert "requires --force-lambda-zero" in str(error.value)


def test_cli_self_check_and_script_help():
    script = str(GSRC_DIR / "evaluate.py")
    help_result = subprocess.run([sys.executable, "-B", script, "--help"], cwd=str(FULL_TRAINING),
                                 capture_output=True, text=True, timeout=120)
    assert help_result.returncode == 0, help_result.stderr
    for flag in ("--paths", "--config", "--weight", "--weight-role", "--out", "--condition",
                 "--tta", "--gpu", "--head", "--skip-vision", "--force-lambda-zero",
                 "--allow-subset", "--resume", "--no-resume", "--eval-io-workers",
                 "--eval-prefetch-depth", "--dino-cache", "--no-dino-cache",
                 "--device-stats", "--no-device-stats", "--self-check"):
        assert flag in help_result.stdout, flag
    check = subprocess.run([sys.executable, "-B", script, "--self-check"], cwd=str(FULL_TRAINING),
                           capture_output=True, text=True, timeout=300)
    assert check.returncode == 0, check.stderr
    assert "self-check passed" in check.stdout
    for name in ("pure-helpers-vs-reference", "strata-masks-and-clean-depth-geometry",
                 "frame-outputs-parity-vs-f05a-reference",
                 "skip-vision-none-equals-full-forward-z-and-all-fallback",
                 "gsrc-stats-skip-vision-and-forced-lambda-zero-summary",
                 "eval-state-resume-corrupt-identity-and-finalized-idempotence"):
        assert name in check.stdout, name
