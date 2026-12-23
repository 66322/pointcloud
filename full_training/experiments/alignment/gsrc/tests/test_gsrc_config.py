"""Tests for the GSRC configuration layer: protocol JSON, base template, configgen.

Run from ``full_training``::

    python -m pytest experiments/alignment/gsrc/tests/test_gsrc_config.py -q
    python -m unittest experiments.alignment.gsrc.tests.test_gsrc_config -v

No data, no GPU, no network, no training: the only "training" is a tiny CPU linear
model driven through the real V3 CheckpointLifecycle for synthetic E02 baseline tests.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import shlex
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

FT_ROOT = Path(__file__).resolve().parents[4]               # full_training/
if str(FT_ROOT) not in sys.path:
    sys.path.insert(0, str(FT_ROOT))

from experiments.alignment.gsrc import configgen as C          # noqa: E402
from experiments.alignment.gsrc import model as gmodel         # noqa: E402
from experiments.alignment.gsrc import protocol as G           # noqa: E402
from experiments.v3 import checkpoint as ck                    # noqa: E402
from experiments.v3 import configgen as v3configgen            # noqa: E402
from experiments.v3 import protocol as v3p                     # noqa: E402
from experiments.v3.train_state import CheckpointLifecycle     # noqa: E402

E02_RUN_ID = "E02_s1_f05a_v3_r01"
STRESS = set(G.STRESS_RUNS)
CANON_STRATA = [
    "all", "dist_0_20", "dist_20_40", "dist_40_plus",
    "boundary_3d_mixed", "depth_jump_2d", "boundary_intersect_depth_jump",
    "depth_unknown_independent", "mixed_patch", "front", "other", "outside", "overlap",
]


def _j(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _run_main(argv):
    """Call configgen.main with captured stdout/stderr; returns (code, out, err)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = C.main(argv)
    return code, out.getvalue(), err.getvalue()


# --------------------------------------------------------------------------- synthetic E02 baseline
def _synthetic_e02_run(parent, *, total_epochs=50, finalize=True, slot="E02",
                       run_id=E02_RUN_ID, model=None, seed=None):
    """Build a real tiny E02/F05a-V3 run (V3 CheckpointLifecycle, real completion.json).

    ``parent`` is the directory that contains ``v3/`` and ``configs/`` (i.e. the GSRC
    run_root's parent).  Returns ``(e02_config, e02_run_dir, config_path)``.
    """
    parent = Path(parent)
    kwargs = {}
    if model is not None:
        kwargs["model"] = model
    if seed is not None:
        kwargs["seed"] = seed
    e02_config = v3configgen.build_effective_config(slot, run_id, **kwargs)
    config_path = _write_json(parent / "v3" / "configs" / f"{run_id}.json", e02_config)
    run_dir = parent / "v3" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    lifecycle = CheckpointLifecycle(run_dir, protocol=e02_config, total_epochs=total_epochs)
    torch.manual_seed(20261221)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    init = {"initial_weight": "empty", "dino": "vit_large_patch14_reg4_dinov2", "synthetic_test": True}
    scene = {}

    def scene_writer(epoch):
        scene[f"epoch_{epoch:02d}_clean"] = np.full((1, 16, 16), epoch, dtype=np.int64)
        np.savez(run_dir / "scene_confusion.npz", class_names=np.array(["c"] * 16),
                 scenes=np.array(["s0"]), **scene)

    for epoch in range(1, total_epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(torch.randn(4, 2)) ** 2).mean()
        loss.backward()
        optimizer.step()
        scheduler.step()
        metric = round(55.0 + 0.01 * epoch, 4)
        lifecycle.commit_epoch(
            epoch=epoch, model=model, optimizer=optimizer, scheduler=scheduler,
            validation={"miou_pct": metric, "ordinary_sampled_val_miou": metric, "frames": 6019},
            init=init, attempts=2 * epoch, updates=2 * epoch, stats={"epoch": epoch},
            row={"epoch": epoch, "val_miou": metric}, columns=("epoch", "val_miou"),
            scene_writer=scene_writer)
    if finalize:
        result = lifecycle.finalize()
        assert result.ok and result.status == "completed", (result.status, result.problems)
    return e02_config, run_dir, config_path


def _write_receipt(run_dir, config, role, condition):
    """Write an authentic 3-head E02 receipt using real weight-validation metadata."""
    report = ck.validate_weight_for_eval(Path(run_dir) / "model" / f"model_{role}.pth",
                                         role, config, tta=1)
    for head in C.HEADS:
        directory = Path(run_dir) / "eval" / role / "tta1" / condition / head
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "status.json").write_text(json.dumps({
            "status": "completed", "condition": condition, "role": role, "tta": 1,
            "head": head, "test_aug_count": 1, "outside_changes_zero": True,
        }) + "\n", encoding="utf-8")
        (directory / "summary.json").write_text(json.dumps({
            "condition": condition, "role": role, "head": head, "test_aug_count": 1,
            "v3_weight": report, "overall": {"miou_pct": 42.0},
        }) + "\n", encoding="utf-8")
    return report


class SyntheticBaseline:
    """Class-level reusable E02 baseline shared (copied) by discovery/matrix tests."""

    tmp: Path
    e02_config: dict
    e02_dir: Path
    config_path: Path
    reports: dict

    @classmethod
    def ensure(cls):
        if not hasattr(cls, "tmp"):
            cls.build()
        return cls

    @classmethod
    def build(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="gsrc_config_e02_"))
        old_fsync = ck.FSYNC
        ck.FSYNC = False
        try:
            cls.e02_config, cls.e02_dir, cls.config_path = _synthetic_e02_run(cls.tmp / "runs")
            cls.reports = {
                role: ck.validate_weight_for_eval(cls.e02_dir / "model" / f"model_{role}.pth",
                                                  role, cls.e02_config, tta=1)
                for role in ("best", "last")
            }
        finally:
            ck.FSYNC = old_fsync

    @classmethod
    def copy_to(cls, target_tmp):
        """Copy the reusable baseline (run dir + config) under ``target_tmp/runs``."""
        target_tmp = Path(target_tmp)
        shutil.copytree(cls.e02_dir, target_tmp / "runs" / "v3" / E02_RUN_ID)
        shutil.copy2(cls.config_path, _ensure_parent(target_tmp / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json"))
        return target_tmp / "runs" / "v3" / E02_RUN_ID


def _ensure_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return Path(path)


# =========================================================================== protocol / base template
class ProtocolJsonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pj = C.load_protocol_json()
        cls.base = json.loads(C.BASE_CONFIG.read_text(encoding="utf-8"))
        cls.eval_block = C.build_eval_block()

    def test_protocol_schema_and_identity(self):
        pj = self.pj
        self.assertEqual(pj["schema"], G.PROTOCOL_SCHEMA)
        self.assertEqual(pj["series"], G.SERIES)
        self.assertTrue(pj["frozen"])
        self.assertEqual(pj["schema"], "gsrc_research_protocol_v1")
        self.assertEqual(pj["repository_commit"], "84390cb6ac9500e3cc4e03c7f56032135e3152bf")
        self.assertRegex(pj["repository_commit"], r"^[0-9a-f]{40}$")
        for key in ("data", "matrix", "training", "j_training", "gsrc", "evaluation",
                    "performance", "plan", "unverified", "authorization"):
            self.assertIn(key, pj)
        self.assertFalse(pj["authorization"]["auto_train"])
        self.assertFalse(pj["authorization"]["auto_queue"])
        self.assertFalse(pj["authorization"]["server_access"])

    def test_data_constants_match_protocol_py(self):
        d = self.pj["data"]
        self.assertEqual(d["classes"], list(G.CLASS_NAMES))
        self.assertEqual(d["num_classes"], G.CLASSES)
        self.assertEqual(d["ignore_labels"], list(G.IGNORE_LABELS))
        self.assertEqual(d["focus_classes"], list(G.FOCUS_CLASSES))
        self.assertEqual(d["special_scenes"], list(G.SPECIAL_SCENES))
        self.assertEqual(d["views"], G.VIEWS)
        self.assertEqual(d["camera_order"], list(G.CAMERA_ORDER))
        self.assertEqual(d["front_camera"], G.FRONT_CAMERA)
        self.assertEqual(d["image_hw"], [378, 672])
        self.assertEqual(d["image_hw"], [G.IMAGE_H, G.IMAGE_W])
        self.assertEqual(d["patch_size"], 14)
        self.assertEqual(d["feature_hw"], [27, 48])
        self.assertEqual(d["feature_hw"], [G.FEATURE_H, G.FEATURE_W])
        self.assertEqual(d["image_channels"], 1024)
        self.assertEqual(d["image_channels"], G.IMAGE_CHANNELS)
        self.assertEqual(d["validation_frames"], 6019)
        self.assertEqual(d["validation_frames"], G.VALIDATION_FRAMES)
        self.assertEqual(d["validation_scenes"], 150)
        self.assertEqual(d["validation_scenes"], G.VALIDATION_SCENES)
        self.assertEqual(d["bootstrap"]["repeats"], 2000)
        self.assertEqual(d["bootstrap"]["repeats"], G.BOOTSTRAP_REPEATS)
        self.assertEqual(d["bootstrap"]["scenes"], 150)
        self.assertEqual(d["bootstrap"]["unit"], "scene")
        self.assertEqual(d["bootstrap"]["ci"], [0.025, 0.975])
        self.assertEqual(d["strata"], CANON_STRATA)
        self.assertEqual(d["strata"], list(C.STRATA))
        self.assertEqual(sorted(d["strata_definitions"]), sorted(CANON_STRATA))
        self.assertEqual(d["strata_definitions"], self.eval_block["strata_definitions"])

    def test_matrix_matches_protocol_runs_and_order(self):
        m = self.pj["matrix"]
        self.assertEqual(m["count"], 10)
        self.assertEqual(m["order"], [run["run_id"] for run in G.RUNS])
        self.assertEqual(m["order"], list(C.MATRIX_ORDER))
        self.assertEqual([run["stage_index"] for run in m["runs"]], list(range(1, 11)))
        self.assertEqual(m["seeds"], G.SEEDS)
        self.assertEqual(m["seeds"], {"s1": 24549500, "s2": 24549501})
        self.assertEqual(m["tiers"]["core"], ["GSRC-B0-s1", "GSRC-F9-s1", "GSRC-D5-s1",
                                              "GSRC-B0-s2", "GSRC-F9-s2", "GSRC-D5-s2"])
        self.assertEqual(m["tiers"]["extension"], ["GSRC-F5-s1", "GSRC-D5-MidKey-s1",
                                                   "GSRC-B0-J-s1", "GSRC-D5-J-s1"])
        for got, spec in zip(m["runs"], G.RUNS):
            self.assertEqual(got["run_id"], spec["run_id"])
            self.assertEqual(got["variant"], spec["variant"])
            self.assertEqual(got["seed_name"], spec["seed_name"])
            self.assertEqual(got["role"], spec["role"])
            self.assertEqual(got["tier"], spec["tier"])
            self.assertEqual(got["j_training"], spec["j_training"])
            self.assertEqual(got["seed"], G.SEEDS[spec["seed_name"]])
            self.assertEqual(got["model"], G.VARIANTS[spec["variant"]]["model"])
            self.assertEqual(got["treatment"], C.TREATMENTS[spec["variant"]])
            self.assertEqual(got["group"], f"GSRC-{spec['variant']}")
            self.assertEqual(got["candidates"], G.VARIANTS[spec["variant"]]["candidates"])
        self.assertEqual(set(m["variants"]), set(G.VARIANTS))
        self.assertEqual(m["variants"]["D5-MidKey"]["dino_layers"], [12, 18, 24])
        self.assertEqual(m["variants"]["D5-MidKey"]["key_layout"], [16, 16, 32])
        self.assertFalse(m["variants"]["B0"]["gsrc_enabled"])
        self.assertFalse(m["variants"]["B0-J"]["gsrc_enabled"])
        self.assertTrue(m["variants"]["D5-J"]["j_training"])

    def test_training_constants_match_protocol_py_and_base(self):
        t = self.pj["training"]
        base_body = self.base["protocol"]
        for key in ("epochs", "batch_size", "gpus", "global_batch_size", "initial_weight", "dino",
                    "optimizer", "weight_decay", "max_lr", "block_lr", "offset_lr",
                    "param_group_keyword", "offset_param_keyword", "scheduler", "amp",
                    "flash_attention", "sync_bn", "mix_prob", "augmentation", "workers",
                    "prefetch_factor", "distributed", "image_hw", "patch_size", "feature_hw",
                    "image_channels", "views", "validation"):
            self.assertEqual(t[key], base_body[key], f"protocol.training[{key}] != base protocol[{key}]")
        self.assertEqual(t["epochs"], 50)
        self.assertEqual(t["epochs"], G.EPOCHS)
        self.assertEqual(t["batch_size"], 12)
        self.assertEqual(t["global_batch_size"], 12)
        self.assertEqual(t["global_batch_size"], G.GLOBAL_BATCH)
        self.assertEqual(t["gpus"], 1)
        self.assertEqual(t["seeds"], {"s1": 24549500, "s2": 24549501})
        self.assertEqual(t["seeds"], G.SEEDS)
        self.assertEqual(t["seed_names"], ["s1", "s2"])
        self.assertEqual(t["initial_weight"], "empty")
        self.assertEqual(t["optimizer"], "AdamW")
        self.assertEqual(t["weight_decay"], 0.005)
        self.assertEqual(t["max_lr"], 0.002)
        self.assertEqual(t["block_lr"], 0.0002)
        self.assertEqual(t["offset_lr"], 0.0002)
        self.assertAlmostEqual(t["block_lr"], t["max_lr"] * 0.1)
        self.assertEqual(t["offset_lr"], 0.0002)
        self.assertEqual(t["param_group_keyword"], r"^(?!.*img_enc).*block")
        self.assertEqual(t["offset_param_keyword"], r".*lab_gsrc.*offset_predictor.*")
        sched = t["scheduler"]
        self.assertEqual(sched["type"], "OneCycleLR")
        self.assertEqual(sched["anneal_strategy"], "cos")
        self.assertEqual(sched["pct_start"], 0.04)
        self.assertEqual(sched["div_factor"], 10.0)
        self.assertEqual(sched["final_div_factor"], 100.0)
        self.assertIsInstance(sched["total_steps"], str)
        self.assertIn("50", sched["total_steps"])
        self.assertFalse(t["sync_bn"])
        self.assertEqual(t["mix_prob"], 0.8)
        self.assertEqual(t["mix3d"], 0.8)
        self.assertIn("enable_amp", t["amp"])
        self.assertIn("上游", t["flash_attention"])
        self.assertEqual(t["workers"], 16)
        self.assertEqual(t["prefetch_factor"], 2)
        self.assertEqual(t["dino"]["name"], "vit_large_patch14_reg4_dinov2")
        self.assertTrue(t["dino"]["frozen"])
        self.assertEqual(t["dino"]["output_channels"], 1024)
        self.assertEqual(t["image_hw"], [378, 672])
        self.assertEqual(t["patch_size"], 14)
        self.assertEqual(t["feature_hw"], [27, 48])
        dist = t["distributed"]
        self.assertIn("torchrun", dist["launcher"])
        self.assertIn("--nproc_per_node=1", dist["launcher"])
        self.assertFalse(dist["broadcast_buffers"])
        self.assertFalse(dist["find_unused_parameters"])
        self.assertEqual(dist["master_addr"], "127.0.0.1")
        self.assertEqual(dist["static_ports"], [29531, 29532])
        self.assertEqual(t["port_by_gpu"], {"0": 29531, "1": 29532})
        self.assertEqual(t["port_by_gpu"], G.PORT_BY_GPU)
        self.assertEqual(t["loss"]["point_loss_weight"], 0.5)
        self.assertIn("CE", t["loss"]["fused"])
        self.assertIn("Lov", t["loss"]["fused"])
        self.assertIn("CE", t["loss"]["point"])
        self.assertIn("Lov", t["loss"]["point"])
        self.assertIn("0.5", t["loss"]["total"])
        self.assertEqual(t["lr_groups"]["normal_new_layers_peak"], 0.002)
        self.assertEqual(t["lr_groups"]["block_group_peak"], 0.0002)
        self.assertEqual(t["lr_groups"]["d5_offset_head_peak"], 0.0002)
        self.assertEqual(t["lr_groups"]["d5_offset_head_keyword"], t["offset_param_keyword"])
        val = t["validation"]
        self.assertTrue(val["every_epoch"])
        self.assertEqual(val["batch_per_gpu"], 1)
        self.assertEqual(val["best_metric"], "ordinary_sampled_val_miou")
        self.assertEqual(val["tie"], "earliest")
        self.assertEqual(val["last_epoch"], 50)
        self.assertEqual(val["roles"], ["last", "best"])
        self.assertEqual(val["best_weight"], "model/model_best.pth")
        self.assertEqual(val["last_weight"], "model/model_last.pth")
        self.assertIn("model_resume.pth", val["resume_weight"])
        self.assertIn("strictly-best ordinary validation", t["roles"]["best"])
        self.assertIn("earlier epoch wins ties", t["roles"]["best"])
        self.assertIn("epoch-50", t["roles"]["last"])
        self.assertEqual(t["roles"]["last"].split(" ")[0], "model/model_last.pth")
        self.assertEqual(t["roles"]["best"].split(" ")[0], "model/model_best.pth")

    def test_gsrc_constants_match_model_and_geometry(self):
        from experiments.alignment.gsrc import geometry
        pj_gsrc = self.pj["gsrc"]
        self.assertEqual(pj_gsrc["defaults"], gmodel.DEFAULT_GSRC)
        fixed = pj_gsrc["fixed"]
        defaults = gmodel.DEFAULT_GSRC
        for key in ("query_dim", "key_dim", "geo_hidden", "reliability_hidden", "offset_hidden",
                    "chunk_points", "max_offset_px", "lambda_bias_init", "beta_init",
                    "midkey_layers", "midkey_widths", "force_lambda_zero"):
            self.assertEqual(fixed[key], defaults[key], key)
        self.assertEqual(fixed["query_dim"], 64)
        self.assertEqual(fixed["key_dim"], 64)
        self.assertEqual(fixed["geo_hidden"], 32)
        self.assertEqual(fixed["reliability_hidden"], 32)
        self.assertEqual(fixed["offset_hidden"], 64)
        self.assertEqual(fixed["chunk_points"], 4096)
        self.assertEqual(fixed["max_offset_px"], 14.0)
        self.assertEqual(fixed["lambda_bias_init"], -3.0)
        self.assertAlmostEqual(fixed["lambda_init"], 1.0 / (1.0 + np.exp(3.0)), places=12)
        self.assertEqual(fixed["beta_init"], 1.0)
        self.assertFalse(fixed["force_lambda_zero"])
        self.assertEqual(fixed["midkey_layers"], [12, 18, 24])
        self.assertEqual(fixed["midkey_widths"], [16, 16, 32])
        self.assertEqual(sum(fixed["midkey_widths"]), fixed["key_dim"])
        self.assertEqual(fixed["candidate_counts"], {v: G.VARIANTS[v]["candidates"] for v in G.VARIANTS})
        self.assertEqual(fixed["anchor_offsets_px"]["F9"], [list(x) for x in gmodel.F9_OFFSETS])
        self.assertEqual(fixed["anchor_offsets_px"]["F5"], [list(x) for x in gmodel.F5_OFFSETS])
        self.assertEqual(fixed["anchor_offsets_px"]["D5"], [list(x) for x in gmodel.D5_ANCHORS])
        self.assertEqual(fixed["depth_window"], geometry.DEPTH_WINDOW)
        self.assertEqual(fixed["tau_intercept_m"], geometry.TAU_INTERCEPT)
        self.assertEqual(fixed["tau_slope"], geometry.TAU_SLOPE)
        self.assertEqual(fixed["image_hw"], [G.IMAGE_H, G.IMAGE_W])
        self.assertEqual(fixed["feature_hw"], [G.FEATURE_H, G.FEATURE_W])
        self.assertEqual(fixed["views"], G.VIEWS)
        self.assertEqual(fixed["patch_size"], G.PATCH_SIZE)

    def test_j_training_constants(self):
        j = self.pj["j_training"]
        self.assertEqual(j["params"], {"clean_prob": 0.50, "yaw_prob": 0.35,
                                       "translation_prob": 0.15, "yaw_range_deg": 1.0,
                                       "camera_x_range_m": 0.10})
        self.assertEqual(j["distribution"], {"clean": 0.50, "yaw": 0.35, "translation": 0.15})
        self.assertEqual(j["params"]["clean_prob"], G.J_CLEAN_PROB)
        self.assertEqual(j["params"]["yaw_prob"], G.J_YAW_PROB)
        self.assertEqual(j["params"]["translation_prob"], G.J_TRANSLATION_PROB)
        self.assertEqual(j["params"]["yaw_range_deg"], G.J_YAW_RANGE_DEG)
        self.assertEqual(j["params"]["camera_x_range_m"], G.J_CAMERA_X_RANGE_M)
        self.assertAlmostEqual(sum(j["distribution"].values()), 1.0)
        self.assertEqual(j["runs"], ["GSRC-B0-J-s1", "GSRC-D5-J-s1"])
        self.assertEqual(j["variants"], ["B0-J", "D5-J"])
        self.assertEqual(j["params"], C.J_PARAMS)
        # deterministic J draw is the geometry implementation's distribution, not a new RNG
        draws = [geometry_j(epoch) for epoch in range(400)]
        kinds = {kind: draws.count(kind) for kind in ("clean", "yaw", "translation")}
        self.assertEqual(set(kinds), {"clean", "yaw", "translation"})
        self.assertGreater(kinds["clean"], kinds["yaw"])
        self.assertGreater(kinds["yaw"], 0)
        self.assertGreater(kinds["translation"], 0)

    def test_evaluation_constants(self):
        e = self.pj["evaluation"]
        self.assertEqual(e, self.eval_block)
        self.assertEqual(e["conditions"], ["clean", "only_front", "none", "yaw_p1", "yaw_m1"])
        self.assertEqual(e["standard_conditions"], list(G.STANDARD_CONDITIONS))
        self.assertEqual(e["stress_conditions"], ["yaw_p3", "yaw_m3", "trans_p020", "trans_m020",
                                                  "pixel_u_p7", "pixel_u_m7", "pixel_v_p7", "pixel_v_m7"])
        self.assertEqual(e["stress_conditions"], list(G.STRESS_CONDITIONS))
        self.assertEqual(e["stress_runs"], ["GSRC-B0-s1", "GSRC-F9-s1", "GSRC-D5-s1"])
        self.assertEqual(e["stress_runs"], list(G.STRESS_RUNS))
        self.assertEqual(e["stress_role"], "last")
        self.assertEqual(e["roles"], ["last", "best"])
        self.assertEqual(e["tta_values"], [1])
        self.assertEqual(e["tta"], 1)
        self.assertEqual(e["all_tta"], 1)
        self.assertEqual(e["tta_default"], 1)
        self.assertEqual(e["primary"], "last")
        self.assertEqual(e["secondary"], "best")
        self.assertEqual(e["best_metric"], "ordinary_sampled_val_miou")
        self.assertEqual(e["tie"], "earliest")
        self.assertEqual(e["last_epoch"], 50)
        self.assertEqual(e["final_tta"], 10)
        self.assertEqual(e["tta10_roles"], [])
        self.assertEqual(e["tta10_runs"], [])
        self.assertEqual(e["heads"], ["fused", "point_head", "closed_vision"])
        self.assertEqual(e["heads_per_forward"], 3)
        self.assertEqual(e["head_commands_per_logical_eval"], 1)
        self.assertEqual(e["standard_evals"], 100)
        self.assertEqual(e["standard_evals"], G.EXPECTED_STANDARD_EVALS)
        self.assertEqual(e["stress_evals"], 24)
        self.assertEqual(e["stress_evals"], G.EXPECTED_STRESS_EVALS)
        self.assertEqual(e["total_logical_evals"], 124)
        self.assertEqual(e["total_logical_evals"], sum(1 for _ in G.all_eval_keys()))
        self.assertEqual(sum(1 for _ in G.standard_eval_keys()), 100)
        self.assertEqual(sum(1 for _ in G.stress_eval_keys()), 24)
        self.assertEqual(e["evals"]["per_standard_run"], 10)
        self.assertEqual(e["evals"]["per_stress_run"], 18)
        for run_id, count in e["evals"]["per_run"].items():
            self.assertEqual(count, 18 if run_id in STRESS else 10)
        self.assertEqual(e["output_layout"], "<run_dir>/eval/<role>/tta1/<condition>/<head>/")
        self.assertEqual(e["output_root"], "<run_dir>/eval")
        self.assertEqual(e["fused_head_dir"], "<run_dir>/eval/<role>/tta1/<condition>/fused/")
        self.assertEqual(e["condition_specs"], G.CONDITION_SPECS)
        # point-level rule keywords required by the task
        point_level = e["point_level"].lower()
        for token in ("original-point", "fragment_list", "index inverse", "mass-normalized",
                      "per-vote", "common-camera", "fallback"):
            self.assertIn(token, point_level, token)
        rule = e["point_level_rule"]
        self.assertIn("ticket", rule["forward_unit"])
        self.assertIn("index inverse", rule["index_mapping"])
        self.assertIn("mass", rule["normalization"])
        self.assertIn("point-head", rule["fallback"])
        self.assertIn("origin_legal_views", rule["fallback"])
        # strata / focus classes / bootstrap / special scenes
        self.assertEqual(e["strata"], CANON_STRATA)
        self.assertEqual(e["focus_classes"], list(G.FOCUS_CLASSES))
        self.assertTrue(e["focus_classes_overall"])
        self.assertEqual(e["regions"], ["front", "other", "outside"])
        self.assertEqual(e["bootstrap"]["repeats"], 2000)
        self.assertEqual(e["bootstrap"]["scenes"], 150)
        self.assertEqual(e["bootstrap"]["unit"], "scene")
        self.assertEqual(e["special_scenes"], list(G.SPECIAL_SCENES))
        self.assertEqual(len(e["special_scenes"]), 2)
        self.assertEqual(e["b0_s1_reuse"]["run_id"], "GSRC-B0-s1")
        self.assertIn(E02_RUN_ID, e["b0_s1_reuse"]["equivalent_baseline"])
        self.assertEqual(set(e["b0_s1_reuse"]["non_reusable_states"]),
                         {"running", "incomplete", "repair_needed", "weights_ready", "absent"})

    def test_performance_defaults_and_unverified(self):
        p = self.pj["performance"]
        self.assertEqual(p["defaults"], G.PERF_DEFAULTS)
        self.assertEqual(set(p["switches"]), set(G.PERF_DEFAULTS))
        for key, default in G.PERF_DEFAULTS.items():
            self.assertEqual(p["switches"][key]["default"], default)
            self.assertIn("fallback", p["switches"][key])
            self.assertTrue(p["switches"][key]["fallback"])
            self.assertIsInstance(p["switches"][key]["effect"], str)
        self.assertIn("opt-in", p["policy"])
        self.assertIn("reference path", p["reference_path"])
        unverified = self.pj["unverified"]
        self.assertGreaterEqual(len(unverified), 8)
        ids = [item["id"] for item in unverified]
        self.assertEqual(len(ids), len(set(ids)))
        for item in unverified:
            self.assertTrue(item["item"] and item["status"])
        text = json.dumps(self.pj["unverified"], ensure_ascii=False).lower()
        self.assertIn("e02", text)
        self.assertIn("52", text)
        self.assertIn("midkey", text)

    def test_variant_blocks_match_model_normalize(self):
        variants = self.pj["gsrc"]["variants"]
        self.assertEqual(set(variants), set(G.VARIANTS))
        for variant, block in variants.items():
            with self.subTest(variant=variant):
                self.assertEqual(block["variant"], variant)
                self.assertEqual(block["j_training"], G.VARIANTS[variant]["j_training"])
                self.assertEqual(block["j_params"], C.J_PARAMS)
                self.assertIn("bilinear", block["value_sampling"])
                normalized = gmodel.normalize_gsrc_config({"gsrc": block})
                for key in ("enabled", "variant", "candidate_count", "query_dim", "key_dim",
                            "geo_hidden", "reliability_hidden", "offset_hidden", "chunk_points",
                            "max_offset_px", "lambda_bias_init", "beta_init", "midkey_layers",
                            "midkey_widths", "force_lambda_zero", "j_training"):
                    self.assertEqual(normalized[key], block[key], f"{variant}.{key}")
                if variant in ("B0", "B0-J"):
                    self.assertFalse(block["enabled"])
                    self.assertEqual(block["candidate_count"], 1)
                    self.assertIsNone(block["anchors_px"])
                    self.assertIsNone(block["offsets_px"])
                elif variant == "F9":
                    self.assertTrue(block["enabled"])
                    self.assertEqual(block["candidate_count"], 9)
                    self.assertEqual(block["offsets_px"], [list(x) for x in gmodel.F9_OFFSETS])
                    self.assertEqual(len(block["offsets_px"]), 9)
                    self.assertEqual(block["offsets_px"][0], [0.0, 0.0])
                    self.assertIsNone(block["anchors_px"])
                    self.assertEqual(normalized["offsets_px"], block["offsets_px"])
                elif variant == "F5":
                    self.assertTrue(block["enabled"])
                    self.assertEqual(block["candidate_count"], 5)
                    self.assertEqual(block["offsets_px"], [list(x) for x in gmodel.F5_OFFSETS])
                    self.assertEqual(block["offsets_px"][0], [0.0, 0.0])
                    self.assertIsNone(block["anchors_px"])
                else:
                    self.assertTrue(block["enabled"])
                    self.assertEqual(block["candidate_count"], 5)
                    self.assertEqual(block["anchors_px"], [list(x) for x in gmodel.D5_ANCHORS])
                    self.assertEqual(len(block["anchors_px"]), 4)
                    self.assertIsNone(block["offsets_px"])
                    self.assertEqual(normalized["anchors_px"], block["anchors_px"])
                    self.assertEqual(block["midkey_layers"], [12, 18, 24])
                    self.assertEqual(block["midkey_widths"], [16, 16, 32])

    def test_protocol_gsrc_and_base_gsrc_are_install_payloads(self):
        # protocol["gsrc"] itself is a valid enabled D5 block for install(gsrc=...)
        normalized = gmodel.normalize_gsrc_config({"gsrc": self.pj["gsrc"]})
        self.assertEqual(normalized["variant"], "D5")
        self.assertTrue(normalized["enabled"])
        self.assertEqual(normalized["candidate_count"], 5)
        self.assertEqual(normalized["anchors_px"], [list(x) for x in gmodel.D5_ANCHORS])
        # the base template's gsrc block is the concrete D5 default
        self.assertEqual(self.base["gsrc"], self.pj["gsrc"]["variants"]["D5"])
        self.assertEqual(gmodel.normalize_gsrc_config({"gsrc": self.base["gsrc"]})["variant"], "D5")
        self.assertEqual(gmodel.normalize_gsrc_config(self.pj["gsrc"]["variants"]["D5"])["variant"], "D5")
        # install(gsrc=...) accepts the raw block without error up to the point of a real model
        self.assertIsInstance(self.pj["gsrc"]["install_contract"], str)


def geometry_j(epoch):
    from experiments.alignment.gsrc import geometry
    return geometry.j_perturbation(G.SEEDS["s1"], epoch, "frame-0", "CAM_FRONT")["kind"]


class BaseConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = json.loads(C.BASE_CONFIG.read_text(encoding="utf-8"))
        cls.pj = C.load_protocol_json()
        cls.eval_block = C.build_eval_block()

    def test_template_identity(self):
        base = self.base
        self.assertEqual(base["schema"], "gsrc_base_config_v1")
        self.assertEqual(base["id"], "gsrc_base_50ep")
        self.assertEqual(base["series"], "GSRC")
        self.assertNotIn("v3", base)                    # template is not a runnable V3 config
        self.assertEqual(base["validation_frames"], 6019)
        self.assertIn("gsrc_variants", base)
        self.assertEqual(set(base["gsrc_variants"]), set(G.VARIANTS))
        self.assertEqual(base["gsrc_variants"], self.pj["gsrc"]["variants"])
        self.assertEqual(base["gsrc"], self.pj["gsrc"]["variants"]["D5"])
        for run in ("baseline", "protocol", "eval", "fusion", "gsrc", "protocol_source"):
            self.assertIn(run, base)

    def test_fusion_block(self):
        f = self.base["fusion"]
        self.assertEqual(f["point_loss_weight"], 0.5)
        self.assertEqual(f["projection_width"], 32)
        self.assertEqual(f["hidden_width"], 64)
        self.assertEqual(f["levels_cm"], [40, 20, 10, 5])
        self.assertEqual(f["point_channels"], [256, 128, 64, 64])
        self.assertEqual(f["image_channels"], 1024)
        self.assertEqual(f["classes"], 16)
        self.assertEqual(f["views"], 6)
        self.assertEqual(f["gate_bias_init"], 0.0)
        self.assertEqual(f["delta_last_layer_init"], "zero")
        self.assertEqual(f["gate_inputs"], ["hidden64", "point_head_entropy_stop_grad", "valid_view_count"])
        self.assertIn("GSRC", f["method"])
        self.assertIn("0.5", f["loss"])
        self.assertIn("CE+Lovász", f["point_loss_weight_note"])
        self.assertIn("CE+Lovász", f["loss"] if "CE+Lovász" in f["loss"] else f["point_loss_weight_note"])
        self.assertEqual(self.pj["training"]["loss"]["total"], "fused_loss + 0.5 * point_loss")
        self.assertIn("CE", self.pj["training"]["loss"]["fused"])
        self.assertIn("Lov", self.pj["training"]["loss"]["fused"])
        self.assertIn("CE", self.pj["training"]["loss"]["point"])
        self.assertIn("Lov", self.pj["training"]["loss"]["point"])
        self.assertEqual(self.pj["training"]["loss"]["point_loss_weight"], f["point_loss_weight"])
        self.assertEqual(f["eval"]["outputs"], ["fused", "point_head", "closed_vision"])

    def test_eval_block(self):
        e = self.base["eval"]
        self.assertEqual(e, self.eval_block)
        self.assertEqual(e, self.pj["evaluation"])
        self.assertEqual(e["conditions"], list(G.STANDARD_CONDITIONS))
        self.assertEqual(e["stress_conditions"], list(G.STRESS_CONDITIONS))
        self.assertEqual(e["stress_runs"], list(G.STRESS_RUNS))
        self.assertEqual(e["stress_role"], "last")
        self.assertEqual(e["roles"], ["last", "best"])
        self.assertEqual(e["tta_values"], [1])
        self.assertEqual(e["primary"], "last")
        self.assertEqual(e["secondary"], "best")
        self.assertEqual(e["best_metric"], "ordinary_sampled_val_miou")
        self.assertEqual(e["tie"], "earliest")
        self.assertEqual(e["last_epoch"], 50)
        self.assertEqual(e["strata"], CANON_STRATA)
        self.assertEqual(e["focus_classes"], list(G.FOCUS_CLASSES))
        self.assertEqual(e["output_layout"], "<run_dir>/eval/<role>/tta1/<condition>/<head>/")
        self.assertEqual(e["heads"], ["fused", "point_head", "closed_vision"])
        self.assertEqual(e["standard_evals"], 100)
        self.assertEqual(e["stress_evals"], 24)
        for token in ("fragment_list", "index inverse", "mass-normalized", "per-vote", "common-camera"):
            self.assertIn(token, e["point_level"])
        self.assertIn("b0_s1_reuse", e)

    def test_base_protocol_body_matches_f05a(self):
        body = self.base["protocol"]
        self.assertEqual(body["epochs"], 50)
        self.assertEqual(body["batch_size"], 12)
        self.assertEqual(body["gpus"], 1)
        self.assertEqual(body["global_batch_size"], 12)
        self.assertEqual(body["seed"], 24549500)        # placeholder, overwritten per run
        self.assertEqual(body["initial_weight"], "empty")
        self.assertEqual(body["optimizer"], "AdamW")
        self.assertEqual(body["weight_decay"], 0.005)
        self.assertEqual(body["max_lr"], 0.002)
        self.assertEqual(body["block_lr"], 0.0002)
        self.assertEqual(body["offset_lr"], 0.0002)
        self.assertEqual(body["param_group_keyword"], r"^(?!.*img_enc).*block")
        self.assertEqual(body["offset_param_keyword"], r".*lab_gsrc.*offset_predictor.*")
        sched = body["scheduler"]
        self.assertEqual((sched["type"], sched["anneal_strategy"], sched["pct_start"],
                          sched["div_factor"], sched["final_div_factor"]),
                         ("OneCycleLR", "cos", 0.04, 10.0, 100.0))
        self.assertIsInstance(sched["total_steps"], str)
        self.assertEqual(body["dino"]["name"], "vit_large_patch14_reg4_dinov2")
        self.assertTrue(body["dino"]["frozen"])
        self.assertEqual(body["image_hw"], [378, 672])
        self.assertEqual(body["patch_size"], 14)
        self.assertEqual(body["feature_hw"], [27, 48])
        self.assertEqual(body["image_channels"], 1024)
        self.assertEqual(body["views"], 6)
        self.assertFalse(body["sync_bn"])
        self.assertEqual(body["mix_prob"], 0.8)
        self.assertEqual(body["workers"], 16)
        self.assertEqual(body["prefetch_factor"], 2)
        self.assertIn("torchrun", body["distributed"]["launcher"])
        self.assertFalse(body["distributed"]["broadcast_buffers"])
        self.assertFalse(body["distributed"]["find_unused_parameters"])
        self.assertTrue(body["validation"]["every_epoch"])
        self.assertEqual(body["validation"]["best_metric"], "ordinary_sampled_val_miou")
        self.assertEqual(body["validation"]["tie"], "earliest")
        # F05a/E02 lineage constants
        f05a = json.loads((FT_ROOT / "experiments/fusion/point_independent_correction/configs/f_group_50ep.json").read_text(encoding="utf-8"))
        for key in ("epochs", "batch_size", "gpus", "global_batch_size", "initial_weight",
                    "optimizer", "weight_decay", "max_lr", "block_lr", "param_group_keyword",
                    "amp", "flash_attention", "sync_bn", "mix_prob", "workers",
                    "prefetch_factor"):
            self.assertEqual(body[key], f05a["protocol"][key], key)
        for key in ("type", "anneal_strategy", "pct_start", "div_factor", "final_div_factor", "total_steps"):
            self.assertEqual(body["scheduler"][key], f05a["protocol"]["scheduler"][key], f"scheduler.{key}")
        self.assertEqual(body["dino"]["pretrained"], f05a["protocol"]["dino"]["pretrained"])
        self.assertEqual(body["validation"]["reduce"], f05a["protocol"]["validation"]["reduce"])
        self.assertEqual(self.base["fusion"]["levels_cm"], f05a["fusion"]["levels_cm"])
        self.assertEqual(self.base["fusion"]["point_channels"], f05a["fusion"]["point_channels"])
        # E02 effective protocol (if the local V3 config is present) agrees on shared values
        e02_path = FT_ROOT / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json"
        if e02_path.is_file():
            e02 = json.loads(e02_path.read_text(encoding="utf-8"))
            for key in ("epochs", "batch_size", "gpus", "global_batch_size", "initial_weight",
                        "optimizer", "weight_decay", "max_lr", "block_lr", "param_group_keyword",
                        "amp", "flash_attention", "sync_bn", "mix_prob", "workers",
                        "prefetch_factor"):
                self.assertEqual(body[key], e02["protocol"][key], f"E02.protocol[{key}]")
            for key in ("type", "anneal_strategy", "pct_start", "div_factor", "final_div_factor", "total_steps"):
                self.assertEqual(body["scheduler"][key], e02["protocol"]["scheduler"][key], f"E02.scheduler.{key}")


# =========================================================================== effective configs
class EffectiveConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._old_fsync = ck.FSYNC
        ck.FSYNC = False
        cls.configs = {run_id: C.build_effective_config(run_id) for run_id in C.MATRIX_ORDER}

    @classmethod
    def tearDownClass(cls):
        ck.FSYNC = cls._old_fsync

    def test_every_run_builds_v3_identity(self):
        pj = C.load_protocol_json()
        raw_sha = hashlib.sha256(C.PROTOCOL_JSON.read_bytes()).hexdigest()
        self.assertEqual(C.protocol_json_sha256(), raw_sha)
        self.assertEqual(len(self.configs), 10)
        for run_id, cfg in self.configs.items():
            entry = C.RUN_BY_ID[run_id]
            with self.subTest(run_id=run_id):
                self.assertEqual(cfg["schema"], "gsrc_effective_config_v1")
                self.assertEqual(cfg["schema"], G.SCHEMA)
                self.assertEqual(cfg["id"], run_id)
                self.assertEqual(cfg["series"], "GSRC")
                self.assertNotIn("run_id", cfg)                  # run-scoped: only under v3
                self.assertNotIn("gsrc_variants", cfg)
                self.assertNotIn("description", cfg)
                self.assertEqual(cfg["validation_frames"], 6019)
                v3 = cfg["v3"]
                self.assertTrue(v3["enabled"])
                self.assertEqual(v3["schema"], "gsrc_effective_config_v1")
                self.assertEqual(v3["slot"], run_id)
                self.assertEqual(v3["static_id"], run_id)
                self.assertEqual(v3["run_id"], run_id)
                self.assertLessEqual(len(v3["slot"]), 128)
                self.assertRegex(v3["slot"], r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
                self.assertEqual(v3["stage"], "gsrc")
                self.assertEqual(v3["stage_index"], entry["stage_index"])
                self.assertEqual(v3["batch"], 1)
                self.assertEqual(v3["phase"], entry["tier"])
                self.assertEqual(v3["seed"], entry["seed"])
                self.assertEqual(v3["seed_name"], entry["seed_name"])
                self.assertEqual(v3["seed"], G.SEEDS[entry["seed_name"]])
                self.assertEqual(v3["model"], entry["model"])
                self.assertEqual(v3["group"], entry["group"])
                self.assertEqual(v3["family"], "gsrc")
                self.assertEqual(v3["treatment"], entry["treatment"])
                self.assertEqual(v3["train_view"], "six")
                self.assertEqual(v3["input_strategy"], "six_view")
                self.assertEqual(v3["conditions"], [])
                self.assertEqual(v3["config_status"], "gsrc")
                self.assertEqual(v3["plan_epochs"], 50)
                self.assertEqual(v3["last_epoch"], 50)
                self.assertEqual(v3["weights"], {"last": "model/model_last.pth",
                                                 "best": "model/model_best.pth",
                                                 "resume": "model/model_resume.pth"})
                policy = v3["role_policy"]
                self.assertEqual(policy["primary"], "last")
                self.assertEqual(policy["secondary"], "best")
                self.assertEqual(policy["best_metric"], "ordinary_sampled_val_miou")
                self.assertEqual(policy["tie"], "earliest")
                self.assertEqual(policy["last_epoch"], 50)
                self.assertEqual(policy["roles"], ["last", "best"])
                self.assertEqual(policy["exploration_tta"], 1)
                self.assertEqual(policy["final_tta"], 10)
                self.assertEqual(policy["tta10_roles"], [])
                self.assertEqual(policy["weights"], v3["weights"])
                self.assertEqual(policy["eval_output_layout"], "eval/<role>/tta1/<condition>/<head>/")
                self.assertEqual(v3["layout"], {"world_size": 1, "per_gpu_batch": 12,
                                                "global_batch": 12, "launcher": "torchrun",
                                                "distributed": True, "allocation": "1x12=12"})
                self.assertEqual(v3["source_config"], "experiments/alignment/gsrc/configs/gsrc_base_50ep.json")
                self.assertEqual(v3["source_schema"], "gsrc_base_config_v1")
                self.assertEqual(v3["protocol_json_sha256"], raw_sha)
                self.assertEqual(v3["repository_commit"], pj["repository_commit"])
                self.assertIsNone(v3["code_commit"])
                self.assertIsNone(v3["upstream_commit"])
                self.assertIsNone(v3["data_manifest_hash"])
                self.assertEqual(v3["protocol_hash"], v3p.protocol_hash(cfg))
                self.assertEqual(v3p.verify_config_protocol_hash(cfg), v3["protocol_hash"])
                self.assertEqual(len(v3["protocol_hash"]), 64)
                # effective protocol body: base values with this run's seed
                body = cfg["protocol"]
                self.assertEqual(body["epochs"], 50)
                self.assertEqual(body["seed"], entry["seed"])
                self.assertEqual(body["seed"], v3["seed"])
                self.assertEqual(body["max_lr"], 0.002)
                self.assertEqual(body["block_lr"], 0.0002)
                self.assertEqual(body["offset_lr"], 0.0002)
                self.assertEqual(cfg["eval"], C.build_eval_block())
                self.assertEqual(cfg["eval"], pj["evaluation"])
                self.assertEqual(cfg["gsrc"], pj["gsrc"]["variants"][entry["variant"]])
                self.assertEqual(cfg["fusion"]["point_loss_weight"], 0.5)
                self.assertEqual(cfg["fusion"]["projection_width"], 32)
                self.assertEqual(cfg["fusion"]["hidden_width"], 64)
                # V3 identity extraction and CheckpointLifecycle construction (unchanged V3 code)
                identity = v3p.effective_identity(cfg)
                self.assertEqual(identity["run_id"], run_id)
                self.assertEqual(identity["family"], "gsrc")
                self.assertEqual(identity["slot"], run_id)
                self.assertEqual(identity["protocol_hash"], v3["protocol_hash"])
                lifecycle = CheckpointLifecycle(tempfile.mkdtemp(prefix="gsrc_life_"), protocol=cfg, rank=0, world=1)
                self.assertEqual(lifecycle.plan_epochs, 50)
                self.assertEqual(lifecycle.formal_last_epoch, 50)
                self.assertEqual(lifecycle.total_epochs, 50)
                self.assertEqual(lifecycle.identity["protocol_hash"], v3["protocol_hash"])
                self.assertEqual(lifecycle.identity["run_id"], run_id)
                self.assertEqual(lifecycle.identity["model"], entry["model"])
                self.assertEqual(lifecycle.identity["treatment"], entry["treatment"])
                self.assertEqual(lifecycle.identity["family"], "gsrc")
                self.assertEqual(lifecycle.identity["seed"], entry["seed"])
                self.assertEqual(lifecycle.identity["stage"], "gsrc")
                self.assertEqual(lifecycle.best_path, Path(lifecycle.output_dir) / "model" / "model_best.pth")

    def test_gsrc_block_is_concrete_and_normalizes(self):
        pj = C.load_protocol_json()
        expected = {
            "B0": ("false", 1, 1, None, None), "B0-J": ("false", 1, 1, None, None),
            "F9": ("true", 9, 9, None, 9), "F5": ("true", 5, 5, None, 5),
            "D5": ("true", 5, 5, 4, None), "D5-MidKey": ("true", 5, 5, 4, None),
            "D5-J": ("true", 5, 5, 4, None),
        }
        for run_id, cfg in self.configs.items():
            entry = C.RUN_BY_ID[run_id]
            variant = entry["variant"]
            block = cfg["gsrc"]
            with self.subTest(run_id=run_id, variant=variant):
                self.assertEqual(block["variant"], variant)
                enabled, candidates, reported, n_anchors, n_offsets = expected[variant]
                self.assertIs(block["enabled"], enabled == "true")
                self.assertEqual(block["candidate_count"], candidates)
                self.assertEqual(block["query_dim"], 64)
                self.assertEqual(block["key_dim"], 64)
                self.assertEqual(block["geo_hidden"], 32)
                self.assertEqual(block["reliability_hidden"], 32)
                self.assertEqual(block["offset_hidden"], 64)
                self.assertEqual(block["chunk_points"], 4096)
                self.assertEqual(block["max_offset_px"], 14.0)
                self.assertEqual(block["lambda_bias_init"], -3.0)
                self.assertEqual(block["beta_init"], 1.0)
                self.assertEqual(block["midkey_layers"], [12, 18, 24])
                self.assertEqual(block["midkey_widths"], [16, 16, 32])
                self.assertIs(block["force_lambda_zero"], False)
                self.assertEqual(block["j_training"], entry["j_training"])
                self.assertEqual(block["j_training"], G.VARIANTS[variant]["j_training"])
                self.assertEqual(block["j_params"], C.J_PARAMS)
                self.assertIn("bilinear", block["value_sampling"])
                if n_anchors is None:
                    self.assertIsNone(block["anchors_px"])
                else:
                    self.assertEqual(len(block["anchors_px"]), n_anchors)
                if n_offsets is None:
                    self.assertIsNone(block["offsets_px"])
                else:
                    self.assertEqual(len(block["offsets_px"]), n_offsets)
                # model.normalize_gsrc_config({"gsrc": config["gsrc"]}) accepts the block verbatim
                normalized = gmodel.normalize_gsrc_config({"gsrc": block})
                for key in ("enabled", "variant", "candidate_count", "query_dim", "key_dim",
                            "geo_hidden", "reliability_hidden", "offset_hidden", "chunk_points",
                            "max_offset_px", "lambda_bias_init", "beta_init", "midkey_layers",
                            "midkey_widths", "force_lambda_zero", "j_training"):
                    self.assertEqual(normalized[key], block[key], key)
                self.assertEqual(normalized, gmodel.normalize_gsrc_config({"gsrc": pj["gsrc"]["variants"][variant]}))
                # B0/B0-J are the untouched F05a forward; D5-MidKey/j flags are hash-bound via v3 too
                self.assertEqual(cfg["v3"]["model"], G.VARIANTS[variant]["model"])
        # j_training true only for B0-J and D5-J configs
        j_runs = [rid for rid, cfg in self.configs.items() if cfg["gsrc"]["j_training"]]
        self.assertEqual(j_runs, ["GSRC-B0-J-s1", "GSRC-D5-J-s1"])
        enabled_runs = [rid for rid, cfg in self.configs.items() if cfg["gsrc"]["enabled"]]
        self.assertEqual(len(enabled_runs), 7)
        self.assertNotIn("GSRC-B0-s1", enabled_runs)
        self.assertNotIn("GSRC-B0-J-s1", enabled_runs)

    def test_checkpoint_weights_roundtrip(self):
        """Real best/last payloads from a GSRC config validate with V3 validate_weight_for_eval."""
        state = {"weight": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)}
        init = {"initial_weight": "empty", "synthetic_test": True}
        for run_id in ("GSRC-D5-s1", "GSRC-D5-J-s1", "GSRC-B0-s1"):
            cfg = self.configs[run_id]
            with self.subTest(run_id=run_id):
                with tempfile.TemporaryDirectory(prefix="gsrc_weights_") as temp:
                    lifecycle = CheckpointLifecycle(temp, protocol=cfg, rank=0, world=1)
                    validation = {"miou_pct": 61.5, "ordinary_sampled_val_miou": 61.5}
                    self.assertTrue(lifecycle.save_best(epoch=3, validation=validation,
                                                        state_dict=state, init=init))
                    report_best = ck.validate_weight_for_eval(lifecycle.best_path, "best", cfg, tta=1)
                    self.assertEqual(report_best["role"], "best")
                    self.assertEqual(report_best["run_id"], run_id)
                    self.assertEqual(report_best["protocol_hash"], cfg["v3"]["protocol_hash"])
                    self.assertEqual(report_best["epoch"], 3)
                    self.assertEqual(report_best["treatment"], cfg["v3"]["treatment"])
                    # TTA10 is declared but not allowed for any role
                    with self.assertRaises(ck.EvalWeightError):
                        ck.validate_weight_for_eval(lifecycle.best_path, "best", cfg, tta=10)
                    # wrong role is rejected
                    with self.assertRaises(ck.EvalWeightError):
                        ck.validate_weight_for_eval(lifecycle.best_path, "last", cfg, tta=1)
                    # epoch-50 last weight (full run = 50 epochs) validates for role last
                    last_validation = {"miou_pct": 62.25, "ordinary_sampled_val_miou": 62.25}
                    self.assertTrue(lifecycle.save_last(epoch=50, validation=last_validation,
                                                        state_dict=state, init=init))
                    report_last = ck.validate_weight_for_eval(lifecycle.last_path, "last", cfg, tta=1)
                    self.assertEqual(report_last["epoch"], 50)
                    self.assertEqual(report_last["run_id"], run_id)
                    self.assertEqual(report_last["protocol_hash"], cfg["v3"]["protocol_hash"])
                    # epoch-50 last is refused for role best when requested as best
                    with self.assertRaises(ck.EvalWeightError):
                        ck.validate_weight_for_eval(lifecycle.last_path, "best", cfg, tta=1)

    def test_seed_override_and_errors(self):
        cfg = C.build_effective_config("GSRC-F9-s1", seed=123456)
        self.assertEqual(cfg["protocol"]["seed"], 123456)
        self.assertEqual(cfg["v3"]["seed"], 123456)
        self.assertNotEqual(cfg["v3"]["protocol_hash"], self.configs["GSRC-F9-s1"]["v3"]["protocol_hash"])
        self.assertEqual(v3p.verify_config_protocol_hash(cfg), cfg["v3"]["protocol_hash"])
        for bad in (True, "24549500", 1.5):
            with self.assertRaises(C.GSRCConfigError):
                C.build_effective_config("GSRC-F9-s1", seed=bad)
        for bad_id in ("GSRC-nope-s1", "", "../evil", "a/b", None):
            with self.assertRaises((C.GSRCConfigError, KeyError)):
                C.build_effective_config(bad_id)
        self.assertEqual(C.build_effective_config("GSRC-D5-s2")["protocol"]["seed"], 24549501)
        self.assertEqual(C.build_effective_config("GSRC-B0-s2")["protocol"]["seed"], 24549501)
        self.assertEqual(C.build_effective_config("GSRC-D5-MidKey-s1")["protocol"]["seed"], 24549500)

    def test_code_and_repository_commit_hash_semantics(self):
        base = self.configs["GSRC-F9-s1"]
        with_code = C.build_effective_config("GSRC-F9-s1", code_commit="abc123",
                                             upstream_commit="def456")
        self.assertEqual(with_code["v3"]["code_commit"], "abc123")
        self.assertEqual(with_code["v3"]["upstream_commit"], "def456")
        # code_commit / upstream_commit are hash-excluded
        self.assertEqual(with_code["v3"]["protocol_hash"], base["v3"]["protocol_hash"])
        self.assertEqual(v3p.verify_config_protocol_hash(with_code), base["v3"]["protocol_hash"])
        # repository_commit is hash-bound
        with_repo = C.build_effective_config("GSRC-F9-s1", repository_commit="0" * 40)
        self.assertEqual(with_repo["v3"]["repository_commit"], "0" * 40)
        self.assertNotEqual(with_repo["v3"]["protocol_hash"], base["v3"]["protocol_hash"])
        self.assertEqual(v3p.verify_config_protocol_hash(with_repo), with_repo["v3"]["protocol_hash"])
        self.assertEqual(base["v3"]["repository_commit"], C.load_protocol_json()["repository_commit"])

    def test_hash_stable_across_run_scoped_and_sensitive_to_science(self):
        base = self.configs["GSRC-F9-s1"]
        h = base["v3"]["protocol_hash"]
        other_run = copy.deepcopy(base)
        other_run["id"] = "GSRC-F9-s1-renamed"
        other_run["v3"].update({"run_id": "GSRC-F9-s1-renamed", "slot": "renamed", "static_id": "renamed",
                                "stage_index": 99, "stage": "other", "batch": 7, "phase": "x",
                                "config_status": "other", "notes": "changed", "code_commit": "f" * 40,
                                "upstream_commit": "e" * 40, "data_manifest_hash": "d" * 40})
        self.assertEqual(v3p.protocol_hash(other_run), h)
        # run-scoped edits keep the stored hash valid
        self.assertEqual(v3p.verify_config_protocol_hash(other_run), h)
        # sensitive: seed, variant/treatment/model, j, gsrc constants, fusion, eval, repository_commit
        self.assertNotEqual(self.configs["GSRC-F9-s2"]["v3"]["protocol_hash"], h)
        self.assertNotEqual(self.configs["GSRC-B0-s1"]["v3"]["protocol_hash"], h)
        d5 = self.configs["GSRC-D5-s1"]["v3"]["protocol_hash"]
        self.assertNotEqual(self.configs["GSRC-D5-s2"]["v3"]["protocol_hash"], d5)
        self.assertNotEqual(self.configs["GSRC-B0-s1"]["v3"]["protocol_hash"],
                            self.configs["GSRC-B0-J-s1"]["v3"]["protocol_hash"])
        self.assertNotEqual(self.configs["GSRC-D5-s1"]["v3"]["protocol_hash"],
                            self.configs["GSRC-D5-J-s1"]["v3"]["protocol_hash"])
        self.assertNotEqual(self.configs["GSRC-F5-s1"]["v3"]["protocol_hash"], h)
        self.assertNotEqual(self.configs["GSRC-D5-MidKey-s1"]["v3"]["protocol_hash"], d5)
        for mutate in (
            lambda c: c["protocol"].__setitem__("max_lr", 0.003),
            lambda c: c["protocol"].__setitem__("seed", 1),
            lambda c: c["protocol"].__setitem__("offset_lr", 0.0003),
            lambda c: c["gsrc"].__setitem__("lambda_bias_init", -2.0),
            lambda c: c["fusion"].__setitem__("point_loss_weight", 0.4),
            lambda c: c["eval"].__setitem__("stress_runs", ["GSRC-B0-s1"]),
            lambda c: c["gsrc"].__setitem__("j_training", True),
            lambda c: c["v3"].__setitem__("treatment", "gsrc_f9_other"),
            lambda c: c["v3"].__setitem__("repository_commit", "1" * 40),
            lambda c: c["v3"].__setitem__("protocol_json_sha256", "2" * 64),
        ):
            tampered = copy.deepcopy(base)
            mutate(tampered)
            self.assertNotEqual(v3p.protocol_hash(tampered), h)
            with self.assertRaises(v3p.ProtocolError):
                v3p.verify_config_protocol_hash(tampered)
        # all 10 effective configs carry distinct protocol hashes
        hashes = [cfg["v3"]["protocol_hash"] for cfg in self.configs.values()]
        self.assertEqual(len(set(hashes)), 10)
        # same variant+seed yields the same hash under another run id
        renamed = C.build_effective_config("GSRC-D5-s1")           # fresh build, same run
        self.assertEqual(renamed["v3"]["protocol_hash"], d5)


# =========================================================================== generate_config
class GenerateConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gsrc_gen_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_generate_is_atomic_idempotent_and_matches_builder(self):
        out_dir = self.tmp / "configs"
        path = C.generate_config("GSRC-D5-s1", out_dir)
        self.assertEqual(path, (out_dir / "GSRC-D5-s1.json").resolve())
        self.assertTrue(path.is_file())
        expected = C.build_effective_config("GSRC-D5-s1")
        self.assertEqual(path.read_text(encoding="utf-8"), C.render_config(expected))
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), expected)
        self.assertEqual(v3p.verify_config_protocol_hash(json.loads(path.read_text(encoding="utf-8"))),
                         expected["v3"]["protocol_hash"])
        # only the config file was written; no run directory / model / eval dirs
        self.assertEqual(sorted(p.name for p in self.tmp.rglob("*") if p.is_file()), ["GSRC-D5-s1.json"])
        self.assertFalse((self.tmp / "GSRC-D5-s1").exists())
        # idempotent: identical content is left untouched (same mtime, no error)
        before = path.stat().st_mtime_ns
        again = C.generate_config("GSRC-D5-s1", out_dir)
        self.assertEqual(again, path)
        self.assertEqual(path.stat().st_mtime_ns, before)
        self.assertEqual(path.read_text(encoding="utf-8"), C.render_config(expected))

    def test_generate_refuses_to_overwrite_different_content(self):
        out_dir = self.tmp / "configs"
        path = C.generate_config("GSRC-F9-s1", out_dir)
        sentinel = '{"keep": "me"}\n'
        path.write_text(sentinel, encoding="utf-8")
        with self.assertRaises(C.GSRCConfigError):
            C.generate_config("GSRC-F9-s1", out_dir)
        self.assertEqual(path.read_text(encoding="utf-8"), sentinel)
        # even a different seed for the same run id is refused (existing run identity is sacred)
        with self.assertRaises(C.GSRCConfigError):
            C.generate_config("GSRC-F9-s1", out_dir, seed=777)

    def test_generate_refuses_experiments_and_unsafe_ids(self):
        inside = FT_ROOT / "experiments" / "alignment" / "gsrc" / "configs" / "_should_not_exist"
        with self.assertRaises(C.GSRCConfigError):
            C.generate_config("GSRC-D5-s1", inside)
        self.assertFalse(inside.exists())
        with self.assertRaises(C.GSRCConfigError):
            C.effective_config_path("GSRC-D5-s1", FT_ROOT / "experiments")
        with self.assertRaises(C.GSRCConfigError):
            C.generate_configs(FT_ROOT / "experiments" / "alignment" / "gsrc", run_ids=["GSRC-D5-s1"])
        self.assertEqual(sorted(p.name for p in C.BASE_CONFIG.parent.iterdir()),
                         ["gsrc_base_50ep.json", "gsrc_protocol.json"])
        for bad in ("../evil", "a/b", "", "x" * 200, "bad id"):
            with self.assertRaises(C.GSRCConfigError):
                C.effective_config_path(bad, self.tmp)
        with self.assertRaises(C.GSRCConfigError):
            C.generate_config("GSRC-unknown-s1", self.tmp)
        # default out dir is runs/gsrc/configs (path only; never written in this test)
        self.assertEqual(C.effective_config_path("GSRC-D5-s1"),
                         (C.DEFAULT_CONFIG_DIR / "GSRC-D5-s1.json").resolve())

    def test_generate_configs_run_root_and_cli(self):
        run_root = self.tmp / "runs" / "gsrc"
        written = C.generate_configs(run_root, run_ids=["GSRC-B0-s1", "GSRC-D5-J-s1"])
        self.assertEqual([p.name for p in written], ["GSRC-B0-s1.json", "GSRC-D5-J-s1.json"])
        self.assertEqual(sorted(p.name for p in (run_root / "configs").iterdir()),
                         ["GSRC-B0-s1.json", "GSRC-D5-J-s1.json"])
        for p in written:
            cfg = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(cfg["id"], p.stem)
            self.assertEqual(v3p.verify_config_protocol_hash(cfg), cfg["v3"]["protocol_hash"])
            self.assertEqual(cfg["gsrc"], C.load_protocol_json()["gsrc"]["variants"][C.RUN_BY_ID[p.stem]["variant"]])
        # nothing else under the run root (no run dir, no logs, no weights)
        self.assertEqual([p.name for p in run_root.iterdir()], ["configs"])
        # CLI: generate one more run into the same explicit root, JSON output, exit 0
        code, out, err = _run_main(["generate-configs", "--run-root", str(run_root),
                                    "--run-id", "GSRC-F5-s1", "--json"])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["mode"], "generate_configs")
        self.assertFalse(payload["launched"])
        self.assertEqual(payload["count"], 1)
        self.assertTrue((run_root / "configs" / "GSRC-F5-s1.json").is_file())
        self.assertEqual([p.name for p in run_root.iterdir()], ["configs"])
        # CLI idempotent again
        code, out, err = _run_main(["generate-configs", "--run-root", str(run_root), "--run-id", "GSRC-F5-s1"])
        self.assertEqual(code, 0, err)
        self.assertIn("wrote 1 config", out)
        # CLI refuses overwrite: mutate then exit 2, original kept
        target = run_root / "configs" / "GSRC-F5-s1.json"
        target.write_text("{}\n", encoding="utf-8")
        code, out, err = _run_main(["generate-configs", "--run-root", str(run_root), "--run-id", "GSRC-F5-s1"])
        self.assertEqual(code, 2)
        self.assertIn("refusing overwrite", err)
        self.assertEqual(target.read_text(encoding="utf-8"), "{}\n")
        # CLI unknown run id -> exit 2, nothing written
        code, out, err = _run_main(["generate-configs", "--run-root", str(self.tmp / "other"),
                                    "--run-id", "GSRC-nope-s1"])
        self.assertEqual(code, 2)
        self.assertFalse((self.tmp / "other").exists())
        # CLI experiments root -> exit 2
        code, out, err = _run_main(["generate-configs", "--run-root", str(FT_ROOT / "experiments" / "alignment" / "gsrc"),
                                    "--run-id", "GSRC-F5-s1"])
        self.assertEqual(code, 2)
        self.assertIn("experiments", err)
        # CLI missing required option -> exit 2
        code, out, err = _run_main(["generate-configs"])
        self.assertEqual(code, 2)

    def test_cli_show_and_help(self):
        code, out, err = _run_main(["show"])
        self.assertEqual(code, 0, err)
        self.assertIn("GSRC-B0-s1", out)
        self.assertIn("GSRC-D5-J-s1", out)
        code, out, err = _run_main(["show", "--run-id", "GSRC-D5-J-s1", "--json"])
        self.assertEqual(code, 0, err)
        cfg = json.loads(out)
        self.assertEqual(cfg["id"], "GSRC-D5-J-s1")
        self.assertEqual(cfg["gsrc"]["variant"], "D5-J")
        code, out, err = _run_main(["show", "--run-id", "GSRC-nope-s1"])
        self.assertEqual(code, 2)
        code, out, err = _run_main(["bogus"])
        self.assertEqual(code, 2)


# =========================================================================== dry_run
class DryRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gsrc_dry_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.run_root = self.tmp / "runs" / "gsrc"
        self.paths = "configs/paths.local.json"

    def test_plan_contract_and_no_writes(self):
        plan = C.dry_run("GSRC-D5-s1", run_root=self.run_root, paths=self.paths, gpu="0")
        self.assertFalse(self.run_root.exists(), "dry_run must not create the run root")
        self.assertFalse((self.tmp / "runs").exists())
        self.assertEqual(plan["mode"], "dry_run")
        self.assertIs(plan["launched"], False)
        self.assertIs(plan["auto_launch"], False)
        self.assertFalse(plan["blocked"])
        self.assertEqual(plan["config_source"], "generated")
        self.assertEqual(plan["series"], "GSRC")
        self.assertEqual(plan["run_id"], "GSRC-D5-s1")
        self.assertEqual(plan["variant"], "D5")
        self.assertEqual(plan["model"], "GSRC-D5")
        self.assertEqual(plan["group"], "GSRC-D5")
        self.assertEqual(plan["treatment"], "gsrc_d5")
        self.assertEqual(plan["seed_name"], "s1")
        self.assertEqual(plan["seed"], 24549500)
        self.assertEqual(plan["role"], "core")
        self.assertEqual(plan["tier"], "core")
        self.assertIs(plan["j_training"], False)
        self.assertEqual(plan["run_root"], str(self.run_root.resolve()))
        run_dir = (self.run_root / "GSRC-D5-s1").resolve()
        config_path = (self.run_root / "configs" / "GSRC-D5-s1.json").resolve()
        self.assertEqual(plan["run_dir"], str(run_dir))
        self.assertEqual(plan["config_path"], str(config_path))
        self.assertFalse(plan["config_exists"])
        self.assertFalse(config_path.exists())
        out = plan["output_dirs"]
        self.assertEqual(out["weights"], {"best": str(run_dir / "model" / "model_best.pth"),
                                          "last": str(run_dir / "model" / "model_last.pth"),
                                          "resume": str(run_dir / "model" / "model_resume.pth")})
        self.assertEqual(out["eval_root"], str(run_dir / "eval"))
        self.assertEqual(out["train_out"], str(run_dir))
        effective = plan["effective_config"]
        self.assertEqual(effective, C.build_effective_config("GSRC-D5-s1"))
        self.assertEqual(plan["protocol_hash"], effective["v3"]["protocol_hash"])
        self.assertEqual(plan["protocol_hash"], v3p.protocol_hash(effective))
        self.assertEqual(plan["protocol_json_sha256"], hashlib.sha256(C.PROTOCOL_JSON.read_bytes()).hexdigest())
        self.assertEqual(plan["protocol_json_sha256"], effective["v3"]["protocol_json_sha256"])
        self.assertEqual(plan["layout"], {"world_size": 1, "per_gpu_batch": 12, "global_batch": 12,
                                          "launcher": "torchrun", "distributed": True,
                                          "allocation": "1x12=12"})
        self.assertEqual(plan["physical_gpus"], ["0"])
        self.assertEqual(plan["cuda_visible_devices"], "0")
        self.assertEqual(plan["endpoint"], {"mode": "static", "master_addr": "127.0.0.1",
                                            "master_port": 29531, "shared_by_ranks": False,
                                            "nnodes": 1, "node_rank": 0, "nproc_per_node": 1,
                                            "standalone": False})
        self.assertEqual(plan["master_addr"], "127.0.0.1")
        self.assertEqual(plan["master_port"], 29531)
        self.assertEqual(plan["env"], {
            "CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1", "NO_ALBUMENTATIONS_UPDATE": "1", "PYTHONUNBUFFERED": "1"})
        self.assertEqual(plan["cwd"], str(FT_ROOT.resolve()))
        # train argv: --config/--out use the display path (relative when under full_training)
        config_arg = C._display_path(config_path)
        run_arg = C._display_path(run_dir)
        train = ["torchrun", "--nnodes=1", "--node_rank=0", "--nproc_per_node=1",
                 "--master_addr=127.0.0.1", "--master_port", "29531",
                 "experiments/alignment/gsrc/train.py", "--paths", self.paths,
                 "--config", config_arg, "--out", run_arg]
        self.assertEqual(plan["train_command"], train)
        self.assertEqual(plan["command"], train)
        self.assertEqual(plan["resume_command"], train + ["--resume"])
        self.assertIn("cd " + shlex.quote(str(FT_ROOT.resolve())), plan["train_shell"])
        self.assertIn("CUDA_VISIBLE_DEVICES=0", plan["train_shell"])
        self.assertIn("--master_port 29531", plan["train_shell"])
        self.assertNotIn("--resume", plan["train_shell"])
        self.assertTrue(plan["train_shell_resume"].endswith("--resume"))
        self.assertEqual(plan["train_shell_resume"], plan["train_shell"] + " --resume")
        # eval plans: 18 for a stress run, one command per logical eval, 3 heads per forward
        self.assertEqual(plan["eval_count"], 18)
        self.assertEqual(len(plan["eval_plans"]), 18)
        self.assertEqual(plan["expected_eval_count"], 18)
        labels = [item["label"] for item in plan["eval_plans"]]
        self.assertEqual(labels[:5], ["last/tta1/clean/fused", "last/tta1/only_front/fused",
                                      "last/tta1/none/fused", "last/tta1/yaw_p1/fused",
                                      "last/tta1/yaw_m1/fused"])
        self.assertEqual(labels[5:10], ["best/tta1/clean/fused", "best/tta1/only_front/fused",
                                        "best/tta1/none/fused", "best/tta1/yaw_p1/fused",
                                        "best/tta1/yaw_m1/fused"])
        self.assertEqual([item["condition"] for item in plan["eval_plans"][10:]],
                         list(G.STRESS_CONDITIONS))
        self.assertTrue(all(item["role"] == "last" for item in plan["eval_plans"][10:]))
        for item in plan["eval_plans"]:
            role, condition = item["role"], item["condition"]
            weight = run_dir / "model" / f"model_{role}.pth"
            out_dir = run_dir / "eval" / role / "tta1" / condition / "fused"
            self.assertEqual(item["run_id"], "GSRC-D5-s1")
            self.assertEqual(item["weight_run_id"], "GSRC-D5-s1")
            self.assertEqual(item["tta"], 1)
            self.assertEqual(item["head"], "fused")
            self.assertEqual(item["heads"], ["fused", "point_head", "closed_vision"])
            self.assertEqual(item["weight"], str(weight))
            self.assertEqual(item["output_dir"], str(out_dir))
            self.assertEqual(item["out_root"], str(run_dir / "eval"))
            self.assertEqual(item["gpu"], "0")
            self.assertEqual(item["cwd"], str(FT_ROOT.resolve()))
            self.assertEqual(item["protocol_hash"], plan["protocol_hash"])
            self.assertEqual(item["config"], C._display_path(config_path))
            self.assertEqual(item["weight_arg"], C._display_path(weight))
            self.assertEqual(item["env"], plan["env"])
            expected_command = [
                "python", "experiments/alignment/gsrc/evaluate.py",
                "--paths", self.paths, "--config", C._display_path(config_path),
                "--weight", C._display_path(weight), "--weight-role", role,
                "--out", C._display_path(run_dir / "eval"), "--condition", condition,
                "--tta", "1", "--gpu", "0", "--head", "fused",
            ]
            self.assertEqual(item["command"], expected_command)
            self.assertIn("--weight-role " + role, item["command_line"])
            self.assertIn("--condition " + condition, item["command_line"])
            self.assertIn("--tta 1", item["command_line"])
            self.assertIn("--head fused", item["command_line"])
            self.assertEqual(item["shell"], f"cd {shlex.quote(str(FT_ROOT.resolve()))} && " + " ".join(
                [f"CUDA_VISIBLE_DEVICES=0", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "OMP_NUM_THREADS=1",
                 "MKL_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "HF_HUB_OFFLINE=1",
                 "NO_ALBUMENTATIONS_UPDATE=1", "PYTHONUNBUFFERED=1"] + expected_command))
        # still nothing written after plan construction
        self.assertFalse(self.run_root.exists())
        # readable text form
        text = C.format_plan(plan)
        self.assertIn("does NOT write", text)
        self.assertIn("GSRC-D5-s1", text)
        self.assertIn("output_dir:", text)
        self.assertIn("--head fused", text)

    def test_eval_counts_for_all_runs(self):
        total_eval_plans = 0
        expected_conditions = list(G.STANDARD_CONDITIONS)
        for entry in C.MATRIX:
            run_id = entry["run_id"]
            plan = C.dry_run(run_id, run_root=self.run_root, paths=self.paths,
                             gpu="0" if entry["stage_index"] % 2 else "1")
            expected_count = 18 if run_id in STRESS else 10
            with self.subTest(run_id=run_id):
                self.assertEqual(plan["eval_count"], expected_count)
                self.assertEqual(plan["expected_eval_count"], expected_count)
                pairs = [(item["role"], item["condition"]) for item in plan["eval_plans"]]
                expected_pairs = [(role, cond) for role in ("last", "best") for cond in expected_conditions]
                if run_id in STRESS:
                    expected_pairs += [("last", cond) for cond in G.STRESS_CONDITIONS]
                self.assertEqual(pairs, expected_pairs)
                self.assertEqual(len(pairs), len(set(pairs)))
                self.assertEqual(plan["seed"], entry["seed"])
                self.assertEqual(plan["j_training"], entry["j_training"])
                for item in plan["eval_plans"]:
                    self.assertEqual(item["tta"], 1)
                    self.assertEqual(item["heads"], ["fused", "point_head", "closed_vision"])
                    self.assertEqual(item["head"], "fused")
                    self.assertEqual(Path(item["output_dir"]),
                                     (self.run_root / run_id / "eval" / item["role"] / "tta1" / item["condition"] / "fused").resolve())
                total_eval_plans += len(plan["eval_plans"])
        self.assertEqual(total_eval_plans, 124)
        self.assertEqual(total_eval_plans, G.EXPECTED_STANDARD_EVALS + G.EXPECTED_STRESS_EVALS)
        self.assertEqual(total_eval_plans * 3, 372)      # head outputs: 3 per forward
        self.assertFalse(self.run_root.exists())

    def test_gpu_port_mapping_and_validation(self):
        plan1 = C.dry_run("GSRC-F9-s1", run_root=self.run_root, gpu="1")
        self.assertEqual(plan1["physical_gpus"], ["1"])
        self.assertEqual(plan1["env"]["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(plan1["endpoint"]["master_port"], 29532)
        self.assertEqual(plan1["train_command"][plan1["train_command"].index("--master_port") + 1], "29532")
        self.assertIn("--gpu 1", plan1["eval_plans"][0]["command_line"])
        self.assertEqual(plan1["eval_plans"][0]["gpu"], "1")
        self.assertEqual(plan1["eval_plans"][0]["env"]["CUDA_VISIBLE_DEVICES"], "1")
        # explicit matching port accepted
        same = C.dry_run("GSRC-F9-s1", run_root=self.run_root, gpu="1", port=29532)
        self.assertEqual(same["master_port"], 29532)
        # explicit mismatching port refused; nothing written
        for gpu, port in (("0", 29532), ("1", 29531), ("0", 29533)):
            with self.assertRaises(C.GSRCConfigError):
                C.dry_run("GSRC-F9-s1", run_root=self.run_root, gpu=gpu, port=port)
        for bad_gpu in ("2", "x", True, -1):
            with self.assertRaises(C.GSRCConfigError):
                C.dry_run("GSRC-F9-s1", run_root=self.run_root, gpu=bad_gpu)
        # eval card override: training stays on gpu 0 / 29531, evals go to card 1
        plan = C.dry_run("GSRC-F5-s1", run_root=self.run_root, gpu="0", eval_gpu="1")
        self.assertEqual(plan["endpoint"]["master_port"], 29531)
        self.assertEqual(plan["env"]["CUDA_VISIBLE_DEVICES"], "0")
        for item in plan["eval_plans"]:
            self.assertEqual(item["gpu"], "1")
            self.assertEqual(item["env"]["CUDA_VISIBLE_DEVICES"], "1")
            self.assertIn("--gpu 1", item["command_line"])
        with self.assertRaises(C.GSRCConfigError):
            C.dry_run("GSRC-F5-s1", run_root=self.run_root, eval_gpu="9")
        # resume plan: the train command itself carries --resume and matches resume_command
        resumed = C.dry_run("GSRC-F5-s1", run_root=self.run_root, gpu="0", resume=True)
        self.assertTrue(resumed["resume"])
        self.assertEqual(resumed["train_command"][-1], "--resume")
        self.assertEqual(resumed["train_command"], resumed["resume_command"])
        self.assertEqual(resumed["train_shell"], resumed["train_shell_resume"])
        # invalid run id / empty run root path errors
        with self.assertRaises(C.GSRCConfigError):
            C.dry_run("GSRC-nope-s1", run_root=self.run_root)
        self.assertFalse(self.run_root.exists())

    def test_dry_run_never_writes_even_with_write_config(self):
        plan = C.dry_run("GSRC-F9-s1", run_root=self.run_root, write_config=True)
        self.assertFalse(self.run_root.exists())
        self.assertFalse(Path(plan["config_path"]).exists())
        self.assertFalse(plan["config_exists"])
        # an existing, differing config file is reported stale but never touched
        cfg_dir = self.run_root / "configs"
        cfg_dir.mkdir(parents=True)
        stale = cfg_dir / "GSRC-F9-s1.json"
        stale.write_text('{"stale": true}\n', encoding="utf-8")
        fresh = C.dry_run("GSRC-F9-s1", run_root=self.run_root)
        self.assertTrue(fresh["config_exists"])
        self.assertTrue(fresh["config_stale"])
        self.assertEqual(stale.read_text(encoding="utf-8"), '{"stale": true}\n')
        self.assertTrue(any("differs" in note for note in fresh["notes"]))
        self.assertEqual(fresh["protocol_hash"], C.build_effective_config("GSRC-F9-s1")["v3"]["protocol_hash"])

    def test_config_override_reuse_plan(self):
        # E02/F05a config is built by the untouched V3 configgen (pure stdlib)
        e02 = v3configgen.build_effective_config("E02", E02_RUN_ID)
        e02_cfg_path = _write_json(self.tmp / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json", e02)
        e02_dir = (self.tmp / "runs" / "v3" / E02_RUN_ID).resolve()
        e02_dir.mkdir(parents=True)
        plan = C.dry_run("GSRC-B0-s1", run_root=self.run_root, paths=self.paths, gpu="0",
                         config_override=e02, override_config_path=str(e02_cfg_path),
                         override_weight_dir=str(e02_dir))
        self.assertFalse(plan["blocked"])
        self.assertEqual(plan["config_source"], "override")
        self.assertEqual(plan["run_id"], "GSRC-B0-s1")
        self.assertEqual(plan["variant"], "B0")
        self.assertEqual(plan["model"], "GSRC-B0")
        self.assertIsNone(plan["train_command"])
        self.assertIsNone(plan["train_shell"])
        self.assertIsNone(plan["resume_command"])
        self.assertIsNone(plan["train_shell_resume"])
        self.assertIsNone(plan["endpoint"])
        self.assertIsNone(plan["master_port"])
        self.assertEqual(plan["config_path"], str(e02_cfg_path.resolve()))
        self.assertEqual(plan["protocol_hash"], e02["v3"]["protocol_hash"])
        self.assertEqual(plan["protocol_hash"], v3p.protocol_hash(e02))
        self.assertEqual(plan["weight_run_id"], E02_RUN_ID)
        run_dir = (self.run_root / "GSRC-B0-s1").resolve()
        self.assertEqual(plan["output_dirs"]["weights"], {
            "best": str(e02_dir / "model" / "model_best.pth"),
            "last": str(e02_dir / "model" / "model_last.pth"),
            "resume": str(e02_dir / "model" / "model_resume.pth")})
        self.assertEqual(plan["output_dirs"]["eval_root"], str(run_dir / "eval"))
        self.assertEqual(plan["output_dirs"]["train_out"], str(run_dir))
        self.assertEqual(plan["eval_count"], 18)
        for item in plan["eval_plans"]:
            role, condition = item["role"], item["condition"]
            self.assertEqual(item["run_id"], "GSRC-B0-s1")
            self.assertEqual(item["weight_run_id"], E02_RUN_ID)
            self.assertEqual(item["config"], C._display_path(e02_cfg_path))
            self.assertEqual(item["weight"], str(e02_dir / "model" / f"model_{role}.pth"))
            self.assertEqual(item["weight_arg"], C._display_path(e02_dir / "model" / f"model_{role}.pth"))
            self.assertEqual(item["protocol_hash"], e02["v3"]["protocol_hash"])
            self.assertEqual(item["output_dir"], str(run_dir / "eval" / role / "tta1" / condition / "fused"))
            self.assertEqual(item["out_root"], str(run_dir / "eval"))
            self.assertEqual(item["gpu"], "0")
            command = item["command"]
            self.assertIn("--config", command)
            self.assertEqual(command[command.index("--config") + 1], C._display_path(e02_cfg_path))
            self.assertEqual(command[command.index("--weight") + 1],
                             C._display_path(e02_dir / "model" / f"model_{role}.pth"))
            self.assertEqual(command[command.index("--out") + 1], C._display_path(run_dir / "eval"))
            self.assertEqual(command[command.index("--weight-role") + 1], role)
            self.assertEqual(command[command.index("--condition") + 1], condition)
            self.assertEqual(command[command.index("--head") + 1], "fused")
            self.assertIn("--head fused", item["command_line"])
        # nothing was written: no GSRC run root, E02 run dir untouched
        self.assertFalse(self.run_root.exists())
        self.assertEqual(list(e02_dir.iterdir()), [])
        # override passed as a path only: weight dir inferred as <config dir>/../<v3.run_id>
        plan2 = C.dry_run("GSRC-B0-s1", run_root=self.run_root, config_override=str(e02_cfg_path))
        self.assertEqual(plan2["output_dirs"]["weights"]["last"], str(e02_dir / "model" / "model_last.pth"))
        self.assertEqual(plan2["protocol_hash"], e02["v3"]["protocol_hash"])
        # dict override without a readable config path is refused
        with self.assertRaises(C.GSRCConfigError):
            C.dry_run("GSRC-B0-s1", run_root=self.run_root, config_override=e02)
        with self.assertRaises(C.GSRCConfigError):
            C.dry_run("GSRC-B0-s1", run_root=self.run_root, config_override=str(self.tmp / "missing.json"))
        # tampered override hash is refused
        bad = copy.deepcopy(e02)
        bad["v3"]["protocol_hash"] = "0" * 64
        with self.assertRaises(C.GSRCConfigError):
            C.dry_run("GSRC-B0-s1", run_root=self.run_root, config_override=bad,
                      override_config_path=str(e02_cfg_path))
        self.assertFalse(self.run_root.exists())

    def test_baseline_argument_modes(self):
        # absent -> ordinary independent plan for GSRC-B0-s1
        baseline = C.discover_baseline(self.run_root)
        self.assertEqual(baseline["state"], "absent")
        plan = C.dry_run("GSRC-B0-s1", run_root=self.run_root, gpu="0", baseline=baseline)
        self.assertFalse(plan["blocked"])
        self.assertEqual(plan["config_source"], "generated")
        self.assertEqual(plan["train_command"][0], "torchrun")
        self.assertEqual(plan["eval_count"], 18)
        self.assertEqual(plan["baseline"]["state"], "absent")
        # non-reusable baseline -> blocked/external plan, no train command, no evals
        for state in ("running", "incomplete", "repair_needed", "weights_ready"):
            fake = {"state": state, "reusable": False, "run_id": E02_RUN_ID,
                    "run_dir": str(self.tmp / "runs" / "v3" / E02_RUN_ID), "config_path": None,
                    "reasons": [f"synthetic {state} state"], "warnings": [],
                    "weight_hashes": {"best": None, "last": None},
                    "existing_receipts": {}, "missing_conditions": {"last": [], "best": []}}
            with self.subTest(state=state):
                blocked = C.dry_run("GSRC-B0-s1", run_root=self.run_root, gpu="0", baseline=fake)
                self.assertTrue(blocked["blocked"])
                self.assertEqual(blocked["block_state"], state)
                self.assertEqual(blocked["config_source"], "blocked_external")
                self.assertIsNone(blocked["train_command"])
                self.assertIsNone(blocked["train_shell"])
                self.assertIsNone(blocked["resume_command"])
                self.assertEqual(blocked["eval_plans"], [])
                self.assertEqual(blocked["eval_count"], 0)
                self.assertIsNone(blocked["protocol_hash"])
                self.assertIsNone(blocked["config_path"])
                self.assertEqual(blocked["run_id"], "GSRC-B0-s1")
                self.assertEqual(blocked["model"], "GSRC-B0")
                self.assertIn(state, blocked["block_reason"])
                text = C.format_plan(blocked)
                self.assertIn("BLOCKED", text)
                self.assertIn(state, text)
                self.assertFalse(self.run_root.exists())
        # a non-B0 run ignores the baseline argument entirely
        other = C.dry_run("GSRC-F9-s1", run_root=self.run_root, baseline=fake)
        self.assertFalse(other["blocked"])
        self.assertEqual(other["train_command"][0], "torchrun")

    def test_cli_dry_run(self):
        code, out, err = _run_main(["dry-run", "--run-id", "GSRC-D5-s1",
                                    "--run-root", str(self.run_root), "--json"])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["mode"], "dry_run")
        self.assertEqual(payload["run_id"], "GSRC-D5-s1")
        self.assertEqual(payload["eval_count"], 18)
        self.assertFalse(self.run_root.exists())
        code, out, err = _run_main(["dry-run", "--run-id", "GSRC-D5-s1", "--run-root", str(self.run_root),
                                    "--gpu", "1", "--json"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["endpoint"]["master_port"], 29532)
        code, out, err = _run_main(["dry-run", "--run-id", "GSRC-D5-s1", "--run-root", str(self.run_root),
                                    "--gpu", "0", "--port", "29532"])
        self.assertEqual(code, 2)
        self.assertIn("mismatch", err)
        code, out, err = _run_main(["dry-run", "--run-id", "GSRC-nope-s1", "--run-root", str(self.run_root)])
        self.assertEqual(code, 2)
        self.assertFalse(self.run_root.exists())
        # text form
        code, out, err = _run_main(["dry-run", "--run-id", "GSRC-F5-s1", "--run-root", str(self.run_root)])
        self.assertEqual(code, 0, err)
        self.assertIn("does NOT write", out)
        self.assertIn("GSRC-F5-s1", out)
        self.assertFalse(self.run_root.exists())


# =========================================================================== discover_baseline
class DiscoverBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._old_fsync = ck.FSYNC
        ck.FSYNC = False
        SyntheticBaseline.ensure()
        cls.e02_config = SyntheticBaseline.e02_config
        cls.e02_dir = SyntheticBaseline.e02_dir
        cls.reports = SyntheticBaseline.reports

    @classmethod
    def tearDownClass(cls):
        ck.FSYNC = cls._old_fsync

    def _fresh(self):
        tmp = Path(tempfile.mkdtemp(prefix="gsrc_disc_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        run_dir = SyntheticBaseline.copy_to(tmp)
        return tmp, run_dir, tmp / "runs" / "gsrc"

    def test_absent(self):
        tmp = Path(tempfile.mkdtemp(prefix="gsrc_abs_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        run_root = tmp / "runs" / "gsrc"
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "absent")
        self.assertFalse(result["reusable"])
        self.assertIsNone(result["run_dir"])
        self.assertIsNone(result["config_path"])
        self.assertIsNone(result["config"])
        self.assertIsNone(result["protocol_hash"])
        self.assertIsNone(result["completion"])
        self.assertEqual(result["existing_receipts"], {})
        self.assertEqual(result["missing_conditions"], {"last": list(G.STANDARD_CONDITIONS),
                                                        "best": list(G.STANDARD_CONDITIONS)})
        self.assertEqual(result["weight_hashes"], {"best": None, "last": None})
        for role in ("best", "last"):
            self.assertFalse(result["weights"][role]["exists"])
            self.assertFalse(result["weights"][role]["matches"])
        self.assertEqual(len(result["searched_run_dirs"]), 3)
        self.assertTrue(all(E02_RUN_ID in path for path in result["searched_run_dirs"]))
        self.assertTrue(result["reasons"])
        self.assertIn("no E02 baseline", result["reasons"][0])
        self.assertFalse(tmp.joinpath("runs").exists())
        # explicit missing run dir is also absent
        explicit = C.discover_baseline(run_root, explicit_run=tmp / "nope" / E02_RUN_ID)
        self.assertEqual(explicit["state"], "absent")

    def test_legal_non_e02_explicit_baseline_rejected(self):
        """A self-consistent E01/D0-V3 s1 run must not be reused as the E02/F05a-V3 s1 baseline."""
        tmp = Path(tempfile.mkdtemp(prefix="gsrc_non_e02_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        other_id = "E01_s1_d0_v3_r01"
        config, run_dir, config_path = _synthetic_e02_run(
            tmp / "runs", slot="E01", run_id=other_id, model="D0-V3", seed="s1")
        # prove the other run is internally valid for its own config (legal but non-E02)
        for role in ("best", "last"):
            report = ck.validate_weight_for_eval(run_dir / "model" / f"model_{role}.pth", role, config, tta=1)
            self.assertEqual(report["run_id"], other_id)
        problems = C._baseline_identity_problems(config, run_id=other_id)
        self.assertTrue(problems)
        joined = " | ".join(problems)
        for needle in ("not E02", "E01", "model", "family", "treatment"):
            self.assertIn(needle, joined)
        result = C.discover_baseline(tmp / "runs" / "gsrc", explicit_run=run_dir, explicit_config=config_path)
        self.assertEqual(result["state"], "repair_needed")
        self.assertFalse(result["reusable"])
        reasons = " ".join(result["reasons"])
        self.assertIn("baseline identity rejected", reasons)
        self.assertNotIn("validate_weight_for_eval", reasons)
        self.assertEqual(result["existing_receipts"], {})

    def test_reusable_real_checkpoint(self):
        tmp, run_dir, run_root = self._fresh()
        before = sorted(str(p.relative_to(tmp)) for p in tmp.rglob("*"))
        result = C.discover_baseline(run_root)
        after = sorted(str(p.relative_to(tmp)) for p in tmp.rglob("*"))
        self.assertEqual(before, after, "discover_baseline must be read-only")
        self.assertEqual(result["state"], "reusable")
        self.assertTrue(result["reusable"])
        self.assertEqual(result["run_id"], E02_RUN_ID)
        self.assertEqual(result["run_dir"], str(run_dir.resolve()))
        self.assertEqual(result["config_path"], str((tmp / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json").resolve()))
        self.assertEqual(result["protocol_hash"], self.e02_config["v3"]["protocol_hash"])
        self.assertEqual(result["completion_status"], "completed")
        self.assertIs(result["full_protocol"], True)
        self.assertEqual(result["completed_epochs"], 50)
        self.assertEqual(result["completion"]["status"], "completed")
        completion = ck.read_completion(run_dir)
        for role in ("best", "last"):
            weight = run_dir / "model" / f"model_{role}.pth"
            self.assertTrue(result["weights"][role]["exists"])
            self.assertTrue(result["weights"][role]["matches"])
            self.assertEqual(result["weights"][role]["path"], str(weight.resolve()))
            self.assertEqual(result["weights"][role]["weight_hash"], completion["roles"][role]["weight_hash"])
            self.assertEqual(result["weight_hashes"][role], completion["roles"][role]["weight_hash"])
            self.assertIn("eval_report", result["weights"][role])
            self.assertEqual(result["weights"][role]["eval_report"]["role"], role)
            self.assertEqual(result["weights"][role]["eval_report"]["tta"], 1)
        self.assertEqual(result["weight_hashes"]["best"], self.reports["best"]["weight_hash"])
        self.assertEqual(result["weight_hashes"]["last"], self.reports["last"]["weight_hash"])
        reasons = " | ".join(result["reasons"])
        self.assertIn("validate_weight_for_eval(role=best, tta=1) passed", reasons)
        self.assertIn("validate_weight_for_eval(role=last, tta=1) passed", reasons)
        self.assertEqual(result["existing_receipts"], {})
        self.assertEqual(result["receipt_details"], {})
        self.assertEqual(result["missing_conditions"], {"last": list(G.STANDARD_CONDITIONS),
                                                        "best": list(G.STANDARD_CONDITIONS)})
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["lock"]["held"], False)
        # explicit run and explicit config
        explicit = C.discover_baseline(run_root, explicit_run=str(run_dir))
        self.assertEqual(explicit["state"], "reusable")
        explicit_cfg = C.discover_baseline(
            run_root, explicit_run=str(run_dir),
            explicit_config=str(tmp / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json"))
        self.assertEqual(explicit_cfg["state"], "reusable")
        self.assertEqual(explicit_cfg["protocol_hash"], self.e02_config["v3"]["protocol_hash"])

    def test_search_alternate_run_roots_and_config_locations(self):
        for variant_dir in ("v3_stage1_20261221_r02", "v3_stage1_20261221"):
            tmp = Path(tempfile.mkdtemp(prefix="gsrc_alt_"))
            self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
            alt_dir = tmp / "runs" / variant_dir / E02_RUN_ID
            shutil.copytree(self.e02_dir, alt_dir)
            _ensure_parent(tmp / "runs" / variant_dir / "configs" / f"{E02_RUN_ID}.json")
            shutil.copy2(SyntheticBaseline.config_path,
                         tmp / "runs" / variant_dir / "configs" / f"{E02_RUN_ID}.json")
            result = C.discover_baseline(tmp / "runs" / "gsrc")
            self.assertEqual(result["state"], "reusable", variant_dir)
            self.assertEqual(result["run_dir"], str(alt_dir.resolve()))
        # config inside the run dir (config.json) when configs/<run_id>.json is absent
        tmp, run_dir, run_root = self._fresh()
        (tmp / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json").unlink()
        _write_json(run_dir / "config.json", self.e02_config)
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "reusable")
        self.assertEqual(result["config_path"], str((run_dir / "config.json").resolve()))
        # explicit_config wins over the missing default location
        tmp2, run_dir2, run_root2 = self._fresh()
        (tmp2 / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json").unlink()
        custom = _write_json(tmp2 / "custom_e02.json", self.e02_config)
        result2 = C.discover_baseline(run_root2, explicit_run=str(run_dir2), explicit_config=str(custom))
        self.assertEqual(result2["state"], "reusable")
        self.assertEqual(result2["config_path"], str(custom.resolve()))

    def test_receipt_reuse_validation(self):
        tmp, run_dir, run_root = self._fresh()
        for role, condition in (("last", "clean"), ("last", "yaw_p1"), ("best", "none")):
            _write_receipt(run_dir, self.e02_config, role, condition)
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "reusable")
        self.assertEqual(sorted(result["existing_receipts"]), ["best/none", "last/clean", "last/yaw_p1"])
        self.assertEqual(result["missing_conditions"], {
            "last": ["only_front", "none", "yaw_m1"],
            "best": ["clean", "only_front", "yaw_p1", "yaw_m1"]})
        fused = (run_dir / "eval" / "last" / "tta1" / "clean" / "fused").resolve()
        self.assertEqual(result["existing_receipts"]["last/clean"], str(fused))
        detail = result["receipt_details"]["last/clean"]
        self.assertEqual(detail["source_run_id"], E02_RUN_ID)
        self.assertEqual(detail["protocol_hash"], self.e02_config["v3"]["protocol_hash"])
        self.assertEqual(detail["weight_hash"], self.reports["last"]["weight_hash"])
        self.assertEqual(detail["weight"], str((run_dir / "model" / "model_last.pth").resolve()))
        for head in C.HEADS:
            self.assertEqual(detail["files"][head]["summary"],
                             str((fused.parent / head / "summary.json").resolve()))
            self.assertEqual(detail["files"][head]["status"],
                             str((fused.parent / head / "status.json").resolve()))
        self.assertEqual(result["warnings"], [])

        # --- partial receipt: only fused present -> not reusable, reported as a warning --------
        tmp2, run_dir2, run_root2 = self._fresh()
        _write_receipt(run_dir2, self.e02_config, "last", "clean")
        for head in ("point_head", "closed_vision"):
            shutil.rmtree(run_dir2 / "eval" / "last" / "tta1" / "clean" / head)
        partial = C.discover_baseline(run_root2)
        self.assertEqual(partial["state"], "reusable")
        self.assertEqual(partial["existing_receipts"], {})
        self.assertIn("clean", partial["missing_conditions"]["last"])
        self.assertTrue(any("last/clean" in w and "point_head" in w for w in partial["warnings"]))
        # the partially written condition is NOT silently treated as complete

        # --- wrong weight_hash in summary -> not reused ----------------------------------------
        tmp3, run_dir3, run_root3 = self._fresh()
        _write_receipt(run_dir3, self.e02_config, "last", "clean")
        _write_receipt(run_dir3, self.e02_config, "best", "clean")
        summary_path = run_dir3 / "eval" / "last" / "tta1" / "clean" / "fused" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["v3_weight"]["weight_hash"] = "0" * 64
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        tampered = C.discover_baseline(run_root3)
        self.assertEqual(tampered["state"], "reusable")
        self.assertNotIn("last/clean", tampered["existing_receipts"])
        self.assertIn("best/clean", tampered["existing_receipts"])
        self.assertIn("clean", tampered["missing_conditions"]["last"])
        self.assertTrue(any("last/clean" in w and "weight_hash" in w for w in tampered["warnings"]))

        # --- status failed -> not reused; wrong role/condition -> not reused -------------------
        tmp4, run_dir4, run_root4 = self._fresh()
        _write_receipt(run_dir4, self.e02_config, "best", "none")
        status_path = run_dir4 / "eval" / "best" / "tta1" / "none" / "fused" / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8"))
        status["status"] = "failed"
        status_path.write_text(json.dumps(status), encoding="utf-8")
        failed = C.discover_baseline(run_root4)
        self.assertNotIn("best/none", failed["existing_receipts"])
        self.assertTrue(any("best/none" in w and "failed" in w for w in failed["warnings"]))

        # --- identity mismatch: summary v3_weight.run_id of another run -> not reused ---------
        tmp5, run_dir5, run_root5 = self._fresh()
        _write_receipt(run_dir5, self.e02_config, "last", "clean")
        sp = run_dir5 / "eval" / "last" / "tta1" / "clean" / "point_head" / "summary.json"
        sm = json.loads(sp.read_text(encoding="utf-8"))
        sm["v3_weight"]["run_id"] = "GSRC-B0-s1"
        sp.write_text(json.dumps(sm), encoding="utf-8")
        wrong_run = C.discover_baseline(run_root5)
        self.assertNotIn("last/clean", wrong_run["existing_receipts"])
        self.assertTrue(any("last/clean" in w and "run_id" in w for w in wrong_run["warnings"]))

    def test_running_states(self):
        for status_value in ("running", "probing"):
            tmp, run_dir, run_root = self._fresh()
            (run_dir / "completion.json").unlink()
            _write_json(run_dir / "status.json", {"status": status_value, "rank_world": [0, 1]})
            result = C.discover_baseline(run_root)
            self.assertEqual(result["state"], "running", status_value)
            self.assertFalse(result["reusable"])
            self.assertEqual(result["status"], status_value)
            self.assertIsNone(result["config_path"])
            self.assertEqual(result["existing_receipts"], {})
            self.assertEqual(result["missing_conditions"], {"last": list(G.STANDARD_CONDITIONS),
                                                            "best": list(G.STANDARD_CONDITIONS)})
            self.assertTrue(any(status_value in r for r in result["reasons"]))
        # a completed run whose status.json still says running is judged by completion.json
        tmp, run_dir, run_root = self._fresh()
        _write_json(run_dir / "status.json", {"status": "running"})
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "reusable")

    def test_controller_lock_marks_running(self):
        tmp, run_dir, run_root = self._fresh()
        (run_dir / "completion.json").unlink()
        lock_path = run_dir.parent / "controller.lock"
        lock_path.write_bytes(b"0")
        stream = None
        try:
            if os.name == "nt":
                import msvcrt
                stream = lock_path.open("r+b")
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                stream = lock_path.open("r+b")
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if stream is not None:
                stream.close()
            self.skipTest(f"cannot acquire controller lock on this platform: {error}")
        try:
            self.assertIs(C._lock_held(lock_path), True)
            result = C.discover_baseline(run_root)
            self.assertEqual(result["state"], "running")
            self.assertIs(result["lock"]["held"], True)
            self.assertIn("controller lock", " ".join(result["reasons"]))
        finally:
            try:
                if stream is not None:
                    stream.seek(0)
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                    stream.close()
            except OSError:
                pass
        # released -> no longer running (completion missing -> incomplete)
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "incomplete")
        self.assertIs(result["lock"]["held"], False)

    def test_incomplete_states(self):
        # (a) no completion.json, no resume, no status: dir exists only
        tmp, run_dir, run_root = self._fresh()
        (run_dir / "completion.json").unlink()
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "incomplete")
        self.assertFalse(result["reusable"])
        self.assertIsNone(result["config_path"])
        self.assertIn("completion.json missing", " ".join(result["reasons"]))
        # (b) resume checkpoint present -> incomplete, explicitly resumable
        (run_dir / "model" / "model_resume.pth").write_bytes(b"placeholder")
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "incomplete")
        self.assertIn("model_resume.pth present", " ".join(result["reasons"]))
        # (c) completed_short_run -> incomplete (no formal last)
        tmp, run_dir, run_root = self._fresh()
        completion = ck.read_completion(run_dir)
        completion.update({"status": "completed_short_run", "full_protocol": False, "completed_epochs": 10})
        _write_json(run_dir / "completion.json", completion)
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "incomplete")
        self.assertIn("completed_short_run", " ".join(result["reasons"]))
        # (d) completed but full_protocol false
        tmp, run_dir, run_root = self._fresh()
        completion = ck.read_completion(run_dir)
        completion["full_protocol"] = False
        _write_json(run_dir / "completion.json", completion)
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "incomplete")
        self.assertIn("full_protocol", " ".join(result["reasons"]))
        # (e) completed but completed_epochs != 50
        tmp, run_dir, run_root = self._fresh()
        completion = ck.read_completion(run_dir)
        completion["completed_epochs"] = 49
        _write_json(run_dir / "completion.json", completion)
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "incomplete")
        self.assertIn("completed_epochs", " ".join(result["reasons"]))
        # (f) completed but last weight missing
        tmp, run_dir, run_root = self._fresh()
        (run_dir / "model" / "model_last.pth").unlink()
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "incomplete")
        self.assertFalse(result["weights"]["last"]["exists"])
        self.assertTrue(any("model_last.pth missing" in r for r in result["reasons"]))
        self.assertEqual(result["existing_receipts"], {})

    def test_repair_needed_states(self):
        # (a) completion status repair_needed
        tmp, run_dir, run_root = self._fresh()
        completion = ck.read_completion(run_dir)
        completion.update({"status": "repair_needed", "problems": ["synthetic mismatch"]})
        _write_json(run_dir / "completion.json", completion)
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "repair_needed")
        self.assertFalse(result["reusable"])
        self.assertIn("repair_needed", " ".join(result["reasons"]))
        self.assertIn("synthetic mismatch", " ".join(result["reasons"]))
        # (b) corrupt completion.json text
        tmp, run_dir, run_root = self._fresh()
        (run_dir / "completion.json").write_text("{not json", encoding="utf-8")
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "repair_needed")
        # (c) weight tampered: valid checkpoint but different state_dict than registered hash
        tmp, run_dir, run_root = self._fresh()
        weight_path = run_dir / "model" / "model_best.pth"
        payload = ck.read_checkpoint(weight_path)
        payload["state_dict"] = {"weight": torch.tensor([9.0, 9.0, 9.0], dtype=torch.float32)}
        ck.atomic_torch_save(payload, weight_path)
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "repair_needed")
        self.assertFalse(result["weights"]["best"]["matches"])
        self.assertTrue(any("model_best.pth state_dict sha256" in r for r in result["reasons"]))
        self.assertFalse(result["reusable"])
        # (d) weight replaced by garbage bytes -> unreadable -> repair_needed
        tmp, run_dir, run_root = self._fresh()
        (run_dir / "model" / "model_last.pth").write_bytes(b"garbage")
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "repair_needed")
        self.assertTrue(any("unreadable" in r or "corrupt" in r for r in result["reasons"]))

    def test_weights_ready_states(self):
        # (a) config missing: weights are fine but cannot be validated for evaluation
        tmp, run_dir, run_root = self._fresh()
        (tmp / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json").unlink()
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "weights_ready")
        self.assertFalse(result["reusable"])
        self.assertTrue(result["weights"]["best"]["matches"])
        self.assertTrue(result["weights"]["last"]["matches"])
        self.assertIsNone(result["config"])
        self.assertIsNone(result["protocol_hash"])
        self.assertIn("config not found", " ".join(result["reasons"]))
        self.assertEqual(result["existing_receipts"], {})
        # (b) config present but protocol_hash invalid -> weights_ready with reason
        tmp, run_dir, run_root = self._fresh()
        cfg_path = tmp / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json"
        tampered = json.loads(cfg_path.read_text(encoding="utf-8"))
        tampered["protocol"]["max_lr"] = 0.003
        _write_json(cfg_path, tampered)
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "weights_ready")
        self.assertIn("protocol_hash invalid", " ".join(result["reasons"]))
        # (c) verify_weights=False caps the state at weights_ready
        tmp, run_dir, run_root = self._fresh()
        result = C.discover_baseline(run_root, verify_weights=False)
        self.assertEqual(result["state"], "weights_ready")
        self.assertFalse(result["reusable"])
        self.assertIn("verify_weights=False", " ".join(result["reasons"]))
        # (d) self-consistent E02 config with a different seed -> identity check rejects reuse
        tmp, run_dir, run_root = self._fresh()
        cfg_path = tmp / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json"
        changed = json.loads(cfg_path.read_text(encoding="utf-8"))
        changed["protocol"]["seed"] = 123456
        changed["v3"]["seed"] = 123456
        changed["v3"]["protocol_hash"] = v3p.protocol_hash(changed)
        _write_json(cfg_path, changed)
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "repair_needed")
        self.assertFalse(result["reusable"])
        reasons = " ".join(result["reasons"])
        self.assertIn("baseline identity rejected", reasons)
        self.assertIn("seed", reasons)
        self.assertEqual(result["protocol_hash"], changed["v3"]["protocol_hash"])
        # (e) config v3.run_id differs from run dir/weights -> identity check rejects reuse
        tmp, run_dir, run_root = self._fresh()
        cfg_path = tmp / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json"
        renamed = json.loads(cfg_path.read_text(encoding="utf-8"))
        renamed["id"] = "E02_s1_f05a_v3_r02"
        renamed["v3"]["run_id"] = "E02_s1_f05a_v3_r02"
        renamed["v3"]["slot"] = "E02"
        renamed["v3"]["static_id"] = "E02"
        renamed["v3"]["protocol_hash"] = v3p.protocol_hash(renamed)
        _write_json(cfg_path, renamed)
        result = C.discover_baseline(run_root)
        self.assertEqual(result["state"], "repair_needed")
        reasons = " ".join(result["reasons"])
        self.assertIn("baseline identity rejected", reasons)
        self.assertIn("run_id", reasons)


# =========================================================================== matrix_plan
class MatrixPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._old_fsync = ck.FSYNC
        ck.FSYNC = False
        SyntheticBaseline.ensure()

    @classmethod
    def tearDownClass(cls):
        ck.FSYNC = cls._old_fsync

    def _tmp(self, prefix="gsrc_mp_"):
        tmp = Path(tempfile.mkdtemp(prefix=prefix))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        return tmp

    def _node(self, plan, node_id):
        matches = [node for node in plan["nodes"] if node["id"] == node_id]
        self.assertEqual(len(matches), 1, f"node {node_id} appears {len(matches)} times")
        return matches[0]

    def test_absent_baseline_full_matrix(self):
        tmp = self._tmp()
        run_root = tmp / "runs" / "gsrc"
        mp = C.matrix_plan(run_root, paths="configs/paths.local.json", gpus=("0", "1"))
        self.assertFalse(run_root.exists(), "matrix_plan must not create the run root")
        self.assertEqual(mp["mode"], "matrix_plan")
        self.assertIs(mp["launched"], False)
        self.assertEqual(mp["series"], "GSRC")
        self.assertEqual(mp["run_root"], str(run_root.resolve()))
        self.assertEqual(mp["gpus"], ["0", "1"])
        self.assertEqual(mp["baseline"]["state"], "absent")
        self.assertFalse(mp["baseline"]["reusable"])
        self.assertEqual(mp["counts"], {
            "train": 10, "reuse_baseline": 0, "blocked_external": 0, "eval": 124,
            "reuse_receipt": 0, "analysis": 11, "probe": 1, "total": 146, "runs": 10,
            "train_nodes": 10, "train_planned": 10, "logical_evals": 124,
            "logical_evals_declared": 124})
        nodes = mp["nodes"]
        ids = [node["id"] for node in nodes]
        self.assertEqual(len(ids), len(set(ids)), "node ids must be unique")
        by_id = {node["id"]: node for node in nodes}
        self.assertEqual(len(mp["plans"]), 10)
        self.assertEqual([p["run_id"] for p in mp["plans"]], list(C.MATRIX_ORDER))
        # ---- train nodes: one per run, round-robin GPUs, static port follows the card -----
        for index, entry in enumerate(C.MATRIX):
            run_id = entry["run_id"]
            node = by_id[f"train:{run_id}"]
            expected_gpu = "0" if index % 2 == 0 else "1"
            self.assertEqual(node["kind"], "train")
            self.assertEqual(node["run_id"], run_id)
            self.assertEqual(node["tier"], entry["tier"])
            self.assertEqual(node["priority"], entry["stage_index"])
            self.assertEqual(node["dependencies"], [])
            self.assertEqual(node["depends_on"], [])
            self.assertEqual(node["gpu_preferred"], expected_gpu)
            self.assertEqual(node["physical_gpus"], [expected_gpu])
            self.assertEqual(node["master_addr"], "127.0.0.1")
            self.assertEqual(node["master_port"], 29531 if expected_gpu == "0" else 29532)
            self.assertEqual(node["env"]["CUDA_VISIBLE_DEVICES"], expected_gpu)
            self.assertEqual(node["cwd"], str(FT_ROOT.resolve()))
            self.assertEqual(node["command"][0], "torchrun")
            self.assertEqual(node["command"][node["command"].index("--master_port") + 1],
                             str(node["master_port"]))
            self.assertEqual(node["command"][node["command"].index("--out") + 1],
                             C._display_path(run_root / run_id))
            self.assertEqual(node["command"][node["command"].index("--config") + 1],
                             C._display_path(run_root / "configs" / f"{run_id}.json"))
            self.assertEqual(node["output_dir"], str((run_root / run_id).resolve()))
            self.assertEqual(node["config_path"], str((run_root / "configs" / f"{run_id}.json").resolve()))
            self.assertEqual(node["protocol_hash"], C.build_effective_config(run_id)["v3"]["protocol_hash"])
        # ---- assignment table -------------------------------------------------------------
        self.assertEqual(len(mp["assignments"]), 10)
        for index, (assignment, entry) in enumerate(zip(mp["assignments"], C.MATRIX)):
            expected_gpu = "0" if index % 2 == 0 else "1"
            self.assertEqual(assignment["run_id"], entry["run_id"])
            self.assertEqual(assignment["gpu_preferred"], expected_gpu)
            self.assertEqual(assignment["eval_gpu"], expected_gpu)
            self.assertEqual(assignment["master_port"], 29531 if expected_gpu == "0" else 29532)
            self.assertEqual(assignment["train_kind"], "train")
        # ---- eval nodes: 124, deps on own train, exact commands equal dry_run --------------
        eval_nodes = [node for node in nodes if node["kind"] == "eval"]
        self.assertEqual(len(eval_nodes), 124)
        self.assertEqual(len(eval_nodes), 100 + 24)
        for entry in C.MATRIX:
            run_id = entry["run_id"]
            run_evals = [node for node in eval_nodes if node["run_id"] == run_id]
            self.assertEqual(len(run_evals), 18 if run_id in STRESS else 10, run_id)
            self.assertFalse(any(node["run_id"] == run_id and node["kind"] == "train" and False for node in nodes))
            plan = C.dry_run(run_id, run_root=run_root, paths="configs/paths.local.json",
                             gpu="0" if entry["stage_index"] % 2 else "1")
            self.assertEqual([node["command"] for node in run_evals],
                             [item["command"] for item in plan["eval_plans"]])
            for node, item in zip(run_evals, plan["eval_plans"]):
                self.assertEqual(node["id"], item["node_id"])
                self.assertEqual(node["id"], f"eval:{run_id}:{item['role']}:tta1:{item['condition']}")
                self.assertEqual(node["dependencies"], [f"train:{run_id}"])
                self.assertEqual(node["depends_on"], [f"train:{run_id}"])
                self.assertEqual(node["role"], item["role"])
                self.assertEqual(node["tta"], 1)
                self.assertEqual(node["head"], "fused")
                self.assertEqual(node["heads"], ["fused", "point_head", "closed_vision"])
                self.assertEqual(node["weight"], str((run_root / run_id / "model" / f"model_{item['role']}.pth").resolve()))
                self.assertEqual(node["weight_run_id"], run_id)
                self.assertEqual(node["output_dir"], item["output_dir"])
                self.assertEqual(node["config_path"], str((run_root / "configs" / f"{run_id}.json").resolve()))
                self.assertEqual(node["config_arg"], item["config"])
                self.assertEqual(C._display_path(node["config_path"]), item["config"])
                self.assertEqual(node["protocol_hash"], plan["protocol_hash"])
                self.assertEqual(node["gpu_preferred"], plan["eval_plans"][0]["gpu"])
                self.assertEqual(node["gpu"], item["gpu"])
                self.assertEqual(node["command"][node["command"].index("--head") + 1], "fused")
                self.assertEqual(node["command"].count("--gpu"), 1)
                self.assertFalse(node["baseline_reused"])
                self.assertIsNone(node["weight_hash"])
                self.assertEqual(node["state"], "planned")
            # priorities: last standard < best standard < last stress (when present)
            last_std = [n["priority"] for n in run_evals if n["condition"] in G.STANDARD_CONDITIONS and n["role"] == "last"]
            best_std = [n["priority"] for n in run_evals if n["condition"] in G.STANDARD_CONDITIONS and n["role"] == "best"]
            self.assertEqual(len(last_std), 5)
            self.assertEqual(len(best_std), 5)
            self.assertLess(max(last_std), min(best_std))
            stress_evals = [n for n in run_evals if n["condition"] in G.STRESS_CONDITIONS]
            if run_id in STRESS:
                self.assertEqual(len(stress_evals), 8)
                self.assertTrue(all(n["role"] == "last" for n in stress_evals))
                self.assertLess(max(best_std), min(n["priority"] for n in stress_evals))
            else:
                self.assertEqual(stress_evals, [])
        # stress evals only for B0/F9/D5 s1
        stress_runs = sorted({node["run_id"] for node in eval_nodes
                              if node["condition"] in G.STRESS_CONDITIONS})
        self.assertEqual(stress_runs, sorted(G.STRESS_RUNS))
        # every dependency refers to an existing node
        for node in nodes:
            for dep in node["dependencies"]:
                self.assertIn(dep, by_id)
        # ---- analysis / probe nodes are declarative (command None) --------------------------
        analysis = [node for node in nodes if node["kind"] == "analysis"]
        self.assertEqual(len(analysis), 11)
        probe = [node for node in nodes if node["kind"] == "probe"]
        self.assertEqual(len(probe), 1)
        self.assertEqual(probe[0]["id"], "probe:gsrc_zero_training")
        self.assertIsNone(probe[0]["command"])
        self.assertEqual(probe[0]["dependencies"], [])
        self.assertEqual(probe[0]["gpu_preferred"], None)
        series = by_id["analysis:series"]
        self.assertIsNone(series["command"])
        self.assertEqual(series["dependencies"], [f"analysis:{rid}" for rid in C.MATRIX_ORDER])
        self.assertEqual(series["output_dir"], str((run_root / "analysis").resolve()))
        for entry in C.MATRIX:
            run_id = entry["run_id"]
            node = by_id[f"analysis:{run_id}"]
            self.assertIsNone(node["command"])
            self.assertEqual(node["gpu_preferred"], None)
            expected_deps = [n["id"] for n in eval_nodes if n["run_id"] == run_id]
            self.assertEqual(node["dependencies"], expected_deps)
            self.assertEqual(node["priority"], 5000 + entry["stage_index"])
        for kind in ("analysis", "probe"):
            for node in nodes:
                if node["kind"] == kind:
                    self.assertIsNone(node["command"])
        # train + eval nodes all carry real argv; all node ids unique & deterministic
        self.assertTrue(all(isinstance(node["command"], list) and node["command"]
                            for node in nodes if node["kind"] in ("train", "eval")))
        # ---- resources: nominal estimates only ---------------------------------------------
        resources = mp["resources"]
        self.assertEqual(resources["label"], "NOMINAL_ESTIMATES_NOT_MEASUREMENTS")
        hours = resources["gpu_hours"]
        self.assertEqual(hours["training"]["planned_train_runs"], 10)
        self.assertAlmostEqual(hours["training"]["nominal"], 10 * C.NOMINAL_TRAIN_GPU_HOURS)
        self.assertEqual(hours["training"]["range"], [480.0, 580.0])
        self.assertEqual(hours["evaluation"]["logical_evals_to_run"], 124)
        self.assertAlmostEqual(hours["evaluation"]["nominal"], round(124 * C.NOMINAL_EVAL_GPU_HOURS, 2))
        self.assertEqual(hours["evaluation"]["range"], [round(124 * 1.3, 2), round(124 * 2.0, 2)])
        self.assertEqual(hours["reused_receipts"], {"count": 0, "gpu_hours": 0.0})
        self.assertEqual(hours["reused_baseline_training"]["count"], 0)
        self.assertAlmostEqual(hours["total"]["nominal"], round(520.0 + 198.4, 2))
        self.assertIn("NOMINAL", resources["label"])
        self.assertIn("not measurements", " ".join(mp["notes"]).lower())
        # ---- write_configs is a separate command; plan wrote nothing -------------------------
        write = mp["write_configs"]
        self.assertEqual(write["command"][:4], ["python", "-m", "experiments.alignment.gsrc.configgen", "generate-configs"])
        self.assertEqual(write["command"][write["command"].index("--run-root") + 1], str(run_root.resolve()))
        self.assertIn("--run-root", write["command"])
        self.assertEqual(write["writes_only"], "configs")
        self.assertEqual(len(write["targets"]), 10)
        self.assertIn("cd " + shlex.quote(str(FT_ROOT.resolve())), write["shell"])
        self.assertFalse(run_root.exists())
        # warnings mention the absent baseline
        self.assertTrue(any("E02 baseline absent" in w for w in mp["warnings"]))
        self.assertTrue(any("NOMINAL" in w for w in mp["warnings"]))
        # text rendering
        text = C.format_matrix_plan(mp)
        self.assertIn("NOMINAL ESTIMATES ONLY", text)
        self.assertIn("train:GSRC-B0-s1", text)
        self.assertIn("write_configs", text)
        self.assertIn("eval:GSRC-D5-s1:last:tta1:clean", text)
        self.assertIn("eval:GSRC-D5-J-s1:last:tta1:clean", text)
        self.assertNotIn("eval:GSRC-D5-J-s1:last:tta1:yaw_p3", text)

    def test_gpus_argument_variants(self):
        tmp = self._tmp()
        run_root = tmp / "runs" / "gsrc"
        one = C.matrix_plan(run_root, gpus=("0",))
        self.assertEqual(one["gpus"], ["0"])
        for node in one["nodes"]:
            if node["kind"] == "train":
                self.assertEqual(node["gpu_preferred"], "0")
                self.assertEqual(node["master_port"], 29531)
            elif node["kind"] == "eval":
                self.assertEqual(node["gpu_preferred"], "0")
                self.assertEqual(node["command"][node["command"].index("--gpu") + 1], "0")
        self.assertEqual(one["counts"]["eval"], 124)
        self.assertAlmostEqual(one["resources"]["gpu_hours"]["total"]["nominal"], round(10 * 52.0 + 124 * 1.6, 2))
        # comma string accepted
        two = C.matrix_plan(run_root, gpus="0,1")
        self.assertEqual(two["gpus"], ["0", "1"])
        self.assertEqual([n["gpu_preferred"] for n in two["nodes"] if n["kind"] == "train"],
                         ["0", "1"] * 5)
        # reversed preference order
        rev = C.matrix_plan(run_root, gpus=("1", "0"))
        self.assertEqual([n["gpu_preferred"] for n in rev["nodes"] if n["kind"] == "train"],
                         ["1", "0"] * 5)
        self.assertEqual(rev["nodes"][0]["master_port"], 29532)
        # eval_gpu override: all evals prefer that card, training keeps round-robin
        forced = C.matrix_plan(run_root, gpus=("0", "1"), eval_gpu="1")
        for node in forced["nodes"]:
            if node["kind"] == "eval":
                self.assertEqual(node["gpu_preferred"], "1")
                self.assertEqual(node["command"][node["command"].index("--gpu") + 1], "1")
                self.assertEqual(node["env"]["CUDA_VISIBLE_DEVICES"], "1")
            elif node["kind"] == "train":
                self.assertIn(node["gpu_preferred"], ("0", "1"))
        # invalid gpu specs
        for bad in ((), [], "", "0,2", "0,0", ("0", "0"), ("x",), (0.5,)):
            with self.assertRaises(C.GSRCConfigError):
                C.matrix_plan(run_root, gpus=bad)
        with self.assertRaises(C.GSRCConfigError):
            C.matrix_plan(run_root, eval_gpu="2")
        self.assertFalse(run_root.exists())

    def _reusable(self, with_receipts=True):
        tmp = self._tmp("gsrc_mp_base_")
        e02_dir = SyntheticBaseline.copy_to(tmp)
        if with_receipts:
            for role, condition in (("last", "clean"), ("best", "none"), ("best", "yaw_m1")):
                _write_receipt(e02_dir, SyntheticBaseline.e02_config, role, condition)
        return tmp, e02_dir, tmp / "runs" / "gsrc"

    def test_reusable_baseline_with_receipts(self):
        tmp, e02_dir, run_root = self._reusable()
        config_path = tmp / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json"
        before = sorted(str(p.relative_to(tmp)) for p in tmp.rglob("*"))
        mp = C.matrix_plan(run_root, gpus=("0", "1"))
        after = sorted(str(p.relative_to(tmp)) for p in tmp.rglob("*"))
        self.assertEqual(before, after, "matrix_plan must be read-only (including E02 dir)")
        self.assertFalse(run_root.exists())
        self.assertEqual(mp["baseline"]["state"], "reusable")
        self.assertTrue(mp["baseline"]["reusable"])
        self.assertEqual(len(mp["baseline"]["existing_receipts"]), 3)
        self.assertEqual(mp["baseline"]["missing_conditions"], {
            "last": ["only_front", "none", "yaw_p1", "yaw_m1"],
            "best": ["clean", "only_front", "yaw_p1"]})
        self.assertEqual(mp["counts"], {
            "train": 9, "reuse_baseline": 1, "blocked_external": 0, "eval": 121,
            "reuse_receipt": 3, "analysis": 11, "probe": 1, "total": 146, "runs": 10,
            "train_nodes": 10, "train_planned": 9, "logical_evals": 124,
            "logical_evals_declared": 124})
        by_id = {node["id"]: node for node in mp["nodes"]}
        self.assertEqual(len([n for n in mp["nodes"] if n["kind"] == "reuse_baseline"]), 1)
        # ---- reuse_baseline train node -----------------------------------------------------
        node = by_id["train:GSRC-B0-s1"]
        self.assertEqual(node["kind"], "reuse_baseline")
        self.assertEqual(node["state"], "completed")
        self.assertTrue(node["reused"])
        self.assertIsNone(node["command"])
        self.assertIsNone(node["gpu_preferred"])
        self.assertIsNone(node["master_port"])
        self.assertEqual(node["dependencies"], [])
        self.assertEqual(node["priority"], 1)
        self.assertEqual(node["run_id"], "GSRC-B0-s1")
        self.assertEqual(node["variant"], "B0")
        self.assertEqual(node["baseline_run_id"], E02_RUN_ID)
        self.assertEqual(node["baseline_run_dir"], str(e02_dir.resolve()))
        self.assertEqual(node["baseline_config_path"], str(config_path.resolve()))
        self.assertEqual(node["baseline_protocol_hash"], SyntheticBaseline.e02_config["v3"]["protocol_hash"])
        self.assertEqual(node["output_dir"], str((run_root / "GSRC-B0-s1").resolve()))
        for role in ("best", "last"):
            self.assertEqual(node["weights"][role]["path"], str((e02_dir / "model" / f"model_{role}.pth").resolve()))
            self.assertEqual(node["weights"][role]["weight_hash"], SyntheticBaseline.reports[role]["weight_hash"])
            self.assertEqual(node["weights"][role]["epoch"], 50)
        # no normal "train" node for GSRC-B0-s1
        self.assertNotIn("train:GSRC-B0-s1", [n["id"] for n in mp["nodes"] if n["kind"] == "train"])
        # ---- B0-s1 eval/reuse nodes --------------------------------------------------------
        b0 = [n for n in mp["nodes"] if n["run_id"] == "GSRC-B0-s1"]
        self.assertEqual({k: sum(1 for n in b0 if n["kind"] == k) for k in ("train", "reuse_baseline", "eval", "reuse_receipt", "analysis")},
                         {"train": 0, "reuse_baseline": 1, "eval": 15, "reuse_receipt": 3, "analysis": 1})
        expected_reused = {("last", "clean"), ("best", "none"), ("best", "yaw_m1")}
        expected_fresh = {(role, cond) for role in ("last", "best") for cond in G.STANDARD_CONDITIONS} | {
            ("last", cond) for cond in G.STRESS_CONDITIONS}
        expected_fresh -= expected_reused
        self.assertEqual(len(expected_fresh), 15)
        for n in b0:
            if n["kind"] == "reuse_receipt":
                role, cond = n["role"], n["condition"]
                self.assertIn((role, cond), expected_reused)
                self.assertEqual(n["id"], f"reuse:GSRC-B0-s1:{role}:tta1:{cond}")
                self.assertEqual(n["state"], "completed")
                self.assertTrue(n["reused"])
                self.assertIsNone(n["command"])
                self.assertIsNone(n["gpu_preferred"])
                self.assertEqual(n["dependencies"], ["train:GSRC-B0-s1"])
                self.assertEqual(n["source_run_id"], E02_RUN_ID)
                self.assertEqual(n["weight_run_id"], E02_RUN_ID)
                fused = (e02_dir / "eval" / role / "tta1" / cond / "fused").resolve()
                self.assertEqual(n["receipt_dir"], str(fused))
                self.assertEqual(n["output_dir"], str((run_root / "GSRC-B0-s1" / "eval" / role / "tta1" / cond / "fused").resolve()))
                self.assertEqual(n["weight"], str((e02_dir / "model" / f"model_{role}.pth").resolve()))
                self.assertEqual(n["weight_hash"], SyntheticBaseline.reports[role]["weight_hash"])
                self.assertEqual(n["protocol_hash"], SyntheticBaseline.e02_config["v3"]["protocol_hash"])
                self.assertEqual(n["output_dir"], str((run_root / "GSRC-B0-s1" / "eval" / role / "tta1" / cond / "fused").resolve()))
                for head in C.HEADS:
                    self.assertEqual(n["receipt_paths"][head]["summary"],
                                     str((fused.parent / head / "summary.json").resolve()))
                    self.assertEqual(n["receipt_paths"][head]["status"],
                                     str((fused.parent / head / "status.json").resolve()))
            elif n["kind"] == "eval":
                role, cond = n["role"], n["condition"]
                self.assertIn((role, cond), expected_fresh)
                self.assertEqual(n["id"], f"eval:GSRC-B0-s1:{role}:tta1:{cond}")
                self.assertEqual(n["state"], "planned")
                self.assertTrue(n["baseline_reused"])
                self.assertEqual(n["dependencies"], ["train:GSRC-B0-s1"])
                self.assertEqual(n["weight_run_id"], E02_RUN_ID)
                self.assertEqual(n["run_id"], "GSRC-B0-s1")
                self.assertEqual(n["weight"], str((e02_dir / "model" / f"model_{role}.pth").resolve()))
                self.assertEqual(n["weight_hash"], SyntheticBaseline.reports[role]["weight_hash"])
                self.assertEqual(n["gpu_preferred"], "0")
                self.assertEqual(n["config_path"], str(config_path.resolve()))
                self.assertEqual(n["protocol_hash"], SyntheticBaseline.e02_config["v3"]["protocol_hash"])
                expected_out = (run_root / "GSRC-B0-s1" / "eval" / role / "tta1" / cond / "fused").resolve()
                self.assertEqual(n["output_dir"], str(expected_out))
                command = n["command"]
                self.assertEqual(command[0], "python")
                self.assertEqual(command[1], "experiments/alignment/gsrc/evaluate.py")
                self.assertEqual(command[command.index("--config") + 1], C._display_path(config_path))
                self.assertEqual(command[command.index("--weight") + 1],
                                 C._display_path(e02_dir / "model" / f"model_{role}.pth"))
                self.assertEqual(command[command.index("--weight-role") + 1], role)
                self.assertEqual(command[command.index("--out") + 1],
                                 C._display_path(run_root / "GSRC-B0-s1" / "eval"))
                self.assertEqual(command[command.index("--condition") + 1], cond)
                self.assertEqual(command[command.index("--gpu") + 1], "0")
                self.assertEqual(command[command.index("--head") + 1], "fused")
                self.assertEqual(n["env"]["CUDA_VISIBLE_DEVICES"], "0")
        # exactly 15 fresh + 3 reused = 18 logical B0-s1 evals; every E02-valid pair reused
        self.assertEqual(sum(1 for n in b0 if n["kind"] in ("eval", "reuse_receipt")), 18)
        # ---- other runs unaffected: independent train nodes, 106 eval nodes -----------------
        other_evals = [n for n in mp["nodes"] if n["kind"] == "eval" and n["run_id"] != "GSRC-B0-s1"]
        self.assertEqual(len(other_evals), 106)
        for run_id in ("GSRC-F9-s1", "GSRC-D5-s1"):
            node = by_id[f"train:{run_id}"]
            self.assertEqual(node["kind"], "train")
            self.assertEqual(node["dependencies"], [])
            self.assertIsNotNone(node["command"])
        for n in other_evals:
            self.assertEqual(n["dependencies"], [f"train:{n['run_id']}"])
            self.assertFalse(n["baseline_reused"])
            self.assertEqual(n["weight_run_id"], n["run_id"])
        # assignments: B0-s1 reuse has no card/port; evals still prefer card 0 for B0-s1
        assignments = {a["run_id"]: a for a in mp["assignments"]}
        self.assertEqual(assignments["GSRC-B0-s1"]["train_kind"], "reuse_baseline")
        self.assertIsNone(assignments["GSRC-B0-s1"]["gpu_preferred"])
        self.assertIsNone(assignments["GSRC-B0-s1"]["master_port"])
        self.assertEqual(assignments["GSRC-B0-s1"]["eval_gpu"], "0")
        self.assertEqual(assignments["GSRC-D5-s1"]["gpu_preferred"], "0")
        self.assertEqual(assignments["GSRC-D5-s1"]["master_port"], 29531)
        # resources: 9 planned trainings, 121 evals, 3 reused receipts, B0 saved
        hours = mp["resources"]["gpu_hours"]
        self.assertEqual(hours["training"]["planned_train_runs"], 9)
        self.assertAlmostEqual(hours["training"]["nominal"], 9 * 52.0)
        self.assertEqual(hours["reused_baseline_training"], {"count": 1, "gpu_hours_saved_nominal": 52.0})
        self.assertEqual(hours["reused_receipts"], {"count": 3, "gpu_hours": 0.0})
        self.assertEqual(hours["evaluation"]["logical_evals_to_run"], 121)
        self.assertAlmostEqual(hours["total"]["nominal"], round(468.0 + 121 * 1.6, 2))
        # warnings mention reuse
        self.assertTrue(any("Reusing E02 baseline" in w for w in mp["warnings"]))
        self.assertTrue(any("Reusing 3 validated E02 receipt" in w for w in mp["warnings"]))
        # write_configs still generates all 10 configs (incl. GSRC-B0-s1) for the record
        self.assertEqual(len(mp["write_configs"]["targets"]), 10)
        # explicit baseline path form records --baseline-run in write_configs
        explicit = C.matrix_plan(run_root, gpus=("0", "1"), baseline=str(e02_dir), python_exe="python3")
        self.assertEqual(explicit["baseline"]["state"], "reusable")
        wc = explicit["write_configs"]["command"]
        self.assertEqual(wc[wc.index("--baseline-run") + 1], str(e02_dir))
        self.assertEqual(wc[0], "python3")
        self.assertEqual(explicit["counts"]["reuse_receipt"], 3)
        # pre-computed baseline dict accepted
        discovered = C.discover_baseline(run_root)
        as_dict = C.matrix_plan(run_root, gpus=("0", "1"), baseline=discovered)
        self.assertEqual(as_dict["counts"], mp["counts"])
        self.assertFalse(run_root.exists())

    def test_reusable_baseline_without_receipts(self):
        tmp, e02_dir, run_root = self._reusable(with_receipts=False)
        mp = C.matrix_plan(run_root, gpus=("0", "1"))
        self.assertEqual(mp["baseline"]["state"], "reusable")
        self.assertEqual(mp["counts"]["reuse_baseline"], 1)
        self.assertEqual(mp["counts"]["reuse_receipt"], 0)
        self.assertEqual(mp["counts"]["eval"], 124)
        self.assertEqual(mp["counts"]["total"], 146)
        b0_evals = [n for n in mp["nodes"] if n["kind"] == "eval" and n["run_id"] == "GSRC-B0-s1"]
        self.assertEqual(len(b0_evals), 18)
        self.assertTrue(all(n["baseline_reused"] for n in b0_evals))
        self.assertFalse(any(n["kind"] == "reuse_receipt" for n in mp["nodes"]))
        self.assertEqual(mp["resources"]["gpu_hours"]["reused_receipts"]["count"], 0)
        self.assertFalse(run_root.exists())

    def test_all_receipts_reused(self):
        tmp, e02_dir, run_root = self._reusable(with_receipts=False)
        for role in ("last", "best"):
            for cond in G.STANDARD_CONDITIONS:
                _write_receipt(e02_dir, SyntheticBaseline.e02_config, role, cond)
        mp = C.matrix_plan(run_root, gpus=("0", "1"))
        self.assertEqual(mp["counts"]["reuse_receipt"], 10)
        self.assertEqual(mp["counts"]["eval"], 114)
        self.assertEqual(mp["counts"]["logical_evals"], 124)
        self.assertEqual(mp["counts"]["total"], 146)
        self.assertEqual(mp["baseline"]["missing_conditions"], {"last": [], "best": []})
        b0 = [n for n in mp["nodes"] if n["run_id"] == "GSRC-B0-s1" and n["kind"] in ("eval", "reuse_receipt")]
        self.assertEqual(len(b0), 18)
        self.assertEqual(sum(1 for n in b0 if n["kind"] == "reuse_receipt"), 10)
        self.assertEqual(sum(1 for n in b0 if n["kind"] == "eval"), 8)
        self.assertTrue(all(n["condition"] in G.STRESS_CONDITIONS for n in b0 if n["kind"] == "eval"))
        self.assertEqual(mp["resources"]["gpu_hours"]["reused_receipts"]["count"], 10)
        self.assertFalse(run_root.exists())

    def _blocked_setup(self, state):
        tmp = self._tmp("gsrc_mp_block_")
        e02_dir = SyntheticBaseline.copy_to(tmp)
        if state == "running":
            (e02_dir / "completion.json").unlink()
            _write_json(e02_dir / "status.json", {"status": "running"})
        elif state == "incomplete":
            (e02_dir / "completion.json").unlink()
        elif state == "repair_needed":
            completion = ck.read_completion(e02_dir)
            completion.update({"status": "repair_needed", "problems": ["synthetic"]})
            _write_json(e02_dir / "completion.json", completion)
        elif state == "weights_ready":
            (tmp / "runs" / "v3" / "configs" / f"{E02_RUN_ID}.json").unlink()
        else:
            raise AssertionError(state)
        return tmp, e02_dir, tmp / "runs" / "gsrc"

    def test_non_reusable_baseline_blocks_only_b0_s1(self):
        for state in ("running", "incomplete", "repair_needed", "weights_ready"):
            with self.subTest(state=state):
                tmp, e02_dir, run_root = self._blocked_setup(state)
                mp = C.matrix_plan(run_root, gpus=("0", "1"))
                self.assertEqual(mp["baseline"]["state"], state)
                self.assertFalse(mp["baseline"]["reusable"])
                self.assertEqual(mp["counts"], {
                    "train": 9, "reuse_baseline": 0, "blocked_external": 1, "eval": 106,
                    "reuse_receipt": 0, "analysis": 11, "probe": 1, "total": 128, "runs": 10,
                    "train_nodes": 10, "train_planned": 9, "logical_evals": 106,
                    "logical_evals_declared": 124})
                by_id = {n["id"]: n for n in mp["nodes"]}
                node = by_id["train:GSRC-B0-s1"]
                self.assertEqual(node["kind"], "blocked_external")
                self.assertEqual(node["state"], state)
                self.assertTrue(node["blocked"])
                self.assertIsNone(node["command"])
                self.assertIsNone(node["gpu_preferred"])
                self.assertIsNone(node["master_port"])
                self.assertEqual(node["dependencies"], [])
                self.assertEqual(node["priority"], 1)
                self.assertEqual(node["baseline_run_id"], E02_RUN_ID)
                self.assertIn(state, node["reason"])
                # no eval or reuse nodes for GSRC-B0-s1
                b0 = [n for n in mp["nodes"] if n["run_id"] == "GSRC-B0-s1"]
                self.assertEqual({k: sum(1 for n in b0 if n["kind"] == k) for k in ("train", "reuse_baseline", "blocked_external", "eval", "reuse_receipt", "analysis")},
                                 {"train": 0, "reuse_baseline": 0, "blocked_external": 1, "eval": 0, "reuse_receipt": 0, "analysis": 1})
                # its analysis node depends on the blocked train node
                self.assertEqual(by_id["analysis:GSRC-B0-s1"]["dependencies"], ["train:GSRC-B0-s1"])
                # the other 9 runs are independent and fully planned
                other_train = [n for n in mp["nodes"] if n["kind"] == "train"]
                self.assertEqual(len(other_train), 9)
                self.assertNotIn("GSRC-B0-s1", [n["run_id"] for n in other_train])
                for n in other_train:
                    self.assertEqual(n["dependencies"], [])
                    self.assertIsNotNone(n["command"])
                evals = [n for n in mp["nodes"] if n["kind"] == "eval"]
                self.assertEqual(len(evals), 106)
                self.assertEqual(sum(1 for n in evals if n["run_id"] == "GSRC-F9-s1"), 18)
                self.assertEqual(sum(1 for n in evals if n["run_id"] == "GSRC-D5-s1"), 18)
                self.assertEqual(sum(1 for n in evals if n["run_id"] == "GSRC-B0-s2"), 10)
                self.assertFalse(any(n["run_id"] == "GSRC-B0-s1" for n in evals))
                for n in evals:
                    self.assertEqual(n["dependencies"], [f"train:{n['run_id']}"])
                assignments = {a["run_id"]: a for a in mp["assignments"]}
                self.assertEqual(assignments["GSRC-B0-s1"]["train_kind"], "blocked_external")
                self.assertIsNone(assignments["GSRC-B0-s1"]["gpu_preferred"])
                self.assertIsNone(assignments["GSRC-B0-s1"]["master_port"])
                self.assertIsNone(assignments["GSRC-B0-s1"]["eval_gpu"])
                # resources: 9 planned trainings, 106 evals
                hours = mp["resources"]["gpu_hours"]
                self.assertEqual(hours["training"]["planned_train_runs"], 9)
                self.assertEqual(hours["evaluation"]["logical_evals_to_run"], 106)
                self.assertAlmostEqual(hours["total"]["nominal"], round(468.0 + 106 * 1.6, 2))
                self.assertEqual(hours["reused_baseline_training"]["count"], 0)
                self.assertTrue(any("blocked/external" in w and state in w for w in mp["warnings"]))
                self.assertFalse(run_root.exists())
                shutil.rmtree(tmp, ignore_errors=True)

    def test_explicit_missing_baseline_path_is_absent(self):
        tmp = self._tmp()
        run_root = tmp / "runs" / "gsrc"
        mp = C.matrix_plan(run_root, gpus=("0",), baseline=str(tmp / "nope" / E02_RUN_ID))
        self.assertEqual(mp["baseline"]["state"], "absent")
        self.assertEqual(mp["counts"]["train"], 10)
        self.assertEqual(mp["counts"]["eval"], 124)
        self.assertEqual(mp["counts"]["total"], 146)
        self.assertEqual(mp["nodes"][0]["kind"], "train")
        self.assertFalse(run_root.exists())

    def test_write_configs_then_dry_run_matches(self):
        tmp = self._tmp()
        run_root = tmp / "runs" / "gsrc"
        mp = C.matrix_plan(run_root, gpus=("0", "1"))
        self.assertFalse(run_root.exists())
        # run the separate write_configs command through the public CLI
        write_argv = mp["write_configs"]["command"]
        self.assertEqual(write_argv[:3], ["python", "-m", "experiments.alignment.gsrc.configgen"])
        code, out, err = _run_main(write_argv[3:])
        self.assertEqual(code, 0, err)
        self.assertEqual(sorted(p.name for p in (run_root / "configs").iterdir()),
                         sorted(f"{rid}.json" for rid in C.MATRIX_ORDER))
        self.assertEqual([p.name for p in run_root.iterdir()], ["configs"])
        for plan in mp["plans"]:
            on_disk = json.loads((run_root / "configs" / f"{plan['run_id']}.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk, plan["effective_config"])
            self.assertEqual(on_disk["v3"]["protocol_hash"], plan["protocol_hash"])
            self.assertEqual(on_disk["id"], plan["run_id"])
        # now dry_run sees matching configs: exists, not stale; still writes nothing new
        for entry in C.MATRIX:
            run_id = entry["run_id"]
            plan = C.dry_run(run_id, run_root=run_root,
                             gpu="0" if entry["stage_index"] % 2 else "1")
            self.assertTrue(plan["config_exists"])
            self.assertFalse(plan["config_stale"])
            self.assertEqual([p.name for p in run_root.iterdir()], ["configs"])
        # configs were generated with code_commit=None, matching a code_commit plan's hash
        mp_code = C.matrix_plan(run_root, gpus=("0", "1"), code_commit="abc1234")
        self.assertTrue(any("--code-commit" in " ".join(mp_code["write_configs"]["command"]) for _ in [0]))
        self.assertEqual(mp_code["plans"][0]["effective_config"]["v3"]["code_commit"], "abc1234")
        self.assertEqual(mp_code["plans"][0]["protocol_hash"], mp["plans"][0]["protocol_hash"])

    def test_cli_plan_json_and_text(self):
        tmp = self._tmp()
        run_root = tmp / "runs" / "gsrc"
        code, out, err = _run_main(["plan", "--run-root", str(run_root),
                                    "--paths", "configs/paths.local.json", "--gpus", "0,1", "--json"])
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["mode"], "matrix_plan")
        self.assertFalse(payload["launched"])
        self.assertEqual(payload["counts"], {
            "train": 10, "reuse_baseline": 0, "blocked_external": 0, "eval": 124,
            "reuse_receipt": 0, "analysis": 11, "probe": 1, "total": 146, "runs": 10,
            "train_nodes": 10, "train_planned": 10, "logical_evals": 124,
            "logical_evals_declared": 124})
        self.assertEqual(payload["baseline"]["state"], "absent")
        self.assertEqual(len(payload["nodes"]), 146)
        self.assertFalse(run_root.exists())
        code, out, err = _run_main(["plan", "--run-root", str(run_root), "--gpus", "0"])
        self.assertEqual(code, 0, err)
        self.assertIn("GSRC matrix plan", out)
        self.assertIn("NOMINAL ESTIMATES ONLY", out)
        self.assertIn("write_configs", out)
        self.assertIn("eval:GSRC-F9-s1:last:tta1:yaw_p3", out)
        self.assertFalse(run_root.exists())
        # usage / validation errors -> exit code 2
        for argv in (["plan", "--run-root", str(run_root), "--gpus", "0,2"],
                     ["plan", "--run-root", str(run_root), "--gpus", "2"],
                     ["plan"],
                     ["bogus"]):
            code, out, err = _run_main(argv)
            self.assertEqual(code, 2, argv)
            self.assertTrue(err.strip(), argv)
        self.assertFalse(run_root.exists())

    def test_cli_plan_and_dry_run_with_reusable_and_blocked_baseline(self):
        tmp, e02_dir, run_root = self._reusable()
        # CLI dry-run for GSRC-B0-s1 auto-detects the reusable E02 baseline -> override plan
        code, out, err = _run_main(["dry-run", "--run-id", "GSRC-B0-s1", "--run-root", str(run_root), "--json"])
        self.assertEqual(code, 0, err)
        plan = json.loads(out)
        self.assertEqual(plan["config_source"], "override")
        self.assertFalse(plan["blocked"])
        self.assertIsNone(plan["train_command"])
        self.assertEqual(plan["eval_count"], 18)
        self.assertEqual(plan["weight_run_id"], E02_RUN_ID)
        self.assertEqual(plan["protocol_hash"], SyntheticBaseline.e02_config["v3"]["protocol_hash"])
        self.assertTrue(all(item["weight"] == str((e02_dir / "model" / f"model_{item['role']}.pth").resolve())
                            for item in plan["eval_plans"]))
        self.assertFalse(run_root.exists())
        # --no-baseline forces the ordinary independent GSRC-B0-s1 plan
        code, out, err = _run_main(["dry-run", "--run-id", "GSRC-B0-s1", "--run-root", str(run_root),
                                    "--no-baseline", "--json"])
        self.assertEqual(code, 0, err)
        independent = json.loads(out)
        self.assertEqual(independent["config_source"], "generated")
        self.assertEqual(independent["train_command"][0], "torchrun")
        # CLI plan uses the reusable baseline: reuse node + 3 reused receipts
        code, out, err = _run_main(["plan", "--run-root", str(run_root), "--gpus", "0,1", "--json"])
        self.assertEqual(code, 0, err)
        mp = json.loads(out)
        self.assertEqual(mp["baseline"]["state"], "reusable")
        self.assertEqual(mp["counts"]["reuse_baseline"], 1)
        self.assertEqual(mp["counts"]["reuse_receipt"], 3)
        self.assertEqual(mp["counts"]["eval"], 121)
        self.assertEqual(mp["counts"]["total"], 146)
        self.assertFalse(run_root.exists())
        # blocked state via CLI: remove completion + mark running
        (e02_dir / "completion.json").unlink()
        _write_json(e02_dir / "status.json", {"status": "running"})
        code, out, err = _run_main(["dry-run", "--run-id", "GSRC-B0-s1", "--run-root", str(run_root), "--json"])
        self.assertEqual(code, 0, err)
        blocked = json.loads(out)
        self.assertTrue(blocked["blocked"])
        self.assertEqual(blocked["block_state"], "running")
        self.assertIsNone(blocked["train_command"])
        self.assertEqual(blocked["eval_plans"], [])
        code, out, err = _run_main(["plan", "--run-root", str(run_root), "--gpus", "0,1", "--json"])
        self.assertEqual(code, 0, err)
        mp2 = json.loads(out)
        self.assertEqual(mp2["baseline"]["state"], "running")
        self.assertEqual(mp2["counts"]["blocked_external"], 1)
        self.assertEqual(mp2["counts"]["train"], 9)
        self.assertEqual(mp2["counts"]["eval"], 106)
        self.assertEqual(mp2["counts"]["total"], 128)
        self.assertEqual(mp2["nodes"][0]["kind"], "blocked_external")
        self.assertFalse(run_root.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
