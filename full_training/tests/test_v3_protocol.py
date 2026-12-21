"""V3 身份/名额/有效配置/dry-run 测试（task-1；纯标准库，不依赖 torch/GPUs/数据）。

运行（cwd = full_training）::

    python -B -m unittest discover -s tests -p test_v3_protocol.py -v
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v3 import configgen, protocol                       # noqa: E402
from experiments.v3.protocol import ProtocolError                     # noqa: E402

S1 = 24549500
S2 = 24549501
OLD_SEED_T0 = 28024989
OLD_CONFIGS = (
    "experiments/fusion/_ditr_base/configs/ditr_nuscenes_50ep.json",
    "experiments/fusion/point_independent_correction/configs/f_group_50ep.json",
    "experiments/fusion/invalid_visual_isolation/configs/f0_50ep.json",
    "experiments/fusion/scale_division/configs/scale_division_50ep.json",
    "experiments/point/_ptv3_base/configs/ptv3_50ep.json",
)
VALID_MODELS = {
    "E01": "D0-V3", "E02": "F05a-V3", "E03": "F01a", "E04": "F05a-Z",
    "E05": "P10c", "E06": "I-continuous", "E07": "PI", "E08": "F07a",
    "C01": "D0-V3", "C02": "F05a-Z", "C03": "T0-new", "V01": "D0-V3", "V02": "F05a-Z",
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evidence_for(slot, model=None):
    """最小合法证据：条件名额给触发；C02/V02 给锁定候选。"""
    model = model or VALID_MODELS.get(slot)
    evidence = {}
    if slot in ("E03", "E04", "E05", "E06", "E07", "E08"):
        entry = {"triggered": True}
        if model:
            entry["model"] = model
        evidence["triggers"] = {slot: entry}
    if slot in ("C02", "V02"):
        evidence["locks"] = {"candidate": {"model": model, "confirmed": True}}
    return evidence


class ProtocolContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = protocol.load_protocol()
        cls.registry = protocol.load_slots()
        cls.old_hashes = {rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}

    def test_protocol_contract_values(self):
        p = self.protocol
        self.assertEqual(p["schema"], "three_branch_plan_v3.0")
        self.assertEqual(p["authorization"], {"auto_train": False, "auto_queue": False,
                                              "server_access": False})
        self.assertEqual((p["train"]["s1"], p["train"]["s2"]), (S1, S2))
        self.assertEqual(p["train"]["global_batch"], 12)
        self.assertEqual(p["train"]["layout_preferred"], [12])
        self.assertEqual(p["train"]["layout_fusion_fallback"], [6, 6])
        self.assertEqual(p["train"]["ports_if_static"], [29531, 29532])
        self.assertEqual(p["train"]["f05a_point_loss"], 0.5)
        b = p["budget"]
        self.assertEqual((b["exploration_max"], b["confirmation_slots"],
                          b["permanent_front_slots"], b["max_full_starts"]), (8, 3, 2, 13))
        self.assertEqual(b["epochs_per_full_run"], 50)
        self.assertFalse(b["exact_resume_new_slot"])
        self.assertTrue(b["rerun_from_scratch_new_slot"])
        self.assertFalse(b["allow_untriggered_fill"])
        e = p["eval"]
        self.assertEqual((e["primary"], e["secondary"], e["tie"], e["last_epoch"]),
                         ("last", "best", "earliest", 50))
        self.assertEqual(e["best_metric"], "ordinary_sampled_val_miou")
        self.assertEqual((e["exploration_tta"], e["final_tta"]), (1, 10))
        self.assertEqual(e["tta10_roles"], ["last"])
        self.assertEqual(e["tta10_slots"],
                         ["E01", "locked_candidate_s1", "C01", "C02", "C03", "V01", "V02"])
        self.assertEqual(e["conditions"], ["clean", "only_front", "none"])
        self.assertEqual(p["data"]["development_frames"], 6019)

    def test_protocol_json_sha256_matches_raw_bytes(self):
        actual = hashlib.sha256(Path(protocol.PROTOCOL_PATH).read_bytes()).hexdigest()
        self.assertEqual(protocol.protocol_json_sha256(), actual)
        self.assertEqual(len(actual), 64)
        self.assertEqual(actual,
                         "fe2f95f7a3a0642645ba40dd942a8d72645e9e763faff587995a905a90fe21c6")

    def test_registry_verifies_and_has_13_slots(self):
        summary = protocol.verify_registry()
        self.assertEqual(summary["slots"], list(protocol.FORMAL_SLOTS))
        self.assertEqual(len(summary["slots"]), 13)
        self.assertEqual(summary["counts"],
                         {"exploration": 8, "confirmation": 3, "permanent_front": 2})
        self.assertEqual(self.registry["seeds"], {"s1": S1, "s2": S2})
        for name in ("D0-V3", "F05a-V3", "F05a-Z", "F05a-G", "F01a", "F04b", "T0-new"):
            self.assertIn(name, summary["models"])
        for rel in OLD_CONFIGS:
            self.assertTrue((ROOT / rel).is_file(), rel)

    def test_old_configs_unchanged_after_checks(self):
        self.assertEqual({rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}, self.old_hashes)

    def test_effective_config_path_defaults_and_guards(self):
        rid = "E01_s1_d0_v3_r01"
        default = configgen.effective_config_path(rid)
        self.assertEqual(default, (protocol.DEFAULT_CONFIG_DIR / f"{rid}.json").resolve())
        self.assertIn("runs", default.parts)
        self.assertNotIn("experiments", default.parts)
        # 拒绝写进 experiments/ 下任何旧配置/代码目录
        for bad in (ROOT / "experiments/fusion/_ditr_base/configs",
                    ROOT / "experiments/v3", ROOT / "experiments"):
            with self.assertRaises(ProtocolError) as ctx:
                configgen.effective_config_path(rid, bad)
            self.assertIn("拒绝写入", str(ctx.exception))
        # 旧配置哈希未受影响
        self.assertEqual({rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}, self.old_hashes)
        # 相对 out_dir 以 full_training 为基准
        self.assertEqual(configgen.effective_config_path(rid, "runs/v3/tmp_configs"),
                         (ROOT / "runs/v3/tmp_configs" / f"{rid}.json").resolve())

    def test_run_id_validation(self):
        for good in ("E01_s1_d0_v3_r01", "C02-s2.locked", "A1"):
            self.assertEqual(protocol.validate_run_id(good), good)
        for bad in ("", ".hidden", "..", "../evil", "a/b", "a\\b", "E01 x", "E01\r\n",
                    "x" * 129, "-E01", "E01/../x"):
            with self.subTest(run_id=bad), self.assertRaises(ProtocolError):
                configgen.effective_config_path(bad, tempfile.gettempdir())

    def test_old_config_not_v3_and_identity_requires_enabled(self):
        old = json.loads((ROOT / OLD_CONFIGS[0]).read_text(encoding="utf-8"))
        self.assertFalse(protocol.is_v3_enabled(old))
        self.assertNotIn("v3", old)
        with self.assertRaises(ProtocolError):
            protocol.effective_identity(old)
        with self.assertRaises(ProtocolError):
            protocol.verify_config_protocol_hash(old)


class SeedWhitelistTests(unittest.TestCase):
    def setUp(self):
        self.protocol = protocol.load_protocol()

    def test_all_slots_seed_matrix(self):
        for slot, model in VALID_MODELS.items():
            ev = evidence_for(slot, model)
            allowed = [S2] if slot in ("C01", "C02") else [S1]
            expected_default = allowed[0]
            reg = protocol.validate_slot(slot, model=model, evidence=ev)
            self.assertEqual(reg["seed"], expected_default, slot)
            self.assertEqual(reg["seed_name"], "s2" if slot in ("C01", "C02") else "s1")
            for seed in (S1, S2):
                with self.subTest(slot=slot, seed=seed):
                    if seed in allowed:
                        reg = protocol.validate_slot(slot, model=model, seed=seed, evidence=ev)
                        self.assertEqual(reg["seed"], seed)
                    else:
                        with self.assertRaises(ProtocolError):
                            protocol.validate_slot(slot, model=model, seed=seed, evidence=ev)

    def test_s2_only_for_c01_c02_with_clear_message(self):
        with self.assertRaises(ProtocolError) as ctx:
            protocol.validate_slot("E01", seed=S2)
        self.assertIn("只允许 s1", str(ctx.exception))
        self.assertIn("s2 仅用于 C01/C02", str(ctx.exception))
        with self.assertRaises(ProtocolError) as ctx:
            protocol.validate_slot("C03", seed=S2)
        self.assertIn("C01/C02", str(ctx.exception))
        for slot in ("V01", "V02", "E02", "E08"):
            ev = evidence_for(slot)
            with self.subTest(slot=slot), self.assertRaises(ProtocolError):
                protocol.validate_slot(slot, seed=S2, evidence=ev)
        for slot in ("C01", "C02"):
            ev = evidence_for(slot)
            with self.subTest(slot=slot), self.assertRaises(ProtocolError) as ctx:
                protocol.validate_slot(slot, model=VALID_MODELS[slot], seed=S1, evidence=ev)
            self.assertIn("只允许 s2", str(ctx.exception))

    def test_invalid_seeds_rejected(self):
        for bad in (OLD_SEED_T0, 24549502, 0, -1, True, "s3", "24549500", 24549500.0, None):
            if bad is None:
                continue
            with self.subTest(seed=bad), self.assertRaises(ProtocolError):
                protocol.validate_slot("E01", seed=bad)
            with self.subTest(seed=bad, slot="C01"), self.assertRaises(ProtocolError):
                protocol.validate_slot("C01", seed=bad)

    def test_seed_name_strings(self):
        self.assertEqual(protocol.validate_slot("E01", seed="s1")["seed"], S1)
        with self.assertRaises(ProtocolError):
            protocol.validate_slot("E01", seed="s2")
        self.assertEqual(protocol.validate_slot("C01", seed="s2")["seed"], S2)
        with self.assertRaises(ProtocolError):
            protocol.validate_slot("C01", seed="s1")

    def test_t0_new_uses_s1_not_historical_seed(self):
        self.assertEqual(protocol.validate_slot("C03")["seed"], S1)
        with self.assertRaises(ProtocolError):
            protocol.validate_slot("C03", seed=OLD_SEED_T0)
        old_p = json.loads((ROOT / OLD_CONFIGS[4]).read_text(encoding="utf-8"))
        self.assertEqual(old_p["protocol"]["seed"], OLD_SEED_T0)  # 旧配置保留历史种子


class SlotRegistrationTests(unittest.TestCase):
    def test_default_models_per_slot(self):
        expected = {
            "E01": ("D0-V3", "d0_v3", "six", "six_view"),
            "E02": ("F05a-V3", "f05a_v3", "six", "six_view"),
            "E03": ("F01a", "masked_max_valid_rows", "six", "six_view"),
            "C01": ("D0-V3", "d0_v3", "six", "six_view"),
            "C03": ("T0-new", "t0_new", "none", "point_only"),
        }
        for slot, (model, treatment, view, strategy) in expected.items():
            with self.subTest(slot=slot):
                reg = protocol.validate_slot(slot, evidence=evidence_for(slot))
                self.assertEqual((reg["model"], reg["treatment"], reg["train_view"],
                                  reg["input_strategy"]), (model, treatment, view, strategy))
                self.assertEqual(reg["static_id"], slot)
        v01 = protocol.validate_slot("V01")
        self.assertEqual((v01["model"], v01["treatment"], v01["train_view"],
                          v01["input_strategy"]), ("D0-V3", "d0_v3", "only_front", "only_front"))
        self.assertEqual(v01["seed"], S1)

    def test_stage_and_eval_conditions(self):
        reg = protocol.validate_slot("E01")
        self.assertEqual((reg["phase"], reg["stage"], reg["stage_index"], reg["batch"]),
                         ("exploration", 1, 1, 1))
        self.assertEqual(reg["eval_conditions"], ["clean", "only_front", "none"])
        self.assertEqual(protocol.validate_slot("C01")["stage"], 5)
        self.assertEqual(protocol.validate_slot("V01")["stage"], 6)
        self.assertEqual(protocol.validate_slot("C03")["eval_conditions"], ["none"])
        self.assertEqual(protocol.validate_slot("V01")["eval_conditions"],
                         ["only_front", "none"])
        v02 = protocol.validate_slot("V02", model="F05a-Z",
                                     evidence=evidence_for("V02", "F05a-Z"))
        self.assertEqual(v02["eval_conditions"], ["only_front", "none"])
        self.assertEqual(v02["stage"], 6)

    def test_wrong_model_rejected(self):
        cases = [
            ("E01", "F05a-V3", {}),
            ("E02", "D0-V3", {}),
            ("E03", "F04b", {"triggers": {"E03": True}}),
            ("C01", "F05a-V3", {}),
            ("C03", "F05a-V3", {}),
            ("V01", "F05a-V3", {}),
            ("C02", "D0-V3", {"locks": {"candidate": "D0-V3"}}),
            ("C02", "I-control", {"locks": {"candidate": "I-control"}}),
            ("V02", "I-control", {"locks": {"candidate": "I-control"}}),
            ("E04", "F01a", {"triggers": {"E04": {"triggered": True, "model": "F01a"}}}),
            ("E08", "F05a-V3", {"triggers": {"E08": {"triggered": True, "model": "F05a-V3"}}}),
            ("E01", "T0-new", {}),
        ]
        for slot, model, ev in cases:
            with self.subTest(slot=slot, model=model), self.assertRaises(ProtocolError) as ctx:
                protocol.validate_slot(slot, model=model, evidence=ev)
            self.assertIn("不允许模型", str(ctx.exception))

    def test_treatment_validation(self):
        good = [
            ("E01", "D0-V3", "d0_v3", {}),
            ("E02", "F05a-V3", "f05a_v3", {}),
            ("E03", "F01a", "masked_max_valid_rows", evidence_for("E03", "F01a")),
            ("E04", "F04b", "coarse_semantic_fine_detail", evidence_for("E04", "F04b")),
            ("E04", "F05a-Z", "f05a_z", evidence_for("E04", "F05a-Z")),
            ("E04", "F05a-G", "f05a_g", evidence_for("E04", "F05a-G")),
            ("E08", "F07a", "f07a", evidence_for("E08", "F07a")),
            ("E05", "P10c", "p10c", evidence_for("E05", "P10c")),
            ("C03", "T0-new", "t0_new", {}),
            ("C02", "F01a", "masked_max_valid_rows", evidence_for("C02", "F01a")),
            ("V02", "F04b", "coarse_semantic_fine_detail", evidence_for("V02", "F04b")),
        ]
        for slot, model, treatment, ev in good:
            with self.subTest(slot=slot, model=model):
                reg = protocol.validate_slot(slot, model=model, treatment=treatment, evidence=ev)
                self.assertEqual(reg["treatment"], treatment)
        bad = [
            ("E01", {"treatment": "f05a_v3"}),
            ("E03", {"treatment": "four_layer", "evidence": evidence_for("E03", "F01a")}),
            ("E04", {"model": "F04b", "treatment": "four_layer",
                     "evidence": evidence_for("E04", "F04b")}),
            ("E04", {"model": "F05a-Z", "treatment": "f04b",
                     "evidence": evidence_for("E04", "F05a-Z")}),
            ("E05", {"model": "P10c", "treatment": "f05a_v3",
                     "evidence": evidence_for("E05", "P10c")}),
            ("E08", {"model": "F07a", "treatment": "f05a_v3",
                     "evidence": evidence_for("E08", "F07a")}),
            ("C03", {"treatment": "ptv3_base"}),
            ("V02", {"model": "F04b", "treatment": "four_layer",
                     "evidence": evidence_for("V02", "F04b")}),
        ]
        for slot, kwargs in bad:
            with self.subTest(slot=slot, kwargs=kwargs), self.assertRaises(ProtocolError) as ctx:
                protocol.validate_slot(slot, **kwargs)
            self.assertIn("treatment", str(ctx.exception))

    def test_train_view_validation(self):
        bad = [
            ("E01", {"train_view": "only_front"}),
            ("E01", {"train_view": "none"}),
            ("E02", {"train_view": "none"}),
            ("C01", {"train_view": "only_front"}),
            ("C03", {"train_view": "six"}),
            ("C03", {"train_view": "only_front"}),
            ("V01", {"train_view": "six"}),
            ("V01", {"train_view": "none"}),
            ("V02", {"model": "F05a-Z", "train_view": "six",
                     "evidence": evidence_for("V02", "F05a-Z")}),
            ("C02", {"model": "F05a-Z", "train_view": "only_front",
                     "evidence": evidence_for("C02", "F05a-Z")}),
            ("E08", {"model": "F07a", "train_view": "only_front",
                     "evidence": evidence_for("E08", "F07a")}),
        ]
        for slot, kwargs in bad:
            with self.subTest(slot=slot, kwargs=kwargs), self.assertRaises(ProtocolError) as ctx:
                protocol.validate_slot(slot, **kwargs)
            self.assertIn("train_view", str(ctx.exception))
        self.assertEqual(protocol.validate_slot("V01", train_view="only_front")["train_view"],
                         "only_front")
        self.assertEqual(protocol.validate_slot("V02", model="F05a-Z", train_view="only_front",
                                                evidence=evidence_for("V02", "F05a-Z"))["train_view"],
                         "only_front")

    def test_input_strategy_validation(self):
        bad = [
            ("E01", {"input_strategy": "only_front"}),
            ("E01", {"input_strategy": "point_only"}),
            ("E01", {"input_strategy": "camera_dropout"}),
            ("V01", {"input_strategy": "six_view"}),
            ("V01", {"input_strategy": "camera_dropout"}),
            ("C03", {"input_strategy": "six_view"}),
            ("C03", {"input_strategy": "only_front"}),
            ("E08", {"model": "F07a", "input_strategy": "six_view",
                     "evidence": evidence_for("E08", "F07a")}),
            ("E08", {"model": "B3", "input_strategy": "camera_dropout",
                     "evidence": evidence_for("E08", "B3")}),
            ("E08", {"model": "D2", "input_strategy": "camera_dropout",
                     "evidence": evidence_for("E08", "D2")}),
            ("C02", {"model": "F07a", "input_strategy": "six_view",
                     "evidence": evidence_for("C02", "F07a")}),
            ("C02", {"model": "F05a-Z", "input_strategy": "only_front",
                     "evidence": evidence_for("C02", "F05a-Z")}),
        ]
        for slot, kwargs in bad:
            with self.subTest(slot=slot, kwargs=kwargs), self.assertRaises(ProtocolError) as ctx:
                protocol.validate_slot(slot, **kwargs)
            self.assertIn("input_strategy", str(ctx.exception))
        reg = protocol.validate_slot("E08", model="F07a", evidence=evidence_for("E08", "F07a"))
        self.assertEqual(reg["input_strategy"], "camera_dropout")
        self.assertEqual(reg["train_view"], "six")
        c02 = protocol.validate_slot("C02", model="F07a", evidence=evidence_for("C02", "F07a"))
        self.assertEqual(c02["input_strategy"], "camera_dropout")
        v02 = protocol.validate_slot("V02", model="F07a", evidence=evidence_for("V02", "F07a"))
        self.assertEqual((v02["train_view"], v02["input_strategy"]), ("only_front", "only_front"))

    def test_multi_model_slots_require_explicit_model(self):
        for slot in ("E04", "E05", "E06", "E07", "E08", "C02", "V02"):
            with self.subTest(slot=slot), self.assertRaises(ProtocolError) as ctx:
                protocol.validate_slot(slot, evidence=evidence_for(slot, "F05a-Z"))
            self.assertIn("需显式指定 model", str(ctx.exception))
        # 唯一属性可消歧时允许省略 model（E08 只有 F07a 用 camera_dropout）
        reg = protocol.validate_slot("E08", input_strategy="camera_dropout",
                                     evidence={"triggers": {"E08": {"triggered": True,
                                                                     "model": "F07a"}}})
        self.assertEqual(reg["model"], "F07a")

    def test_slot_options_registry(self):
        options = protocol.slot_options("E04")
        self.assertEqual([item["model"] for item in options], ["F05a-Z", "F05a-G", "F04b"])
        self.assertEqual(options[2]["treatment"], "coarse_semantic_fine_detail")
        with self.assertRaises(ProtocolError):
            protocol.slot_options("E09")


class EffectiveConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_cfg_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cfg_dir = self.tmp / "configs"
        self.old_hashes = {rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}

    def generate(self, slot, run_id, **kwargs):
        path = configgen.generate_config(slot, run_id, self.cfg_dir, **kwargs)
        config = json.loads(path.read_text(encoding="utf-8"))
        return path, config

    def assert_common(self, path, config, slot, run_id):
        self.assertTrue(path.is_file())
        self.assertTrue(str(path.resolve()).startswith(str(self.tmp.resolve())))
        self.assertEqual(config["id"], run_id)
        self.assertEqual(config["schema"], protocol.EFFECTIVE_SCHEMA)
        self.assertTrue(protocol.is_v3_enabled(config))
        v3 = config["v3"]
        self.assertEqual(v3["slot"], slot)
        self.assertEqual(v3["static_id"], slot)
        self.assertEqual(v3["run_id"], run_id)
        self.assertEqual(v3["plan_epochs"], 50)
        self.assertEqual(v3["last_epoch"], 50)
        self.assertEqual(v3["protocol_json_sha256"], protocol.protocol_json_sha256())
        self.assertEqual(len(v3["protocol_hash"]), 64)
        self.assertEqual(protocol.verify_config_protocol_hash(config), v3["protocol_hash"])
        identity = protocol.effective_identity(config)
        self.assertEqual(identity["run_id"], run_id)
        self.assertEqual(identity["slot"], slot)
        self.assertEqual(identity["protocol_hash"], v3["protocol_hash"])
        self.assertEqual(config, json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(path.read_text(encoding="utf-8"), configgen.render_config(config))
        # v3.eval 输出/CLI 约定
        ev = v3["eval"]
        self.assertEqual(ev["output_layout"], "<out>/<role>/tta<tta>/<condition>/<head>/")
        self.assertEqual(ev["full_layout"],
                         "runs/v3/<run_id>/eval/<role>/tta<tta>/<condition>/<head>/")
        self.assertEqual(ev["weight_role_flag"], "--weight-role")
        self.assertEqual(ev["out_flag"], "--out")
        self.assertEqual(ev["out_argument"], "runs/v3/<run_id>/eval")
        self.assertEqual(ev["weight_files"]["last"], "model/model_last.pth")
        self.assertEqual(ev["weight_files"]["best"], "model/model_best.pth")
        self.assertEqual(ev["conditions"], config["eval"]["conditions"])
        for key in ("enabled", "schema", "slot", "run_id", "stage", "seed", "model",
                    "treatment", "train_view", "role_policy", "protocol_hash",
                    "source_config", "protocol_json_sha256"):
            self.assertIn(key, v3)

    def test_five_base_models_generate_with_old_structure(self):
        # 1) E01 D0-V3
        path, c = self.generate("E01", "E01_s1_d0_v3_r01")
        self.assert_common(path, c, "E01", "E01_s1_d0_v3_r01")
        self.assertEqual(c["v3"]["source_config"], OLD_CONFIGS[0])
        self.assertEqual(c["v3"]["family"], "ditr_base")
        self.assertEqual(c["v3"]["model"], "D0-V3")
        self.assertEqual(c["v3"]["treatment"], "d0_v3")
        self.assertEqual(c["v3"]["seed"], S1)
        self.assertEqual(c["v3"]["seed_name"], "s1")
        self.assertEqual((c["v3"]["train_view"], c["v3"]["input_strategy"]),
                         ("six", "six_view"))
        self.assertEqual(c["v3"]["conditions"], [])
        self.assertEqual(c["v3"]["config_status"], "base")
        body = c["protocol"]
        self.assertEqual((body["epochs"], body["batch_size"], body["gpus"],
                          body["global_batch_size"], body["seed"]), (50, 12, 1, 12, S1))
        self.assertEqual((body["optimizer"], body["weight_decay"], body["max_lr"],
                          body["block_lr"]), ("AdamW", 0.005, 0.002, 0.0002))
        self.assertEqual(body["scheduler"]["type"], "OneCycleLR")
        self.assertEqual((body["scheduler"]["pct_start"], body["scheduler"]["div_factor"],
                          body["scheduler"]["final_div_factor"],
                          body["scheduler"]["anneal_strategy"]), (0.04, 10, 100, "cos"))
        self.assertEqual(body["mix_prob"], 0.8)
        self.assertFalse(body["sync_bn"])
        self.assertTrue(body["dino"]["frozen"])
        self.assertIn("--nnodes=1", body["distributed"]["launcher"])
        self.assertIn("--master_addr=127.0.0.1", body["distributed"]["launcher"])
        self.assertNotIn("--standalone", body["distributed"]["launcher"])
        self.assertEqual(body["distributed"]["static_ports"], [29531, 29532])
        self.assertEqual(body["validation"]["last_weight"], "model/model_last.pth")
        self.assertEqual(body["validation"]["best_weight"], "model/model_best.pth")
        self.assertIn("model_resume.pth", body["validation"]["resume_weight"])
        self.assertEqual(c["baseline"]["author_published_miou_pct"], 83.1)
        self.assertEqual(c["validation_frames"], 6019)
        self.assertEqual(c["eval"]["conditions"], ["clean", "only_front", "none"])
        self.assertEqual((c["eval"]["tta"], c["eval"]["tta_default"],
                          c["eval"]["exploration_tta"], c["eval"]["final_tta"]), (1, 1, 1, 10))
        self.assertEqual(c["eval"]["tta10_roles"], ["last"])
        self.assertEqual(c["eval"]["roles"], ["last", "best"])
        self.assertEqual((c["eval"]["primary"], c["eval"]["secondary"], c["eval"]["tie"]),
                         ("last", "best", "earliest"))
        self.assertEqual(c["eval"]["tta_scales"], [0.9, 0.95, 1, 1.05, 1.1])
        self.assertEqual(c["v3"]["role_policy"]["weights"]["last"], "model/model_last.pth")
        self.assertEqual(c["v3"]["layout"]["allocation"], "1x12=12")
        self.assertEqual(c["v3"]["eval"]["default_head"], "main")
        self.assertEqual(c["v3"]["eval"]["heads"], ["main"])

        # 2) E02 F05a-V3
        path, c = self.generate("E02", "E02_s1_f05a_v3_r01")
        self.assert_common(path, c, "E02", "E02_s1_f05a_v3_r01")
        self.assertEqual(c["v3"]["source_config"], OLD_CONFIGS[1])
        self.assertEqual(c["v3"]["family"], "point_independent_correction")
        self.assertEqual((c["v3"]["model"], c["v3"]["treatment"], c["v3"]["seed"]),
                         ("F05a-V3", "f05a_v3", S1))
        self.assertEqual(c["fusion"]["point_loss_weight"], 0.5)
        self.assertEqual(c["fusion"]["levels_cm"], [40, 20, 10, 5])
        self.assertEqual(c["eval"]["conditions"], ["clean", "only_front", "none"])
        self.assertEqual(c["v3"]["eval"]["default_head"], "fused")
        self.assertEqual(c["v3"]["eval"]["heads"], ["fused", "point_head", "closed_vision"])
        self.assertEqual(c["v3"]["eval"]["head_flag"], "--head")
        self.assertEqual(c["protocol"]["seed"], S1)

        # 3) E03 F01a（masked_max_valid_rows）
        path, c = self.generate("E03", "E03_s1_f01a_r01",
                                evidence=evidence_for("E03", "F01a"))
        self.assert_common(path, c, "E03", "E03_s1_f01a_r01")
        self.assertEqual(c["v3"]["source_config"], OLD_CONFIGS[2])
        self.assertEqual(c["v3"]["family"], "invalid_visual_isolation")
        self.assertEqual((c["v3"]["model"], c["v3"]["treatment"]),
                         ("F01a", "masked_max_valid_rows"))
        self.assertIn("masked_max_valid_rows", c["treatments"])
        self.assertEqual(c["treatments"]["masked_max_valid_rows"]["pooling"], "masked_max")
        self.assertEqual(c["base_protocol"]["id"], "ditr_d0_nuscenes_50ep")
        self.assertEqual(c["protocol"]["seed"], S1)
        self.assertEqual(c["v3"]["eval"]["default_head"], "main")
        self.assertIsNone(c["v3"]["eval"]["head_flag"])

        # 4) E04 F04b（coarse_semantic_fine_detail）
        path, c = self.generate("E04", "E04_s1_f04b_r01", model="F04b",
                                evidence=evidence_for("E04", "F04b"))
        self.assert_common(path, c, "E04", "E04_s1_f04b_r01")
        self.assertEqual(c["v3"]["source_config"], OLD_CONFIGS[3])
        self.assertEqual(c["v3"]["family"], "scale_division")
        self.assertEqual((c["v3"]["model"], c["v3"]["treatment"], c["v3"]["seed"]),
                         ("F04b", "coarse_semantic_fine_detail", S1))
        self.assertIn("coarse_semantic_fine_detail", c["treatments"])
        self.assertIn("detail", c["treatments"]["coarse_semantic_fine_detail"]["finest_mode"])
        self.assertEqual(c["image"]["patch_size"], 14)
        self.assertEqual(c["image"]["resolution"], [378, 672])
        self.assertEqual(c["base_protocol"]["id"], "ditr_d0_nuscenes_50ep")
        self.assertEqual(c["v3"]["conditions"], [])
        self.assertEqual(c["v3"]["eval"]["default_head"], "main")

        # 5) C03 T0-new（独立纯点）
        path, c = self.generate("C03", "C03_s1_t0_new_r01")
        self.assert_common(path, c, "C03", "C03_s1_t0_new_r01")
        self.assertEqual(c["v3"]["source_config"], OLD_CONFIGS[4])
        self.assertEqual(c["v3"]["family"], "ptv3_base")
        self.assertEqual((c["v3"]["model"], c["v3"]["treatment"], c["v3"]["seed"],
                          c["v3"]["seed_name"]), ("T0-new", "t0_new", S1, "s1"))
        self.assertEqual((c["v3"]["train_view"], c["v3"]["input_strategy"],
                          c["v3"]["conditions"]), ("none", "point_only", []))
        self.assertEqual(c["v3"]["stage"], "confirmation")
        self.assertEqual(c["v3"]["stage_index"], 5)
        self.assertEqual(c["v3"]["layout"]["launcher"], "python")
        self.assertFalse(c["v3"]["layout"]["distributed"])
        body = c["protocol"]
        self.assertEqual((body["epochs"], body["batch_size"], body["gpus"],
                          body["global_batch_size"], body["seed"]), (50, 12, 1, 12, S1))
        self.assertEqual(body["gpu"], "single")
        self.assertNotEqual(body["seed"], OLD_SEED_T0)
        self.assertEqual(body["initialization"],
                         "random（不加载任何权重）")
        self.assertEqual(c["baseline"]["id"], "P0")
        self.assertTrue(c["scene_confusions"])
        self.assertNotIn("fusion", c)
        self.assertEqual(c["eval"]["conditions"], ["none"])
        self.assertEqual((c["eval"]["tta"], c["eval"]["exploration_tta"],
                          c["eval"]["final_tta"], c["eval"]["tta10_roles"]),
                         (1, 1, 10, ["last"]))
        self.assertIsNone(c["v3"]["eval"]["condition_flag"])
        self.assertIsNone(c["v3"]["eval"]["head_flag"])
        self.assertEqual(c["v3"]["eval"]["default_head"], "main")
        self.assertEqual(c["validation_frames"], 6019)

        # 旧配置字节不变
        self.assertEqual({rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}, self.old_hashes)

    def test_condition_variants_identity_and_flags(self):
        e02_path, e02 = self.generate("E02", "E02_s1_f05a_v3_r01")
        z_path, z = self.generate("E04", "E04_s1_f05az_r01", model="F05a-Z",
                                  evidence=evidence_for("E04", "F05a-Z"))
        self.assertEqual((z["v3"]["family"], z["v3"]["model"], z["v3"]["treatment"]),
                         ("point_independent_correction", "F05a-Z", "f05a_z"))
        self.assertEqual(z["v3"]["conditions"], ["F05a-Z"])
        self.assertEqual(z["v3"]["config_status"], "condition_module")
        self.assertEqual(z["fusion"]["point_loss_weight"], 0.5)
        self.assertEqual(z["v3"]["seed"], S1)
        self.assertNotEqual(z["v3"]["protocol_hash"], e02["v3"]["protocol_hash"])
        g_path, g = self.generate("E04", "E04_s1_f05ag_r01", model="F05a-G",
                                  evidence=evidence_for("E04", "F05a-G"))
        self.assertEqual((g["v3"]["treatment"], g["v3"]["conditions"]), ("f05a_g", ["F05a-G"]))
        self.assertNotEqual(g["v3"]["protocol_hash"], z["v3"]["protocol_hash"])
        p10_path, p10 = self.generate("E05", "E05_s1_p10c_r01", model="P10c",
                                      evidence=evidence_for("E05", "P10c"))
        self.assertEqual((p10["v3"]["treatment"], p10["v3"]["conditions"],
                          p10["v3"]["stage_index"]), ("p10c", ["P10c"], 3))
        i08_path, i08 = self.generate("E06", "E06_s1_i08a_r01", model="I08a",
                                      evidence=evidence_for("E06", "I08a"))
        self.assertEqual((i08["v3"]["treatment"], i08["v3"]["conditions"]),
                         ("i08a", ["I08a"]))
        pi_path, pi = self.generate("E07", "E07_s1_pi_r01", model="PI",
                                    evidence=evidence_for("E07", "PI"))
        self.assertEqual((pi["v3"]["treatment"], pi["v3"]["conditions"], pi["v3"]["stage_index"]),
                         ("pi", ["PI"], 4))
        f07_path, f07 = self.generate("E08", "E08_s1_f07a_r01", model="F07a",
                                      evidence=evidence_for("E08", "F07a"))
        self.assertEqual((f07["v3"]["model"], f07["v3"]["treatment"], f07["v3"]["conditions"],
                          f07["v3"]["train_view"], f07["v3"]["input_strategy"]),
                         ("F07a", "f07a", ["F07a"], "six", "camera_dropout"))
        b3_path, b3 = self.generate("E08", "E08_s1_b3_r01", model="B3",
                                    evidence=evidence_for("E08", "B3"))
        self.assertEqual((b3["v3"]["treatment"], b3["v3"]["conditions"],
                          b3["v3"]["input_strategy"]), ("b3", ["B3"], "six_view"))
        self.assertNotEqual(f07["v3"]["protocol_hash"], b3["v3"]["protocol_hash"])
        self.assertEqual({rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}, self.old_hashes)

    def test_confirmation_and_front_variants(self):
        _, e01 = self.generate("E01", "E01_s1_d0_v3_r01")
        _, c01 = self.generate("C01", "C01_s2_d0_v3_r01")
        self.assertEqual((c01["v3"]["seed"], c01["v3"]["seed_name"]), (S2, "s2"))
        self.assertEqual(c01["protocol"]["seed"], S2)
        self.assertEqual(c01["v3"]["model"], "D0-V3")
        self.assertNotEqual(c01["v3"]["protocol_hash"], e01["v3"]["protocol_hash"])

        _, f05az = self.generate("E04", "E04_s1_f05az_r01", model="F05a-Z",
                                 evidence=evidence_for("E04", "F05a-Z"))
        _, c02 = self.generate("C02", "C02_s2_f05az_r01", model="F05a-Z",
                               evidence=evidence_for("C02", "F05a-Z"))
        self.assertEqual((c02["v3"]["seed"], c02["v3"]["model"], c02["v3"]["train_view"],
                          c02["v3"]["conditions"]), (S2, "F05a-Z", "six", ["F05a-Z"]))
        self.assertEqual(c02["protocol"]["seed"], S2)
        self.assertNotEqual(c02["v3"]["protocol_hash"], f05az["v3"]["protocol_hash"])

        _, v01 = self.generate("V01", "V01_s1_d0_front_r01")
        self.assertEqual((v01["v3"]["model"], v01["v3"]["treatment"], v01["v3"]["seed"],
                          v01["v3"]["train_view"], v01["v3"]["input_strategy"]),
                         ("D0-V3", "d0_v3", S1, "only_front", "only_front"))
        self.assertEqual(v01["eval"]["conditions"], ["only_front", "none"])
        self.assertEqual(v01["v3"]["eval"]["conditions"], ["only_front", "none"])
        self.assertEqual(v01["protocol"]["seed"], S1)
        self.assertNotEqual(v01["v3"]["protocol_hash"], e01["v3"]["protocol_hash"])

        _, v02 = self.generate("V02", "V02_s1_f05az_front_r01", model="F05a-Z",
                               evidence=evidence_for("V02", "F05a-Z"))
        self.assertEqual((v02["v3"]["model"], v02["v3"]["seed"], v02["v3"]["train_view"],
                          v02["v3"]["input_strategy"], v02["v3"]["conditions"]),
                         ("F05a-Z", S1, "only_front", "only_front", ["F05a-Z"]))
        self.assertEqual(v02["eval"]["conditions"], ["only_front", "none"])
        self.assertNotEqual(v02["v3"]["protocol_hash"], f05az["v3"]["protocol_hash"])
        self.assertNotEqual(v02["v3"]["protocol_hash"], c02["v3"]["protocol_hash"])

        _, c02_f07 = self.generate("C02", "C02_s2_f07a_r01", model="F07a",
                                   evidence=evidence_for("C02", "F07a"))
        _, v02_f07 = self.generate("V02", "V02_s1_f07a_front_r01", model="F07a",
                                   evidence=evidence_for("V02", "F07a"))
        self.assertEqual((c02_f07["v3"]["input_strategy"], c02_f07["v3"]["conditions"]),
                         ("camera_dropout", ["F07a"]))
        self.assertEqual((v02_f07["v3"]["input_strategy"], v02_f07["v3"]["train_view"],
                          v02_f07["v3"]["conditions"]), ("only_front", "only_front", ["F07a"]))
        self.assertNotEqual(c02_f07["v3"]["protocol_hash"], v02_f07["v3"]["protocol_hash"])

        _, v02_f04 = self.generate("V02", "V02_s1_f04b_front_r01", model="F04b",
                                   evidence=evidence_for("V02", "F04b"))
        self.assertEqual((v02_f04["v3"]["treatment"], v02_f04["v3"]["train_view"]),
                         ("coarse_semantic_fine_detail", "only_front"))

    def test_hash_semantics_and_tamper_rejection(self):
        _, a = self.generate("E01", "E01_s1_d0_v3_r01")
        _, b = self.generate("E01", "E01_other_run_id")
        self.assertEqual(a["v3"]["protocol_hash"], b["v3"]["protocol_hash"])
        self.assertEqual(protocol.protocol_hash(a), protocol.protocol_hash(b))
        # provenance 运行期字段不参与哈希；run_id/slot 各自独立身份
        injected = configgen.build_effective_config("E01", "E01_s1_d0_v3_r01",
                                                    code_commit="deadbeef",
                                                    upstream_commit="cafe",
                                                    data_manifest_hash="abc")
        self.assertEqual(injected["v3"]["protocol_hash"], a["v3"]["protocol_hash"])
        self.assertEqual(injected["v3"]["code_commit"], "deadbeef")
        tampered = copy.deepcopy(a)
        tampered["protocol"]["seed"] = S2
        with self.assertRaises(ProtocolError) as ctx:
            protocol.verify_config_protocol_hash(tampered)
        self.assertIn("不匹配", str(ctx.exception))
        tampered = copy.deepcopy(a)
        tampered["v3"]["model"] = "F05a-V3"
        with self.assertRaises(ProtocolError):
            protocol.verify_config_protocol_hash(tampered)
        tampered = copy.deepcopy(a)
        tampered["eval"]["tta"] = 10
        with self.assertRaises(ProtocolError):
            protocol.verify_config_protocol_hash(tampered)
        tampered = copy.deepcopy(a)
        tampered["v3"]["treatment"] = "other"
        with self.assertRaises(ProtocolError):
            protocol.verify_config_protocol_hash(tampered)
        tampered = copy.deepcopy(a)
        tampered["v3"]["protocol_hash"] = "0" * 64
        with self.assertRaises(ProtocolError):
            protocol.verify_config_protocol_hash(tampered)
        self.assertEqual(protocol.protocol_hash(a), a["v3"]["protocol_hash"])

    def test_generated_configs_pass_root_v3_selfcheck(self):
        """与 root 的 experiments.v3.selfcheck 集成：生成配置应直接通过 V3 自检。"""
        try:
            from experiments.v3 import selfcheck
        except Exception as error:  # root 尚未落盘时不让本测试阻塞
            self.skipTest(f"experiments.v3.selfcheck 不可用：{error}")
        cases = [
            ("E01", "D0-V3", {}),
            ("E02", "F05a-V3", {}),
            ("E03", "F01a", {"triggers": {"E03": True}}),
            ("E04", "F05a-Z", {"triggers": {"E04": {"triggered": True, "model": "F05a-Z"}}}),
            ("E04", "F04b", {"triggers": {"E04": {"triggered": True, "model": "F04b"}}}),
            ("E05", "P10c", {"triggers": {"E05": {"triggered": True, "model": "P10c"}}}),
            ("E08", "F07a", {"triggers": {"E08": {"triggered": True, "model": "F07a"}}}),
            ("C01", "D0-V3", {}),
            ("C02", "F01a", {"locks": {"candidate": "F01a"}}),
            ("C03", "T0-new", {}),
            ("V01", "D0-V3", {}),
            ("V02", "F04b", {"locks": {"candidate": "F04b"}}),
            ("V02", "F07a", {"locks": {"candidate": "F07a"}}),
        ]
        for slot, model, ev in cases:
            rid = f"{slot}_{model.replace('-', '').lower()}_selfcheck_r01"
            with self.subTest(slot=slot, model=model):
                path = configgen.generate_config(slot, rid, self.cfg_dir, model=model,
                                                 evidence=ev)
                config = json.loads(path.read_text(encoding="utf-8"))
                # 与 root 入口一致：expected_family/expected_group 必须匹配（组别=入口组别）
                passed = selfcheck.check_training_config(
                    path, expected_family=config["v3"]["family"],
                    expected_group=config["v3"]["group"])
                self.assertIn("v3:protocol-hash", passed)
                self.assertTrue(any(item.startswith("v3:slot-identity:") for item in passed))
        for slot, model in (("E01", "D0-V3"), ("E02", "F05a-V3")):
            with self.subTest(slot=slot, layout="2x6"):
                rid = f"{slot}_{model.replace('-', '').lower()}_2card_selfcheck_r01"
                path = configgen.generate_config(slot, rid, self.cfg_dir, model=model, nproc=2)
                config = json.loads(path.read_text(encoding="utf-8"))
                passed = selfcheck.check_training_config(
                    path, expected_family=config["v3"]["family"],
                    expected_group=config["v3"]["group"])
                self.assertIn("v3:layout:2x6=12", passed)
        # 主角色必须是 last：即使重算哈希让配置自洽，tta_policy 存在也不能绕过该检查。
        bad_path = self.cfg_dir / "E01_s1_d0_v3_bad_primary_r01.json"
        bad = configgen.build_effective_config("E01", "E01_s1_d0_v3_bad_primary_r01")
        bad["eval"]["primary"] = "best"
        bad["v3"]["protocol_hash"] = protocol.protocol_hash(bad)
        bad_path.write_text(configgen.render_config(bad), encoding="utf-8")
        with self.assertRaisesRegex(AssertionError, "主角色必须是 last"):
            selfcheck.check_training_config(
                bad_path, expected_family="ditr_base", expected_group="D0")

    def test_layout_nproc2(self):
        _, one = self.generate("E01", "E01_s1_d0_v3_r01")
        path, two = self.generate("E01", "E01_s1_d0_v3_2card_r01", nproc=2)
        self.assert_common(path, two, "E01", "E01_s1_d0_v3_2card_r01")
        self.assertEqual((two["protocol"]["batch_size"], two["protocol"]["gpus"],
                          two["protocol"]["global_batch_size"]), (6, 2, 12))
        self.assertEqual(two["v3"]["layout"]["world_size"], 2)
        self.assertEqual(two["v3"]["layout"]["per_gpu_batch"], 6)
        self.assertEqual(two["v3"]["layout"]["allocation"], "2x6=12")
        self.assertIn("--nproc_per_node=2", two["protocol"]["distributed"]["launcher"])
        self.assertNotEqual(two["v3"]["protocol_hash"], one["v3"]["protocol_hash"])
        with self.assertRaises(ProtocolError):
            configgen.build_effective_config("C03", "C03_s1_t0_new_2card", nproc=2)
        for bad in (0, 3, -1, "2", True):
            with self.subTest(nproc=bad), self.assertRaises(ProtocolError):
                configgen.build_effective_config("E01", "E01_bad_nproc", nproc=bad)

    def test_generate_never_overwrites_and_is_idempotent(self):
        rid = "E01_s1_d0_v3_r01"
        path1, c1 = self.generate("E01", rid)
        bytes1 = path1.read_bytes()
        path2 = configgen.generate_config("E01", rid, self.cfg_dir)
        self.assertEqual(path1, path2)
        self.assertEqual(path2.read_bytes(), bytes1)
        # 不同内容（2×6）同 run_id：拒绝覆盖
        with self.assertRaises(ProtocolError) as ctx:
            configgen.generate_config("E01", rid, self.cfg_dir, nproc=2)
        self.assertIn("拒绝覆盖", str(ctx.exception))
        self.assertEqual(path1.read_bytes(), bytes1)
        # 已有任意文件：拒绝覆盖
        other = self.cfg_dir / "C03_s1_t0_new_r01.json"
        other.write_text('{"old": true}\n', encoding="utf-8")
        with self.assertRaises(ProtocolError):
            configgen.generate_config("C03", "C03_s1_t0_new_r01", self.cfg_dir)
        self.assertEqual(other.read_text(encoding="utf-8"), '{"old": true}\n')
        # 指向旧配置目录：拒绝且旧配置不变
        before = {rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}
        with self.assertRaises(ProtocolError):
            configgen.generate_config("E01", "E01_evil", ROOT / "experiments/fusion/_ditr_base/configs")
        self.assertFalse((ROOT / "experiments/fusion/_ditr_base/configs/E01_evil.json").exists())
        self.assertEqual({rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}, before)

    def test_generate_invalid_requests_write_nothing(self):
        cases = [
            ("E01", "bad_seed", {"seed": S2}),
            ("E01", "bad_model", {"model": "F05a-V3"}),
            ("E03", "no_trigger", {}),
            ("E04", "no_trigger", {"model": "F05a-Z"}),
            ("C02", "no_lock", {"model": "F05a-Z"}),
            ("E09", "ninth", {}),
            ("E01", "../escape", {}),
        ]
        for slot, rid, kwargs in cases:
            with self.subTest(slot=slot, rid=rid), self.assertRaises(ProtocolError):
                configgen.generate_config(slot, rid, self.cfg_dir, **kwargs)
        self.assertFalse(self.cfg_dir.exists() and any(self.cfg_dir.iterdir()))


class TriggerAndBudgetTests(unittest.TestCase):
    def setUp(self):
        self.protocol = protocol.load_protocol()
        self.registry = protocol.load_slots()

    def test_conditional_slots_require_trigger(self):
        cases = [("E03", "F01a"), ("E04", "F05a-Z"), ("E04", "F05a-G"), ("E04", "F04b"),
                 ("E05", "P10c"), ("E06", "I08a"), ("E07", "PI"), ("E08", "F07a"),
                 ("E08", "B3"), ("E08", "D2")]
        for slot, model in cases:
            with self.subTest(slot=slot, model=model):
                with self.assertRaises(ProtocolError) as ctx:
                    protocol.validate_slot(slot, model=model)
                self.assertIn("未触发", str(ctx.exception))
                with self.assertRaises(ProtocolError):
                    protocol.validate_slot(slot, model=model,
                                           evidence={"triggers": {slot: {"triggered": False}}})
                with self.assertRaises(ProtocolError):
                    protocol.validate_slot(slot, model=model,
                                           evidence={"triggers": {slot: False}})
                with self.assertRaises(ProtocolError):
                    protocol.validate_slot(slot, model=model,
                                           evidence={"triggers": {"E01": True}})
                reg = protocol.validate_slot(slot, model=model,
                                             evidence={"triggers": {slot: {"triggered": True,
                                                                           "model": model}}})
                self.assertEqual(reg["model"], model)
                self.assertTrue(reg["trigger"]["triggered"])
                self.assertTrue(reg["is_new_start"])
        # 无条件名额不需要触发
        for slot in ("E01", "E02", "C01", "C03", "V01"):
            self.assertTrue(protocol.validate_slot(slot)["is_new_start"])

    def test_e04_e08_require_trigger_model(self):
        for slot, model, other in (("E04", "F05a-Z", "F05a-G"), ("E04", "F04b", "F05a-Z"),
                                   ("E08", "F07a", "B3"), ("E08", "D2", "F07a")):
            with self.subTest(slot=slot, model=model):
                with self.assertRaises(ProtocolError) as ctx:
                    protocol.validate_slot(slot, model=model,
                                           evidence={"triggers": {slot: {"triggered": True}}})
                self.assertIn("必须注明", str(ctx.exception))
                with self.assertRaises(ProtocolError) as ctx:
                    protocol.validate_slot(slot, model=model, evidence={
                        "triggers": {slot: {"triggered": True, "model": other}}})
                self.assertIn("不一致", str(ctx.exception))
                reg = protocol.validate_slot(slot, model=model, evidence={
                    "triggers": {slot: {"triggered": True, "model": model}}})
                self.assertEqual(reg["trigger"]["model"], model)

    def test_e05_e06_e07_trigger_model_optional_but_checked(self):
        reg = protocol.validate_slot("E05", model="P10c", evidence={"triggers": {"E05": True}})
        self.assertEqual(reg["trigger"]["model"], "P10c")
        with self.assertRaises(ProtocolError) as ctx:
            protocol.validate_slot("E05", model="P10c", evidence={
                "triggers": {"E05": {"triggered": True, "model": "C0"}}})
        self.assertIn("不一致", str(ctx.exception))
        reg = protocol.validate_slot("E06", model="PI", evidence={
            "triggers": {"E06": {"triggered": True, "model": "PI", "trigger": "intersection>=50%"}}})
        self.assertEqual(reg["trigger"]["trigger"], "intersection>=50%")
        with self.assertRaises(ProtocolError):
            protocol.validate_slot("E07", model="PI", evidence={
                "triggers": {"E07": {"passed": False}}})
        self.assertEqual(protocol.validate_slot("E07", model="PI", evidence={
            "triggers": {"E07": {"passed": True}}})["model"], "PI")

    def test_closed_slots_cannot_be_backfilled(self):
        for slot, model in (("E03", "F01a"), ("E04", "F05a-Z"), ("E05", "P10c"),
                            ("E08", "F07a")):
            ev = evidence_for(slot, model)
            ev["closed_slots"] = [slot]
            with self.subTest(slot=slot), self.assertRaises(ProtocolError) as ctx:
                protocol.validate_slot(slot, model=model, evidence=ev)
            self.assertIn("不得回填", str(ctx.exception))
        # 关闭其它名额不影响本名额
        ev = evidence_for("E03", "F01a")
        ev["closed_slots"] = ["E04", "E08"]
        self.assertEqual(protocol.validate_slot("E03", model="F01a", evidence=ev)["model"], "F01a")
        # 已启动且 resume 也不能绕过关闭
        ev = evidence_for("E03", "F01a")
        ev.update({"closed_slots": ["E03"], "started_slots": ["E03"]})
        with self.assertRaises(ProtocolError):
            protocol.validate_slot("E03", model="F01a", evidence=ev, resume=True)

    def test_locks_required_and_match(self):
        for slot in ("C02", "V02"):
            with self.subTest(slot=slot):
                with self.assertRaises(ProtocolError) as ctx:
                    protocol.validate_slot(slot, model="F05a-Z")
                self.assertIn("锁定", str(ctx.exception))
                with self.assertRaises(ProtocolError) as ctx:
                    protocol.validate_slot(slot, model="F05a-Z",
                                           evidence={"locks": {"candidate": "F05a-G"}})
                self.assertIn("锁定候选", str(ctx.exception))
                with self.assertRaises(ProtocolError) as ctx:
                    protocol.validate_slot(slot, model="F05a-Z", evidence={
                        "locks": {"candidate": {"model": "F05a-Z", "confirmed": False}}})
                self.assertIn("未确认", str(ctx.exception))
                reg = protocol.validate_slot(slot, model="F05a-Z",
                                             evidence={"locks": {"candidate": "F05a-Z"}})
                self.assertEqual(reg["lock"], {"candidate": "F05a-Z", "confirmed": True})
                reg = protocol.validate_slot(slot, model="F05a-Z", evidence={
                    "locks": {"candidate": {"model": "F05a-Z", "confirmed": True}}})
                self.assertTrue(reg["lock"]["confirmed"])
        # 锁定非候选/对照模型：模型不允许或锁定不匹配
        with self.assertRaises(ProtocolError):
            protocol.validate_slot("C02", model="I-control",
                                   evidence={"locks": {"candidate": "I-control"}})
        # 可用模型均可作为锁定候选；C02 保持六路与各自 input_strategy
        for model in ("F05a-V3", "F05a-G", "F01a", "F04b", "P10c", "C0", "I-continuous",
                      "I08a", "I-layer", "PI", "I+D2", "F07a", "B3", "D2"):
            with self.subTest(candidate=model):
                ev = evidence_for("C02", model)
                reg = protocol.validate_slot("C02", model=model, evidence=ev)
                self.assertEqual((reg["model"], reg["seed"], reg["train_view"]),
                                 (model, S2, "six"))

    def test_trigger_and_lock_flags_reject_non_boolean_values(self):
        """字符串 'false'/'0' 等非空值不得被 bool() 强转成已触发/已确认。"""
        for flag in ("triggered", "passed"):
            for bad in ("false", "0", "true", 0, 1, None):
                with self.subTest(flag=flag, bad=bad), self.assertRaises(ProtocolError):
                    protocol.validate_slot("E04", model="F04b", evidence={
                        "triggers": {"E04": {flag: bad, "model": "F04b"}}})
        for flag in ("confirmed", "locked"):
            for bad in ("false", "0", "true", 0, 1, None):
                with self.subTest(flag=flag, bad=bad), self.assertRaises(ProtocolError):
                    protocol.validate_slot("C02", model="F05a-Z", evidence={
                        "locks": {"candidate": {"model": "F05a-Z", flag: bad}}})
        # 真正的 bool 仍按原语义工作。
        reg = protocol.validate_slot("E06", model="PI", evidence={
            "triggers": {"E06": {"passed": True, "model": "PI"}}})
        self.assertTrue(reg["trigger"]["triggered"])
        reg = protocol.validate_slot("C02", model="F05a-Z", evidence={
            "locks": {"candidate": {"model": "F05a-Z", "confirmed": True}}})
        self.assertTrue(reg["lock"]["confirmed"])

    def test_budget_caps_and_ninth_exploration(self):
        all_e = ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08"]
        # 第九次探索：无论是否提供触发证据都拒绝
        for slot in ("E09", "E10", "E99"):
            with self.subTest(slot=slot), self.assertRaises(ProtocolError) as ctx:
                protocol.validate_slot(slot, model="F05a-Z", evidence={
                    "triggers": {slot: {"triggered": True, "model": "F05a-Z"}},
                    "started_slots": all_e})
            self.assertIn("第九次", str(ctx.exception))
            self.assertIn("封顶", str(ctx.exception))
        for slot in ("C04", "C05", "V03", "X01"):
            with self.subTest(slot=slot), self.assertRaises(ProtocolError):
                protocol.validate_slot(slot)
        # 前 7 个探索已启动 -> 第 8 个 E08 仍可新启动
        reg = protocol.validate_slot("E08", model="F07a", evidence={
            "started_slots": all_e[:7], "triggers": {"E08": {"triggered": True, "model": "F07a"}}})
        self.assertTrue(reg["is_new_start"])
        self.assertEqual(reg["budget_counts_before"],
                         {"exploration": 7, "confirmation": 0, "permanent_front": 0})
        # 8 个探索全启动：新探索无名额（E09 拒）；E01-E08 只能 resume
        for slot in all_e:
            with self.subTest(slot=slot), self.assertRaises(ProtocolError) as ctx:
                protocol.validate_slot(slot, model=VALID_MODELS[slot],
                                       evidence={"started_slots": all_e,
                                                 **evidence_for(slot)})
            self.assertIn("已正式启动", str(ctx.exception))
            # 真实续训不需要重新证明触发/锁定
            reg = protocol.validate_slot(slot, model=VALID_MODELS[slot],
                                         evidence={"started_slots": all_e}, resume=True)
            self.assertFalse(reg["is_new_start"])
            self.assertTrue(reg["resume"])
            self.assertEqual(reg["budget_counts_before"]["exploration"], 8)
        # 8 个探索后仍可做固定用途 C/V：C01/C02/C03、V01、V02 到第 13 位
        started = list(all_e)
        for slot, model in (("C01", "D0-V3"), ("C02", "F05a-Z"), ("C03", "T0-new"),
                            ("V01", "D0-V3"), ("V02", "F05a-Z")):
            ev = {"started_slots": list(started), **evidence_for(slot, model)}
            reg = protocol.validate_slot(slot, model=model, evidence=ev)
            self.assertTrue(reg["is_new_start"])
            started.append(slot)
            self.assertEqual(reg["budget_counts_before"]["exploration"], 8)
        self.assertEqual(len(started), 13)
        # 全部 13 位已启动后：任何名额非 resume 都拒绝
        for slot, model in list(VALID_MODELS.items())[:8]:
            with self.assertRaises(ProtocolError):
                protocol.validate_slot(slot, model=model,
                                       evidence={"started_slots": started,
                                                 **evidence_for(slot, model)})

    def test_budget_caps_follow_protocol_values(self):
        all_e = ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08"]
        # 探索上限 7（改协议副本）
        p = copy.deepcopy(self.protocol)
        p["budget"]["exploration_max"] = 7
        with self.assertRaises(ProtocolError) as ctx:
            protocol.validate_slot("E08", model="F07a", protocol=p, evidence={
                "started_slots": all_e[:7],
                "triggers": {"E08": {"triggered": True, "model": "F07a"}}})
        self.assertIn("名额已满", str(ctx.exception))
        # 复核上限 2：C01、C02 已启动后 C03 新启动拒绝
        p = copy.deepcopy(self.protocol)
        p["budget"]["confirmation_slots"] = 2
        started = all_e + ["C01", "C02"]
        with self.assertRaises(ProtocolError) as ctx:
            protocol.validate_slot("C03", protocol=p, evidence={"started_slots": started})
        self.assertIn("名额已满", str(ctx.exception))
        # 永久前视上限 1：V01 已启动后 V02 新启动拒绝
        p = copy.deepcopy(self.protocol)
        p["budget"]["permanent_front_slots"] = 1
        started = all_e + ["C01", "C02", "C03", "V01"]
        with self.assertRaises(ProtocolError) as ctx:
            protocol.validate_slot("V02", model="F05a-Z", protocol=p, evidence={
                "started_slots": started, "locks": {"candidate": "F05a-Z"}})
        self.assertIn("名额已满", str(ctx.exception))
        # 总启动上限 12：前面 12 位已启动后 V02（第 13）新启动拒绝
        p = copy.deepcopy(self.protocol)
        p["budget"]["max_full_starts"] = 12
        started = all_e + ["C01", "C02", "C03", "V01"]
        with self.assertRaises(ProtocolError) as ctx:
            protocol.validate_slot("V02", model="F05a-Z", protocol=p, evidence={
                "started_slots": started, "locks": {"candidate": "F05a-Z"}})
        self.assertIn("max_full_starts", str(ctx.exception))

    def test_started_and_resume_consistency(self):
        with self.assertRaises(ProtocolError) as ctx:
            protocol.validate_slot("E01", resume=True)
        self.assertIn("resume=True", str(ctx.exception))
        with self.assertRaises(ProtocolError) as ctx:
            protocol.validate_slot("E01", evidence={"started_slots": ["E01"]})
        self.assertIn("已正式启动", str(ctx.exception))
        reg = protocol.validate_slot("E01", evidence={"started_slots": ["E01"]}, resume=True)
        self.assertFalse(reg["is_new_start"])
        for bad in ("E01", ["E09"], ["E01", "E01"]):
            with self.subTest(started=bad), self.assertRaises(ProtocolError):
                protocol.validate_slot("E01", evidence={"started_slots": bad})
        # 条件名额续训无需重复触发/锁定证据；若提供则仍核对
        ev = {"started_slots": ["E04"]}
        self.assertEqual(protocol.validate_slot("E04", model="F05a-Z", evidence=ev,
                                                resume=True)["model"], "F05a-Z")
        ev_bad = {"started_slots": ["E04"],
                  "triggers": {"E04": {"triggered": True, "model": "F05a-G"}}}
        with self.assertRaises(ProtocolError):
            protocol.validate_slot("E04", model="F05a-Z", evidence=ev_bad, resume=True)
        ev = {"started_slots": ["C02"]}
        self.assertEqual(protocol.validate_slot("C02", model="F05a-Z", evidence=ev,
                                                resume=True)["model"], "F05a-Z")
        with self.assertRaises(ProtocolError):
            protocol.validate_slot("C02", model="F05a-Z",
                                   evidence={"started_slots": ["C02"],
                                             "locks": {"candidate": "F04b"}}, resume=True)

    def test_allow_untriggered_fill_protocol_rejected(self):
        p = copy.deepcopy(self.protocol)
        p["budget"]["allow_untriggered_fill"] = True
        with self.assertRaises(ProtocolError) as ctx:
            protocol.validate_slot("E01", protocol=p)
        self.assertIn("allow_untriggered_fill", str(ctx.exception))
        with self.assertRaises(ProtocolError):
            protocol.validate_slot("E03", model="F01a", protocol=p,
                                   evidence={"triggers": {"E03": True}})

    def test_check_budget_false_allows_eval_identity_only(self):
        started = ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08"]
        reg = protocol.validate_slot("E04", model="F05a-Z", evidence={
            "started_slots": started, "triggers": {"E04": {"triggered": True,
                                                           "model": "F05a-Z"}}},
            check_budget=False)
        self.assertIsNone(reg["is_new_start"])
        with self.assertRaises(ProtocolError):
            protocol.validate_slot("E04", model="F05a-Z", evidence={
                "started_slots": started, "triggers": {"E04": {"triggered": True,
                                                               "model": "F05a-Z"}}})


class DryRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_dry_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cfg_dir = self.tmp / "configs"
        self.run_root = self.tmp / "runs"

    def dry(self, slot, run_id, **kwargs):
        kwargs.setdefault("config_out_dir", self.cfg_dir)
        kwargs.setdefault("run_root", self.run_root)
        return configgen.dry_run(slot, run_id, **kwargs)

    def test_e01_plan_fields_and_eval_matrix(self):
        plan = self.dry("E01", "E01_s1_d0_v3_r01")
        self.assertEqual(plan["mode"], "dry_run")
        self.assertFalse(plan["launched"])
        self.assertFalse(plan["auto_launch"])
        self.assertEqual((plan["slot"], plan["static_id"], plan["run_id"]),
                         ("E01", "E01", "E01_s1_d0_v3_r01"))
        self.assertEqual((plan["seed"], plan["seed_name"]), (S1, "s1"))
        self.assertEqual((plan["model"], plan["family"], plan["treatment"]),
                         ("D0-V3", "ditr_base", "d0_v3"))
        self.assertEqual((plan["train_view"], plan["input_strategy"], plan["conditions"]),
                         ("six", "six_view", []))
        self.assertEqual((plan["stage"], plan["stage_index"]), ("exploration", 1))
        self.assertTrue(plan["is_new_start"])
        self.assertFalse(plan["resume"])
        # 物理卡 / 静态端口 / 环境
        self.assertEqual(plan["physical_gpus"], ["0"])
        self.assertEqual(plan["logical_gpus"], [0])
        self.assertEqual(plan["cuda_visible_devices"], "0")
        self.assertEqual(plan["nproc_per_node"], 1)
        self.assertEqual(plan["endpoint"]["mode"], "static")
        self.assertEqual(plan["endpoint"]["master_addr"], "127.0.0.1")
        self.assertEqual(plan["endpoint"]["master_port"], 29531)
        self.assertFalse(plan["endpoint"]["shared_by_ranks"])
        self.assertEqual((plan["master_addr"], plan["master_port"]), ("127.0.0.1", 29531))
        self.assertEqual(plan["env"]["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(plan["env"]["OMP_NUM_THREADS"], "1")
        self.assertEqual(plan["env"]["MKL_NUM_THREADS"], "1")
        self.assertEqual(plan["env"]["OPENBLAS_NUM_THREADS"], "1")
        self.assertEqual(plan["env"]["HF_HUB_OFFLINE"], "1")
        self.assertEqual(plan["env"]["NO_ALBUMENTATIONS_UPDATE"], "1")
        self.assertEqual(plan["cwd"], str(ROOT.resolve()))
        # 真实训练命令
        cmd = plan["command"]
        self.assertEqual(cmd[0], "torchrun")
        self.assertIn("--nnodes=1", cmd)
        self.assertIn("--node_rank=0", cmd)
        self.assertIn("--nproc_per_node=1", cmd)
        self.assertIn("--master_addr=127.0.0.1", cmd)
        self.assertIn("--master_port=29531", cmd)
        self.assertNotIn("--standalone", cmd)
        self.assertNotIn("--treatment", cmd)
        self.assertNotIn("--resume", cmd)
        self.assertIn("experiments/fusion/_ditr_base/train.py", cmd)
        i = cmd.index("--paths")
        self.assertEqual(cmd[i + 1], "configs/paths.local.json")
        i = cmd.index("--config")
        self.assertEqual(Path(cmd[i + 1]).resolve(), Path(plan["config_path"]).resolve())
        self.assertTrue(plan["config_path"].startswith(str(self.cfg_dir.resolve())))
        i = cmd.index("--out")
        self.assertEqual(Path(cmd[i + 1]).resolve(), Path(plan["run_dir"]).resolve())
        self.assertEqual(plan["run_dir"], str((self.run_root / "E01_s1_d0_v3_r01").resolve()))
        self.assertIn("CUDA_VISIBLE_DEVICES=0", plan["shell"])
        self.assertIn("torchrun", plan["shell"])
        self.assertIn("--master_port=29531", plan["command_line"])
        self.assertTrue(Path(plan["config_path"]).is_file())
        # 输出目录
        outdirs = plan["output_dirs"]
        self.assertEqual(outdirs["train_out"], plan["run_dir"])
        self.assertEqual(outdirs["model_dir"], str(Path(plan["run_dir"]) / "model"))
        self.assertEqual(outdirs["eval_root"], str(Path(plan["run_dir"]) / "eval"))
        self.assertEqual(outdirs["weights"]["last"],
                         str(Path(plan["run_dir"]) / "model" / "model_last.pth"))
        self.assertEqual(outdirs["weights"]["best"],
                         str(Path(plan["run_dir"]) / "model" / "model_best.pth"))
        self.assertEqual(outdirs["weights"]["resume"],
                         str(Path(plan["run_dir"]) / "model" / "model_resume.pth"))
        # dry-run 不创建训练/评测目录
        self.assertFalse(Path(plan["run_dir"]).exists())
        self.assertFalse(self.run_root.exists())
        # 评测矩阵：last/tta1 三条件 -> best/tta1 三条件 -> last/tta10 三条件
        labels = [item["label"] for item in plan["eval_plans"]]
        self.assertEqual(plan["eval_count"], 9)
        self.assertEqual(labels, [
            "last/tta1/clean/main", "last/tta1/only_front/main", "last/tta1/none/main",
            "best/tta1/clean/main", "best/tta1/only_front/main", "best/tta1/none/main",
            "last/tta10/clean/main", "last/tta10/only_front/main", "last/tta10/none/main",
        ])
        eval_root = str(Path(plan["run_dir"]) / "eval")
        self.assertEqual(plan["eval_output_root"], eval_root)
        for item in plan["eval_plans"]:
            role, tta, condition, head = item["role"], item["tta"], item["condition"], item["head"]
            with self.subTest(label=item["label"]):
                self.assertEqual(head, "main")
                self.assertEqual(item["out_root"], eval_root)
                self.assertEqual(item["output_dir"],
                                 str(Path(eval_root) / role / f"tta{tta}" / condition / head))
                self.assertEqual(item["weight"], str(Path(plan["run_dir"]) / "model" /
                                                      f"model_{role}.pth"))
                self.assertEqual(item["weight_arg"], item["weight"].replace(
                    str(ROOT.resolve()) + os.sep, "").replace(os.sep, "/")
                    if item["weight"].startswith(str(ROOT.resolve())) else item["weight"])
                ec = item["command"]
                self.assertEqual(ec[0], "python")
                self.assertIn("experiments/fusion/_ditr_base/evaluate.py", ec)
                self.assertNotIn("--treatment", ec)
                self.assertNotIn("--head", ec)
                self.assertEqual(ec[ec.index("--weight-role") + 1], role)
                self.assertEqual(ec[ec.index("--tta") + 1], str(tta))
                self.assertEqual(ec[ec.index("--condition") + 1], condition)
                self.assertEqual(ec[ec.index("--out") + 1], eval_root)
                self.assertEqual(ec[ec.index("--gpu") + 1], "0")
                self.assertEqual(Path(ec[ec.index("--weight") + 1]).resolve(),
                                 Path(item["weight"]).resolve())
                self.assertEqual(Path(ec[ec.index("--config") + 1]).resolve(),
                                 Path(plan["config_path"]).resolve())
                self.assertEqual(item["env"]["CUDA_VISIBLE_DEVICES"], "0")
        # plan 可 JSON 序列化；effective_config 与落盘一致
        json.dumps(plan, ensure_ascii=False)
        self.assertEqual(json.loads(json.dumps(plan))["eval_count"], 9)
        self.assertEqual(plan["effective_config"],
                         json.loads(Path(plan["config_path"]).read_text(encoding="utf-8")))
        self.assertEqual(plan["protocol_hash"], plan["effective_config"]["v3"]["protocol_hash"])

    def test_two_independent_tasks_disjoint(self):
        p1 = self.dry("E01", "E01_s1_d0_v3_r01")
        p2 = self.dry("E02", "E02_s1_f05a_v3_r01")
        self.assertEqual((p1["physical_gpus"], p1["master_port"]), (["0"], 29531))
        self.assertEqual((p2["physical_gpus"], p2["endpoint"]["master_port"],
                          p2["master_port"]), (["1"], 29532, 29532))
        self.assertEqual(p2["env"]["CUDA_VISIBLE_DEVICES"], "1")
        self.assertTrue(p2["command_line"].startswith("torchrun"))
        self.assertIn("experiments/fusion/point_independent_correction/train.py", p2["command"])
        self.assertNotIn("--treatment", p2["command"])
        self.assertFalse(p2["endpoint"]["shared_by_ranks"])
        self.assertNotEqual(p1["run_dir"], p2["run_dir"])
        self.assertNotEqual(p1["config_path"], p2["config_path"])
        self.assertTrue(configgen.validate_launch_set([p1, p2]))
        # 同卡冲突
        p2_same = self.dry("E02", "E02_s1_f05a_v3_samecard", gpu=0)
        self.assertEqual(p2_same["physical_gpus"], ["0"])
        with self.assertRaises(ProtocolError) as ctx:
            configgen.validate_launch_set([p1, p2_same])
        self.assertIn("物理卡", str(ctx.exception))
        # 端点冲突（不同卡但强制同端口）
        p2_port = self.dry("E02", "E02_s1_f05a_v3_sameport", gpu=1, port=29531)
        self.assertEqual(p2_port["physical_gpus"], ["1"])
        self.assertEqual(p2_port["master_port"], 29531)
        with self.assertRaises(ProtocolError) as ctx:
            configgen.validate_launch_set([p1, p2_port])
        self.assertIn("静态端点", str(ctx.exception))
        # 同 run_id 不同名额 -> 配置/输出路径冲突
        p3 = self.dry("E02", "SHARED_RUN_ID", gpu=1)
        p4 = self.dry("E01", "SHARED_RUN_ID", gpu=0, config_out_dir=self.tmp / "configs2")
        with self.assertRaises(ProtocolError) as ctx:
            configgen.validate_launch_set([p4, p3])
        self.assertIn("冲突", str(ctx.exception))
        with self.assertRaises(ProtocolError):
            configgen.validate_launch_set([{"mode": "train"}])

    def test_f05a_eval_heads_and_locked_tta10(self):
        p = self.dry("E02", "E02_s1_f05a_v3_r01")
        labels = [item["label"] for item in p["eval_plans"]]
        self.assertEqual(labels, [
            "last/tta1/clean/fused", "last/tta1/only_front/fused", "last/tta1/none/fused",
            "best/tta1/clean/fused", "best/tta1/only_front/fused", "best/tta1/none/fused",
        ])
        for item in p["eval_plans"]:
            self.assertIn("--head", item["command"])
            self.assertEqual(item["command"][item["command"].index("--head") + 1], "fused")
            self.assertEqual(item["head"], "fused")
            self.assertIn(item["command"][item["command"].index("--weight-role") + 1],
                          ("last", "best"))
            self.assertIn("--tta", item["command"])
        # 锁定候选 s1：F05a-V3 只在 E02 登记 -> 自动补 last/tta10
        locked = {"locks": {"candidate": {"model": "F05a-V3", "confirmed": True}}}
        p = self.dry("E02", "E02_s1_f05a_v3_locked_r01", evidence=locked)
        labels = [item["label"] for item in p["eval_plans"]]
        self.assertEqual(len(labels), 9)
        self.assertEqual(labels[6:], ["last/tta10/clean/fused", "last/tta10/only_front/fused",
                                      "last/tta10/none/fused"])
        for item in p["eval_plans"][6:]:
            self.assertEqual(item["role"], "last")
            self.assertEqual(item["weight"], str(Path(p["run_dir"]) / "model" / "model_last.pth"))
            self.assertEqual(item["command"][item["command"].index("--weight-role") + 1], "last")
            self.assertEqual(item["command"][item["command"].index("--tta") + 1], "10")
            self.assertEqual(item["command"][item["command"].index("--head") + 1], "fused")
        # 锁定其它模型不应给 E02 补 tta10
        p = self.dry("E02", "E02_s1_f05a_v3_notlocked_r01",
                     evidence={"locks": {"candidate": {"model": "F01a", "confirmed": True}}})
        self.assertEqual(p["eval_count"], 6)
        # F05a 评测器一次前向同时写三头；dry-run 每个 role/tta/condition 只列一条 fused 主命令，
        # 不按辅助头重复调度（否则会重复跑同一评测并覆盖/冲突）。
        p = self.dry("E02", "E02_s1_f05a_v3_unique_r01")
        labels = [item["label"] for item in p["eval_plans"]]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(len(labels), 6)
        self.assertTrue(all(label.endswith("/fused") for label in labels))
        self.assertTrue(all(item["head"] == "fused" for item in p["eval_plans"]))
        self.assertEqual(p["effective_config"]["v3"]["eval"]["heads"],
                         ["fused", "point_head", "closed_vision"])
        self.assertEqual(p["effective_config"]["v3"]["eval"]["auxiliary_heads"],
                         ["point_head", "closed_vision"])

    def test_e04_variants_plan(self):
        ev = evidence_for("E04", "F04b")
        p = self.dry("E04", "E04_s1_f04b_r01", model="F04b", evidence=ev)
        cmd = p["command"]
        self.assertIn("--treatment", cmd)
        self.assertEqual(cmd[cmd.index("--treatment") + 1], "coarse_semantic_fine_detail")
        self.assertIn("experiments/fusion/scale_division/train.py", cmd)
        self.assertEqual(p["input_strategy"], "six_view")
        labels = [item["label"] for item in p["eval_plans"]]
        self.assertEqual(len(labels), 6)
        self.assertEqual(labels[0], "last/tta1/clean/main")
        for item in p["eval_plans"]:
            self.assertIn("experiments/fusion/scale_division/evaluate.py", item["command"])
            self.assertEqual(item["command"][item["command"].index("--treatment") + 1],
                             "coarse_semantic_fine_detail")
            self.assertIn("--condition", item["command"])
            self.assertNotIn("--head", item["command"])
        # F05a-Z: A 族无 --treatment；条件在配置里
        p = self.dry("E04", "E04_s1_f05az_r01", model="F05a-Z",
                     evidence=evidence_for("E04", "F05a-Z"))
        self.assertNotIn("--treatment", p["command"])
        self.assertIn("experiments/fusion/point_independent_correction/train.py", p["command"])
        self.assertEqual(p["effective_config"]["v3"]["conditions"], ["F05a-Z"])
        for item in p["eval_plans"]:
            self.assertIn("--head", item["command"])
            self.assertNotIn("--treatment", item["command"])
        # 锁定候选 F05a-Z 在 E04 唯一登记 -> 补 tta10
        p = self.dry("E04", "E04_s1_f05az_locked_r01", model="F05a-Z", evidence={
            "triggers": {"E04": {"triggered": True, "model": "F05a-Z"}},
            "locks": {"candidate": {"model": "F05a-Z", "confirmed": True}}})
        self.assertEqual(p["eval_count"], 9)
        self.assertEqual(p["eval_plans"][6]["label"], "last/tta10/clean/fused")
        # E03 F01a 带 treatment
        p = self.dry("E03", "E03_s1_f01a_r01", evidence=evidence_for("E03", "F01a"))
        self.assertEqual(p["command"][p["command"].index("--treatment") + 1],
                         "masked_max_valid_rows")
        self.assertEqual(p["eval_count"], 6)
        for item in p["eval_plans"]:
            self.assertEqual(item["command"][item["command"].index("--treatment") + 1],
                             "masked_max_valid_rows")

    def test_c03_t0_new_plan(self):
        p = self.dry("C03", "C03_s1_t0_new_r01")
        self.assertEqual((p["model"], p["family"], p["seed"], p["train_view"],
                          p["input_strategy"]), ("T0-new", "ptv3_base", S1, "none", "point_only"))
        self.assertEqual(p["nproc_per_node"], 1)
        self.assertEqual(p["physical_gpus"], ["0"])
        self.assertEqual(p["endpoint"]["mode"], "single_process")
        self.assertIsNone(p["master_addr"])
        self.assertIsNone(p["master_port"])
        self.assertFalse(p["endpoint"]["shared_by_ranks"])
        cmd = p["command"]
        self.assertEqual(cmd[0], "python")
        self.assertIn("experiments/point/_ptv3_base/train.py", cmd)
        self.assertNotIn("torchrun", cmd)
        self.assertNotIn("--master_port", cmd)
        self.assertEqual(cmd[cmd.index("--gpu") + 1], "0")
        self.assertEqual(Path(cmd[cmd.index("--config") + 1]).resolve(),
                         Path(p["config_path"]).resolve())
        self.assertEqual(p["env"]["CUDA_VISIBLE_DEVICES"], "0")
        labels = [item["label"] for item in p["eval_plans"]]
        self.assertEqual(labels, ["last/tta1/none/main", "best/tta1/none/main",
                                  "last/tta10/none/main"])
        for item, role, tta in zip(p["eval_plans"], ("last", "best", "last"), (1, 1, 10)):
            ec = item["command"]
            self.assertEqual(ec[0], "python")
            self.assertIn("experiments/point/_ptv3_base/evaluate.py", ec)
            self.assertEqual(ec[ec.index("--weight-role") + 1], role)
            self.assertEqual(ec[ec.index("--tta") + 1], str(tta))
            self.assertEqual(ec[ec.index("--out") + 1], p["eval_output_root"])
            self.assertEqual(ec[ec.index("--gpu") + 1], "0")
            self.assertNotIn("--condition", ec)
            self.assertNotIn("--head", ec)
            self.assertNotIn("--treatment", ec)
            self.assertEqual(item["weight"], str(Path(p["run_dir"]) / "model" /
                                                  f"model_{role}.pth"))
            self.assertEqual(item["head"], "main")
            self.assertEqual(item["condition"], "none")
        # 评测换卡
        p2 = self.dry("C03", "C03_s1_t0_new_evalgpu_r01", eval_gpu=1)
        self.assertEqual(p2["physical_gpus"], ["0"])
        self.assertEqual(p2["eval_plans"][0]["gpu"], "1")
        self.assertEqual(p2["eval_plans"][0]["env"]["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(p2["eval_plans"][0]["command"][
            p2["eval_plans"][0]["command"].index("--gpu") + 1], "1")
        # 纯点不能双卡、不能传 --port
        with self.assertRaises(ProtocolError):
            self.dry("C03", "C03_s1_t0_new_2card", nproc=2)
        with self.assertRaises(ProtocolError):
            self.dry("C03", "C03_s1_t0_new_port", port=29531)

    def test_v01_v02_front_plans(self):
        v01 = self.dry("V01", "V01_s1_d0_front_r01")
        self.assertEqual((v01["train_view"], v01["input_strategy"], v01["physical_gpus"],
                          v01["master_port"]), ("only_front", "only_front", ["0"], 29531))
        self.assertEqual([item["label"] for item in v01["eval_plans"]], [
            "last/tta1/only_front/main", "last/tta1/none/main",
            "best/tta1/only_front/main", "best/tta1/none/main",
            "last/tta10/only_front/main",
        ])
        self.assertEqual([item["command"][item["command"].index("--condition") + 1]
                          for item in v01["eval_plans"]],
                         ["only_front", "none", "only_front", "none", "only_front"])
        v02 = self.dry("V02", "V02_s1_f04b_front_r01", model="F04b",
                       evidence=evidence_for("V02", "F04b"))
        self.assertEqual((v02["model"], v02["treatment"], v02["train_view"],
                          v02["input_strategy"], v02["physical_gpus"], v02["master_port"]),
                         ("F04b", "coarse_semantic_fine_detail", "only_front", "only_front",
                          ["1"], 29532))
        self.assertIn("--treatment", v02["command"])
        self.assertEqual(v02["command"][v02["command"].index("--treatment") + 1],
                         "coarse_semantic_fine_detail")
        self.assertEqual([item["label"] for item in v02["eval_plans"]], [
            "last/tta1/only_front/main", "last/tta1/none/main",
            "best/tta1/only_front/main", "best/tta1/none/main",
            "last/tta10/only_front/main",
        ])
        for item in v02["eval_plans"]:
            self.assertEqual(item["command"][item["command"].index("--treatment") + 1],
                             "coarse_semantic_fine_detail")
        v02_f05 = self.dry("V02", "V02_s1_f05az_front_r01", model="F05a-Z",
                           evidence=evidence_for("V02", "F05a-Z"))
        self.assertEqual(v02_f05["effective_config"]["v3"]["conditions"], ["F05a-Z"])
        self.assertNotIn("--treatment", v02_f05["command"])
        self.assertEqual([item["label"] for item in v02_f05["eval_plans"]], [
            "last/tta1/only_front/fused", "last/tta1/none/fused",
            "best/tta1/only_front/fused", "best/tta1/none/fused",
            "last/tta10/only_front/fused",
        ])

    def test_nproc2_two_card_shared_endpoint(self):
        rid = "E01_s1_d0_v3_2card_r01"
        plan = self.dry("E01", rid, nproc=2)
        self.assertEqual(plan["physical_gpus"], ["0", "1"])
        self.assertEqual(plan["logical_gpus"], [0, 1])
        self.assertEqual(plan["cuda_visible_devices"], "0,1")
        self.assertEqual(plan["env"]["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(plan["nproc_per_node"], 2)
        self.assertEqual(plan["endpoint"]["master_addr"], "127.0.0.1")
        self.assertEqual(plan["endpoint"]["master_port"], 29531)
        self.assertTrue(plan["endpoint"]["shared_by_ranks"])
        self.assertEqual(plan["layout"]["allocation"], "2x6=12")
        cmd = plan["command"]
        self.assertIn("--nproc_per_node=2", cmd)
        self.assertIn("--master_addr=127.0.0.1", cmd)
        self.assertIn("--master_port=29531", cmd)
        self.assertNotIn("--standalone", cmd)
        self.assertNotIn("--gpu", cmd)
        self.assertEqual(cmd.count("--master_port=29531"), 1)  # 单个 torchrun 端点，两 rank 共用
        cfg = plan["effective_config"]
        self.assertEqual((cfg["protocol"]["batch_size"], cfg["protocol"]["gpus"],
                          cfg["protocol"]["global_batch_size"]), (6, 2, 12))
        self.assertEqual(cfg["v3"]["layout"]["world_size"], 2)
        self.assertEqual(cfg["v3"]["layout"]["per_gpu_batch"], 6)
        self.assertTrue(configgen.validate_launch_set([plan]))
        # 双卡任务与任何其它 GPU 任务互斥
        other = self.dry("C01", "C01_s2_d0_v3_r01")
        with self.assertRaises(ProtocolError) as ctx:
            configgen.validate_launch_set([plan, other])
        self.assertIn("物理卡", str(ctx.exception))
        # 显式换静态端口（仍共享）
        plan2 = self.dry("E01", "E01_s1_d0_v3_2card_p2_r01", nproc=2, port=29532)
        self.assertEqual(plan2["endpoint"]["master_port"], 29532)
        self.assertTrue(plan2["endpoint"]["shared_by_ranks"])
        with self.assertRaises(ProtocolError):
            self.dry("E01", "E01_s1_d0_v3_bad2", nproc=2, gpu=0)
        # E02 也支持 2×6（融合回退）
        e02 = self.dry("E02", "E02_s1_f05a_v3_2card_r01", nproc=2)
        self.assertEqual(e02["effective_config"]["protocol"]["batch_size"], 6)
        self.assertEqual(e02["physical_gpus"], ["0", "1"])
        self.assertTrue(e02["endpoint"]["shared_by_ranks"])

    def test_invalid_gpu_port_and_eval_filters(self):
        for bad_gpu in (2, -1, "2", "x", True):
            with self.subTest(gpu=bad_gpu), self.assertRaises(ProtocolError):
                self.dry("E01", "E01_bad_gpu", gpu=bad_gpu)
        for bad_port in (29533, 0, "abc", True):
            with self.subTest(port=bad_port), self.assertRaises(ProtocolError):
                self.dry("E01", "E01_bad_port", port=bad_port)
        with self.assertRaises(ProtocolError):
            self.dry("E01", "E01_bad_evalgpu", eval_gpu=5)
        p = self.dry("E01", "E01_eval_last_only_r01", eval_roles=["last"])
        self.assertEqual(p["eval_count"], 6)
        self.assertEqual([item["role"] for item in p["eval_plans"]],
                         ["last"] * 6)
        p = self.dry("E01", "E01_eval_best_only_r01", eval_roles=["best"])
        self.assertEqual([item["label"] for item in p["eval_plans"]],
                         ["best/tta1/clean/main", "best/tta1/only_front/main",
                          "best/tta1/none/main"])
        p = self.dry("E01", "E01_eval_none_r01", eval_roles=[])
        self.assertEqual((p["eval_count"], p["eval_plans"]), (0, []))
        p = self.dry("E01", "E01_eval_tta1_r01", eval_ttas=[1])
        self.assertEqual(p["eval_count"], 6)
        self.assertFalse(any(item["tta"] == 10 for item in p["eval_plans"]))
        p = self.dry("E01", "E01_eval_tta10_r01", eval_ttas=[10])
        self.assertEqual([item["label"] for item in p["eval_plans"]],
                         ["last/tta10/clean/main", "last/tta10/only_front/main",
                          "last/tta10/none/main"])
        with self.assertRaises(ProtocolError):
            configgen.eval_matrix(protocol.validate_slot("E01"), roles=["middle"])
        with self.assertRaises(ProtocolError):
            configgen.eval_matrix(protocol.validate_slot("E01"), ttas=[5])
        with self.assertRaises(ProtocolError):
            self.dry("E01", "E01_bad_evalrole", eval_roles=["middle"])

    def test_resume_plan_and_no_run_dirs_created(self):
        fresh = self.dry("E01", "E01_s1_d0_v3_r01")
        resumed = self.dry("E01", "E01_s1_d0_v3_r01", evidence={"started_slots": ["E01"]},
                           resume=True)
        self.assertTrue(resumed["resume"])
        self.assertFalse(resumed["is_new_start"])
        self.assertEqual(resumed["command"][-1], "--resume")
        self.assertEqual(resumed["protocol_hash"], fresh["protocol_hash"])
        self.assertEqual(resumed["eval_count"], fresh["eval_count"])
        self.assertEqual(resumed["run_dir"], fresh["run_dir"])
        with self.assertRaises(ProtocolError) as ctx:
            self.dry("E01", "E01_s1_d0_v3_r01", evidence={"started_slots": ["E01"]})
        self.assertIn("已正式启动", str(ctx.exception))
        with self.assertRaises(ProtocolError):
            self.dry("E01", "E01_s1_d0_v3_r01", resume=True)
        # 条件名额续训：无需重复触发；命令带 --resume
        resumed = self.dry("E04", "E04_s1_f05az_r01", model="F05a-Z",
                           evidence={"started_slots": ["E04"]}, resume=True)
        self.assertTrue(resumed["resume"])
        self.assertIn("--resume", resumed["command"])
        self.assertNotIn("--treatment", resumed["command"])
        # 所有 dry-run 都不得创建训练/评测目录
        self.assertFalse(self.run_root.exists())
        # eval only 身份检查（check_budget=False）可行
        p = self.dry("E04", "E04_s1_f05az_eval_r01", model="F05a-Z",
                     evidence={"triggers": {"E04": {"triggered": True, "model": "F05a-Z"}}},
                     check_budget=False)
        self.assertIsNone(p["is_new_start"])
        self.assertEqual(p["eval_count"], 6)
        self.assertFalse(self.run_root.exists())

    def test_eval_identity_helpers(self):
        reg = protocol.validate_slot("E01")
        checked = protocol.validate_eval_request(reg, role="last", tta=1, condition="clean")
        self.assertEqual(checked, {"role": "last", "tta": 1, "condition": "clean",
                                   "weight": "model/model_last.pth"})
        self.assertEqual(protocol.validate_eval_request(reg, role="last", tta=10,
                                                        condition="none")["tta"], 10)
        with self.assertRaises(ProtocolError):
            protocol.validate_eval_request(reg, role="best", tta=10, condition="clean")
        with self.assertRaises(ProtocolError):
            protocol.validate_eval_request(reg, role="last", tta=5, condition="clean")
        reg_front = protocol.validate_slot("V01")
        with self.assertRaises(ProtocolError):
            protocol.validate_eval_request(reg_front, role="last", tta=1, condition="clean")
        self.assertEqual(protocol.validate_eval_request(reg_front, role="last", tta=10,
                                                        condition="only_front")["condition"],
                         "only_front")
        with self.assertRaises(ProtocolError):
            protocol.validate_eval_request(reg_front, role="last", tta=10, condition="none")
        reg_t0 = protocol.validate_slot("C03")
        with self.assertRaises(ProtocolError):
            protocol.validate_eval_request(reg_t0, role="last", tta=1, condition="clean")
        self.assertEqual(protocol.validate_eval_request(reg_t0, role="last", tta=1,
                                                        condition="none")["condition"], "none")
        run = Path("/tmp/v3_run")
        self.assertEqual(protocol.weight_path(run, "last"), run / "model" / "model_last.pth")
        self.assertEqual(protocol.weight_path(run, "best"), run / "model" / "model_best.pth")
        with self.assertRaises(ProtocolError):
            protocol.weight_path(run, "resume")
        self.assertEqual(protocol.eval_output_dir(run, "best", 1, "clean", "fused"),
                         run / "eval" / "best" / "tta1" / "clean" / "fused")
        self.assertEqual(protocol.eval_output_dir(run, "last", 10, "only_front", "main"),
                         run / "eval" / "last" / "tta10" / "only_front" / "main")
        with self.assertRaises(ProtocolError):
            protocol.eval_output_dir(run, "last", 5, "clean", "main")

    def test_ttA10_locked_candidate_inference(self):
        # E06/PI 在 E06/E07 均登记 -> 仅凭模型无法唯一确定，默认不列 tta10
        ev = evidence_for("E06", "PI")
        p = self.dry("E06", "E06_s1_pi_r01", model="PI", evidence=ev)
        self.assertEqual(p["eval_count"], 6)
        self.assertFalse(any(item["tta"] == 10 for item in p["eval_plans"]))
        # s1_slot 明确指向 E06 -> 补 tta10
        ev = evidence_for("E06", "PI")
        ev["locks"] = {"candidate": {"model": "PI", "confirmed": True, "s1_slot": "E06"}}
        p = self.dry("E06", "E06_s1_pi_slotlock_r01", model="PI", evidence=ev)
        self.assertEqual(p["eval_count"], 9)
        self.assertEqual(p["eval_plans"][6]["label"], "last/tta10/clean/fused")
        # s1_run_id 匹配/不匹配
        ev = evidence_for("E06", "PI")
        ev["locks"] = {"candidate": {"model": "PI", "confirmed": True,
                                     "s1_run_id": "E06_s1_pi_runlock_r01"}}
        p = self.dry("E06", "E06_s1_pi_runlock_r01", model="PI", evidence=ev)
        self.assertEqual(p["eval_count"], 9)
        ev["locks"]["candidate"]["s1_run_id"] = "other_run"
        p = self.dry("E06", "E06_s1_pi_runlock_miss_r01", model="PI", evidence=ev)
        self.assertEqual(p["eval_count"], 6)
        # E05 C0 在 E05/E07 均登记 -> 需 s1_slot 明确指向 E05
        ev = evidence_for("E05", "C0")
        ev["locks"] = {"candidate": {"model": "C0", "confirmed": True, "s1_slot": "E05"}}
        p = self.dry("E05", "E05_s1_c0_locked_r01", model="C0", evidence=ev)
        self.assertEqual(p["eval_count"], 9)
        # C02/V02 固定补 tta10（即使不靠模型推断）
        ev = evidence_for("C02", "F01a")
        p = self.dry("C02", "C02_s2_f01a_r01", model="F01a", evidence=ev)
        self.assertEqual((p["eval_count"], p["eval_plans"][-1]["label"]),
                         (9, "last/tta10/none/main"))
        self.assertEqual(p["eval_plans"][6]["label"], "last/tta10/clean/main")
        self.assertEqual(p["seed"], S2)


class CLITests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="v3_cli_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cfg_dir = self.tmp / "configs"
        self.run_root = self.tmp / "runs"
        self.env = dict(os.environ)
        self.env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
        self.old_hashes = {rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}

    def cli(self, *args, timeout=120):
        return subprocess.run(
            [sys.executable, "-B", "-m", "experiments.v3.configgen", *args],
            cwd=str(ROOT), env=self.env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout)

    def test_check_list_show(self):
        result = self.cli("check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("自检通过", result.stdout)
        self.assertIn("E01", result.stdout)
        self.assertIn("protocol_json_sha256=", result.stdout)
        result = self.cli("list")
        self.assertEqual(result.returncode, 0, result.stderr)
        for slot in protocol.FORMAL_SLOTS:
            self.assertIn(slot, result.stdout)
        result = self.cli("show", "--slot", "E04")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["slot"], "E04")
        self.assertTrue(payload["requires_trigger"])
        self.assertEqual([item["model"] for item in payload["options"]],
                         ["F05a-Z", "F05a-G", "F04b"])
        result = self.cli("show", "--slot", "E09")
        self.assertNotEqual(result.returncode, 0)

    def test_generate_and_dry_run_json(self):
        rid = "E01_s1_d0_v3_r01"
        result = self.cli("generate", "--slot", "E01", "--run-id", rid,
                          "--out-dir", str(self.cfg_dir))
        self.assertEqual(result.returncode, 0, result.stderr)
        path = self.cfg_dir / f"{rid}.json"
        self.assertTrue(path.is_file())
        # Windows 临时目录可能含 8.3 短名（如 ZHAIZE~1）；CLI 返回 resolve() 后的规范路径。
        self.assertIn(str(path.resolve()), result.stdout)
        self.assertIn("protocol_hash=", result.stdout)
        config = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(protocol.is_v3_enabled(config))
        self.assertEqual(config["v3"]["model"], "D0-V3")
        # 重复生成幂等
        again = self.cli("generate", "--slot", "E01", "--run-id", rid,
                         "--out-dir", str(self.cfg_dir))
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(path.read_text(encoding="utf-8"), configgen.render_config(config))
        # dry-run JSON（E02）
        result = self.cli("dry-run", "--slot", "E02", "--run-id", "E02_s1_f05a_v3_r01",
                          "--config-out-dir", str(self.cfg_dir),
                          "--run-root", str(self.run_root), "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["mode"], "dry_run")
        self.assertFalse(plan["launched"])
        self.assertEqual(plan["slot"], "E02")
        self.assertEqual(plan["model"], "F05a-V3")
        self.assertEqual(plan["physical_gpus"], ["1"])
        self.assertEqual(plan["master_port"], 29532)
        self.assertEqual(plan["eval_count"], 6)
        self.assertEqual(plan["eval_plans"][0]["label"], "last/tta1/clean/fused")
        self.assertTrue((self.cfg_dir / "E02_s1_f05a_v3_r01.json").is_file())
        self.assertFalse(self.run_root.exists())
        self.assertFalse((Path(plan["run_dir"])).exists())
        # dry-run 人类可读输出
        result = self.cli("dry-run", "--slot", "E01", "--run-id", "E01_s1_d0_v3_human_r01",
                          "--config-out-dir", str(self.cfg_dir),
                          "--run-root", str(self.run_root))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("dry-run", result.stdout)
        self.assertIn("29531", result.stdout)
        self.assertIn("--weight-role best", result.stdout)
        self.assertIn("last/tta10/clean/main", result.stdout)
        self.assertIn("eval", result.stdout)
        self.assertFalse(self.run_root.exists())
        self.assertEqual({rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}, self.old_hashes)

    def test_cli_conditional_and_lock_flags(self):
        # E03 无触发 -> 非零退出且提示未触发
        result = self.cli("generate", "--slot", "E03", "--run-id", "E03_s1_f01a_r01",
                          "--out-dir", str(self.cfg_dir))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("未触发", result.stderr)
        self.assertFalse((self.cfg_dir / "E03_s1_f01a_r01.json").exists())
        result = self.cli("generate", "--slot", "E03", "--run-id", "E03_s1_f01a_r01",
                          "--out-dir", str(self.cfg_dir), "--trigger", "E03")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.cfg_dir / "E03_s1_f01a_r01.json").is_file())
        # E04 F05a-Z 需要带模型的触发
        result = self.cli("dry-run", "--slot", "E04", "--run-id", "E04_s1_f05az_r01",
                          "--model", "F05a-Z", "--config-out-dir", str(self.cfg_dir),
                          "--run-root", str(self.run_root), "--json")
        self.assertNotEqual(result.returncode, 0)
        result = self.cli("dry-run", "--slot", "E04", "--run-id", "E04_s1_f05az_r01",
                          "--model", "F05a-Z", "--trigger", "E04=F05a-Z",
                          "--config-out-dir", str(self.cfg_dir),
                          "--run-root", str(self.run_root), "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["model"], "F05a-Z")
        self.assertEqual(plan["effective_config"]["v3"]["conditions"], ["F05a-Z"])
        self.assertEqual(plan["eval_count"], 6)
        # 证据文件：锁定候选 + 触发 -> tta10 也列出
        evidence = self.tmp / "evidence.json"
        evidence.write_text(json.dumps({
            "triggers": {"E04": {"triggered": True, "model": "F05a-Z"}},
            "locks": {"candidate": {"model": "F05a-Z", "confirmed": True}},
        }), encoding="utf-8")
        result = self.cli("dry-run", "--slot", "E04", "--run-id", "E04_s1_f05az_locked_r01",
                          "--model", "F05a-Z", "--evidence", str(evidence),
                          "--config-out-dir", str(self.cfg_dir),
                          "--run-root", str(self.run_root), "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["eval_count"], 9)
        self.assertEqual(plan["eval_plans"][6]["label"], "last/tta10/clean/fused")
        # C02 需要 lock-model；s2 自动
        result = self.cli("generate", "--slot", "C02", "--run-id", "C02_s2_f05az_r01",
                          "--model", "F05a-Z", "--out-dir", str(self.cfg_dir))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("锁定", result.stderr)
        result = self.cli("generate", "--slot", "C02", "--run-id", "C02_s2_f05az_r01",
                          "--model", "F05a-Z", "--lock-model", "F05a-Z",
                          "--out-dir", str(self.cfg_dir))
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads((self.cfg_dir / "C02_s2_f05az_r01.json").read_text(encoding="utf-8"))
        self.assertEqual((config["v3"]["seed"], config["v3"]["seed_name"]), (S2, "s2"))

    def test_cli_rejections(self):
        cases = [
            (["generate", "--slot", "E09", "--run-id", "E09_x"], "第九次"),
            (["generate", "--slot", "E01", "--run-id", "E01_wrong_seed",
              "--seed", "24549501"], "只允许 s1"),
            (["generate", "--slot", "E01", "--run-id", "E01_wrong_model",
              "--model", "F05a-V3"], "不允许模型"),
            (["generate", "--slot", "E03", "--run-id", "E03_wrong_treatment",
              "--treatment", "four_layer", "--trigger", "E03"], "treatment"),
            (["generate", "--slot", "E01", "--run-id", "E01_wrong_view",
              "--train-view", "only_front"], "train_view"),
            (["generate", "--slot", "V01", "--run-id", "V01_wrong_input",
              "--input-strategy", "six_view"], "input_strategy"),
            (["generate", "--slot", "E01", "--run-id", "../escape"], "run_id"),
            (["generate", "--slot", "E01", "--run-id", "E01_c04", "--closed-slots", "E01"],
             "不得回填"),
            (["dry-run", "--slot", "E01", "--run-id", "E01_bad_port", "--port", "29533"],
             "静态端口"),
            (["dry-run", "--slot", "E01", "--run-id", "E01_bad_gpu", "--gpu", "2"],
             "物理卡"),
            (["dry-run", "--slot", "C03", "--run-id", "C03_port", "--port", "29531"],
             "纯点"),
            (["dry-run", "--slot", "E01", "--run-id", "E01_bad_role",
              "--eval-role", "middle"], "评测角色"),
        ]
        for args, needle in cases:
            with self.subTest(args=args):
                if args[0] == "generate":
                    extra = ["--out-dir", str(self.cfg_dir)]
                else:
                    extra = ["--config-out-dir", str(self.cfg_dir)]
                result = self.cli(*args, *extra)
                self.assertEqual(result.returncode, 2, (result.stdout, result.stderr))
                self.assertIn(needle, result.stderr)
        # 在任何失败请求后旧配置与目标目录无残留
        self.assertEqual({rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}, self.old_hashes)
        self.assertFalse(self.cfg_dir.exists() and any(self.cfg_dir.iterdir()))

    def test_cli_refuses_experiments_out_dir(self):
        old_dir = ROOT / "experiments/fusion/_ditr_base/configs"
        result = self.cli("generate", "--slot", "E01", "--run-id", "E01_into_old",
                          "--out-dir", str(old_dir))
        self.assertEqual(result.returncode, 2)
        self.assertIn("拒绝写入", result.stderr)
        self.assertFalse((old_dir / "E01_into_old.json").exists())
        self.assertEqual({rel: sha256_file(ROOT / rel) for rel in OLD_CONFIGS}, self.old_hashes)

    def test_cli_eval_filters(self):
        result = self.cli("dry-run", "--slot", "E02", "--run-id", "E02_s1_f05a_eval_r01",
                          "--config-out-dir", str(self.cfg_dir),
                          "--run-root", str(self.run_root), "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["eval_count"], 6)
        labels = [item["label"] for item in plan["eval_plans"]]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertTrue(all(label.endswith("/fused") for label in labels))
        self.assertEqual(plan["effective_config"]["v3"]["eval"]["heads"],
                         ["fused", "point_head", "closed_vision"])
        result = self.cli("dry-run", "--slot", "E01", "--run-id", "E01_s1_d0_v3_lastonly_r01",
                          "--config-out-dir", str(self.cfg_dir),
                          "--run-root", str(self.run_root), "--eval-role", "last",
                          "--eval-tta", "10", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual([item["label"] for item in plan["eval_plans"]],
                         ["last/tta10/clean/main", "last/tta10/only_front/main",
                          "last/tta10/none/main"])
        result = self.cli("dry-run", "--slot", "E01", "--run-id", "E01_s1_d0_v3_noeval_r01",
                          "--config-out-dir", str(self.cfg_dir),
                          "--run-root", str(self.run_root), "--eval-role", "none", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["eval_count"], 0)

    def test_cli_gbk_stdout_does_not_break_json_or_human_output(self):
        """Windows 默认 GBK 控制台：--json/普通输出含 U+2212 也不得 UnicodeEncodeError。

        复现：去掉 PYTHONUTF8/PYTHONIOENCODING，强制 PYTHONIOENCODING=gbk 后运行 E02 --json。
        configgen.main 会把 stdio 重配为 UTF-8（errors=backslashreplace），输出按 UTF-8 解码可解析。
        """
        env = dict(os.environ)
        for key in ("PYTHONUTF8", "PYTHONIOENCODING"):
            env.pop(key, None)
        env["PYTHONIOENCODING"] = "gbk"

        def run_gbk(*args):
            return subprocess.run(
                [sys.executable, "-B", "-m", "experiments.v3.configgen", *args],
                cwd=str(ROOT), env=env, capture_output=True, timeout=120)

        result = run_gbk("dry-run", "--slot", "E02", "--run-id", "E02_s1_f05a_gbk_r01",
                         "--config-out-dir", str(self.cfg_dir),
                         "--run-root", str(self.run_root), "--json")
        stderr = result.stderr.decode("utf-8", errors="replace")
        self.assertEqual(result.returncode, 0, stderr)
        self.assertNotIn("UnicodeEncodeError", stderr)
        stdout = result.stdout.decode("utf-8")
        plan = json.loads(stdout)
        self.assertEqual((plan["slot"], plan["model"], plan["eval_count"]),
                         ("E02", "F05a-V3", 6))
        # 确认计划里确实含 GBK 不能编码的 U+2212，测试不是空跑
        self.assertIn("\u2212", stdout)
        # 普通（非 JSON）输出同样不因 GBK 报错
        result = run_gbk("dry-run", "--slot", "E01", "--run-id", "E01_s1_d0_v3_gbk_r01",
                         "--config-out-dir", str(self.cfg_dir),
                         "--run-root", str(self.run_root))
        stderr = result.stderr.decode("utf-8", errors="replace")
        self.assertEqual(result.returncode, 0, stderr)
        self.assertNotIn("UnicodeEncodeError", stderr)
        text = result.stdout.decode("utf-8")
        self.assertIn("V3 dry-run", text)
        self.assertIn("last/tta10/clean/main", text)
        self.assertIn("评测计划", text)
        # 生成配置内容与编码不受 stdio 重配影响：文件为 UTF-8，哈希可复算
        config_path = self.cfg_dir / "E02_s1_f05a_gbk_r01.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(protocol.verify_config_protocol_hash(config),
                         plan["protocol_hash"])

    def test_run_v3_shell_wrapper_present(self):
        wrapper = ROOT / "scripts" / "run_v3.sh"
        self.assertTrue(wrapper.is_file())
        text = wrapper.read_text(encoding="utf-8")
        self.assertIn('exec "$PY" -B -m experiments.v3.configgen "$@"', text)
        self.assertIn("set -euo pipefail", text)
        self.assertIn("dry-run", text)
        self.assertIn("PYTHONIOENCODING", text)
        # 包装器不直接调用训练/评测入口
        code_lines = [line.strip() for line in text.splitlines()
                      if line.strip() and not line.strip().startswith("#")]
        self.assertFalse(any("train.py" in line or "evaluate.py" in line.replace(
            "experiments.v3.configgen", "") for line in code_lines))


if __name__ == "__main__":
    unittest.main(verbosity=2)
