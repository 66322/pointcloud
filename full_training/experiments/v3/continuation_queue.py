"""在原 V3 E01/E02 完成后接续条件名额；只读旧回执、仅使用物理 GPU 0。"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import configgen, decision, protocol, reports, route, stage1_queue


SCHEMA = "v3_continuation_v1"
BASES = ("D0-V3", "F05a-V3", "F05a-G", "F05a-Z", "F01a", "F04b")
POINT = ("P10c", "C0")
IMAGE = ("I-continuous", "I08a", "I-layer")
GPU = "0"


class EvidencePending(RuntimeError):
    """An unavailable observation cannot be treated as a negative result."""


def require_bool(value, name):
    if not isinstance(value, bool):
        raise EvidencePending(f"缺少有效实测证据：{name}")
    return value


def fraction(value):
    return Fraction(str(value))


def receipt_bundle(run, tta=1):
    head = configgen.FAMILY_EVAL[run["family"]]["default_head"]
    out = Path(run.get("eval_root", Path(run["run_dir"]) / "eval"))
    bundle = {}
    for role in ("last", "best"):
        for condition in run["conditions_eval"]:
            file = out / role / f"tta{tta}" / condition / head / "summary.json"
            if file.is_file():
                rec = reports.ingest_eval_summary(file)
                if (rec.run_id != run["run_id"] or rec.protocol_hash != run["protocol_hash"]
                        or rec.weight_hash != run["completion"]["roles"][role]["weight_hash"]):
                    raise RuntimeError(f"回执身份与冻结 run 不一致: {file}")
                if rec.role != role or rec.condition != condition or rec.tta != tta or rec.head != head:
                    raise RuntimeError(f"回执条件/头/角色不匹配: {file}")
                bundle[role, condition] = rec
    return bundle


def read_run(config_path, run_dir, *, stage1=False):
    config_path, run_dir = Path(config_path), Path(run_dir)
    if not config_path.is_file():
        raise EvidencePending(f"尚无有效配置: {config_path}")
    config = stage1_queue.read_json(config_path)
    digest = protocol.verify_config_protocol_hash(config)
    v3 = config["v3"]
    if v3["run_id"] != run_dir.name or config["protocol"]["epochs"] != 50:
        raise RuntimeError(f"结续输入非登记的 50 轮 run: {run_dir}")
    if config["protocol"]["global_batch_size"] != 12 or int(v3["layout"]["world_size"]) != 1:
        raise RuntimeError(f"本队列只承接单卡全局批量 12 的协议: {run_dir}")
    conditions = ({"six": ["clean", "only_front", "none"], "only_front": ["only_front", "none"],
                   "none": ["none"]})[v3["train_view"]]
    plan = {
        "run_id": v3["run_id"], "run_dir": str(run_dir), "protocol_hash": digest,
        "effective_config": config, "family": v3["family"],
        "output_dirs": {"weights": {r: str(protocol.weight_path(run_dir, r)) for r in ("last", "best")}},
    }
    completion = stage1_queue.completed_training(plan)
    if completion is None:
        raise EvidencePending(f"{run_dir.name} 尚未完成正式训练")
    for role in ("last", "best"):
        ttas = [1, 10] if role == "last" and (v3["slot"] == "E01" or v3["slot"].startswith(("C", "V"))) else [1]
        for tta in ttas:
            for cond in conditions:
                if tta == 10 and v3["train_view"] == "only_front" and cond == "none":
                    continue
                output = protocol.eval_output_dir(run_dir, role, tta, cond,
                                                    configgen.FAMILY_EVAL[v3["family"]]["default_head"])
                if not stage1_queue.completed_evaluation(plan, {"output_dir": str(output), "role": role,
                                                               "tta": tta, "condition": cond}, completion):
                    raise EvidencePending(f"{run_dir.name} 尚未完成正式评测: {role}/tta{tta}/{cond}")
    result = {"slot": v3["slot"], "run_id": v3["run_id"], "model": v3["model"],
              "family": v3["family"], "recipe": config.get("condition_recipe"),
              "protocol_hash": digest, "config_path": str(config_path), "run_dir": str(run_dir),
              "completion": completion, "conditions_eval": conditions, "code_commit": v3["code_commit"],
              "stage1": stage1}
    # Do not rely on completion/status alone. Ingestion validates exact scene matrices and full frame count.
    bundle = receipt_bundle(result)
    if len(bundle) != len(conditions) * 2:
        raise EvidencePending(f"尚未齐备全部 TTA1 回执: {run_dir}")
    return result


def read_stage1(old_root):
    records = {}
    for slot, run_id in stage1_queue.STAGE1:
        run = read_run(old_root / "configs" / f"{run_id}.json", old_root / run_id, stage1=True)
        if run["slot"] != slot or run["model"] != {"E01": "D0-V3", "E02": "F05a-V3"}[slot]:
            raise RuntimeError(f"旧队列 {slot} 的登记身份不匹配")
        records[slot] = run
    if records["E01"]["code_commit"] != records["E02"]["code_commit"]:
        raise RuntimeError("原 E01/E02 不属于同一冻结代码提交")
    return records


@contextlib.contextmanager
def old_queue_guard(old_root, interval=30, wait=True, pause=time.sleep):
    """只读旧锁文件；在旧队列同一 controller.lock 仍持有时不启动任何 GPU 任务。"""
    import fcntl

    lockfile = old_root / "controller.lock"
    if not lockfile.is_file() or lockfile.is_symlink():
        raise EvidencePending(f"未找到可信原队列锁文件: {lockfile}")
    with lockfile.open("rb") as stream:
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                if not wait:
                    raise EvidencePending("原 E01/E02 控制器仍在运行")
                print("[等待] 旧 E01/E02 队列仍持有锁，未接触 GPU", flush=True)
                pause(interval)
                continue
            break
        yield


def slice_readout(payload, name):
    item = (payload.get("slices") or {}).get(name)
    if not isinstance(item, dict):
        raise EvidencePending(f"缺少 {name} 残余切片")
    # Recalculate the threshold from integer matrices and scene counts, not a free-form Boolean.
    actual = route.slice_statistics(payload["matrix"], item["error_matrix"], item["scene_counts"])
    if actual["triggered"]:
        return actual
    if item.get("unknown_errors") != 0:
        raise EvidencePending(f"{name} 未越线但仍有未观测错误点，不能认定未触发")
    return actual


def choose_e03(d0):
    readout = d0.get("isolation") or {}
    scenes = readout.get("scenes")
    points = readout.get("affected_visible_points")
    if isinstance(scenes, int) and isinstance(points, int) and scenes >= 10 and points >= 1000:
        return "F01a"
    if d0.get("projection_replay_changed") is True:
        return "F01a"
    if isinstance(scenes, int) and isinstance(points, int) and d0.get("projection_replay_changed") is False:
        return None
    raise EvidencePending("E03 缺混合父格或固定投影重复前向的完整判定")


def choose_e04(d, d0, f05a, gradient_trigger=None):
    if d < fraction("-0.30"):
        return None
    # Z requires both D and its depth-supported subgroup to pass.
    if slice_readout(f05a, "D")["triggered"] and slice_readout(f05a, "Z")["triggered"]:
        return "F05a-Z"
    if require_bool(gradient_trigger, "F05a-G 预登记梯度触发判定"):
        return "F05a-G"
    if d == fraction("-0.30"):
        return None
    item = d0.get("f04b")
    if not isinstance(item, dict):
        raise EvidencePending("E04 缺 E01 40cm 同帧同相机跨块证据")
    calculated = route.slice_statistics(d0["matrix"], item["error_matrix"], item["scene_counts"])
    if calculated["triggered"]:
        return "F04b"
    if item.get("unknown_errors") != 0:
        raise EvidencePending("E04 F04b 不能把未知跨块证据当作未触发")
    return None


def gradient_conflict(payload, required_checks):
    if required_checks is None:
        return None
    observations = payload.get("gradient_observations") or {}
    epochs = protocol.load_protocol()["telemetry"]["deep_epochs"]
    valid = [observations.get(str(epoch)) for epoch in epochs]
    observed = [value for value in valid if isinstance(value, (int, float)) and math.isfinite(value)]
    negative = sum(value < 0 for value in observed)
    if negative >= required_checks:
        return True
    if negative + len(epochs) - len(observed) < required_checks:
        return False
    return None


def choose_point(payload):
    options = {"P10c": slice_readout(payload, "C"), "C0": slice_readout(payload, "C0")}
    applicable = [name for name in POINT if options[name]["triggered"]]
    if not applicable:
        return None
    return max(applicable, key=lambda name: (fraction(options[name]["U_exact_pp"]), name == "P10c"))


def choose_image(payload):
    a = slice_readout(payload, "A")
    # A qualifies by true mixed-block evidence. Fragmentation requires its own observable slice.
    if a["triggered"]:
        ratio = (payload.get("readouts") or {}).get("block_vector_identical_ratio")
        if ratio is None:
            raise EvidencePending("I 方法缺合法块内视觉向量同值率")
        if fraction(ratio) >= fraction("0.5"):
            return "I-continuous"
        return "I-layer" if slice_readout(payload, "visible_fragmentation")["triggered"] else "I08a"
    return "I-layer" if slice_readout(payload, "visible_fragmentation")["triggered"] else None


def overlap_passes(payload, image, other):
    image_slice = "visible_fragmentation" if image == "I-layer" else "A"
    other_slice = {"P10c": "C", "C0": "C0", "D2": "D"}[other]
    left = slice_readout(payload, image_slice)["actionable_errors"]
    right = slice_readout(payload, other_slice)["actionable_errors"]
    if not min(left, right):
        return False
    intersection = (payload.get("overlap") or {}).get(f"{image_slice}:{other_slice}")
    if not isinstance(intersection, int) or not 0 <= intersection <= min(left, right):
        raise EvidencePending(f"缺少 {image_slice}/{other_slice} 的真实交集计数")
    threshold = fraction(protocol.load_protocol()["route"]["overlap_intersection_over_smaller_min"])
    return Fraction(intersection, min(left, right)) >= threshold


def base_recipe(run, components=(), *, variant=None):
    old = run.get("recipe") or {}
    inherited = list(old.get("components", []))
    if old and run["model"] not in BASES:
        inherited.append(run["model"])
    recipe = {**old, "host": old.get("host", run["model"]),
              "components": list(dict.fromkeys(inherited + list(components)))}
    if variant is not None:
        recipe["visual_variant"] = variant
    return recipe


def choose_e08(run, residual, bundle, teacher=None):
    for cond in ("only_front", "none"):
        last = bundle["last", "clean"].miou_exact - bundle["last", cond].miou_exact
        best = bundle["best", "clean"].miou_exact - bundle["best", cond].miou_exact
        if last >= fraction("0.50") and best > 0:
            return "F07a"
    if slice_readout(residual, "B")["triggered"]:
        teacher = teacher or residual.get("teacher_availability")
        if not teacher or teacher.get("missing") or teacher.get("available") is False:
            raise EvidencePending("E08 B3 缺训练侧冻结教师锚点可用性")
        if route.teacher_availability_status(teacher)["ok"]:
            return "B3"
    recipe = base_recipe(run)
    if recipe["host"] in ("F05a-V3", "F05a-G", "F05a-Z"):
        if "D2" not in recipe["components"] and "I+D2" not in recipe["components"]:
            return "D2" if slice_readout(residual, "D")["triggered"] else None
    return None


class Continuation:
    def __init__(self, old_root, root, paths, code_commit, gpu_idle, atomic_json,
                 *, old_checkout=None, gradient_conflict_checks=2):
        self.old_root = Path(old_root).resolve()
        self.root = Path(root).resolve()
        self.paths = Path(paths).resolve()
        self.code_commit = code_commit
        self.gpu_idle = gpu_idle
        self.atomic_json = atomic_json
        self.old_checkout = Path(old_checkout).resolve() if old_checkout else None
        if self.root == self.old_root or self.root.is_relative_to(self.old_root):
            raise ValueError("接续必须使用原队列目录之外的新 run-root")
        self.path = self.root / "continuation.json"
        identity = {"schema": SCHEMA, "stage1_root": str(self.old_root), "code_commit": code_commit,
                    "paths": str(self.paths), "gpu": GPU,
                    "old_checkout": str(self.old_checkout) if self.old_checkout else None}
        self.state = stage1_queue.read_json(self.path)
        if self.state and any(self.state.get(key) != val for key, val in identity.items()):
            raise RuntimeError("现有接续状态属于其他冻结代码、路径或原队列")
        if not self.state:
            self.state = {**identity, "slots": {}, "decisions": {}, "locks": {}, "status": "waiting_stage1"}
        previous_rule = self.state.get("gradient_conflict_checks")
        if previous_rule is not None and gradient_conflict_checks not in (None, previous_rule):
            raise RuntimeError("已记录的 F05a-G 触发规则不能在实验接续期间更改")
        self.state["gradient_conflict_checks"] = previous_rule if previous_rule is not None else gradient_conflict_checks
        self.runs = {}

    def persist(self):
        self.atomic_json(self.path, self.state)

    def ready(self):
        self.runs.update(read_stage1(self.old_root))
        for slot, run in self.runs.items():
            marked = self.state["slots"].get(slot)
            actual = {"status": "completed", "model": run["model"], "run_id": run["run_id"],
                      "protocol_hash": run["protocol_hash"], "source": str(self.old_root)}
            if slot == "E02":
                actual["reference"] = "E01"
            if marked and any(marked.get(key) != value for key, value in actual.items() if key != "reference"):
                raise RuntimeError(f"旧队列 {slot} 的接续身份发生变化")
            self.state["slots"][slot] = actual
        self.state["status"] = "running"
        self.state.pop("error", None)
        self.persist()

    def evidence(self, slot, model, recipe):
        states = self.state["slots"]
        started = [name for name, item in states.items() if item["status"] in ("selected", "completed") and name != slot]
        evidence = {"started_slots": started, "closed_slots": [name for name, item in states.items() if item["status"] == "closed"]}
        if slot.startswith("E"):
            evidence["triggers"] = {slot: {"triggered": True, "model": model}}
        if self.state["locks"].get("candidate"):
            evidence["locks"] = {"candidate": self.state["locks"]["candidate"]}
        if recipe:
            evidence["condition_recipe"] = recipe
        return evidence

    def preflight(self, plan):
        config = plan["effective_config"]
        v3 = config["v3"]
        if (v3["family"] == "ptv3_base" or not (v3["conditions"] or v3["train_view"] == "only_front")
                or Path(plan["run_dir"]).exists()):
            return
        directory = self.root / "preflight" / plan["run_id"]
        receipt = directory / "verified.json"
        previous = stage1_queue.read_json(receipt)
        if previous.get("protocol_hash") == plan["protocol_hash"]:
            return
        directory.mkdir(parents=True, exist_ok=True)
        attempt = 1
        while (directory / f"attempt{attempt:02d}").exists():
            attempt += 1
        output = directory / f"attempt{attempt:02d}" / plan["run_id"]
        output.parent.mkdir(parents=True)
        command = list(plan["command"])
        command[command.index("--out") + 1] = str(output)
        command += ["--probe-batch", "12"]
        stage1_queue.run_command(command, plan["env"], plan["cwd"], GPU, self.gpu_idle)
        probe = stage1_queue.read_json(output / "probe.json")
        if (probe.get("mode") != "probe_only" or probe.get("batch_size") != 12
                or probe.get("updates", 0) < 3 or probe.get("dino", {}).get("source") != "timm_pretrained"):
            raise RuntimeError(f"GPU 实测未通过固定协议: {output}")
        self.atomic_json(receipt, {"protocol_hash": plan["protocol_hash"], "source": str(output), "probe": probe})

    def run(self, slot, model, reference=None, recipe=None, components=()):
        states = self.state["slots"]
        run_id = configgen.default_run_id(slot, model, "s2" if slot in ("C01", "C02") else "s1")
        selection = {"model": model, "run_id": run_id, "recipe": recipe,
                     "reference": reference, "components": list(components)}
        previous = states.get(slot)
        if previous:
            if previous["status"] == "closed" or any(previous.get(k) != v for k, v in selection.items()):
                raise RuntimeError(f"不允许为已有名额 {slot} 更换模型/宿主或参照")
        else:
            states[slot] = {**selection, "status": "selected"}
            self.persist()
        if slot in self.runs:
            return self.runs[slot]
        evidence = self.evidence(slot, model, recipe)
        plan = configgen.dry_run(slot, run_id, run_root=self.root, config_out_dir=self.root / "configs",
                                model=model, evidence=evidence, code_commit=self.code_commit,
                                nproc=1, gpu=GPU, eval_gpu=GPU, paths=str(self.paths), python_exe=sys.executable,
                                eval_ttas=(1,) if slot.startswith("E") else None)
        if previous and previous.get("protocol_hash") not in (None, plan["protocol_hash"]):
            raise RuntimeError(f"续训 {slot} 的科学配置哈希变化")
        states[slot]["protocol_hash"] = plan["protocol_hash"]
        self.persist()
        self.preflight(plan)
        stage1_queue.run_plan(plan, GPU, self.gpu_idle, self.atomic_json)
        run = read_run(plan["config_path"], plan["run_dir"])
        self.runs[slot] = run
        states[slot]["status"] = "completed"
        self.persist()
        return run

    def dispatch(self, slot, select, reference=None, recipe=None, components=()):
        existing = self.state["slots"].get(slot)
        if existing:
            if existing["status"] == "closed":
                return True
            self.run(slot, existing["model"], existing.get("reference"), existing.get("recipe"), existing.get("components", ()))
            return True
        try:
            choice = select()
        except EvidencePending as error:
            self.state.setdefault("pending", {})[slot] = str(error)
            self.persist()
            print(f"[证据待补] {slot}: {error}", flush=True)
            return False
        self.state.setdefault("pending", {}).pop(slot, None)
        if not choice:
            self.state["slots"][slot] = {"status": "closed", "reason": "登记触发线未达到"}
            self.persist()
            return True
        self.run(slot, choice, reference(choice) if callable(reference) else reference,
                 recipe(choice) if callable(recipe) else recipe, components)
        return True

    def replay(self, slot, *, teacher=False):
        run = self.runs[slot]
        out = self.root / "evidence" / run["run_id"]
        file = out / ("teacher.json" if teacher else "routing.json")
        if not file.is_file():
            out.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-B", "-m", "experiments.v3.replay", "--config", run["config_path"],
                       "--paths", str(self.paths), "--run-dir", run["run_dir"], "--out", str(out)]
            if teacher:
                command.append("--teacher-availability")
            stage1_queue.run_command(command, {"CUDA_VISIBLE_DEVICES": GPU}, configgen.ROOT, GPU, self.gpu_idle)
        payload = stage1_queue.read_json(file)
        if not payload:
            raise EvidencePending(f"真实重放未产生证据 {file}")
        identity = payload.get("identity") or {}
        if (identity.get("run_id") != run["run_id"] or identity.get("protocol_hash") != run["protocol_hash"]
                or identity.get("weight_hash") != run["completion"]["roles"]["last"]["weight_hash"]):
            raise RuntimeError(f"重放证据身份与正式权重不一致: {file}")
        if teacher:
            return payload
        clean = receipt_bundle(run)["last", "clean"]
        if payload.get("n_frames") != clean.frames or not np.array_equal(np.asarray(payload.get("matrix")), clean.matrix):
            raise RuntimeError(f"重放证据与正式全场 clean 评测不一致: {file}")
        return payload

    def compare(self, slot):
        run = self.runs[slot]
        reference = self.state["slots"][slot]["reference"]
        components = self.state["slots"][slot].get("components", ())
        d0 = receipt_bundle(self.runs["E01"])
        candidate = receipt_bundle(run)
        component_bundles = {name: receipt_bundle(self.runs[name]) for name in components}
        result = decision.decide(candidate, receipt_bundle(self.runs[reference]), d0,
                                 reference_is_d0=reference == "E01", components=component_bundles)
        self.state["decisions"][slot] = {"direct": result, "d0": decision.decide(candidate, d0, reference_is_d0=True)}
        self.persist()
        return result

    def latency(self, name, slots):
        jobs = ["E01", *slots]
        out = self.root / "evidence" / f"latency_{name}"
        file = out / "latency.json"
        if not file.is_file():
            command = [sys.executable, "-B", "-m", "experiments.v3.latency", "--paths", str(self.paths), "--out", str(out)]
            for slot in jobs:
                run = self.runs[slot]
                command += ["--run", slot, run["config_path"], run["run_dir"]]
            stage1_queue.run_command(command, {"CUDA_VISIBLE_DEVICES": GPU}, configgen.ROOT, GPU, self.gpu_idle)
        data = stage1_queue.read_json(file)
        spec = protocol.load_protocol()["telemetry"]
        warmup = data.get("warmup_frame_names", [])
        timed = data.get("timed_frame_names", [])
        if (len(set(warmup)) != spec["latency_warmup_frames"] or len(set(timed)) < spec["latency_min_frames"]
                or set(warmup) & set(timed) or data.get("measurement_order") != jobs):
            raise RuntimeError(f"配对时延帧集合不符合 V3: {file}")
        p50 = data.get("d0_p50_ms")
        if not isinstance(p50, (int, float)) or not math.isfinite(p50) or p50 <= 0:
            raise RuntimeError(f"D0 P50 时延异常: {file}")
        for slot in jobs:
            item = data["runs"][slot]
            run = self.runs[slot]
            identity = item["identity"]
            if (identity["run_id"] != run["run_id"] or identity["protocol_hash"] != run["protocol_hash"]
                    or identity["weight_hash"] != run["completion"]["roles"]["last"]["weight_hash"]):
                raise RuntimeError(f"时延回执与冻结权重不匹配: {slot}")
            value, active = item["p50_ms"], item["active_params"]
            if (not math.isfinite(value) or value <= 0 or not isinstance(active, int) or active <= 0
                    or not math.isclose(item["p50_increase_ratio_vs_d0"], (value - p50) / p50)):
                raise RuntimeError(f"时延或参数量回执异常: {slot}")
        return data

    def select_host(self, name, slots):
        old = self.state["locks"].get(name)
        if old:
            return old
        candidates = []
        registered = protocol.load_slots()["models"]
        for slot in slots:
            if slot == "E01" or slot not in self.runs:
                continue
            direct = self.compare(slot)
            if direct.get("decision") == "invalid":
                print(f"[排除无效候选] {slot}: {direct.get('reasons')}", flush=True)
                continue
            if not registered[self.runs[slot]["model"]].get("candidate"):
                continue
            # A direct reference is mandatory for promotion. C* ranking and
            # special-condition priority are determined relative to D0.
            against_d0 = self.state["decisions"][slot]["d0"]
            view = dict(direct if direct["decision"] == "promote" else against_d0, reference_is_d0=True)
            if direct["decision"] != "promote" and view["decision"] == "promote":
                view.update(decision="return", is_promoted=False)
            candidates.append({"id": slot, "slot": slot, "result": view})
        result = decision.choose_winner(candidates, main_model="E01")
        if result["status"] in ("needs_latency_measurement", "needs_active_parameters"):
            measured = self.latency(name, result["tied"])
            for item in candidates:
                timing = measured["runs"].get(item["slot"])
                if timing:
                    item.update(p50_ms=timing["p50_ms"], active_params=timing["active_params"],
                                p50_increase_ratio_vs_d0=timing["p50_increase_ratio_vs_d0"])
            result = decision.choose_winner(candidates, main_model="E01", d0_p50_ms=measured["d0_p50_ms"])
        self.state["decisions"][name] = result
        if result["status"] in ("needs_latency_measurement", "needs_active_parameters"):
            self.persist()
            raise EvidencePending(f"{name} 并列候选缺协议规定的同机交错 P50/活跃参数测量: {result.get('missing')}")
        chosen = result["winner"]
        self.state["locks"][name] = chosen
        self.persist()
        return chosen

    def stage_two(self):
        d0, f05a = self.runs["E01"], self.runs["E02"]
        # Do not re-evaluate a trigger after the associated slot has been selected/closed.
        d = receipt_bundle(f05a)["last", "clean"].miou_exact - receipt_bundle(d0)["last", "clean"].miou_exact
        if self.state["slots"].get("E02", {}).get("reference") is None:
            self.state["slots"]["E02"]["reference"] = "E01"
            self.persist()
        first = self.dispatch("E03", lambda: choose_e03(self.replay("E01")), "E01")
        second = self.dispatch("E04", lambda: (None if d < fraction("-0.30") else choose_e04(
            d, self.replay("E01"), self.replay("E02"), gradient_conflict(self.replay("E02"), self.state["gradient_conflict_checks"]))),
            lambda model: "E01" if model == "F04b" else "E02")
        return first and second

    def stage_three(self):
        host = self.select_host("H", ("E01", "E02", "E03", "E04"))
        run = self.runs[host]
        residual = self.replay(host)
        try:
            p, i = choose_point(residual), choose_image(residual)
            pi = bool(p and i and overlap_passes(residual, i, p))
            d2 = bool(i and not pi and run["family"] == "point_independent_correction"
                      and slice_readout(residual, "D")["triggered"] and overlap_passes(residual, i, "D2"))
        except EvidencePending as error:
            self.state.setdefault("pending", {})["stage3"] = str(error)
            self.persist()
            return False
        self.state.setdefault("pending", {}).pop("stage3", None)
        first = p or i
        self.dispatch("E05", lambda: first, host, lambda _: base_recipe(run))
        second_ref, second_components = host, ()
        if pi:
            second, second_recipe = "PI", base_recipe(run, (p, i))
            second_ref, second_components = "E05", ("E05",)
        elif d2:
            second, second_recipe = "I+D2", base_recipe(run, (i,))
            if first == i:
                second_ref, second_components = "E05", ("E05",)
        elif p and i:
            second = i
            second_recipe = base_recipe(run)
        elif p or i:
            second = "P-control" if p else "I-control"
            second_recipe = base_recipe(run, (first,))
        else:
            second, second_recipe = None, None
        self.dispatch("E06", lambda: second, second_ref, second_recipe, components=second_components)
        return True

    def stage_four(self):
        host = self.state["locks"]["H"]
        r3 = self.select_host("R3", ("E01", "E02", "E03", "E04", "E05", "E06"))
        r3_run = self.runs[r3]
        # E08 is independent of E07. Freeze R3 before either dispatch.
        def eighth():
            residual = self.replay(r3)
            try:
                return choose_e08(r3_run, residual, receipt_bundle(r3_run))
            except EvidencePending as error:
                if "B3" not in str(error):
                    raise
                return choose_e08(r3_run, residual, receipt_bundle(r3_run), self.replay(r3, teacher=True))

        eighth_ok = self.dispatch("E08", eighth, r3, lambda _: base_recipe(r3_run))
        def seventh():
            stage3 = [self.runs[slot] for slot in ("E05", "E06") if slot in self.runs]
            p = next((run for run in stage3 if run["model"] in POINT), None)
            i = next((run for run in stage3 if run["model"] in IMAGE), None)
            composite = next((run for run in stage3 if run["model"] in ("PI", "I+D2")), None)
            if composite and not i:
                return next(name for name in composite["recipe"]["components"] if name in IMAGE)
            if p and i and all(self.compare(run["slot"])["decision"] == "promote" for run in (p, i)):
                return "PI"
            if not stage3 or composite or any(run["model"] in ("I-control", "P-control") for run in stage3):
                return None
            # With two measured singles and no qualifying combination, the plan
            # permits an empty position; do not launch an unrelated third method.
            return None

        singles = [slot for slot in ("E05", "E06") if slot in self.runs and self.runs[slot]["model"] in POINT + IMAGE]
        choice = seventh()
        components = singles if choice == "PI" else ()
        direct = max(singles, key=lambda slot: receipt_bundle(self.runs[slot])["last", "clean"].miou_exact) if components else host
        seventh_ok = self.dispatch("E07", lambda: choice, direct,
            lambda model: base_recipe(self.runs[host], [self.runs[slot]["model"] for slot in singles] if model == "PI" else ()),
            components=components)
        return seventh_ok and eighth_ok

    def locked_tta10(self, run):
        old = run.get("stage1")
        cwd = self.old_checkout / "full_training" if old and self.old_checkout else configgen.ROOT
        if old:
            if self.old_checkout is None:
                raise EvidencePending("锁定旧 E02 如需补 TTA10，请指定其冻结 --stage1-checkout，不重新训练")
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()
            if commit != run["code_commit"]:
                raise RuntimeError("--stage1-checkout 不属于旧正式实验的冻结提交")
        eval_root = self.root / "locked_s1_eval" / run["run_id"] / "eval"
        family = configgen.FAMILY_EVAL[run["family"]]
        entry = protocol.load_slots()["families"][run["family"]]
        v3 = stage1_queue.read_json(Path(run["config_path"]))["v3"]
        for cond in run["conditions_eval"]:
            item = {"role": "last", "tta": 10, "condition": cond,
                    "output_dir": str(eval_root / "last" / "tta10" / cond / family["default_head"])}
            if stage1_queue.completed_evaluation(run, item, run["completion"]):
                continue
            command = [sys.executable, entry["evaluator"], "--paths", str(self.paths), "--config", run["config_path"],
                       "--weight", str(protocol.weight_path(run["run_dir"], "last")), "--weight-role", "last",
                       "--out", str(eval_root), "--condition", cond, "--tta", "10", "--gpu", GPU]
            if entry["train_requires_treatment"]:
                command += ["--treatment", v3["treatment"]]
            if family["head_flag"]:
                command += [family["head_flag"], family["default_head"]]
            stage1_queue.run_command(command, {"CUDA_VISIBLE_DEVICES": GPU, "HF_HUB_OFFLINE": "1"}, cwd, GPU, self.gpu_idle)
            if not stage1_queue.completed_evaluation(run, item, run["completion"]):
                raise EvidencePending(f"锁定模型 TTA10 未完成：{cond}")
        self.state["locked_s1_eval"] = str(eval_root)
        self.persist()

    def final_evidence(self, candidate_slot):
        from dataclasses import replace
        from .conditions.stress import stress_conditions
        from .pairing import verify_pair_against_matrices
        from .stress_evaluate import validate_condition

        ref = self.runs["E01"]
        cand = self.runs[candidate_slot]
        expected = {"clean", "only_front", "none", *(item.name for item in stress_conditions())}
        pressure = {}
        for run in (ref, cand):
            out = self.root / "evidence" / run["run_id"] / "stress"
            file = out / "stress.json"
            if not file.is_file():
                command = [sys.executable, "-B", "-m", "experiments.v3.stress_evaluate", "--paths", str(self.paths),
                           "--config", run["config_path"], "--run-dir", run["run_dir"], "--out", str(out)]
                stage1_queue.run_command(command, {"CUDA_VISIBLE_DEVICES": GPU}, configgen.ROOT, GPU, self.gpu_idle)
            data = stage1_queue.read_json(file)
            identity = data.get("identity", {})
            if (data.get("status") != "completed" or set(data.get("conditions", {})) != expected
                    or identity.get("run_id") != run["run_id"] or identity.get("protocol_hash") != run["protocol_hash"]
                    or identity.get("weight_hash") != run["completion"]["roles"]["last"]["weight_hash"]):
                raise RuntimeError(f"压力评测回执不完整或权重不符: {file}")
            bundle = receipt_bundle(run)
            clean = bundle["last", "clean"]
            for name in ("clean", "only_front", "none"):
                formal = bundle["last", name]
                cached = data["conditions"][name]
                if (cached["frames"] != formal.frames or tuple(cached["scene_ids"]) != formal.scene_ids
                        or not np.array_equal(np.asarray(cached["scene_matrices"]).reshape(-1, 16, 16),
                                              np.asarray(formal.scene_matrices).reshape(-1, 16, 16))):
                    raise RuntimeError(f"复用的压力回执与正式评测不符: {file}/{name}")
            clean = replace(clean, scene_frames=tuple(data["conditions"]["clean"]["scene_frames"]))
            for condition in stress_conditions():
                validate_condition(data["conditions"][condition.name], condition, clean, identity)
            pressure[run["slot"]] = data["conditions"]
        comparison = {}
        for condition in sorted(expected):
            reference = pressure["E01"][condition]
            candidate = pressure[candidate_slot][condition]
            if reference["scene_ids"] != candidate["scene_ids"] or reference["scene_frames"] != candidate["scene_frames"]:
                raise RuntimeError(f"压力评测两侧场景不一致: {condition}")
            a, b = fraction(reference["miou_exact_pp"]), fraction(candidate["miou_exact_pp"])
            comparison[condition] = {"d0_miou_pct": float(a), "candidate_miou_pct": float(b),
                                     "candidate_minus_d0_pp": float(b - a),
                                     "drop_difference_pp": float(fraction(candidate["delta_vs_clean_exact_pp"]) -
                                                                 fraction(reference["delta_vs_clean_exact_pp"]))}
        self.atomic_json(self.root / "stress_comparison.json", comparison)

        out = self.root / "evidence" / cand["run_id"] / "pair_vs_d0"
        file = out / "pair.json"
        if not file.is_file():
            command = [sys.executable, "-B", "-m", "experiments.v3.pair_evaluate", "--paths", str(self.paths),
                       "--reference", ref["config_path"], ref["run_dir"],
                       "--candidate", cand["config_path"], cand["run_dir"], "--out", str(out)]
            stage1_queue.run_command(command, {"CUDA_VISIBLE_DEVICES": GPU}, configgen.ROOT, GPU, self.gpu_idle)
        pair = stage1_queue.read_json(file)
        for key, run in (("reference", ref), ("candidate", cand)):
            identity = pair["identities"][key]
            if (identity["run_id"] != run["run_id"] or identity["protocol_hash"] != run["protocol_hash"]
                    or identity["weight_hash"] != run["completion"]["roles"]["last"]["weight_hash"]):
                raise RuntimeError(f"同点配对回执权重身份不一致: {file}")
        ref_bundle = receipt_bundle(ref)
        cand_bundle = receipt_bundle(cand)
        verify_pair_against_matrices(pair["pair"], ref_bundle["last", "clean"].matrix,
                                    cand_bundle["last", "clean"].matrix)
        cost = self.latency("final_pair", [candidate_slot])
        for slot, bundle in (("E01", ref_bundle), (candidate_slot, cand_bundle)):
            measure = cost["runs"][slot]
            measure["peak_gpu_bytes"] = bundle["last", "clean"].peak_gpu_bytes
            measure["gpu_seconds"] = sum(measure["network_ms"]) / 1000
            measure["notes"] += " 显存峰值来自独立正式 clean 评测，GPU 秒为配对计时段网络 CUDA event 总时长。"
        cand_tta10 = receipt_bundle(dict(cand, eval_root=self.state["locked_s1_eval"]), tta=10)
        reference_tta10 = receipt_bundle(ref, tta=10)
        t0 = self.runs["C03"]
        reports.build_reports(list(cand_bundle.values()) + list(cand_tta10.values()),
                              list(ref_bundle.values()) + list(reference_tta10.values()),
                              output_root=self.root / "reports", reference_is_d0=True,
                              t0new=list(receipt_bundle(t0).values()) + list(receipt_bundle(t0, tta=10).values()),
                              pairs=[pair], residuals=self.replay(candidate_slot), cost=list(cost["runs"].values()))
        self.state["final_evidence"] = {"stress": str(self.root / "stress_comparison.json"),
                                        "pair": str(file), "reports": str(self.root / "reports")}
        self.persist()

    def final_stages(self):
        # An E06 combination selected before its image-only attribution run must
        # also pass against that completed component before final ranking.
        e06, e07 = self.runs.get("E06"), self.runs.get("E07")
        if e06 and e07 and e06["model"] in ("PI", "I+D2") and e07["model"] in IMAGE:
            components = self.state["slots"]["E06"].setdefault("components", [])
            if "E07" not in components:
                components.append("E07")
                self.persist()
        winner = self.select_host("final_host", tuple(f"E{i:02d}" for i in range(1, 9)))
        winner_info = self.state["decisions"]["final_host"]
        candidate_slot = winner if winner != "E01" else winner_info.get("c_star")
        if candidate_slot:
            candidate = self.runs[candidate_slot]
            lock = {"model": candidate["model"], "confirmed": True, "s1_slot": candidate_slot,
                    "s1_run_id": candidate["run_id"], "recipe": candidate.get("recipe")}
            old = self.state["locks"].get("candidate")
            if old and old != lock:
                raise RuntimeError("已经锁定的候选身份或组件发生变化")
            self.state["locks"]["candidate"] = lock
            self.persist()
            self.locked_tta10(candidate)
        else:
            candidate = None
        self.run("C01", "D0-V3", "E01")
        if candidate:
            c02 = self.run("C02", candidate["model"], "C01", candidate.get("recipe"))
            s1_result = self.state["decisions"][candidate_slot]["d0"]
            s2_result = decision.decide(receipt_bundle(c02), receipt_bundle(self.runs["C01"]), reference_is_d0=True)
            self.state["decisions"]["final_review"] = decision.final_review([s1_result, s2_result])
            self.persist()
        else:
            self.dispatch("C02", lambda: None)
        self.run("C03", "T0-new", "E01")
        self.run("V01", "D0-V3", "E01")
        if candidate:
            self.run("V02", candidate["model"], "V01", candidate.get("recipe"))
        else:
            self.dispatch("V02", lambda: None)
        if candidate:
            self.final_evidence(candidate_slot)
        self.state["status"] = "completed"
        self.persist()

    def execute(self):
        self.ready()
        for stage in (self.stage_two, self.stage_three, self.stage_four):
            if not stage():
                self.state["status"] = "evidence_pending"
                self.persist()
                return False
        self.final_stages()
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("status", "run"))
    parser.add_argument("--stage1-root", type=Path, required=True)
    parser.add_argument("--stage1-checkout", type=Path)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--gpu", choices=(GPU,), default=GPU)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "status":
        print(json.dumps(stage1_queue.read_json(args.run_root / "continuation.json"), ensure_ascii=False, indent=2))
        return 0
    try:
        if sys.platform != "linux" or os.environ.get("CUDA_VISIBLE_DEVICES", GPU) != GPU:
            raise RuntimeError("接续只能运行在 Linux GPU 0；CUDA_VISIBLE_DEVICES 必须为 0")
        if args.poll_seconds < 1:
            raise ValueError("--poll-seconds 必须为正整数")
        sys.path.insert(0, str(configgen.ROOT.parent))
        from pointcloud_lab.campaign import atomic_json, controller_lock, gpu_idle, project_gpu_lock, validate_server_output
        from experiments.fusion._ditr_base import paths as ditr_paths

        validate_server_output(args.run_root)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=configgen.ROOT, text=True).strip()
        def wait_idle(gpu):
            while not gpu_idle(gpu):
                if args.no_wait:
                    return False
                print(f"[等待] GPU {gpu} 有训练进程，等待空闲", flush=True)
                time.sleep(args.poll_seconds)
            return True

        controller = Continuation(args.stage1_root, args.run_root, args.paths, commit, wait_idle, atomic_json,
                                  old_checkout=args.stage1_checkout)
        controller.root.mkdir(parents=True, exist_ok=True)
        with controller_lock(controller.root):
            controller.persist()
            with old_queue_guard(controller.old_root, args.poll_seconds, not args.no_wait):
                # Source lock prevents an old restart colliding with continuation.
                read_stage1(controller.old_root)
                while True:
                    try:
                        device_lock = project_gpu_lock(controller.root, diagnostic_gpu=GPU)
                    except RuntimeError as error:
                        if args.no_wait or "A controller already owns" not in str(error):
                            raise
                        print("[等待] GPU 0 项目锁由另一控制器持有", flush=True)
                        time.sleep(args.poll_seconds)
                        continue
                    break
                with device_lock:
                    try:
                        resolved = ditr_paths.load(controller.paths)
                        ditr_paths.samples_file(resolved)
                        stage1_queue.prepare_dino_cache(resolved)
                        if not controller.execute():
                            return 2
                    except Exception as error:
                        controller.state.update(status="evidence_pending" if isinstance(error, EvidencePending) else "stopped",
                                                error=f"{type(error).__name__}: {error}")
                        controller.persist()
                        raise
        return 0
    except EvidencePending as error:
        print(f"[证据待补] {error}", file=sys.stderr, flush=True)
        return 2
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"[接续停止] {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
