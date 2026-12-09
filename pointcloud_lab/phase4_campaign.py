"""Compose the Phase 4 inventory using the existing campaign controller."""
from collections import Counter
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import shutil
import sys

from . import campaign, diagnostic_campaign, proposal_queue
from .common import fresh_dir, git_state, load_infos, read_json, timestamp, write_json
from .point_lineage import C0_METHODS, validate_c0
from .eval_conditions import (HET_CONDITIONS, HET_COVERAGE_LEVELS, condition_description,
                              local_occlusion_description, proposal_condition_description)
from .phase4_methods import (LIDAR_DISTILL_METHODS, DIRECT_CONTROLS, EXTERNAL_METHODS, NAMED_ROUTE_METHODS, POINT_ONLY_METHODS,
                             POINT_PROBE_METHODS, TEMPORAL_METHODS, point_probe_runtime_error)


NUSCENES_VALIDATION_FRAMES = 6019


def missing_het_inputs(stage, paths):
    if stage == "EXP-HET-D1":
        return []  # The native SemanticSTF root is validated by the diagnostics stage.
    directories, files = ["data_root"], ["info"]
    if stage != "EXP-HET-D0":
        directories.extend(("ditr_root", "hf_cache"))
        files.extend(("config", "weight"))
    return ([key for key in directories if not paths.get(key) or not Path(paths[key]).is_dir()]
            + [key for key in files if not paths.get(key) or not Path(paths[key]).is_file()])


def expand(suite, root, output, groups=(), resources=None, method=None, *, allow_blocked=False):
    if (suite["seed"], suite["gpus"], suite["max_jobs_per_gpu"]) != (20261101, [0, 1], 1):
        raise ValueError("Use the registered single seed and one job per physical GPU 0/1")
    stages = {stage["id"]: stage for stage in suite["stages"]}
    if len(stages) != len(suite["stages"]) or set(groups) - stages.keys():
        raise ValueError("Duplicate or unknown suite stage")
    jobs, protocols, pending, terminal, signature, selected = [], {}, {}, {}, {}, set()
    named_nodes = {}
    if groups:
        todo = list(groups)
        while todo:
            stage_id = todo.pop()
            if stage_id not in selected:
                if stage_id not in stages:
                    raise ValueError(f"Unknown suite dependency: {stage_id}")
                selected.add(stage_id)
                todo.extend(stages[stage_id]["deps"])
    else:
        selected = {stage_id for stage_id, stage in stages.items() if stage.get("default", True)}
    visit = list(stages)
    while visit:
        progressed = False
        for stage_id in visit[:]:
            stage = stages[stage_id]
            if stage_id not in selected:
                visit.remove(stage_id)
                progressed = True
                continue
            deps = stage["deps"]
            if set(deps) - stages.keys():
                raise ValueError(f"Unknown dependencies for {stage_id}")
            if not all(dep in terminal or dep in pending for dep in deps):
                continue
            visit.remove(stage_id)
            progressed = True
            if suite.get("shared_cpu_budget") and resources is not None:
                missing = missing_het_inputs(stage_id, resources)
                if not missing and stage.get("scene_confusions", stage_id == "REDESIGN-M0-PLACEBO"):
                    from .common import resolve_raw

                    samples = resources.get("nuscenes_samples") or resolve_raw(
                        resources["data_root"], "v1.0-trainval/sample.json")
                    if not Path(samples).is_file():
                        missing.append("nuscenes_samples")
                if missing:
                    pending[stage_id] = {"missing_inputs": missing}
                    continue
            if stage.get("task") == "het_training":
                if any(dep in pending for dep in deps):
                    pending[stage_id] = "前置依赖不可用"
                    continue
                spec = read_json(root / stage["config"])
                if "epochs" in stage:
                    spec = dict(spec, epochs=stage["epochs"], id=stage.get("protocol_id", spec["id"]))
                variants, missing = het_variants(stage, method, resources, spec=spec)
                if missing:
                    pending[stage_id] = missing
                if (stage_id == "STAGE5-ARCH-STF" and missing.get("stf_val")) or (
                        stage.get("require_complete_pairs") and (missing or len(variants) < 2)):
                    if not missing and variants:
                        pending[stage_id] = "充分训练须选择完整直接对照"
                    continue
                batch, cohort, ids = het_training_jobs(
                    stage_id, spec, output, variants, named_nodes,
                    propagation_strata=stage.get("propagation_strata", False),
                    instance_strata=stage_id == "EXP-UNI-3" or stage.get("instance_strata", False),
                    single_augmentation=stage.get("single_augmentation", False),
                    autonomous_profile=stage.get("autonomous_profile", False),
                    scene_confusions=stage.get("scene_confusions", False),
                )
                if stage.get("scene_followup"):
                    from .review_handoff import bind_scene_followups

                    bind_scene_followups(stage, batch)
                jobs.extend(batch)
                protocols.update(cohort)
                terminal[stage_id] = ids
                continue
            if stage.get("task") in {"diagnostics", "view_coverage"}:
                selectable = stage_id in {"EXP-HET-D2", "EXP-HET-D2-CLEAN", "EXP-UNI-2-WEIGHTS",
                                          "STAGE1-DIAG-04", "STAGE1-DIAG-05", diagnostic_campaign.VISUAL_STAGE,
                                          "REDESIGN-M0-PLACEBO"}
                if (method and not selectable) or any(dep in pending for dep in deps):
                    pending[stage_id] = "独立诊断或前置依赖不可用"
                    continue
                if resources is not None:
                    missing = [name for name in stage.get("requires", ()) if not resources.get(name)
                               or not (Path(resources[name]).is_absolute() and Path(resources[name]).is_dir())]
                    if missing:
                        pending[stage_id] = "缺少配置的数据或预测目录 " + ", ".join(missing)
                        continue
                    if stage_id == "EXP-B-MOTION-EMA":
                        tracked = Path(resources.get("nuscenes_tracking_predictions") or "")
                        if not (tracked.is_absolute() and tracked.is_file() and resources.get("nuscenes_tracking_causal") is True):
                            pending[stage_id] = "需要因果 LiDAR 跟踪 JSON 和经过核查的 nuscenes_tracking_causal"
                            continue
                prior = [key for dep in deps for key in terminal[dep]]
                config = read_json(root / stage["config"]) if "config" in stage else {}
                batch = diagnostic_campaign.diagnostic_jobs(stage_id, config, output, prior, method=method,
                                                             audit_steps=stage.get("audit_steps", 1))
                if stage_id in {"STAGE1-DIAG-05", diagnostic_campaign.VISUAL_STAGE} and batch:
                    protocol = dict(config["screen_protocol"], workers=stage["workers"],
                                    prefetch_factor=stage["prefetch_factor"])
                    if stage_id == diagnostic_campaign.VISUAL_STAGE:
                        protocol.update(id="phase5_visual_numeric_audit", profile_steps=0,
                                        methods=["control", *diagnostic_campaign.VISUAL_METHODS])
                    if protocol["seed"] != suite["seed"]:
                        raise ValueError(f"{stage_id} has a different screening seed")
                    protocols[stage_id] = protocol
                jobs.extend(batch)
                terminal[stage_id] = [j["id"] for j in batch]
                continue
            if not stage.get("config") or any(dep in pending for dep in deps):
                pending[stage_id] = stage.get("blocked_reason", "设计项或存在未接入的依赖")
                continue
            config = read_json(root / stage["config"])
            proposal = config.get("schema") == "proposal_v1"
            master = config["protocol"] if proposal else config["screen_protocol"]
            if proposal and config.get("scene_confusions") and resources is not None:
                from .common import resolve_raw

                samples = resources.get("nuscenes_samples") or resolve_raw(
                    resources["data_root"], "v1.0-trainval/sample.json")
                if not Path(samples).is_file():
                    pending[stage_id] = "Scene evidence requires nuScenes sample.json"
                    continue
            if (proposal and suite["seed"] not in config["seeds"]) or (
                    not proposal and master["seed"] != suite["seed"]):
                raise ValueError(f"{stage_id} has a different screening seed")
            matched = {master["methods"][0], method} if method else set(master["methods"])
            if method and method.startswith("b8_cross_"):
                matched.add(method.replace("dinov3", "dinov2"))
            weather = stage.get("semanticstf", False)
            stage_methods = config["external_methods"] if weather else master["methods"]
            if method and method not in stage_methods:
                terminal[stage_id] = []
                continue
            if weather and resources is not None:
                from .semanticstf import validation_tokens

                try:
                    validation_tokens(resources.get("semanticstf_root") or "")
                except (OSError, ValueError) as error:
                    pending[stage_id] = {name: f"SemanticSTF val 不可用: {error}" for name in stage_methods
                                         if name in matched}
                    continue
            if method:
                control = method
                while control in DIRECT_CONTROLS:
                    control = DIRECT_CONTROLS[control]
                    if control in matched:
                        break
                    matched.add(control)
                if method.startswith(("b18_", "b19_")):
                    matched.add("b18_isolated_control")
            absent = {}
            if resources is not None:
                for name in sorted(matched):
                    missing = [key for key in EXTERNAL_METHODS.get(name, ()) if not resources.get(key)
                               or (not key.endswith("_commit") and not (
                                   Path(resources[key]).is_absolute() and Path(resources[key]).exists()))]
                    if missing:
                        absent[name] = "缺少本地资源 " + ", ".join(missing)
                    elif name.startswith("b1_diveup_"):
                        from importlib.util import find_spec

                        if find_spec("natten") is None:
                            absent[name] = "需要与实际 PyTorch/CUDA 匹配的 NATTEN"
                    elif name in POINT_PROBE_METHODS and (reason := point_probe_runtime_error()):
                        absent[name] = reason
                for candidate in matched & set(master["methods"]):
                    control = DIRECT_CONTROLS.get(candidate)
                    if control in absent and candidate not in absent:
                        absent[candidate] = f"直接对照 {control} 缺少资源"
                if absent:
                    pending[stage_id] = absent
                    if method in absent or master["methods"][0] in absent:
                        continue
                    if (stage.get("reference_requires_candidates") and method is None
                            and not (matched - absent.keys() - {master["methods"][0]})):
                        continue
            if proposal:
                cells, batch = proposal_queue.schedule(config, output, [suite["seed"]], with_stf=weather)
                if weather:
                    batch = [item for item in batch if item["method"] in stage_methods
                             and (item["kind"] == "train" or item.get("condition") in {"clean", "stf_val"})]
            else:
                plan = campaign.validate_plan(config)
                cells = {"screen": master, "medium": dict(
                    master, id=plan["id"] + "_medium", epochs=plan["medium_epochs"])}
                batch = campaign.make_jobs(plan, output)
            if method:
                batch = [j for j in batch if j["method"] in matched]
            if absent:
                batch = [j for j in batch if j["method"] not in absent]
            contrasts = {}
            if proposal and config.get("report_registered_contrasts"):
                for contrast in config["contrasts"]:
                    for condition in contrast["conditions"]:
                        pair = (contrast["method"], condition)
                        if pair in contrasts:
                            raise ValueError(f"{stage_id} has ambiguous registered controls for {pair}")
                        contrasts[pair] = {"control": contrast["reference"]}
            stage_ids, known = [], {}
            for item in batch:
                phase = item["phase"] if proposal or item["phase"] == "medium" else "screen"
                protocol = cells[phase]
                protocol_name = stage_id + "_" + phase
                protocols[protocol_name] = protocol
                # Only reuse the same effective treatment, budget and evidence condition.
                spec = {k: v for k, v in protocol.items() if k not in
                        {"id", "methods", "workers", "prefetch_factor", "profile_steps"}}
                key = json.dumps((item["kind"], item["method"], spec, item.get("condition"),
                                  item.get("camera_count"), item.get("shift_x"), item.get("scene_confusions"),
                                  item.get("checkpoint_epoch")), sort_keys=True)
                original = item["id"]
                streamed = item.get("metrics_only") or item.get("condition") == "stf_val" or (
                    proposal and master.get("proposal_training") == "se3_calibration") or (
                    not proposal and (stage.get("metrics_only") or item["phase"] in {"robust", "projection"}
                                      or (suite.get("shared_cpu_budget") and not stage.get("requires_dense_predictions"))))
                if key in signature:
                    job = signature[key]
                    group = stage_id + "/" + item["phase"]
                    if group not in job["groups"]:
                        job["groups"].append(group)
                    if job["kind"] == "train" and job["method"] == master["methods"][0]:
                        job["protected_weight"] = True
                    if job["kind"] == "eval" and not streamed:
                        job.pop("metrics_only", None)
                else:
                    job = dict(item, id=stage_id + "__" + original, phase=protocol_name,
                               groups=[stage_id + "/" + item["phase"]], proposal=proposal,
                               control_method=master["methods"][0])
                    if item["kind"] == "eval" and streamed:
                        job["metrics_only"] = True
                    job["output"] = str(output / "jobs" / job["id"])
                    job["dependencies"] = [known[d] for d in item["dependencies"]]
                    if job["kind"] == "train":
                        job["checkpoint_layout"] = "split"
                        job["protected_weight"] = (
                            job["method"] == master["methods"][0] or job["method"] in DIRECT_CONTROLS.values())
                        job["retain_optimizer"] = stage["tier"] == "full_retrain"
                        if item["phase"] == "screen" and job["method"] in stage.get("evidence_only_weights", {}):
                            job["discard_weight_reason"] = stage["evidence_only_weights"][job["method"]]
                        job["dependencies"].extend(j for dep in deps for j in terminal[dep])
                    else:
                        job["train_job"] = known[item["train_job"]]
                    job["dependencies"] = list(dict.fromkeys(job["dependencies"]))
                    signature[key] = job
                    jobs.append(job)
                if item["kind"] == "eval" and (pair := (item["method"], item["condition"])) in contrasts:
                    job.setdefault("proposal_comparisons", {})[f'{stage_id}/{item["phase"]}'] = contrasts[pair]
                stage_ids.append(job["id"])
                known[original] = job["id"]
            terminal[stage_id] = list(dict.fromkeys(stage_ids))
        if not progressed:
            raise ValueError("Suite dependencies contain a cycle")
    if method and not any(method in (job["method"], job.get("het_model")) for job in jobs) and not (
            allow_blocked and any(isinstance(reason, dict) and (method in reason or "missing_inputs" in reason)
                                  for reason in pending.values())):
        raise ValueError(f"Method is unavailable in the selected runnable stages: {method}; {pending}")
    return protocols, jobs, pending


def het_variants(stage, method, paths, *, spec=None):
    matrix = stage.get("matrix")
    if matrix == "mechanisms":
        pairs = stage["pairs"]
        chosen = list(dict.fromkeys((*(pairs.values()), *pairs)))
        if method:
            if method not in chosen:
                return [], {}
            chosen = [method]
            while chosen[0] in pairs and pairs[chosen[0]] not in chosen:
                chosen.insert(0, pairs[chosen[0]])
        missing = {}
        if paths is not None:
            for name in chosen:
                for key in EXTERNAL_METHODS.get(name, ()):
                    if not paths.get(key) or (not key.endswith("_commit") and not (
                            Path(paths[key]).is_absolute() and Path(paths[key]).exists())):
                        missing[name] = f"缺少本地资源 {key}"
                        break
            transfer = C0_METHODS.intersection(chosen) - missing.keys()
            if transfer:
                try:
                    validate_c0(paths, spec or read_json(campaign.ROOT / stage["config"]))
                except (OSError, ValueError, KeyError, TypeError) as error:
                    missing.update({name: f"C0 来源未通过核验: {error}" for name in transfer})
        if paths is not None and any(name in TEMPORAL_METHODS for name in chosen):
            source = Path(paths.get("nuscenes_samples") or
                          Path(paths.get("data_root", ".")) / "raw/v1.0-trainval/sample.json")
            if not source.is_file():
                missing.update({name: "需要真实 nuScenes sample.json" for name in chosen if name in TEMPORAL_METHODS})
        tests = tuple(stage.get("tests", HET_CONDITIONS))
        if (followup := stage.get("scene_followup")) and not {
            followup["candidate"], followup["control"]
        } <= set(chosen) - missing.keys():
            tests = tuple(condition for condition in tests if condition != followup["condition"])
        if "stf_val" in tests and paths is not None:
            stf_root = paths.get("semanticstf_root")
            if stf_root:
                from .semanticstf import validation_tokens

                try:
                    validation_tokens(stf_root)
                except (OSError, ValueError):
                    stf_root = None
            if not stf_root:
                tests = tuple(condition for condition in tests if condition != "stf_val")
                missing["stf_val"] = "SemanticSTF 验证名单或根目录未配置"
        for name in chosen:
            control = pairs.get(name)
            if control in missing and name not in missing:
                missing[name] = f"直接对照 {control} 缺少资源"
        return [(name, name, None if name in POINT_ONLY_METHODS - LIDAR_DISTILL_METHODS else stage.get("training_condition", "only_front"),
                 ("point_only",) if name in POINT_ONLY_METHODS else
                 (*tests, "uni_dark_skip") if stage["id"] == "EXP-UNI-4" and name == "b15_corrupt_control" else tests,
                 pairs.get(name, name)) for name in chosen if name not in missing], missing
    if matrix == "coverage":
        online = ("control", "valid_both", "b6_knn_prop")
        if method and method not in {*online, "het_lidar_distill", "b9_lidar_only"}:
            return [], {}
        arms = [("point_only", "b9_lidar_only", None, ("point_only",), "point_only")]
        for condition in HET_COVERAGE_LEVELS:
            if method in (None, *online):
                arms.extend((f"{name}_{condition}", name, condition, (condition,), f"control_{condition}")
                            for name in online if name in {"control", method} or method is None)
            if condition != "none" and method in (None, "het_lidar_distill"):
                arms.append((f"distill_{condition}", "het_lidar_distill", condition, ("point_only",), "point_only"))
        return arms, {}
    if method:
        return [], {}
    return [(arm, "b9_lidar_only" if arm == "point_only" else "control", condition, tests, "full")
            for arm, condition, tests in (("full", None, HET_CONDITIONS),
                                           ("only_front", "only_front", HET_CONDITIONS),
                                           ("random_one", "random_one", HET_CONDITIONS),
                                           ("point_only", None, ("point_only",)))], {}


def het_training_jobs(stage, spec, output, variants, index, *, propagation_strata=False, instance_strata=False,
                      single_augmentation=False, autonomous_profile=False, scene_confusions=False):
    from .training_protocol import validate_protocol

    if spec["seed"] != 20261101 or spec["methods"] != ["control", "b9_lidar_only"]:
        raise ValueError("Phase 5 needs the shared seed and independent point-only control")
    jobs, protocols, ids = [], {}, []
    for arm, method, condition, conditions, control in variants:
        phase = f"{stage}_{arm}"
        protocol = dict(spec, methods=[method] if method == "control" else spec["methods"])
        if method not in protocol["methods"]:
            protocol["methods"] = ["control", method]
        if condition and (condition != "clean" or method in NAMED_ROUTE_METHODS or method in LIDAR_DISTILL_METHODS):
            protocol["het_training"] = condition
        protocol = validate_protocol(protocol)
        key = (method, json.dumps({k: v for k, v in protocol.items() if k not in {"id", "methods"}}, sort_keys=True))
        fields = {"phase": phase, "status": "pending", "proposal": False}
        registered = index.get((key, None))
        if registered is None:
            train = f"{stage}__{arm}_train"
            registered = dict(fields, id=train, kind="train", method=method, groups=[stage], dependencies=[],
                              output=str(output / "jobs" / train), checkpoint_layout="split",
                              protected_weight=True, retain_optimizer=True)
            index[key, None] = registered
            jobs.append(registered)
            protocols[phase] = protocol
        elif stage not in registered["groups"]:
            registered["groups"].append(stage)
        train = registered["id"]
        ids.append(train)
        for name in conditions:
            job = f"{stage}__{arm}_{name}"
            single = single_augmentation and name != "stf_val"
            profile = autonomous_profile and name in {"clean", "point_only", "none"}
            eval_key = (key, name, single, profile)
            registered = index.get(eval_key)
            if registered is None:
                registered = dict(fields, id=job, kind="eval", method=arm, control_method=control, het_model=method,
                                  groups=[stage],
                                  condition=name, het_condition=name, train_job=train, dependencies=[train],
                                  output=str(output / "jobs" / job), metrics_only=True, het_comparisons={})
                if single:
                    registered["single_augmentation"] = True
                if profile:
                    registered["autonomous_profile"] = True
                index[eval_key] = registered
                jobs.append(registered)
            elif stage not in registered["groups"]:
                registered["groups"].append(stage)
            if propagation_strata and name != "stf_val":
                registered["propagation_strata"] = True
            if instance_strata and name != "stf_val":
                registered["instance_strata"] = True
            if scene_confusions and name != "stf_val":
                registered["scene_confusions"] = True
            registered["het_comparisons"][stage] = {"method": arm, "control": control, "training_condition": condition}
            ids.append(registered["id"])
    return jobs, protocols, ids


def command(job, output, by_id, frames):
    if job.get("official_ptv3"):
        from . import official_ptv3

        return official_ptv3.command(job, output, by_id)
    if "diagnostic" in job:
        return diagnostic_campaign.command(job, output, by_id)
    if "het_condition" in job:
        from .run_training import validation_command

        stf = job["het_condition"] == "stf_val"
        args = validation_command(output / "paths.json", by_id[job["train_job"]]["output"],
                                  output / ("stf_tokens.json" if stf else "tokens.json"),
                                  job["gpu"], job["output"], 250 if stf else NUSCENES_VALIDATION_FRAMES,
                                  output / "code/configs/experiments/default_assignment.json")
        args += ["--metrics-only", "--proposal-condition" if stf else "--het-condition", job["het_condition"]]
        if job.get("propagation_strata"):
            args.append("--propagation-strata")
        if job.get("instance_strata"):
            args.append("--instance-strata")
        if job.get("scene_confusions"):
            args.append("--scene-confusions")
        if job.get("archive_paired_predictions"):
            args.append("--archive-paired-predictions")
        if job.get("single_augmentation"):
            args.append("--single-augmentation")
        if job.get("autonomous_profile"):
            args += ["--autonomous-profile", "--no-image-cache"]
        return args
    if job["kind"] == "cpu_diag":
        return [sys.executable, "-u", "-m", "pointcloud_lab.view_coverage", "--paths", str(output / "paths.json"),
                "--tokens", str(output / "tokens.json"), "--condition", job["condition"], "--outage", job["outage"],
                "--out", job["output"]]
    build = proposal_queue.command if job["proposal"] else campaign.job_command
    args = build(job, output, by_id, frames)
    if job["kind"] == "train" and job.get("checkpoint_layout") == "split":
        args.append("--split-checkpoint")
    return args


def evaluation_contrast(job, group):
    return job.get("proposal_comparisons", {}).get(group, job.get("het_comparisons", {}).get(group, {}))


def report(output, jobs):
    rows = []
    evaluations = [(group, job, evaluation_contrast(job, group))
                   for job in jobs if job["kind"] == "eval" for group in job["groups"]]
    milestone_parents = {job["train_job"] for _, job, _ in evaluations if job.get("checkpoint_epoch") is not None}
    final_epochs = {job["id"]: job.get("summary", {}).get("epochs") for job in jobs if job["id"] in milestone_parents}
    observed = {(group, job["condition"], contrast.get("method", job["method"]), job.get("checkpoint_epoch")):
                job.get("summary", {}).get("miou_pct")
                for group, job, contrast in evaluations}
    coverage_curves = []
    for group, job, contrast in evaluations:
        score = job.get("summary", {}).get("miou_pct")
        method = contrast.get("method", job["method"])
        control = contrast.get("control", DIRECT_CONTROLS.get(method, job["control_method"]))
        base = observed.get((group, job["condition"], control, job.get("checkpoint_epoch")))
        delta = None if base is None or score is None else round(score - base, 4)
        row = {"group": group, "method": method, "condition": job["condition"], "status": job["status"],
               "miou_pct": score, "delta_vs_control_pp": delta, "matched_control": control, "source": job["output"]}
        if milestone_parents:
            row["checkpoint_epoch"] = job.get("checkpoint_epoch", final_epochs.get(job.get("train_job")))
        rows.append(row)
        if not (group.startswith("EXP-HET-P1-C") or group in {"STAGE5-COV-CURVE", "STAGE5-COV-C1"}):
            continue
        summary = job.get("summary", {})
        point_only = job["condition"] == "point_only"
        pure_arm = "b9_fresh_lidar" if group == "STAGE5-COV-C1" else "point_only"
        pure = observed.get((group, "point_only", pure_arm, None))
        # The pure-control curve uses the same predictions in each coverage stratum.
        if group == "STAGE5-COV-C1":
            conditions = HET_COVERAGE_LEVELS if point_only else (job["condition"],)
        else:
            conditions = HET_COVERAGE_LEVELS if method == "point_only" else (contrast["training_condition"],)
        for condition in conditions:
            # A distilled student is still associated with the teacher's training coverage.
            evidence = summary.get("reference_conditions", {}).get(condition, {}) if point_only else summary
            all_group = evidence.get("groups", {}).get("all", {})
            all_coverage = all_group.get("all_points", {}).get("coverage_pct")
            coverage_curves.append({**row, "coverage_condition": condition,
                                    "coverage_all_pct": all_coverage,
                                    "coverage_valid_pct": all_group.get("valid_points", {}).get("coverage_pct"),
                                    "deployment_image_coverage_pct": 0. if point_only else all_coverage,
                                    "delta_vs_independent_lidar_pp": round(score - pure, 4)
                                    if pure is not None and score is not None else None})
    diagnostics = {job["id"]: {"status": job["status"], "output": job["output"],
                               "summary": job.get("summary", {})}
                   for job in jobs if "diagnostic" in job}
    native = {job["official_ptv3"]: {"status": job["status"], "summary": job.get("summary", {})}
              for job in jobs if job.get("official_ptv3")}
    if native:
        native["comparison"] = {
            "author_reported_miou_pct": 80.3,
            "official_weight_miou_pct": native.get("author", {}).get("summary", {}).get("miou_pct"),
            "scratch_weight_miou_pct": native.get("scratch", {}).get("summary", {}).get("miou_pct"),
        }
    campaign.atomic_json(output / "summary.json", {"schema": "phase4_suite_v1", "results": rows,
                                                   "diagnostics": diagnostics,
                                                   **({"official_ptv3": native} if native else {}),
                                                   **({"coverage_curves": coverage_curves} if coverage_curves else {}),
                                                   "status_counts": dict(Counter(j["status"] for j in jobs))})
    proposal_queue.csv_file(output / "comparison.csv", rows)
    proposal_queue.csv_file(output / "coverage_curve.csv", coverage_curves)
    if all(job["status"] in campaign.TERMINAL for job in jobs):
        lines = ["# 配对实验观察", "",
                 "各差值使用同阶段、同条件、同种子的登记对照。短训或单次结果仅支持该协议下的观察。", "",
                 "| 组 | 方法 | 条件 | mIoU % | 直接对照 | 差值 pp | 状态 |",
                 "|---|---|---|---:|---|---:|---|"]
        for r in rows:
            score, delta = r["miou_pct"], r["delta_vs_control_pp"]
            lines.append(f"| {r['group']} | {r['method']} | {r['condition']} | "
                         f"{score if score is not None else '待核验'} | {r['matched_control']} | "
                         f"{delta if delta is not None else '证据不足'} | {r['status']} |")
        if failures := [job for job in jobs if job["status"] in {"failed", "blocked"}]:
            lines.extend(["", "## 失败或依赖阻塞", ""])
            lines.extend(f"- {job['id']} · {job['status']} · {job.get('log', '')}" for job in failures)
        (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def same_runtime_snapshot(output, prior):
    from .throughput import FROZEN_TRAIN, source_hash

    management = {"campaign.py", "phase4_campaign.py", "proposal_queue.py", "diagnostic_campaign.py",
                  "queue_resources.py", "throughput.py", "resource_monitor.py",
                  "artifact_cleanup.py", "export_record.py", "proposal_record.py", "prepare_point_probe.py",
                  "research_window.py", "continuous_campaign.py", "official_ptv3.py", "official_ptv3_identity.py",
                  "dispatch_priority.py", "visual_risk_registry.py", "review_handoff.py",
                  "workspace_audit.py", "resource_audit.py", "resource_discovery.py", "dataset_inventory.py",
                  "opr_diagnostic.py", "opr_nuscenes.py", "core_catalog.py", "core_pool.py",
                  "review_chain.py", "review_first_update.py", "research_resources.py"}

    def sources(run):
        directory = run / "code"
        return {p.relative_to(directory) for p in (directory / "pointcloud_lab").rglob("*.py")
                if p.name not in management and "_frozen_visual" not in p.relative_to(directory).parts}

    current = sources(output)
    comparison = Path("configs/experiments/default_assignment.json")
    trainer = Path("pointcloud_lab/train.py")
    # These exact files differ only by a short-trial exit and its telemetry.
    reviewed = {FROZEN_TRAIN, "1a2f6b39b12c689c27ecac5afbefddc852663a6bf27547e1078eb156dbe398ae"}

    def same_file(name):
        left, right = output / "code" / name, prior / "code" / name
        return (left.is_file() and right.is_file() and
                (left.read_bytes() == right.read_bytes() or
                 name == trainer and {source_hash(left), source_hash(right)} == reviewed))

    return (bool(current) and current == sources(prior)
            and all(same_file(name) for name in current | {comparison}))


def evaluation_groups(metrics):
    return metrics.get("groups") or metrics.get("reference_conditions", {}).get("clean", {}).get("groups", {})


def research_evidence_matches(job, metrics):
    groups = set(job.get("groups", ()))
    if {"EXP-R02-B33-PTV3", "EXP-R02-B34-PTV3", "EXP-R02-C33-ANCHORUP", "EXP-R02-B3-PROJECTION"} & groups:
        if not {"semantic_boundary", "semantic_non_boundary", "small_objects"} <= evaluation_groups(metrics).keys():
            return False
    if {"EXP-R02-C33-ANCHORUP", "EXP-R02-B3-PROJECTION"} & groups and not metrics.get("visual_feature_recovery"):
        return False
    if "EXP-R02-HET-VISPROP" in groups and not metrics.get("pre_post_propagation", {}).get("support_definition"):
        return False
    return True


def matching_research_budget(train, source, receipt, protocol):
    if not any(group.startswith(("EXP-R02-", "EXP-R03-", "EXP-R04-")) for group in train.get("groups", ())):
        return True
    provenance = campaign.optional_json(source / "provenance.json") or {}
    steps = provenance.get("steps_per_epoch")
    attempts, updates = receipt.get("attempts"), receipt.get("optimizer_updates")
    return (isinstance(steps, int) and steps > 0 and receipt.get("epochs") == protocol["epochs"]
            and attempts == steps * protocol["epochs"] and isinstance(updates, int) and 0 < updates <= attempts
            and receipt.get("amp_skipped_steps") == attempts - updates)


def reuse_prior(output, prior, jobs, paths, tokens, *, allow_cleaned_missing=True):
    from .artifact_cleanup import cleanup_receipts

    old = campaign.optional_json(prior / "queue.json")
    old_paths = campaign.optional_json(prior / "paths.json")
    provenance_fields = {"data_root", "info", "config", "weight"}
    if not old or not old_paths or old_paths.get("expected_upstream_commit") != paths.get("expected_upstream_commit"):
        return []
    upstream_relocated = old_paths.get("ditr_root") != paths.get("ditr_root")
    if upstream_relocated:
        if any(not old_paths.get(key) or not paths.get(key)
               or Path(old_paths[key]).resolve() != Path(paths[key]).resolve() for key in provenance_fields):
            return []
    elif any(old_paths.get(key) != paths.get(key) for key in provenance_fields):
        return []
    same_tokens = campaign.optional_json(prior / "tokens.json") == tokens
    snapshots = [campaign.optional_json(p / "code/snapshot.json") or {} for p in (output, prior)]
    new, previous = [snapshot.get("source_git", {}) for snapshot in snapshots]
    same_commit = new.get("sha") and new == previous and not new.get("dirty")
    same_runtime = same_commit or same_runtime_snapshot(output, prior)
    plan = campaign.optional_json(output / "plan.json") or {}
    hold_prior_revision = plan.get("hold_prior_revision", False)
    deliberate_reruns = set(plan.get("recovery_rerun_job_ids", ()))
    verified_history = plan.get("recovery_verified_history", {})
    external_tokens = campaign.optional_json(output / "stf_tokens.json")
    legacy = {"control", "mean", "bilinear", "camera_dropout", "whole_camera_dropout", "gate", "center_select",
              "local_attention", "camera_dropout_half", "uniform_camera_dropout"}
    prior_jobs = [job for job in old["jobs"] if job["status"] in campaign.DONE]
    prior_removed = cleanup_receipts(prior)
    reused = reuse_named_diagnostics(prior, jobs, prior_jobs, paths, tokens) if same_tokens and not upstream_relocated else []
    for train in jobs:
        if (train["kind"] != "train" or train["status"] != "pending"
                or train.get("resume_checkpoint") or train.get("started_at")):
            continue
        if not same_tokens and not any(group.startswith("EXP-R02-") for group in train.get("groups", ())):
            continue
        method = train["method"]
        compatible = same_runtime or (not train["proposal"] and method in legacy)
        resources = set(EXTERNAL_METHODS.get(method, ()))
        if method in C0_METHODS:
            if not paths.get("c0_source"):
                continue
            resources.add("c0_source")
        if method.startswith(("b21_", "b22_")):
            resources.add("nuscenes_samples")
        if any(paths.get(key) != old_paths.get(key) for key in resources):
            continue
        protocol = read_json(output / (train["phase"] + "_protocol.json"))
        desired = [job for job in jobs if job.get("train_job") == train["id"]]
        cleaned_candidate = None
        different_revision = None
        for candidate in prior_jobs:
            if (candidate["kind"], candidate["method"]) != ("train", method):
                continue
            source = Path(candidate["output"])
            old_spec = campaign.optional_json(source / "experiment.json")
            receipt = campaign.optional_json(source / "summary.json")
            status = campaign.optional_json(source / "status.json") or {}
            if (not old_spec or not receipt or status.get("status") != "completed"
                    or old_spec["method"] != method or not campaign.same_budget(protocol, old_spec["protocol"])
                    or not matching_research_budget(train, source, receipt, protocol)):
                continue
            weight = (source / "model/model_last.pth").is_file()
            relative = source.relative_to(prior) / "model/model_last.pth" if source.is_relative_to(prior) else None
            cleaned = (not weight and ("model/model_last.pth" in cleanup_receipts(source) or
                       (relative and relative.as_posix() in prior_removed)))
            proof = verified_history.get(train["id"])
            reviewed = False
            if not compatible and proof and Path(proof["run"]).resolve() == prior.resolve() and proof["train_id"] == candidate["id"]:
                from .common import sha256

                provenance_path = source / "provenance.json"
                reviewed = (not new.get("dirty") and not previous.get("dirty")
                            and proof["historical_source"] == previous.get("sha")
                            and proof["target_source"] == new.get("sha")
                            and provenance_path.is_file() and sha256(provenance_path) == proof["provenance_sha256"]
                            and (weight and sha256(source / "model/model_last.pth") == proof["weight_sha256"]
                                 or cleaned and proof["weight_sha256"] is None))
            if not compatible and not reviewed:
                if cleaned or hold_prior_revision:
                    different_revision = source
                continue
            if upstream_relocated:
                provenance = campaign.optional_json(source / "provenance.json") or {}
                upstream = provenance.get("upstream_git", {})
                source_audit = provenance.get("diagnostic_upstream", {})
                if (upstream.get("sha") != paths["expected_upstream_commit"]
                        or upstream.get("dirty") != "" and not (
                            source_audit.get("sha") == paths["expected_upstream_commit"]
                            and source_audit.get("tracked_clean") is True)):
                    if hold_prior_revision:
                        different_revision = source
                    continue
            comparable = {}
            for eval_job in desired:
                for old_eval in prior_jobs:
                    fields = (("kind", "het_condition", "single_augmentation", "autonomous_profile") if "het_condition" in eval_job
                              else ("kind", "method", "condition", "camera_count", "shift_x", "checkpoint_epoch"))
                    if old_eval.get("train_job") != candidate["id"] or any(
                            old_eval.get(key) != eval_job.get(key) for key in fields):
                        continue
                    evaluated = Path(old_eval["output"])
                    if (campaign.optional_json(evaluated / "status.json") or {}).get("status") != "completed":
                        continue
                    metrics = campaign.optional_json(evaluated / "summary.json")
                    prov = campaign.optional_json(evaluated / "provenance.json")
                    if eval_job["condition"] == "stf_val":
                        cond = proposal_condition_description("stf_val")
                    elif "het_condition" in eval_job:
                        from .het_coverage import condition_description as het_description

                        cond = het_description(eval_job["het_condition"])
                    else:
                        cond = (proposal_condition_description(eval_job["condition"])
                                if train["proposal"] else condition_description(eval_job["camera_count"], eval_job["shift_x"]))
                    if "local_pattern" in eval_job:
                        cond["local_occlusion"] = local_occlusion_description(eval_job["local_pattern"],
                                                                              eval_job["local_fraction"])
                    required_tokens = tokens
                    if eval_job["condition"] == "stf_val":
                        required_tokens = external_tokens
                        if not required_tokens or paths.get("semanticstf_root") != old_paths.get("semanticstf_root"):
                            continue
                    if (metrics and prov and prov.get("tokens") == required_tokens and research_evidence_matches(eval_job, metrics)
                            and bool(prov.get("single_augmentation")) == bool(eval_job.get("single_augmentation"))
                            and (not eval_job.get("autonomous_profile") or prov.get("autonomous_profile"))
                            and (not eval_job.get("propagation_strata") or prov.get("propagation_strata"))
                            and (not eval_job.get("instance_strata")
                                 or prov.get("instance_strata")
                                 and "small_instance_below_1m3" in evaluation_groups(metrics))
                            and (not eval_job.get("archive_paired_predictions")
                                 or prov.get("original_point_pred_cache") and (evaluated / "result").is_dir())
                            and prov.get("evaluation_condition") == cond
                            and prov.get("checkpoint_epoch") == eval_job.get("checkpoint_epoch")
                            and prov.get("paths", {}).get("weight") == str(source / "model/model_last.pth")
                            and (not eval_job.get("scene_confusions") or (evaluated / "scene_confusions.json").is_file())
                            and (eval_job.get("metrics_only") or prov.get("dense_prediction_cache", True))
                            and {"miou_pct", "macc_pct", "oa_pct"}.issubset(metrics)):
                        comparable[eval_job["id"]] = (str(evaluated), campaign.queue_summary(eval_job, metrics))
                        break
            if not weight and len(comparable) != len(desired):
                if cleaned:
                    cleaned_candidate = (source, receipt, comparable)
                continue
            train.update(status="reused", output=str(source), summary=receipt, weights_available=weight)
            if reviewed:
                train["historical_compatibility"] = proof
            reused.append(train["id"])
            for eval_job in desired:
                if eval_job["id"] in comparable:
                    path, metrics = comparable[eval_job["id"]]
                    eval_job.update(status="reused", output=path, summary=metrics)
                    reused.append(eval_job["id"])
                elif (epoch := eval_job.get("checkpoint_epoch")) is not None and not (
                        source / "model" / f"model_epoch_{epoch:03d}.pth").is_file():
                    eval_job.update(status="blocked", error="Historical adaptation snapshot missing for this epoch")
            break
        if train["status"] == "pending" and cleaned_candidate and allow_cleaned_missing and train["id"] not in deliberate_reruns:
            source, receipt, comparable = cleaned_candidate
            train.update(status="reused", output=str(source), summary=receipt, weights_available=False)
            reused.append(train["id"])
            for eval_job in desired:
                if eval_job["id"] in comparable:
                    path, metrics = comparable[eval_job["id"]]
                    eval_job.update(status="reused", output=path, summary=metrics)
                    reused.append(eval_job["id"])
                else:
                    eval_job.update(status="blocked", error="Completed training weights were cleaned; new inference needs a retained compatible checkpoint")
        elif train["status"] == "pending" and different_revision and allow_cleaned_missing and train["id"] not in deliberate_reruns:
            train.update(status="blocked", historical_receipt=str(different_revision),
                         error="Matching historical protocol completed on another source revision; verify compatibility before a deliberate rerun.")
    return reused


def reuse_named_diagnostics(prior, jobs, prior_jobs, paths, tokens):
    from .het_coverage import condition_description as het_description

    reused = []
    fields = ("het_condition", "pool_intervention", "sparse_unpooling", "single_augmentation", "visual_placebo")
    candidates = {tuple(job.get(field) for field in fields): job for job in prior_jobs
                  if job.get("diagnostic") == "het_eval"}
    for job in jobs:
        if job["status"] != "pending" or job.get("diagnostic") != "het_eval":
            continue
        candidate = candidates.get(tuple(job.get(field) for field in fields))
        if not candidate:
            continue
        source = Path(candidate["output"]).resolve()
        if not source.is_relative_to(prior.parent.resolve()):
            continue
        status = campaign.optional_json(source / "status.json") or {}
        prov = campaign.optional_json(source / "provenance.json") or {}
        metrics = campaign.optional_json(source / "summary.json") or {}
        if (status.get("status") != "completed" or prov.get("tokens") != tokens
                or prov.get("evaluation_condition") != het_description(job["het_condition"])
                or prov.get("paths", {}).get("weight") != paths["weight"]
                or prov.get("upstream_git", {}).get("sha") != paths.get("expected_upstream_commit")
                or prov.get("single_augmentation") is not bool(job.get("single_augmentation"))
                or prov.get("visual_pool_intervention") != job.get("pool_intervention")
                or prov.get("sparse_unpooling") != job.get("sparse_unpooling")
                or prov.get("visual_placebo") != job.get("visual_placebo")
                or (job.get("scene_confusions") and not (source / "scene_confusions.json").is_file())
                or prov.get("training_experiment") is not None
                or prov.get("injection_stages") != "all"
                or metrics.get("frames") != len(tokens)
                or not {"miou_pct", "macc_pct", "oa_pct"} <= metrics.keys()):
            continue
        job.update(status="reused", output=str(source), summary=campaign.queue_summary(job, metrics))
        reused.append(job["id"])
    return reused


def reuse_registered(output, preferred, jobs, paths, tokens, runs, *, stopped_queue_sha256=None):
    matches = campaign.optional_json(output / "reuse.json") or {"jobs": [], "sources": {}}
    prior = [Path(preferred)] if preferred else []
    for registry in dict.fromkeys((runs.resolve(), output.parent.resolve())):
        if registry.is_dir():
            for item in sorted(registry.iterdir()):
                if not item.is_dir() or item.is_symlink():
                    continue
                candidates = [item]
                if (item / "sequence.json").is_file():
                    candidates.extend(item / f"{item.name}_{stage}" for stage in ("window", "phase5"))
                prior.extend(path for path in candidates if not path.is_symlink() and path != output and path not in prior)
    terminal = []
    for item in prior:
        state = campaign.optional_json(item / "status.json")
        if state and state["status"] in {"completed", "completed_with_failures", "failed"}:
            terminal.append(item)
        elif item == Path(preferred or ".") and stopped_queue_sha256 and state and state["status"] == "paused_for_review":
            from .common import sha256

            queue = item / "queue.json"
            if sha256(queue) != stopped_queue_sha256 or any(
                    job["status"] == "running" for job in read_json(queue)["jobs"]):
                raise ValueError("Verified stopped queue changed before reuse")
            terminal.append(item)
    for allow_cleaned in (False, True):
        for item in terminal:
            reused = reuse_prior(output, item, jobs, paths, tokens, allow_cleaned_missing=allow_cleaned)
            if reused:
                matches["jobs"] = list(dict.fromkeys((*matches["jobs"], *reused)))
                matches.setdefault("sources", {}).update({key: str(item) for key in reused})
    return matches



def missing_required_reuse(suite, jobs):
    required = set(suite.get("require_reused_training", ()))
    return sorted(job["id"] for job in jobs if job["kind"] == "train"
                  and (job["method"] in required or job["id"] in suite.get("require_reused_job_ids", ()))
                  and job["status"] not in campaign.DONE)


def retain_released_dependencies(suite, jobs, output, tokens, reused):
    """Recover evidence from the sealed origin without executing completed nodes."""
    if not (origin := suite.get("recovery_origin")):
        return
    from .review_chain import released
    from .review_handoff import PROJECT, fixed_location, payload, report_rows

    prior = fixed_location(origin["run"], PROJECT / "runs")
    if prior == output or not released(prior, origin["grant_sha256"]):
        raise ValueError("Recovery requires a separate run and its original verified release")
    queue, digest = payload(prior / "queue.json")
    if digest != origin["queue_sha256"]:
        raise ValueError("The recovery origin changed after plan generation")
    old = {job["id"]: job for job in queue["jobs"]}
    current = {job["id"]: job for job in jobs}
    same_tokens = campaign.optional_json(prior / "tokens.json") == tokens
    for key in suite.get("recovery_completed_job_ids", ()):
        job = current[key]
        previous = old[key]
        if previous["status"] not in campaign.DONE:
            raise ValueError(f"Recovery dependency was never completed: {key}")
        if job["status"] == "reused":
            continue
        old_scope, new_scope = (report_rows([row])[key] for row in (previous, job))
        for scope in (old_scope, new_scope):
            scope.pop("dependencies")
        parent = job.get("train_job")
        same_parent = not parent or (current[parent]["status"] == "reused"
                                     and current[parent]["output"] == old[parent]["output"])
        if (same_tokens and same_parent and job["kind"] != "train" and old_scope == new_scope
                and previous.get("summary") and Path(previous["output"]).is_dir()):
            job.update(status="reused", output=previous["output"], summary=previous["summary"])
            reused["jobs"].append(key)
            reused["sources"][key] = str(prior)
        else:
            job.update(status="blocked", error="Completed December dependency requires matching reusable evidence")

def select_diagnostic_jobs(jobs, groups, identifiers):
    from .research_window import NUMERIC_DIAGNOSTIC_GROUPS

    numeric_groups = set(groups) & NUMERIC_DIAGNOSTIC_GROUPS
    selected = set(identifiers)
    matched = [job for job in jobs if job["id"] in selected and job["phase"] in numeric_groups
               and job["kind"] == "gpu_diag" and job.get("diagnostic") == "first_update" and not job["dependencies"]]
    if len(selected) != len(identifiers) or {job["id"] for job in matched} != selected:
        raise ValueError("--diagnostic-job requires distinct registered first-update IDs with no dependencies")
    return matched


def continuous_diagnostics(jobs):
    # The operator reported CUDA verification for the two current pooling arms.
    skipped = {"STAGE1-DIAG-05__valid_pool", "STAGE1-DIAG-05__valid_both"}
    pilots = {"STAGE1-DIAG-05__control", "STAGE1-DIAG-05-VISUAL__b12_dynamic_current"}
    selected = [job for job in jobs if job["id"] not in skipped]
    present = {job["id"] for job in selected} & pilots
    for job in selected:
        if job["id"] == "STAGE1-DIAG-05-VISUAL__b12_dynamic_current":
            job["require_coverage_pass"] = True
        if job.get("diagnostic") == "first_update" and job["id"] not in pilots:
            job["dependencies"] = list(dict.fromkeys((*job["dependencies"], *sorted(present))))
    return selected, sorted(skipped & {job["id"] for job in jobs})


def hold_frozen_visual_risks(output, jobs):
    from .visual_risk_registry import RISK_TASKS, verify_risk_jobs

    if output.name != "phase4_full_20261130_r01":
        raise ValueError("The visual risk registry only applies to the registered frozen Phase 4 run")
    verify_risk_jobs(jobs)
    if any(job["id"] in RISK_TASKS and job["status"] == "running" for job in jobs):
        raise RuntimeError("Resolve already-running visual risk tasks before protected dispatch")
    for job in jobs:
        if job["id"] in RISK_TASKS and job["status"] == "pending":
            job.update(status="blocked", error="Unqualified frozen visual path; use a separate repaired run")


def continuation_priority(job):
    if job.get("official_ptv3"):
        return 0
    if job.get("diagnostic") == "first_update":
        return 1
    if job["id"].startswith("REDESIGN-"):
        return 2
    if job["id"].startswith("EXP-L2__") and job["method"] in {"control", "p_reject", "p_prior", "p_imgdepth"}:
        return 2
    return 3


def run(args, suite):
    from .artifact_cleanup import SERVER_RUNS, finalize_queue
    from .queue_resources import prepare_resume
    from . import research_window

    output = Path(args.out or ".").resolve()
    window = research_window.request(args)
    grant_file = getattr(args, "review_grant", None)
    grant_digest = getattr(args, "authorize_review", None)
    grant = None
    if grant_file or grant_digest:
        from . import review_handoff

        if (not grant_file or not grant_digest or args.preview or window or args.after
                or not args.continuous or args.gpus != "0,1" or args.method
                or args.restart_paused or args.retention_review or args.diagnostic_job
                or args.archive_paired_predictions or args.workers is not None or args.prefetch_factor is not None
                or args.official_ptv3 or args.hold_unqualified_visual or args.priority_file or args.review_stage):
            raise ValueError("Use the exact approved independent review selection")
        grant = review_handoff.verify_grant(grant_file, grant_digest, output)
        if not args.resume and (args.group != grant["groups"]
                                or Path(args.plan).resolve() != Path(grant["plan"])
                                or Path(args.paths).resolve() != Path(grant["paths"])):
            raise ValueError("Command differs from the approved review grant")
        review_handoff.verify_stop(grant)
    if window:
        research_window.verify_location(window, output)
    if args.with_stf or (args.seed is not None and args.seed != [suite["seed"]]):
        raise ValueError("Suite uses its registered seed. Select EXP-B-WEATHER to run SemanticSTF.")
    phase5 = suite.get("shared_cpu_budget", False)
    continuous = getattr(args, "continuous", False)
    native_inputs = getattr(args, "official_ptv3", None)
    hold_visual = getattr(args, "hold_unqualified_visual", False)
    priority_file = getattr(args, "priority_file", None)
    review_stage = getattr(args, "review_stage", None)
    if (priority_file or review_stage) and not (priority_file and review_stage and hold_visual):
        raise ValueError("Use --priority-file and --review-stage with protected Phase 4 recovery")
    gpus = tuple(getattr(args, "gpus", "0,1").split(","))
    if native_inputs and (not window or not continuous or args.resume):
        raise ValueError("Native PTv3 enrollment requires a fresh, explicitly authorized continuous maintenance run")
    if hold_visual and (not continuous or not args.resume or window):
        raise ValueError("Frozen visual risk holds require resuming the released Phase 4 queue")
    diagnostic_jobs = getattr(args, "diagnostic_job", ())
    if diagnostic_jobs and args.resume:
        raise ValueError("Resume uses the original diagnostic job selection")
    archive_pairs = getattr(args, "archive_paired_predictions", False)
    if archive_pairs and (not phase5 or args.resume or not args.method):
        raise ValueError("Paired predictions require a new Phase 5 queue with a selected --method")
    requested = {key: value for key in ("workers", "prefetch_factor")
                 if (value := getattr(args, key, None)) is not None}
    if requested and (not phase5 or args.resume):
        raise ValueError("Loader overrides require a new Phase 5 queue")
    if requested.get("workers", 0) < 0 or requested.get("prefetch_factor", 1) < 1:
        raise ValueError("Expected nonnegative workers and positive prefetch")
    if args.preview:
        if args.resume:
            raise ValueError("Preview takes a plan, not a running queue")
        resources = campaign.optional_json(Path(args.paths))
        _, jobs, pending = expand(suite, campaign.ROOT, output, args.group,
                                  resources=resources, method=args.method, allow_blocked=True)
        if diagnostic_jobs:
            jobs = select_diagnostic_jobs(jobs, args.group, diagnostic_jobs)
        if suite.get("continuous_diagnostics"):
            jobs, _ = continuous_diagnostics(jobs)
        if args.retention_review:
            from .artifact_cleanup import validate_training_review

            validate_training_review(read_json(args.retention_review), jobs)
        preview = {"jobs": dict(Counter(j["kind"] for j in jobs)), "pending": pending,
                   "predeclared_evidence_only_training": [j["id"] for j in jobs if j.get("discard_weight_reason")],
                   "resource_config_checked": resources is not None,
                   **({"archive_paired_predictions": archive_pairs} if phase5 else {}),
                   "configured_groups": sorted({g.split("/")[0] for j in jobs for g in j["groups"]})}
        if phase5:
            preview.update(loader_overrides=requested,
                           shared_nodes=dict(Counter(j["kind"] for j in jobs if len(j["groups"]) > 1)),
                           merged_memberships=dict(Counter(j["kind"] for j in jobs
                                                         for _ in range(len(j["groups"]) - 1))))
        if suite.get("require_reused_training"):
            preview["historical_parent_training_requires_reuse"] = missing_required_reuse(suite, jobs)
        if getattr(args, "preview_details", False):
            preview["nodes"] = [{key: job.get(key) for key in
                                 ("id", "kind", "method", "groups", "dependencies", "het_comparisons",
                                  "propagation_strata")}
                                for job in jobs]
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        return
    if suite.get("requires_review_grant") and grant is None:
        raise ValueError("This research suite requires a review grant with real first-update qualification")
    campaign.validate_server_output(output)
    if args.resume:
        if args.method or args.group or args.after or args.retention_review:
            raise ValueError("Resume uses the original stage selection and protocol snapshots")
        paths = read_json(output / "paths.json")
        selection = read_json(output / "selection.json")
        if selection.get("maintenance") != window:
            raise ValueError("Resume must use the original explicit maintenance authorization")
        if selection.get("review_grant_sha256") != grant_digest:
            raise ValueError("Resume requires the original review authorization")
        tokens = read_json(output / "tokens.json")
    else:
        paths = read_json(args.paths)
        protocols, jobs, pending = expand(suite, campaign.ROOT, output, args.group, paths, args.method)
        if diagnostic_jobs:
            jobs = select_diagnostic_jobs(jobs, args.group, diagnostic_jobs)
        skipped_diagnostics = []
        if suite.get("continuous_diagnostics"):
            jobs, skipped_diagnostics = continuous_diagnostics(jobs)
        if window:
            research_window.validate_selection(suite, args.group, jobs, protocols)
        if native_inputs:
            from . import official_ptv3
            from .diagnostic_upstream import audit_upstream
            from .point_lineage import PARENT

            native = official_ptv3.verify_inputs(read_json(native_inputs))
            try:
                audit_upstream(paths)
            except (OSError, ValueError) as error:
                pending["strict_ditr_source"] = str(error)
                for job in jobs:
                    if job.get("visual_candidate_audit") or (
                        job["kind"] == "train" and job["method"] in C0_METHODS | {PARENT}
                    ):
                        job.update(status="blocked", error=f"Strict DITR source preflight: {error}")
            jobs = official_ptv3.jobs(output) + jobs
        if grant:
            jobs, unavailable = review_handoff.restrict(grant, jobs, prune_unavailable="excluded" in grant,
                                                        controls=suite.get("review_controls"))
            review_handoff.check_training_protocols(grant, protocols, jobs)
            pending["review_unavailable_jobs"] = unavailable
        c0_job = next((job for job in jobs if job["kind"] == "train" and job["method"] in C0_METHODS), None)
        if c0_job:
            try:
                paths["c0_source"] = validate_c0(paths, protocols[c0_job["phase"]])
            except (KeyError, ValueError, OSError) as error:
                if not grant:
                    raise
                for job in jobs:
                    if job["method"] in C0_METHODS:
                        job.update(status="blocked", error=str(error))
        if not (window or grant) and (phase5 or suite.get("requires_prior_run")) and any(job["kind"] != "cpu_diag" for job in jobs):
            if not args.after:
                raise ValueError("GPU dispatch requires --after with the previous project GPU run")
            prior = Path(args.after).resolve(strict=True)
            campaign.validate_server_output(prior)
            if output.is_relative_to(prior):
                raise ValueError("Previous GPU run must be separate from the new output")
        if not jobs and not grant:
            raise ValueError(f"Selected stages have no runnable jobs: {pending}")
        if archive_pairs:
            selected_evals = [job for job in jobs if job.get("propagation_strata") and
                              job["het_condition"] == "only_front"]
            if not selected_evals:
                raise ValueError("The selected method has no registered fixed-front propagation evaluation")
            for job in selected_evals:
                job["archive_paired_predictions"] = True
        stf_coverage_only = all(job.get("dataset") == "semanticstf" and job["kind"] == "cpu_diag" for job in jobs)
        tokens = [] if stf_coverage_only or not jobs else [str(row["lidar_token"]) for row in load_infos(paths["info"])]
        expected = suite.get("validation_frames")
        if any(job["kind"] == "eval" and job.get("het_condition") not in (None, "stf_val") for job in jobs):
            if expected not in (None, NUSCENES_VALIDATION_FRAMES):
                raise ValueError("Named nuScenes evaluation requires the registered full validation split")
            expected = NUSCENES_VALIDATION_FRAMES
        if jobs and expected is not None and (len(tokens) != expected or len(set(tokens)) != expected):
            raise ValueError(f"This suite requires {expected} distinct validation frames")
        external = None
        if any(job.get("condition") == "stf_val" for job in jobs):
            from .semanticstf import validation_tokens

            external = validation_tokens(paths["semanticstf_root"])
        selection = {"after": str(Path(args.after).resolve()) if args.after else None,
                     "groups": args.group, "method": args.method, "pending": pending}
        if diagnostic_jobs:
            selection["diagnostic_jobs"] = diagnostic_jobs
        if skipped_diagnostics:
            selection["operator_verified_cuda_skips"] = skipped_diagnostics
        if window:
            selection["maintenance"] = window
        if grant:
            selection["review_grant_sha256"] = grant_digest
        from .artifact_cleanup import validate_training_review

        review = validate_training_review(read_json(args.retention_review), jobs) if args.retention_review else None
        fresh_dir(output)
        (output / "jobs").mkdir()
        (output / "logs").mkdir()
        shutil.copytree(campaign.ROOT / "pointcloud_lab", output / "code/pointcloud_lab",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if any(job.get("visual_variant") == "frozen" for job in jobs):
            from .visual_numeric import archive_frozen_sources

            archive_frozen_sources(campaign.ROOT, output / "code/pointcloud_lab/_frozen_visual")
        experiment = Path("configs/experiments/default_assignment.json")
        (output / "code" / experiment.parent).mkdir(parents=True)
        shutil.copy2(campaign.ROOT / experiment, output / "code" / experiment)
        provenance = {"source_git": git_state(campaign.ROOT), "created_at": timestamp()}
        for name, payload in (("code/snapshot", provenance), ("plan", suite), ("paths", paths),
                              ("tokens", tokens), ("selection", selection), ("provenance", provenance)):
            write_json(output / (name + ".json"), payload)
        if native_inputs:
            write_json(output / "official_ptv3.json", native)
        for name, protocol in protocols.items():
            write_json(output / (name + "_protocol.json"), protocol)
        if requested:
            resources = output / "resources"
            resources.mkdir()
            campaign.atomic_json(resources / "current.json", {
                "id": "launch", "settings": requested,
                "eligible_job_ids": [j["id"] for j in jobs if j["kind"] == "train"],
            })
        if external is not None:
            write_json(output / "stf_tokens.json", external)
        if review:
            write_json(output / "retention_review.json", review)
        if grant:
            campaign.atomic_json(output / "review_inputs.json", review_handoff.seal_inputs(output))
        campaign.atomic_json(output / "queue.json", {"jobs": jobs, "updated_at": timestamp()})
    priority_record = output / "resources" / "dispatch_priority.json"
    ranks, selected_ids = None, None
    builder = command
    with campaign.controller_lock(output):
        if args.resume:
            from .maintenance import OPEN, read_marker

            if read_marker(output).get("status") in OPEN:
                raise RuntimeError("Release the authorized maintenance window before resuming dispatch")
            jobs = read_json(output / "queue.json")["jobs"]
            if grant:
                if len(review_handoff.restrict(grant, jobs)[0]) != len(jobs):
                    raise ValueError("The initialized queue has tasks outside the approved whitelist")
                if read_json(output / "review_inputs.json") != review_handoff.seal_inputs(output):
                    raise ValueError("Initialized protocol, data registry or code snapshot changed")
            if priority_record.exists() and not priority_file:
                raise RuntimeError("Resume this reviewed Phase 4 dispatch with an explicit priority file and review stage")
        if priority_file:
            from .dispatch_priority import build_scope
            from .maintenance import frozen_controller_call

            policy = read_json(priority_file)
            ranks, selected_ids, closure = build_scope(policy, jobs, review_stage)

            def builder(job, run, _index, frames):
                return frozen_controller_call(run, "command", [job, frames])
        pause = campaign.optional_json(output / "resources/pause.json") or {}
        if pause.get("status") == "stopping":
            raise RuntimeError("Finish the targeted performance pause before resuming this queue")
        if not (window or grant):
            campaign.atomic_json(output / "controller.json", {"pid": os.getpid(), "started_at": timestamp()})
        active_attempt = not (window or grant)
        try:
            if selection["after"]:
                campaign.wait_for_prior(Path(selection["after"]), output)
            with ExitStack() as session:
                lock_fds, execution = (), nullcontext()
                if window:
                    proof, lock_fds = session.enter_context(research_window.admit(window, output))
                    execution = research_window.record_execution(output, proof)
                elif grant:
                    execution = review_handoff.admit(grant, grant_digest, output)
                elif any(job["kind"] != "cpu_diag" for job in jobs):
                    session.enter_context(campaign.project_gpu_lock(output))
                with execution as receipt:
                    if grant:
                        receipt, lock_fds = receipt
                    active_attempt = True
                    if window or grant:
                        campaign.atomic_json(output / "controller.json", {"pid": os.getpid(), "started_at": timestamp()})
                    prior_status = campaign.optional_json(output / "status.json") if priority_file else None
                    if args.resume:
                        resumed = prepare_resume(output, jobs, args.restart_paused)
                        if resumed:
                            campaign.atomic_json(output / "queue.json", {"jobs": jobs, "updated_at": timestamp()})
                            campaign.atomic_json(output / "resources/pause.json", resumed)
                    if hold_visual:
                        hold_frozen_visual_risks(output, jobs)
                    if priority_file:
                        priority_record.parent.mkdir(exist_ok=True)
                        record = {"stage": review_stage, "gpus": list(gpus), "policy": policy,
                                  "dispatch_source": git_state(campaign.ROOT), "created_at": timestamp(),
                                  "frozen_source": campaign.optional_json(output / "code/snapshot.json"),
                                  "prior_status": prior_status,
                                  "additional_dependencies": sorted(closure)}
                        campaign.atomic_json(priority_record, record)
                        archive = priority_record.parent / "dispatch_priority_history"
                        archive.mkdir(exist_ok=True)
                        stamp = record["created_at"].replace(":", "").replace("+", "_").replace(".", "_")
                        campaign.atomic_json(archive / f"{stamp}.json", record)
                    if suite.get("reuse_prior_runs", True) and any(
                            job["status"] == "pending" and
                            (job["kind"] == "train" or job.get("diagnostic") == "het_eval") for job in jobs):
                        prior = (str(review_handoff.locations()[0]) if grant else
                                 window["run"] if window else selection["after"])
                        reused = reuse_registered(output, prior, [job for job in jobs if not job.get("official_ptv3")],
                                                 paths, tokens, SERVER_RUNS,
                                                 stopped_queue_sha256=receipt["proof"]["frozen_queue_sha256"]
                                                 if grant else None)
                        retain_released_dependencies(suite, jobs, output, tokens, reused)
                        campaign.atomic_json(output / "queue.json", {"jobs": jobs, "updated_at": timestamp()})
                        campaign.atomic_json(output / "reuse.json", reused)
                    if unresolved := missing_required_reuse(suite, jobs):
                        if not grant:
                            raise RuntimeError("Historical training needs verified reuse or a deliberate rerun decision: "
                                               + ", ".join(unresolved))
                        for job in jobs:
                            if job["id"] in unresolved:
                                job.update(status="blocked", error="Historical parent lacks verified reuse")
                    if grant:
                        review_handoff.attach_controls(suite, jobs)
                        qualification_file = paths.get("review_gpu_qualifications")
                        qualification = campaign.optional_json(Path(qualification_file)) if qualification_file else {}
                        staged = review_handoff.hold_unqualified(
                            jobs, qualification, grant, output, lock_fds,
                            qualify_at_dispatch=suite.get("qualify_at_dispatch", False))
                        if staged:
                            def builder(job, run, by_id, frames):
                                args = command(job, run, by_id, frames)
                                if job["id"] in staged:
                                    return review_handoff.qualification_command(args, run, job, staged[job["id"]], grant)
                                return args
                        review_handoff.attach_controls(suite, jobs)
                        campaign.atomic_json(output / "queue.json", {"jobs": jobs, "updated_at": timestamp()})
                    campaign.atomic_json(output / "status.json", {"status": "running", "started_at": timestamp()})
                    shared_cpu = None
                    if phase5 and jobs:
                        from .queue_resources import loader_budget
                        from .resource_monitor import inventory

                        shared_cpu = loader_budget(inventory(include_gpu=False, data_paths=[
                            paths[key] for key in ("data_root", "decoded_train_cache", "decoded_val_cache")
                            if paths.get(key) and Path(paths[key]).exists()
                        ]))
                    state = campaign.execute_queue(output, jobs, len(tokens), command_builder=builder, reporter=report,
                                                   managed_resources=True, shared_cpu=shared_cpu, gpus=gpus,
                                                   selected_ids=selected_ids,
                                                   **({"scene_gate": review_handoff.check_scene_gate} if grant and
                                                       any(job.get("scene_gate") for job in jobs) else {}),
                                                   **({"pause_shared_errors": True, "priority": (
                                                       (lambda job: ranks.get(job["id"], len(ranks)))
                                                       if ranks is not None else continuation_priority)}
                                                      if continuous else {}),
                                                   **({"lock_fds": lock_fds} if lock_fds else {}))
                    campaign.atomic_json(output / "status.json", {"status": state, "ended_at": timestamp()})
                    if receipt is not None:
                        receipt.update(status=state, job_status_counts=dict(Counter(job["status"] for job in jobs)))
                active_attempt = False
                if state in {"completed", "completed_with_failures"}:
                    if any(job.get("scene_confusions") and job["id"].startswith("REDESIGN-") for job in jobs):
                        from .compare import suite_scene_comparisons

                        campaign.atomic_json(output / "scene_comparisons.json",
                                             {"comparisons": suite_scene_comparisons(jobs)})
                    try:
                        result = finalize_queue(output, jobs, SERVER_RUNS,
                                                **({"evidence_only": True} if continuous else {}))
                        final = {"status": "completed", **result}
                    except (OSError, ValueError, KeyError) as error:
                        final = {"status": "failed", "error": str(error)}
                        print(f"Retention/evidence finalization needs attention: {error}", flush=True)
                    campaign.atomic_json(output / "artifact_finalize.json", final)
        except BaseException as error:
            if active_attempt:
                campaign.atomic_json(output / "status.json", {
                    "status": "failed", "ended_at": timestamp(), "error": str(error)})
            raise
