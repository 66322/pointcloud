"""Index the existing experiment registry and verified lightweight receipts."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

from .campaign import same_budget
from .common import read_json
from .experiment_registry import B_RESEARCH, UNIMODAL_REUSE
from .phase4_campaign import evaluation_contrast, expand
from .phase4_methods import DIRECT_CONTROLS
from .throughput import measured_window
from .scene_metrics import SCENE_CONFUSIONS, paired_scene_summary

ROOT = Path(__file__).resolve().parents[1]
PLANS = {4: "phase4_b1_b25_suite", 5: "phase5_heterogeneous_suite", "r03": "research_continuation_r03",
         "r04": "research_methods_r04"}
TERMINAL = {"completed", "reused", "failed", "blocked"}
DIAGNOSTICS = {"cpu_diag", "diag_eval", "gpu_diag"}
RECEIPT_SCHEMAS = {"server_receipt_v1", "server_receipt_v2"}
METHOD_ID = re.compile(r"^[bB](\d+)(?:_|$)")
TASK_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,179}")
RESEARCH = {**B_RESEARCH, 26: ("F1/EFF", None), 27: ("F2/M/EFF", None),
            28: ("T/EFF", None), 29: ("Q/M/EFF", None), 30: ("F2/M/HET", None),
            31: ("F2/M/HET", None), 32: ("F1/F3", None), 33: ("F2/F3/M", None),
            34: ("F2/A", None), 35: ("F1/Q/EFF", None), 36: ("T/M", None), 37: ("F1/F2/M", None)}
ADDITIONAL = {
    "EXP-R03-INDEPENDENT-GATE": "F3/Q/M", "EXP-R03-METRIC-OFFSET": "F3/A",
    "EXP-R03-METRIC-LOCAL": "F2/F3/A",
    "EXP-D0": "M/HET", "EXP-D2": "A/Q/M", "EXP-D3": "Q/M", "EXP-D4": "M/T/HET",
    "EXP-L1": "HET", "EXP-B-WEATHER": "HET", "EXP-B-OVERLAP": "HET",
    "EXP-HET-P1-B": "F1/F2/F3/A/M/T", "EXP-HET-P1-C": "F2/F3/M",
    "EXP-P2-BoundaryProp": "F2/F3/M/HET", "EXP-P2-ProtoMatch": "F2/M/HET",
    "EXP-P2-RegionProp": "F2/M/HET/EFF", "EXP-P3-LiteArch": "EFF",
    "STAGE1-DIAG-04": "F2/F3", "STAGE1-A-SYNC": "F2/F3",
    "STAGE2-IMG-01": "F1/EFF", "STAGE2-IMG-02": "F1/A/EFF", "STAGE2-PT-01": "F2/F3/EFF",
    "STAGE2-IMG-03": "F1", "STAGE2-PT-02": "F2/HET", "STAGE2-PT-POOL": "F2/M",
    "STAGE2-VIEW-01": "F3/A/Q", "STAGE2-CORR-01": "A", "STAGE2-QUAL-01": "Q",
    "STAGE2-DIST-01": "F2/M/HET", "STAGE2-MISS-01": "M/Q", "STAGE2-PROP-01": "M/HET",
    "STAGE5-COV-CURVE": "HET/M", "STAGE5-COV-C1": "HET/M",
    "STAGE2-FUS-01": "F3/Q", "STAGE2-C-TRANSFER": "F2/F3/M", "STAGE4-ARCH-MVP": "F2/F3/M/EFF",
    "STAGE4-ARCH-CORE": "F2/F3/M/EFF",
    "STAGE4-ARCH-TTA": "F2/F3/M/EFF", "STAGE5-ARCH-STF": "HET/Q/M",
    "EXP-P2-BoundaryK": "F2/F3/M/HET", "EXP-P2-ProtoCandidates": "F2/M/HET",
}
STAGE_CANDIDATES = {"EXP-P2-BoundaryProp": [6, 24, 30], "EXP-P2-ProtoMatch": [6, 31],
                    "EXP-P2-RegionProp": [6, 27], "EXP-HET-P1-B": [1, 6, 9, 13, 18, 19, 21, 25],
                    "EXP-HET-P1-C": [6, 18, 19, 25], "EXP-EFF-1": [29], "EXP-EFF-2": [26],
                    "EXP-EFF-4": [28]}
DOCUMENTED = ("EXP-EFF-1", "EXP-EFF-2", "EXP-EFF-4", "EXP-HET-P2-SK", "EXP-HET-P2-OCC",
              "EXP-HET-P2-WAYMO", "EXP-HET-P2-INDOOR", "EXP-HET-P3-XFER", "EXP-HET-P3-CAUSAL")
HISTORICAL = {
    "env_baseline_audit_20261101": ("F/HET", "environment_preflight", "dependency and baseline asset audit"),
    "view_assignment_fullval_20261101_r02": ("F/F3/HET", "formal_evaluation", "historical multi-view assignment"),
    "finetune_stage1_20261101_r02": ("F/F3/Q/M", "formal_evaluation", "two-epoch fusion and missing-image controls"),
    "multi_route_20261101_r01": ("F/F3/A/Q/M", "formal_evaluation_and_failures", "ten-epoch and missing-image controls"),
    "coverage_overlap_range_pilot100_20261101": ("F/F3/HET", "geometry_only_reusable", "label mapping correction applies"),
    "het_d1_semanticstf_val_20261201": ("A/Q/HET", "local_real_cpu_geometry", "250 validation frames"),
    "het_p2_sk_native_frame08_20261201": ("M/HET", "local_real_cpu_native_input", "one official validation frame"),
}
PURPOSES = {
    "EXP-L1": "Measure clean fusion and robustness to fixed camera loss after ten-epoch fine-tuning",
    "EXP-L-RECOVERY": "Measure local fusion, observation masking, camera loss and pixel-shift interventions",
    "EXP-D0": "Locate sensitivity to removing visual information or injecting it at individual levels",
    "EXP-D2": "Measure spatial sensitivity to RGB erasure and texture displacement",
    "EXP-D3": "Compare calibration strategies with separate fitting and evaluation scenes",
    "EXP-D4": "Measure geometry-only coverage recovered by a previous frame under camera outages",
    "EXP-B-TIME-ONLINE": "Compare causal online scores against the single-frame arm on identical scenes",
    "EXP-B-INSTANCE-SIZE": "Stratify same-weight predictions by official annotated object boxes",
    "EXP-B-OVERLAP": "Compare multi-view aggregation on identical validation points by overlap",
}
TREATMENTS = {
    "control": "Native DITR visual assignment and decoder injection",
    "mean": "Mean over surviving geometrically valid camera views",
    "gate": "Learned per-point visual-residual gate in the decoder",
    "center_select": "Select one valid view by distance to the image center",
    "center_weighted": "Average valid views with center-distance weights",
    "bilinear": "Continuous bilinear point-to-token interpolation",
    "local_attention": "Train a query over the valid 3×3 token neighborhood",
    "camera_dropout": "Independent camera-mask dropout with registered probability",
    "camera_dropout_half": "Independent camera-mask dropout with p=0.5",
    "whole_camera_dropout": "Mask all camera correspondence for a sampled training frame",
    "uniform_camera_dropout": "Sample the number of retained cameras uniformly from 0 through 6",
    "valid_pool": "Propagate visual support with an observation-aware pooling reduction",
    "valid_both": "Combine observation-aware pooling and post-projection validity masking",
}


def candidate_ids(label):
    numbers = set()
    for first, last in re.findall(r"B(\d+)(?:\.\d+)?(?:-B(\d+))?", label):
        numbers.update(range(int(first), int(last or first) + 1))
    return numbers


def directions(candidate_ids, stages):
    labels = {line for number in candidate_ids for line in RESEARCH[number][0].split("/")}
    for stage in stages:
        stage = stage.removesuffix("-10EP")
        labels.update(ADDITIONAL.get(stage, "").split("/"))
        if stage.startswith("EXP-HET"):
            labels.add("HET")
        if stage.startswith("EXP-EFF"):
            labels.add("EFF")
        if stage.startswith(("EXP-HET-D2", "EXP-HET-P1-A", "EXP-HET-P2-SK", "EXP-HET-P2-OCC")):
            labels.add("M")
    if labels.intersection({"F1", "F2", "F3"}):
        labels.add("F")
    return sorted(labels - {""})


def plan_index(root):
    stages, jobs, pending = {}, {}, {}
    for phase, name in PLANS.items():
        spec = read_json(root / "configs/training" / (name + ".json"))
        for stage in spec["stages"]:
            key = stage["id"]
            numbers = sorted(candidate_ids(stage.get("b_id", "")) |
                             set(STAGE_CANDIDATES.get(key.removesuffix("-10EP"), ())))
            stages[key] = {"phase": phase, "candidate_ids": numbers, "directions": directions(numbers, [key]),
                           "tier": stage["tier"], "selected_by_default": stage.get("default", True)}
        selected = () if phase == 4 else tuple(stage["id"] for stage in spec["stages"])
        _, nodes, gaps = expand(spec, root, root / "runs/read_only_preview", selected)
        jobs[phase] = unique_jobs(nodes)
        pending[phase] = gaps
    for key in DOCUMENTED:
        numbers = STAGE_CANDIDATES.get(key, [])
        stages[key] = {"phase": 5, "candidate_ids": numbers, "directions": directions(numbers, [key]),
                       "tier": "documented_standalone_or_future", "selected_by_default": False}
    return stages, jobs, pending


def unique_jobs(jobs):
    result = {}
    for job in jobs:
        key = job["id"]
        if not TASK_ID.fullmatch(key) or key in result:
            raise ValueError(f"Invalid or duplicate job ID: {key}")
        result[key] = job
    return result


def snapshots(inbox, run_id):
    if not TASK_ID.fullmatch(run_id):
        raise ValueError("Invalid run ID")
    base = inbox / run_id
    if base.resolve() != base:
        raise ValueError("Unsafe receipt directory")
    receipts = []
    for path in base.glob("*/progress.json"):
        if path.resolve() != path:
            raise ValueError(f"Unsafe snapshot path: {path.name}")
        observed = read_json(path)
        if observed["schema"] not in RECEIPT_SCHEMAS or observed["run_id"] != run_id:
            raise ValueError(f"Invalid snapshot schema or run ID at {path.parent.name}")
        jobs = unique_jobs(observed["jobs"])
        if len(jobs) != observed["total_jobs"] or Counter(j["status"] for j in jobs.values()) != observed["status_counts"]:
            raise ValueError(f"Job totals differ at {path.parent.name}")
        at = datetime.fromisoformat(observed["observed_at"])
        if at.utcoffset() is None:
            raise ValueError("Snapshot timestamp must include a timezone")
        receipts.append((at, path, observed, jobs))
    return sorted(receipts)


def load_terminal(inbox, receipt, jobs):
    run_id = receipt["run_id"]
    terminal = {}
    for key, reference in receipt["terminal_evidence"].items():
        parts = Path(reference).parts
        if (len(parts) != 4 or parts[0] != run_id or parts[1] in {".", ".."}
                or parts[2:] != ("jobs", key + ".json") or key not in jobs):
            raise ValueError(f"Unsafe or unrelated evidence reference for {key}")
        path = inbox.joinpath(*parts)
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or unsafe evidence for {key}")
        record = read_json(path)
        expected = jobs[key]
        if (record["run_id"], record["id"], record["kind"], record["status"]) != (
                run_id, key, expected["kind"], expected["status"]) or expected["status"] not in TERMINAL:
            raise ValueError(f"Evidence identity/status mismatch for {key}")
        terminal[key] = record
    return terminal


def job_context(job, planned, item, stages):
    groups = job.get("groups") or item.get("groups") or planned.get("groups") or [job["id"].split("__")[0]]
    stage_ids = {g.split("/")[0] for g in groups}
    method = METHOD_ID.match(job.get("method") or "")
    # Named treatments get their own candidate direction, while shared controls keep all group links.
    labels = {int(method[1])} if method and int(method[1]) in RESEARCH else set()
    if not labels:
        labels = {number for key in stage_ids for number in stages.get(key, {}).get("candidate_ids", ())}
    return {"groups": groups, "group_source": ("frozen_receipt" if job.get("groups") or item.get("groups")
                                               else "current_plan" if planned.get("groups") else "id_prefix"),
            "candidate_ids": sorted(labels), "directions": directions(labels, stage_ids)}


def artifact(record, key):
    files = record.get("artifacts", {})
    return files.get(key) or files.get("result/" + key) or {}


def facts(job, record):
    summary = artifact(record, "summary.json")
    provenance = artifact(record, "provenance.json")
    audit = artifact(record, "model_audit.json")
    runtime = artifact(record, "runtime.json")
    state = job["status"]
    result = {"queue_status": state, "artifact_status": artifact(record, "status.json").get("status"),
              "source_snapshot": (provenance.get("source_snapshot") or {}).get("source_git"),
              "diagnostic_execution": summary.get("execution"),
              "upstream_sha": (provenance.get("upstream_git") or {}).get("sha"),
              "resources": record.get("resources"),
              "failure_category": record.get("failure_category"), "exit_code": record.get("exit_code"),
              "artifact_fields": sorted(record.get("artifacts", {})), "omitted": record.get("omitted", {})}
    if job["kind"] == "train":
        protocol = provenance.get("protocol") or artifact(record, "experiment.json").get("protocol", {})
        result["budget"] = {key: protocol.get(key) for key in ("epochs", "batch_size", "seed", "workers", "prefetch_factor")}
        result["training_protocol"] = protocol or None
        result["scheduler"] = provenance.get("scheduler")
        result["initialization"] = {key: provenance.get(key) for key in (
            "initial_weight_name", "initial_weight_bytes", "point_initialization", "visual_initialization",
            "upstream_config_name", "checkpoint_loading", "amp", "augmentation_seed")}
        result["effective_loader"] = (artifact(record, "loader_resume.json")
                                      or artifact(record, "loader.json") or provenance.get("loader") or None)
        result["actual"] = {key: summary.get(key) for key in (
            "attempts", "optimizer_updates", "amp_skipped_steps", "peak_allocated_bytes", "wall_seconds_this_invocation")}
        result["actual"].update({key: provenance.get(key) for key in ("steps_per_epoch", "train_frames_per_epoch",
                                                                    "samples_used_per_epoch", "total_attempted_steps")})
        result["training_tail_windows"] = record.get("training_tail_windows")
        result["recent_training_window"] = recent_training_window(
            result["training_tail_windows"] or [], result["budget"]["batch_size"])
        result["training_completed"] = state == "completed" and result["artifact_status"] == "completed"
    else:
        result["evaluation_completed"] = (job["kind"] == "eval" and state == "completed"
                                          and result["artifact_status"] == "completed" and score(record) is not None)
        result["test_augmentation"] = {"single": provenance.get("single_augmentation"), "count": audit.get("test_aug_count")}
        result["evaluation_condition"] = provenance.get("evaluation_condition")
        result["ordered_frame_count"] = provenance.get("ordered_frame_count") or (
            len(provenance["tokens"]) if isinstance(provenance.get("tokens"), list) else summary.get("frames"))
        frames = frame_digest(provenance)
        result["ordered_frame_sha256"] = frames[1] if frames else None
        weight = (provenance.get("paths") or {}).get("weight")
        result["evaluation_protocol"] = {"dataset": job.get("dataset") or (
            "semanticstf" if job.get("condition") == "stf_val" else None),
            "weight_name": Path(weight).name if isinstance(weight, str) else None,
            "weight_bytes": provenance.get("weight_bytes"), "counterfactual": provenance.get("counterfactual"),
            "injection_stages": provenance.get("injection_stages"), "memory": provenance.get("ordered_memory")}
        result["resource_metrics"] = {key: runtime.get(key) for key in
                                      ("frames", "peak_allocated_bytes", "wall_seconds_with_io_tta_logging", "pipeline",
                                       "wall_seconds", "wall_seconds_this_invocation")}
        result["metrics"] = {key: summary[key] for key in (
            "miou_pct", "macc_pct", "oa_pct", "per_class", "stratified", "comparison_stratified", "groups",
            "comparison_minus_original_miou_pp", "metrics_by_camera_count", "counts", "reference_conditions",
            "pre_post_propagation", "boundary_propagation", "prototype_match", "baseline", "comparison",
            "intervention_agreement", "fit_epochs", "partition", "difficulty", "results", "dynamic_scope",
            "historical_camera_age_ms_range", "history_new_pct_of_paired_current_uncovered",
            "retained_current_names", "outage", "definition", "labelled_points", "target_support", "iou_pct",
            "miou_present_pct", "miou_fixed16_pct", "macc_fixed16_pct", "present_union_classes",
            "fusion_quadrants_by_visual_stratum", "darkening_intensity_factor", "by_class_and_volume",
            "semantic_metrics_by_volume", "volume_thresholds_m3", "scope", "git_checkpoint",
            "checkpoint_signature", "protocol", "intervention", "contrast")
                             if key in summary}
    return result


def evidence_scope(job, entry):
    kind = job["kind"]
    if job["status"] not in TERMINAL:
        return "plan_or_progress_only"
    if job["status"] in {"failed", "blocked"}:
        return "execution_failure_or_dependency"
    if kind == "train":
        epochs = entry["budget"]["epochs"]
        return {2: "two_epoch_training", 10: "ten_epoch_training"}.get(epochs, "training")
    if kind == "eval":
        return ("formal_full_validation" if entry["ordered_frame_count"] == 6019
                else "formal_evaluation_scope_from_receipt")
    if kind == "diag_eval":
        return "fixed_weight_diagnostic"
    return "cpu_analysis" if kind == "cpu_diag" else "gpu_diagnostic"


def registered_jobs(receipt, jobs, contexts, records, deltas, plan):
    comparisons = defaultdict(list)
    for delta in deltas:
        comparisons[delta["job"]].append(delta)
    entries = {}
    for key, job in jobs.items():
        entry = facts({**plan.get(key, {}), **job}, records.get(key, {}))
        reference = receipt["terminal_evidence"].get(key)
        entries[key] = {
            **contexts[key], **entry,
            "kind": job["kind"], "condition": job["condition"], "method": job["method"],
            "phase": job.get("phase"),
            "dependencies": job["dependencies"],
            "purpose": {group: PURPOSES[group.split("/")[0]] for group in contexts[key]["groups"]
                        if group.split("/")[0] in PURPOSES},
            "treatment": TREATMENTS.get(job["method"]),
            "evidence_scope": evidence_scope(job, entry),
            "evidence": reference,
            "comparisons": comparisons[key],
        }
    for entry in entries.values():
        parents = [key for key in entry["dependencies"] if entries.get(key, {}).get("kind") == "train"]
        if entry["kind"] != "train" and len(parents) == 1:
            train = entries[parents[0]]
            entry["training_context"] = {key: train.get(key) for key in (
                "budget", "initialization", "effective_loader", "actual", "training_protocol", "scheduler", "evidence")}
    return entries


def recent_training_window(rows, batch):
    if type(batch) is not int or batch < 1:
        return None
    complete = [row for row in rows if all(k in row for k in ("step", "wall_seconds", "data_wait_seconds"))]
    last_invocation = 0
    for i, (before, after) in enumerate(zip(complete, complete[1:]), 1):
        if (after["step"] <= before["step"] or after["wall_seconds"] < before["wall_seconds"]
                or after["data_wait_seconds"] < before["data_wait_seconds"]):
            last_invocation = i
    rows = complete[last_invocation:]
    return measured_window(rows, rows[0]["step"], rows[-1]["step"], batch) if len(rows) >= 3 else None


def score(record):
    value = artifact(record, "summary.json").get("miou_pct")
    return value if type(value) in (int, float) and 0 <= value <= 100 else None


def frame_digest(provenance):
    if "ordered_frame_sha256" in provenance:
        return provenance.get("ordered_frame_count"), provenance["ordered_frame_sha256"]
    tokens = provenance.get("tokens")
    if isinstance(tokens, list) and tokens and all(isinstance(token, str) for token in tokens):
        encoded = json.dumps(tokens, separators=(",", ":"), ensure_ascii=False).encode()
        return len(tokens), hashlib.sha256(encoded).hexdigest()
    return None


def frozen_git(provenance):
    git = (provenance.get("source_snapshot") or {}).get("source_git") or {}
    return (git["sha"], bool(git.get("dirty"))) if git.get("sha") else None


def formal_context(job, records, run_id):
    if job["status"] != "completed" or job["id"] not in records or len(job["dependencies"]) != 1:
        return None, "formal score or exact training dependency unavailable"
    record = records[job["id"]]
    train_id = job["dependencies"][0]
    training = records.get(train_id, {})
    if (score(record) is None or artifact(record, "status.json").get("status") != "completed"
            or training.get("kind") != "train" or training.get("status") != "completed"
            or artifact(training, "status.json").get("status") != "completed"):
        return None, "formal score or training completion unavailable"
    ep, tp = artifact(record, "provenance.json"), artifact(training, "provenance.json")
    paths = ep.get("paths") or {}
    summary = artifact(training, "summary.json")
    checkpoint = summary.get("checkpoint")
    if (not isinstance(checkpoint, str) or checkpoint != paths.get("weight")
            or not checkpoint.endswith(f"/{run_id}/jobs/{train_id}/model/model_last.pth")
            or ep.get("training_experiment") != artifact(training, "experiment.json")
            or training.get("method") != (record.get("het_model") or job.get("method"))):
        return None, "checkpoint is not proven to belong to the declared training job"
    protocol = tp.get("protocol") or {}
    if not all(protocol.get(key) is not None for key in ("seed", "epochs", "batch_size")):
        return None, "seed or training budget missing"
    comparable = {"evaluation_paths": tuple(paths.get(key) for key in ("data_root", "info", "config")),
                  "frames": frame_digest(ep), "single_augmentation": ep.get("single_augmentation"),
                  "augmentations": artifact(record, "model_audit.json").get("test_aug_count"),
                  "input": ep.get("evaluation_condition"),
                  "injection": ep.get("injection_stages"), "counterfactual": ep.get("counterfactual"),
                  "frozen_sha": frozen_git(ep),
                  "upstream": (ep.get("upstream_git") or {}).get("sha"),
                  "training_frozen_sha": frozen_git(tp),
                  "training_upstream": (tp.get("upstream_git") or {}).get("sha"),
                  "initialization": tuple(tp.get(key) for key in ("initial_checkpoint", "initial_weight_bytes",
                                                                  "upstream_config_name")),
                  "actual_budget": (tp.get("train_frames_per_epoch"), tp.get("samples_used_per_epoch"),
                                    tp.get("steps_per_epoch"), summary.get("attempts")),
                  "amp": tp.get("amp"), "augmentation_seed": tp.get("augmentation_seed")}
    if tp.get("point_initialization") and tp.get("upstream_config_name"):
        comparable["initialization"] = (tp["point_initialization"], tp["upstream_config_name"])
        if tp.get("visual_initialization"):
            comparable["visual_initialization"] = tp["visual_initialization"]
    if any(value is None or (isinstance(value, tuple) and None in value)
           for key, value in comparable.items() if key != "counterfactual"):
        return None, "split, initialization, actual budget, TTA or version evidence missing"
    if comparable["frozen_sha"] != comparable["training_frozen_sha"] or comparable["upstream"] != comparable["training_upstream"]:
        return None, "evaluation and training version differ"
    return (comparable, protocol), None


def comparison_pairs(jobs, plan, contexts):
    rows = defaultdict(set)
    requests = []
    for key, job in jobs.items():
        if job["kind"] != "eval":
            continue
        proposed = plan.get(key, job)
        for group in contexts[key]["groups"]:
            contrast = evaluation_contrast(proposed, group)
            method = contrast.get("method", job["method"])
            default = proposed.get("control_method")
            control = contrast.get("control", method if method == default else DIRECT_CONTROLS.get(method, default))
            rows[group, job["condition"], method].add(key)
            if control and control != method and not (method == "point_only" and group.startswith("EXP-HET-P1-A")):
                requests.append((key, group, control))
    return [(key, group, control, sorted(rows[group, jobs[key]["condition"], control]))
            for key, group, control in requests]


def matched_budget(left, right, group, planned_candidate, planned_control):
    if group in {"EXP-HET-P1-A", "EXP-HET-P1-A-10EP"}:
        # In the P1-A ablation, train-view selection is the explicitly varied factor.
        arms = [j.get("het_comparisons", {}).get(group, {}) for j in (planned_candidate, planned_control)]
        if all(arm and arm.get("training_condition") == protocol.get("het_training")
               for arm, protocol in zip(arms, (left, right))):
            left = {k: v for k, v in left.items() if k != "het_training"}
            right = {k: v for k, v in right.items() if k != "het_training"}
    return same_budget(left, right)


def same_formal_context(left, right, group):
    left, right = left.copy(), right.copy()
    if group == "STAGE2-IMG-01" and all(context.get("visual_initialization") for context in (left, right)):
        for context in (left, right):
            context.pop("visual_initialization")
    if group.startswith(("STAGE2-PT-01", "STAGE4-ARCH-", "STAGE5-ARCH-STF")):
        for context in (left, right):
            source, config = context["initialization"] if len(context["initialization"]) == 2 else (None, None)
            if isinstance(source, dict) and source.get("kind") == "random":
                context["initialization"] = (dict(source, family="registered varied point family"), config)
    return left == right


def compare(jobs, plan, contexts, records, run_id):
    deltas, gaps = {}, []
    for key, group, method, matches in comparison_pairs(jobs, plan, contexts):
        if len(matches) != 1:
            gaps.append({"job": key, "group": group, "control_method": method,
                         "reason": "direct control missing or ambiguous", "candidates": matches})
            continue
        control = matches[0]
        if jobs[key]["status"] != "completed":
            continue
        left, reason = formal_context(jobs[key], records, run_id)
        if left is not None:
            right, reason = formal_context(jobs[control], records, run_id)
            if right is not None and (not same_formal_context(left[0], right[0], group) or not matched_budget(
                    left[1], right[1], group, plan.get(key, {}), plan.get(control, {}))):
                reason = "different split, initialization, budget, TTA, input or version"
            if reason is None:
                left_summary = artifact(records[key], "summary.json")
                right_summary = artifact(records[control], "summary.json")
                a = left_summary.get("per_class", {})
                b = right_summary.get("per_class", {})
                classes = {name: round(a[name]["iou_pct"] - b[name]["iou_pct"], 4)
                           for name in sorted(a.keys() & b.keys()) if a[name].get("id") == b[name].get("id")
                           and all(type(entry.get("iou_pct")) in (int, float) for entry in (a[name], b[name]))}
                pair = deltas.setdefault((key, control), {"job": key, "control": control, "groups": [],
                                         "miou_pp": round(score(records[key]) - score(records[control]), 4),
                                         "class_iou_pp": classes,
                                         "paired_stratum_miou_pp": paired_strata(left_summary, right_summary)})
                if not pair["groups"]:
                    reference_scene = artifact(records[control], SCENE_CONFUSIONS)
                    candidate_scene = artifact(records[key], SCENE_CONFUSIONS)
                    if reference_scene or candidate_scene:
                        try:
                            paired = paired_scene_summary(reference_scene, candidate_scene)
                            if (frame_digest(artifact(records[key], "provenance.json")) != (
                                    candidate_scene["frames"], candidate_scene["ordered_frame_sha256"])
                                    or abs(paired["delta_miou_pp"] - pair["miou_pp"]) > .00011):
                                raise ValueError("Scene evidence differs from the evaluation receipt")
                            pair["scene_uncertainty"] = paired
                        except (KeyError, TypeError, ValueError) as error:
                            pair["scene_uncertainty_gap"] = str(error)
                pair["groups"].append(group)
        if reason:
            gaps.append({"job": key, "group": group, "control_method": method, "control": control, "reason": reason})
    return list(deltas.values()), gaps


def paired_strata(left, right):
    """Use verified same-condition groups that have recorded, agreeing valid support."""
    observed = left.get("groups") or {}
    reference = right.get("groups") or {}
    result = {}
    for key in sorted(observed.keys() & reference.keys()):
        a, b = observed[key], reference[key]
        support = [g.get("labelled_points", g.get("valid_points", {}).get("points")) for g in (a, b)]
        sa, sb = (g.get("segmentation", g).get("miou_pct") for g in (a, b))
        if support[0] == support[1] and type(support[0]) is int and support[0] > 0 and all(
                type(value) in (int, float) and 0 <= value <= 100 for value in (sa, sb)):
            result[key] = {"miou_pp": round(sa - sb, 4), "labelled_points": support[0]}
    return result


def plan_difference(frozen, current, pending, receipt):
    shared = frozen.keys() & current.keys()
    fields = ("kind", "method", "condition", "phase", "dependencies", "groups", "camera_count", "shift_x")
    only = {key: {field: current[key].get(field) for field in fields} for key in sorted(current.keys() - frozen.keys())}
    changed = {key: {field: [frozen[key][field], current[key].get(field)] for field in fields
                     if field in frozen[key] and frozen[key][field] != current[key].get(field)} for key in sorted(shared)}
    return {"static_total": len(current), "frozen_total": len(frozen), "shared": len(shared),
            "current_only_by_kind": dict(Counter(job["kind"] for job in only.values())), "current_only": only,
            "frozen_only": sorted(frozen.keys() - current.keys()),
            "shared_id_definition_changes": {key: value for key, value in changed.items() if value},
            "missing_dependencies": {key: missing for key, job in frozen.items()
                                     if (missing := sorted(set(job["dependencies"]) - frozen.keys()))},
            "completed_with_unfinished_dependencies": {
                key: incomplete for key, job in frozen.items() if job["status"] in {"completed", "reused"}
                and (incomplete := [d for d in job["dependencies"] if d in frozen
                                    and frozen[d]["status"] not in {"completed", "reused"}])},
            "static_non_nodes": pending, "frozen_selection": receipt.get("frozen_selection"),
            "recorded_reuse": receipt.get("recorded_reuse"),
            "queue_reused_ids": [j["id"] for j in frozen.values() if j["status"] == "reused"]}


def active_gpu_jobs(jobs):
    active = [{key: job.get(key) for key in ("id", "kind", "gpu")} for job in jobs.values()
              if job["status"] == "running" and job["kind"] != "cpu_diag"]
    by_kind = sorted({job["kind"] for job in active})
    return {"jobs": active, "activity": "mixed" if len(by_kind) > 1 else (by_kind[0] if by_kind else None)}


def historical_index(root):
    result = {}
    for key, (group, evidence, scope) in HISTORICAL.items():
        base = Path("records/experiments") / key
        row = {"directions": group.split("/"), "evidence_type": evidence, "scope": scope,
               "record": (base / "README.md").as_posix(), "artifacts": {}}
        for name in ("reported_results.json", "summary.json", "preflight.json", "comparison.csv", "per_class.csv"):
            path = base / name
            if (root / path).is_file():
                row["artifacts"][name] = path.as_posix()
        reported = row["artifacts"].get("reported_results.json")
        if reported:
            payload = read_json(root / reported)
            row["protocol"] = payload.get("protocol")
            row["reported_source_commit"] = (payload.get("reported_source_commit_prefix")
                                             or payload.get("reported_source_commit_prefix_from_first_update_receipt"))
            row["reported_rows"] = {field: payload[field] for field in (
                "results", "normal_input_results", "missing_camera_results", "pixel_shift_results",
                "medium_results", "failures", "blocked_jobs") if field in payload}
        result[key] = row
    return result


def build_index(root, inbox, run_id, phase, snapshot=None):
    stages, planned, pending = plan_index(root)
    source = snapshots(inbox, run_id)
    if not source:
        raise ValueError(f"No structured snapshots found for {run_id}")
    stable = [entry for entry in source if entry[2].get("queue_unchanged_during_read") is True
              and (snapshot is None or entry[1].parent.name == snapshot)]
    if not stable:
        raise ValueError("No stable snapshot available")
    _, path, receipt, jobs = stable[-1]
    records = load_terminal(inbox, receipt, jobs)
    contexts = {key: job_context(job, planned[phase].get(key, {}), records.get(key, {}), stages)
                for key, job in jobs.items()}
    deltas, gaps = compare(jobs, planned[phase], contexts, records, run_id)
    by_direction = {name: sorted(key for key, context in contexts.items() if name in context["directions"])
                    for name in ("F", "F1", "F2", "F3", "A", "Q", "M", "T", "HET", "EFF")}
    checks = {}
    for number, nodes in planned.items():
        all_contexts = {key: job_context(job, job, {}, stages) for key, job in nodes.items()}
        missing_controls = [{"job": key, "group": group, "control_method": control, "candidates": matches}
                            for key, group, control, matches in comparison_pairs(nodes, nodes, all_contexts)
                            if len(matches) != 1]
        checks[number] = {"by_kind": dict(Counter(j["kind"] for j in nodes.values())),
                          "unresolved_direct_controls": missing_controls, "non_nodes": pending[number]}
    return {"run_id": run_id, "selected_snapshot": path.relative_to(inbox).as_posix(),
            "source_snapshot": receipt.get("source_snapshot"), "unique_jobs": len(jobs),
            "by_kind": receipt["by_kind"], "research_candidates": {f"B{number}": directions([number], [])
                                                                 for number in RESEARCH},
            "stages": stages, "job_directions": by_direction, "planned_checks": checks,
            "unimodal_reuse": UNIMODAL_REUSE,
            "historical_evidence": historical_index(root),
            "jobs": registered_jobs(receipt, jobs, contexts, records, deltas, planned[phase]),
            "matched_deltas": deltas, "comparison_gaps": gaps,
            "plan_difference": plan_difference(jobs, planned[phase], pending[phase], receipt),
            "diagnostic_receipts": sorted(key for key, job in jobs.items() if job["kind"] in DIAGNOSTICS
                                          and artifact(records.get(key, {}), "status.json").get("status") == "completed"
                                          and artifact(records.get(key, {}), "summary.json")),
            "history": [{"observed_at": row[2]["observed_at"], "status_counts": row[2]["status_counts"],
                         "by_kind": row[2]["by_kind"], "stable": row[2].get("queue_unchanged_during_read"),
                         "new_or_changed_terminal_receipts": row[2]["new_or_changed_terminal_receipts"],
                         "running_training_windows": row[2].get("running_training_windows"),
                         "recent_training_windows": {
                             key: recent_training_window(windows, row[2].get("running_training_batch_sizes", {}).get(key))
                             for key, windows in (row[2].get("running_training_windows") or {}).items()},
                         "device_observation": row[2].get("device_observation"),
                         "disk_snapshot": row[2].get("disk_snapshot"),
                         "active_gpu_jobs": active_gpu_jobs(row[3]),
                         "snapshot": row[1].relative_to(inbox).as_posix()} for row in source]}


def write_result_table(index, output):
    """Export one row per evidenced terminal job without duplicating pending inventory."""
    fields = ("job_id", "kind", "phase", "groups", "directions", "condition", "method", "queue_status", "evidence_scope",
              "purpose", "treatment", "dependencies", "budget", "initialization", "effective_loader",
              "actual", "scheduler", "test_augmentation", "evaluation_condition", "ordered_frame_count",
              "evaluation_protocol", "miou_pct", "macc_pct", "oa_pct", "metrics", "comparisons",
              "resource_metrics", "resources", "failure_category", "source_snapshot", "upstream_sha", "evidence")
    with output.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for key, entry in index["jobs"].items():
            if not entry["evidence"]:
                continue
            data = {**(entry.get("training_context") or {}), **entry, "job_id": key}
            data.update({key: entry.get("metrics", {}).get(key) for key in ("miou_pct", "macc_pct", "oa_pct")})
            writer.writerow({field: json.dumps(value, ensure_ascii=False, allow_nan=False)
                             if isinstance(value, (dict, list)) else value
                             for field in fields if (value := data.get(field)) is not None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    plans = parser.add_mutually_exclusive_group()
    plans.add_argument("--phase", choices=(4, 5), type=int, default=4)
    plans.add_argument("--suite", choices=("r03", "r04"), help="Index an independent incremental suite")
    parser.add_argument("--snapshot", help="Select a stable snapshot directory by name (default: latest)")
    parser.add_argument("--inbox", type=Path, default=ROOT / "records/server_uploads")
    parser.add_argument("--csv", type=Path, help="Write the evidenced terminal rows to a fresh UTF-8 CSV")
    args = parser.parse_args()
    result = build_index(ROOT, args.inbox.resolve(strict=True), args.run_id, args.suite or args.phase, args.snapshot)
    if args.csv:
        write_result_table(result, args.csv)
    else:
        print(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
