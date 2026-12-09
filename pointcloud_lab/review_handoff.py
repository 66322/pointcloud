"""Admit one explicitly approved incremental suite after the registered Phase 4 review."""
import argparse
from collections import Counter, deque
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import sleep

from . import campaign, continuous_campaign, maintenance
from .common import git_state, read_json, sha256, timestamp
from .dispatch_priority import RUN_ID, build_scope, catalog_digest
from .phase4_campaign import expand
from .visual_risk_registry import RISK_TASKS

PROJECT = Path("/home/jovyan/zzx/pointcloud")
POLICY = campaign.ROOT / "configs/training/phase4_research_priority_20261206.json"
BASELINE = (campaign.ROOT / "records/server_uploads" / RUN_ID /
            "20261206_073551_472107_UTC/progress.json")
STAGE = "priority_pool"
ORIGINAL_DISPATCH = "5f27cc9a61fa18f704c4795b60927e8087c033b4"
SCHEMA = "phase4_review_handoff_v1"
FINISHED = {"completed", "completed_with_failures"}
FROZEN_INPUTS = ("plan.json", "paths.json", "tokens.json", "code/snapshot.json")


class Waiting(RuntimeError):
    """The expected stop has not been published or still owns its locks."""


def payload(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def registered_scope(policy, jobs):
    _, selected, _ = build_scope(policy, jobs, STAGE)
    baseline = read_json(BASELINE)["jobs"]
    outstanding = {j["id"]: j["kind"] for j in baseline
                   if j["id"] in selected and j["status"] not in campaign.TERMINAL}
    counts = [sum(kind == k for kind in outstanding.values()) for k in ("train", "eval")]
    if counts != [29, 76] or len(outstanding) != 105:
        raise ValueError("The registered priority pool must contain 29 train and 76 eval tasks")
    return sorted(selected), sorted(outstanding)


def locations():
    return PROJECT / "runs" / RUN_ID, PROJECT / "runs/continuous_r01"


def fixed_location(path, parent):
    path = Path(path).resolve()
    if path.parent != parent.resolve():
        raise ValueError(f"Expected a direct child of {parent}: {path}")
    return path


def report_rows(jobs):
    fixed = ("kind", "method", "phase", "condition", "het_condition", "het_training", "het_model",
             "camera_count", "shift_x", "single_augmentation", "proposal", "train_job",
             "autonomous_profile", "propagation_strata", "instance_strata", "seed", "diagnostic")
    return {j["id"]: dict({key: j.get(key) for key in fixed},
                          **{key: j[key] for key in ("scene_confusions", "visual_placebo", "scene_gate", "checkpoint_epoch")
                             if key in j},
                          dependencies=sorted(j["dependencies"]))
            for j in jobs}


def seal_inputs(output):
    paths = {"paths.json", "plan.json", "selection.json", "tokens.json", "code/snapshot.json"}
    paths.update(p.name for p in output.glob("*_protocol.json"))
    paths.update(p.relative_to(output).as_posix() for p in (output / "code").rglob("*.py"))
    paths.update(name for name in ("stf_tokens.json", "code/configs/experiments/default_assignment.json")
                 if (output / name).is_file())
    return {name: sha256(output / name) for name in sorted(paths)}


def prune_dependencies(jobs, controls, excluded):
    present = {job["id"] for job in jobs} - excluded.keys()
    while True:
        blocked = {}
        for job in jobs:
            if job["id"] not in present:
                continue
            missing = (set(job["dependencies"]) | set(controls.get(job["id"], ()))) - present
            if missing:
                blocked[job["id"]] = {"reason": "dependency_unavailable", "dependencies": sorted(missing)}
        if not blocked:
            return [job for job in jobs if job["id"] in present]
        excluded.update(blocked)
        present.difference_update(blocked)


def available_selection(suite, paths, out, groups, protocols, selected):
    controls = suite.get("review_controls", {})
    excluded = {}
    for job in selected:
        if job["kind"] == "train":
            protocol = protocols[job["phase"]]
            if (protocol["seed"], protocol["batch_size"]) != (20261101, 6):
                excluded[job["id"]] = {"reason": "training_protocol", "seed": protocol["seed"],
                                       "batch_size": protocol["batch_size"]}
    actual_protocols, expanded, pending = expand(suite, campaign.ROOT, out, groups, resources=paths,
                                                allow_blocked=True)
    eligible = prune_dependencies(selected, controls, excluded)
    grant = {"whitelist": report_rows(eligible), "out": str(out)}
    available, missing = restrict(grant, expanded, prune_unavailable=True, controls=controls)
    expanded_ids = {job["id"] for job in expanded}
    excluded.update({job_id: {"reason": "resource_unavailable" if job_id not in expanded_ids
                              else "dependency_unavailable"} for job_id in missing})
    admitted = {job["id"]: protocols[job["phase"]] for job in available if job["kind"] == "train"}
    check_training_protocols({"training_protocols": admitted}, actual_protocols, available)
    return available, excluded, pending, admitted


def check_training_protocols(grant, protocols, jobs):
    if "training_protocols" not in grant:
        return
    for job in jobs:
        if job["kind"] == "train" and protocols[job["phase"]] != grant["training_protocols"].get(job["id"]):
            raise ValueError(f"Approved effective training protocol changed: {job['id']}")


def prepare(plan, paths, out, groups, ids, probes=None):
    frozen, sequence = locations()
    info, sequence_id = payload(sequence / "experiment.json")
    if info["frozen"] != str(frozen.resolve()):
        raise ValueError("The sequence is registered to a different frozen run")
    queue, _ = payload(frozen / "queue.json")
    policy = read_json(POLICY)
    selected, cohort = registered_scope(policy, queue["jobs"])
    source = git_state(campaign.ROOT)
    if not source["sha"] or source["dirty"]:
        raise ValueError("Prepare from a clean, fixed checkout")
    suite, plan_digest = payload(plan)
    registry, paths_digest = payload(paths)
    if suite.get("schema") != "phase4_suite_v1" or not groups or len(groups) != len(set(groups)):
        raise ValueError("Select distinct registered groups from a native suite")
    protocols, jobs, pending = expand(suite, campaign.ROOT, out, groups, allow_blocked=True)
    if ids:
        jobs = select_jobs(jobs, ids)
    if not jobs:
        raise ValueError("The selection has no registered runnable job definitions")
    approved = {j["id"] for j in jobs}
    if any(set(suite.get("review_controls", {}).get(j["id"], ())) - approved for j in jobs):
        raise ValueError("The whitelist must include the approved condition-matched controls")
    approved_probes = probes or {}
    if set(approved_probes) - {job["id"] for job in jobs if job["kind"] == "train"}:
        raise ValueError("A first-update probe must name an approved training node")
    for job in jobs:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,149}", job["id"]):
            raise ValueError("Invalid registered task ID")
        if job["kind"] == "train" and not suite.get("admit_available_only"):
            proto = protocols[job["phase"]]
            if (proto["seed"], proto["batch_size"]) != (20261101, 6):
                raise ValueError("An incremental training node violates seed/Batch 6")
    admission = {}
    if suite.get("admit_available_only"):
        jobs, excluded, resources, effective = available_selection(suite, registry, out, groups, protocols, jobs)
        if not jobs:
            raise ValueError("No eligible tasks after resource and training protocol checks")
        pending = {"static": pending, "resources": resources}
        admission = {"excluded": excluded, "training_protocols": effective}
        approved_probes = {key: frame for key, frame in approved_probes.items() if key in effective}
    grant = {"schema": SCHEMA, "sequence_identity_sha256": sequence_id, "source": source["sha"],
             "frozen_catalog_sha256": catalog_digest(queue["jobs"]), "frozen_selected": selected,
             "frozen_inputs": {name: sha256(frozen / name) for name in FROZEN_INPUTS},
             "frozen_cohort": cohort, "policy_sha256": sha256(POLICY),
             "plan": str(plan.resolve(strict=True)), "plan_sha256": plan_digest,
             "paths": str(paths.resolve(strict=True)), "paths_sha256": paths_digest,
             "out": str(out), "groups": groups, "whitelist": report_rows(jobs), "unexpanded": pending,
             "first_updates": approved_probes, **admission}
    return grant


def select_jobs(jobs, ids):
    by_id = {j["id"]: j for j in jobs}
    selected = set(ids)
    if len(selected) != len(ids) or not selected <= by_id.keys():
        raise ValueError("Unknown or repeated whitelist IDs")
    if any(set(by_id[j]["dependencies"]) - selected for j in selected):
        raise ValueError("The whitelist must include the registered dependencies")
    return [j for j in jobs if j["id"] in selected]


def verify_grant(path, digest, out):
    grant, actual = payload(path)
    if grant.get("schema") != SCHEMA or not digest or digest != actual:
        raise ValueError("Explicit authorization must match the reviewed grant SHA-256")
    output = fixed_location(out, PROJECT / "runs")
    if Path(grant["out"]) != output or output in {p.resolve() for p in locations()}:
        raise ValueError("Grant binds a different run or an original run path")
    source = git_state(campaign.ROOT)
    if grant["source"] != source["sha"] or source["dirty"]:
        raise ValueError("Run the grant from its original clean checkout")
    for key in ("plan", "paths"):
        if sha256(Path(grant[key])) != grant[key + "_sha256"]:
            raise ValueError(f"Approved {key} bytes changed")
    if sha256(POLICY) != grant["policy_sha256"]:
        raise ValueError("Priority policy changed")
    if not grant["whitelist"] or RISK_TASKS.keys() & grant["whitelist"].keys():
        raise ValueError("Invalid increment whitelist or a held frozen visual job")
    return grant


def restrict(grant, jobs, *, prune_unavailable=False, controls=None):
    allowed = grant["whitelist"]
    result = [j for j in jobs if j["id"] in allowed]
    for key, row in report_rows(result).items():
        if row != allowed[key]:
            raise ValueError(f"Approved task/dependencies changed: {key}")
    if "out" in grant:
        output = Path(grant["out"]).resolve()
        for job in result:
            path = Path(job["output"])
            if job["status"] == "reused":
                if not path.is_absolute() or not path.resolve().is_relative_to(output.parent):
                    raise ValueError("Reused evidence is outside the registered runs root")
            elif not path.is_absolute() or path.resolve() != (output / "jobs" / job["id"]):
                raise ValueError("An increment job's output differs from its registered destination")
    if prune_unavailable:
        result = prune_dependencies(result, controls or {}, {})
    else:
        ids = {j["id"] for j in result}
        if any(set(job["dependencies"]) - ids for job in result):
            raise ValueError("Resource filtering made an approved dependency unavailable")
    ids = {j["id"] for j in result}
    return result, sorted(allowed.keys() - ids)


def attach_controls(suite, jobs):
    by_id = {j["id"]: j for j in jobs}
    for job in jobs:
        required = suite.get("review_controls", {}).get(job["id"], ())
        missing = set(required) - by_id.keys()
        job["review_controls"] = [key for key in required if key in by_id]
        if missing and job["status"] == "pending":
            job.update(status="blocked", error="Approved direct control unavailable: " + ", ".join(sorted(missing)))
    changed = True
    while changed:
        changed = False
        for job in jobs:
            if job["status"] == "pending" and campaign.dependency_state(job, by_id) == "blocked":
                job.update(status="blocked", error="Registered parent or direct control did not qualify")
                changed = True


def bind_scene_followups(stage, jobs):
    rule = stage["scene_followup"]
    evaluations = [job for job in jobs if job["kind"] == "eval"]
    cells = {(job["het_condition"], job["method"]): job for job in evaluations}
    for job in evaluations:
        if job["condition"] != rule["condition"]:
            continue
        comparisons = []
        for condition, threshold in rule["minimum_delta_pp"].items():
            paired = [cells[condition, method] for method in (rule["control"], rule["candidate"])]
            if (condition == rule["condition"] or not math.isfinite(threshold)
                    or not all(row.get("scene_confusions") for row in paired)):
                raise ValueError("A scene follow-up requires distinct registered scene evidence")
            reference, candidate = (row["id"] for row in paired)
            comparisons.append({"reference": reference, "candidate": candidate, "minimum_delta_pp": threshold})
            job["dependencies"] = list(dict.fromkeys((*job["dependencies"], reference, candidate)))
        if not comparisons:
            raise ValueError("The follow-up requires a paired metric threshold")
        job["scene_gate"] = comparisons


def check_scene_gate(job, by_id):
    from .scene_metrics import SCENE_CONFUSIONS, paired_scene_summary

    evidence = []
    for rule in job.get("scene_gate", ()):
        try:
            paths = [Path(by_id[rule[key]]["output"]) / SCENE_CONFUSIONS for key in ("reference", "candidate")]
            paired = paired_scene_summary(*(read_json(p) for p in paths))
            if paired["scope"] != "full_registered_val":
                raise ValueError("Full registered validation required")
        except (OSError, ValueError, KeyError, TypeError) as error:
            return evidence, f"Conditional follow-up has no valid paired evidence: {error}"
        evidence.append({**rule, "delta_miou_pp": paired["delta_miou_pp"], "ci95_pp": paired["ci95_pp"]})
    passed = all(row["delta_miou_pp"] >= row["minimum_delta_pp"] for row in evidence)
    return evidence, None if passed else "Conditional follow-up deferred by registered paired thresholds"


def qualified(manifest, method, grant, protocol_sha=None):
    record = (manifest or {}).get(method, {})
    if (record.get("paths_sha256") != grant["paths_sha256"] or not record.get("summary")
            or protocol_sha and record.get("protocol_sha256") != protocol_sha):
        return False
    try:
        summary = Path(record["summary"]).resolve(strict=True)
        if not summary.is_relative_to((PROJECT / "runs").resolve()):
            return False
        row, digest = payload(summary)
        if grant.get("qualification") == "production_v1":
            if (digest != record.get("summary_sha256") or row["status"] != "production_qualification_ok"
                    or read_json(summary.parent / "status.json")["status"] != "completed"
                    or row["method"] != method or row["lab_git"] != {"sha": grant["source"], "dirty": ""}
                    or row["strict_reload"] is not True):
                return False
            for name, updates in (("initial", 1), ("resumed", 2)):
                run = row[name]
                step = run["attempts"][-1]
                if (run["status"] != "passed" or run["method"] != method or "H800" not in run["cuda_device"]
                        or run["physical_gpu"] not in {"0", "1"} or run["batch_size"] != 6 or run["amp"] is not True
                        or run["peak_allocated_bytes"] <= 0 or step["batch_frames"] != 6
                        or not math.isfinite(step["loss"]) or not step["finite_gradients"]
                        or not math.isfinite(step["gradient_norm"]) or step["gradient_norm"] <= 0
                        or step["amp_skipped"] is not False or step["optimizer_updates"] != updates
                        or not step["parameter_updates"]):
                    return False
            return (row["resumed"]["resume_cursor"] == row["initial"]["checkpoint_cursor"]
                    and bool(row["resumed"]["views"])
                    and all(view["finite_logits"] for view in row["resumed"]["views"].values()))
        from .phase4_methods import AUTONOMOUS_REGION
        from .unified_runner import VIEW_SMOKE_TARGETS

        if method in VIEW_SMOKE_TARGETS:
            views = row["views"]
            if (not row["updated_mechanism_grad_l2"] or not row["strict_reload_all_views"]
                    or not all(views[name]["finite_logits"] and math.isfinite(views[name]["loss"])
                               for name in ("clean", "only_front", "none"))
                    or min(views["clean"]["available_projected_points"],
                           views["only_front"]["available_projected_points"]) <= 0
                    or views["none"]["available_projected_points"] != 0):
                return False
        if method in AUTONOMOUS_REGION:
            if "H800" not in row.get("cuda_device", ""):
                return False
            keys = ("region_fine_points", "region_coarse_points") if method in AUTONOMOUS_REGION[2:] else ()
            if method == "autonomy_region_affinity_aux":
                keys += ("region_supervised_points",)
            if not all(row.get("mechanism", {}).get(key, 0) > 0 for key in keys):
                return False
        return (digest == record.get("summary_sha256")
                and read_json(summary.parent / "status.json")["status"] == "completed"
                and row["method"] == method and row["status"] == "real_ditr_smoke_ok"
                and row["lab_git"] == {"sha": grant["source"], "dirty": ""}
                and row["amp"] is True and row["strict_reload"] is True
                and row["physical_gpu"] in {"0", "1", 0, 1}
                and row["peak_allocated_bytes"] > 0 and math.isfinite(row["loss"])
                and row["updated_tensors"] > 0)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def run_probe(out, job, frame, grant, lock_fds):
    from .research_window import supervised_command

    target = out / "qualification" / job["id"]
    if not target.exists():
        target.mkdir(parents=True)
        status = target / "status.json"
        campaign.atomic_json(status, {"status": "running", "started_at": timestamp()})
        child = (
            "import sys; from pathlib import Path; "
            "from pointcloud_lab.common import write_json,git_state; "
            "from pointcloud_lab.unified_runner import run_real_ditr_smoke; "
            "paths,protocol,method,frame,out,root=sys.argv[1:]; "
            "result=run_real_ditr_smoke(paths,protocol,method,'0',frame_index=int(frame),work_dir=Path(out)); "
            "write_json(Path(out)/'summary.json',dict(result,lab_git=git_state(root)))"
        )
        command = [sys.executable, "-B", "-u", "-c", child, str(out / "paths.json"),
                   str(out / (job["phase"] + "_protocol.json")), job["method"], str(frame),
                   str(target), str(campaign.ROOT)]
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", TMPDIR=str(target))
        command, env = supervised_command(command, lock_fds, env)
        log = target / "console.log"
        with log.open("x", encoding="utf-8") as stream:
            finished = subprocess.run(command, cwd=campaign.ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                      env=env, pass_fds=lock_fds)
        with log.open(encoding="utf-8", errors="replace") as stream:
            tail = "".join(deque(stream, maxlen=25)).lower()
        shared = campaign.shared_runtime_failure(tail)
        passed = finished.returncode == 0 and (target / "summary.json").is_file()
        campaign.atomic_json(status, {"status": "completed" if passed else "failed", "shared_error": shared,
                                      "exit_code": finished.returncode, "ended_at": timestamp()})
        if shared:
            raise RuntimeError(f"Shared runtime failure in {job['id']} qualification; inspect {log}")
    prior = campaign.optional_json(target / "status.json") or {}
    if prior.get("shared_error"):
        raise RuntimeError(f"Shared qualification failure was recorded for {job['id']}; stop dispatch")
    result = target / "summary.json"
    if result.is_file():
        candidate = {job["method"]: {"paths_sha256": grant["paths_sha256"], "summary": str(result),
                                     "summary_sha256": sha256(result)}}
        return qualified(candidate, job["method"], grant)
    return False


def hold_unqualified(jobs, manifest, grant, out=None, lock_fds=(), *, qualify_at_dispatch=False):
    from .phase4_methods import (EXTERNAL_METHODS, LSS_METHODS, REDESIGN_BLUR_METHODS, REDESIGN_FUSION_METHODS,
                                 REDESIGN_POOL_METHODS, SLOT_METHODS, SPCD_METHODS)

    staged = {}
    for job in jobs:
        method = job["method"]
        if job["kind"] != "train" or job["status"] != "pending":
            continue
        probes = grant.get("first_updates", {})
        required = (job["id"] in probes or method in EXTERNAL_METHODS
                    or method in (*LSS_METHODS, *SLOT_METHODS, *SPCD_METHODS, *REDESIGN_BLUR_METHODS,
                                  *REDESIGN_FUSION_METHODS, *REDESIGN_POOL_METHODS)
                    or method.startswith(("p_", "b12_", "b13_", "b14_", "b23_", "b25_route_", "autonomy_region_")))
        if not required:
            continue
        protocol_sha = sha256(out / (job["phase"] + "_protocol.json")) if out and job.get("phase") else None
        if qualified(manifest, method, grant, protocol_sha):
            continue
        if qualify_at_dispatch and job["id"] in probes:
            staged[job["id"]] = probes[job["id"]]
            continue
        if out is not None and job["id"] in probes and run_probe(out, job, probes[job["id"]], grant, lock_fds):
            continue
        job.update(status="blocked", error="Missing approved real GPU first-update evidence")
    return staged


def qualification_command(command, run, job, frame, grant):
    if job["kind"] != "train" or frame != grant["first_updates"].get(job["id"]):
        raise ValueError("Inline GPU qualification requires an approved training node and frame")
    return [sys.executable, "-B", "-u", "-m", "pointcloud_lab.review_first_update",
            str(run), job["id"], str(frame), grant["source"], grant["paths_sha256"], *command]


def verify_stop(grant):
    frozen, sequence = locations()
    info, experiment_digest = payload(sequence / "experiment.json")
    if experiment_digest != grant["sequence_identity_sha256"] or info["frozen"] != str(frozen.resolve()):
        raise ValueError("Original sequence identity changed")
    stage, stage_digest = payload(sequence / "sequence.json")
    if stage.get("stage") != "frozen_phase4" or stage.get("run") != str(frozen.resolve()):
        raise ValueError("Original sequence is not at the registered Phase 4 stage")
    if stage.get("status") != "paused_for_review":
        status = read_json(frozen / "status.json")["status"]
        if status in {"running", "paused_for_review"}:
            raise Waiting("Waiting for the old sequence to publish its stop")
        raise ValueError(f"Original stage stopped unexpectedly: {status}")
    if stage.get("review_stage") != STAGE or read_json(frozen / "status.json")["status"] != "paused_for_review":
        raise ValueError("Expected the priority_pool stop and matching frozen status")
    window, phase5 = continuous_campaign.stage_runs(sequence)
    if not continuous_campaign.terminal(window) or continuous_campaign.queue_status(phase5)["state"] != "not_started":
        raise ValueError("Original window must be terminal and Phase 5 must be unstarted")
    release = maintenance.read_marker(frozen)
    if (release.get("status") != "released" or release.get("id") != info["maintenance_id"]
            or release.get("abandoned")
            or read_json(frozen / "resources/maintenance" / (release["id"] + ".json")) != release):
        raise ValueError("Original maintenance release differs from archive")
    queue, queue_digest = payload(frozen / "queue.json")
    jobs = queue["jobs"]
    policy = read_json(POLICY)
    if catalog_digest(jobs) != grant["frozen_catalog_sha256"]:
        raise ValueError("Frozen queue catalog changed")
    if {name: sha256(frozen / name) for name in FROZEN_INPUTS} != grant["frozen_inputs"]:
        raise ValueError("Frozen plan, paths, tokens or code snapshot identity changed")
    priority = read_json(frozen / "resources/dispatch_priority.json")
    if (priority["stage"] != STAGE or priority["policy"] != policy
            or priority.get("dispatch_source", {}).get("sha") != ORIGINAL_DISPATCH):
        raise ValueError("Stop used a different priority selection")
    selected, cohort = registered_scope(policy, jobs)
    if selected != grant["frozen_selected"] or cohort != grant["frozen_cohort"]:
        raise ValueError("Registered 105 task IDs or predecessor closure changed")
    by_id = {j["id"]: j for j in jobs}
    if any(by_id[j]["status"] not in campaign.TERMINAL for j in selected):
        raise ValueError("The selected task set has nonterminal nodes")
    for run, rows in ((frozen, jobs), (window, read_json(window / "queue.json")["jobs"])):
        check_processes(run, rows)
    sequence_pid = sequence / "sequence.pid"
    if sequence_pid.exists() and campaign.process_alive(int(sequence_pid.read_text().strip()), sequence):
        raise Waiting("Old sequence PID is still active")
    return {"sequence_stop_sha256": stage_digest, "frozen_queue_sha256": queue_digest,
            "selected_status": {j: by_id[j]["status"] for j in cohort}}


def check_processes(run, jobs):
    from .queue_resources import job_process_matches

    controller = campaign.optional_json(run / "controller.json")
    if controller and campaign.process_alive(controller["pid"], run):
        raise Waiting(f"Controller still active: {run.name}")
    if any(j["status"] == "running" or (j.get("pid") and job_process_matches(j["pid"], j, run))
           for j in jobs):
        raise Waiting(f"Registered task still active: {run.name}")


@contextmanager
def locks(out):
    frozen, seq = locations()
    with ExitStack() as stack:
        streams = [stack.enter_context(campaign.controller_lock(run)) for run in (seq, frozen)]
        streams.append(stack.enter_context(campaign.project_gpu_lock(out)))
        streams.extend(stack.enter_context(campaign.project_gpu_lock(out, diagnostic_gpu=gpu))
                       for gpu in ("0", "1"))
        yield tuple(stream.fileno() for stream in streams)


@contextmanager
def admit(grant, digest, out):
    receipt = out / "review_execution.json"
    if (out / "review_release.json").exists():
        raise ValueError("This incremental run has already handed back dispatch")
    with locks(out) as fds:
        stop = verify_stop(grant)
        if not all(campaign.gpu_idle(gpu) for gpu in ("0", "1")):
            raise Waiting("GPU 0 or GPU 1 is occupied")
        proof = {"grant_sha256": digest, **stop}
        previous = campaign.optional_json(receipt)
        if previous and (previous["proof"] != proof or previous["status"] in FINISHED):
            raise ValueError("Previous increment is terminal or stopped queue bytes changed")
        state = {"proof": proof, "status": "running", "pid": os.getpid(), "started_at": timestamp(),
                 "attempt": previous["attempt"] + 1 if previous else 1}
        campaign.atomic_json(receipt, state)
        try:
            yield state, fds
        except BaseException as error:
            state.update(status="interrupted", error=str(error))
            raise
        finally:
            campaign.atomic_json(receipt, dict(state, ended_at=timestamp()))


def release(grant, digest, out):
    with campaign.controller_lock(out), locks(out):
        stop = verify_stop(grant)
        receipt = read_json(out / "review_execution.json")
        queue, queue_hash = payload(out / "queue.json")
        if (len(restrict(grant, queue["jobs"])[0]) != len(queue["jobs"])
                or read_json(out / "review_inputs.json") != seal_inputs(out)):
            raise ValueError("Independent queue or sealed inputs changed before release")
        if (receipt["proof"] != {"grant_sha256": digest, **stop}
                or receipt["status"] not in FINISHED or not continuous_campaign.terminal(out)):
            raise ValueError("Increment has not reached a verified terminal state")
        check_processes(out, queue["jobs"])
        if not all(campaign.gpu_idle(gpu) for gpu in ("0", "1")):
            raise Waiting("GPU 0 or GPU 1 is occupied")
        path = out / "review_release.json"
        record = {"grant_sha256": digest, "frozen_queue_sha256": stop["frozen_queue_sha256"],
                  "increment_queue_sha256": queue_hash, "released_at": timestamp()}
        if not path.exists():
            campaign.atomic_json(path, record)
        return read_json(path)


def queue_progress(out):
    queue = campaign.optional_json(out / "queue.json")
    if not queue:
        return None
    jobs = {job["id"]: job for job in queue["jobs"]}
    return {"counts": dict(Counter(job["status"] for job in jobs.values())),
            "ready": sum(job["status"] == "pending" and campaign.dependency_state(job, jobs) == "ready"
                         for job in jobs.values()),
            "running": {str(job.get("gpu")): job["id"] for job in jobs.values() if job["status"] == "running"},
            "selection": campaign.optional_json(out / "selection.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "status", "watch", "resume", "release"))
    parser.add_argument("--grant", required=True, type=Path)
    parser.add_argument("--authorize", help="SHA-256 of the reviewed grant")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--job", action="append", default=[])
    parser.add_argument("--selection", type=Path, help="Exact selection exported by core_pool")
    parser.add_argument("--qualify", action="append", default=[], metavar="TRAIN_JOB=FRAME",
                        help="Approve one DITR H800 first update for the exact training job")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--auto-release", action="store_true", help="Seal an exhausted increment and hand back locks")
    args = parser.parse_args()
    if args.auto_release and args.action not in {"watch", "resume"}:
        parser.error("Automatic release requires an executing watcher")
    grant_path = fixed_location(args.grant, PROJECT / "workspace/resources/research-plans")
    if args.action == "prepare":
        if args.selection:
            selection = read_json(args.selection)
            if (args.group or args.job or not args.plan
                    or selection["plan_sha256"] != sha256(args.plan)):
                parser.error("Selection must match --plan and replace manual --group/--job")
            args.group, args.job = selection["groups"], selection["job_ids"]
        if not all((args.plan, args.paths, args.out, args.group)) or args.authorize:
            parser.error("prepare needs --plan, --paths, --out and explicit groups or selection")
        out = fixed_location(args.out, PROJECT / "runs")
        if out.exists():
            parser.error("prepare requires a new run ID")
        probes = {}
        for item in args.qualify:
            job, sep, frame = item.partition("=")
            if not sep or not frame.isascii() or not frame.isdecimal() or job in probes:
                parser.error("Expected distinct --qualify TRAIN_JOB=NONNEGATIVE_FRAME entries")
            probes[job] = int(frame)
        grant = prepare(args.plan, args.paths, out, args.group, args.job, probes)
        with grant_path.open("x", encoding="utf-8") as stream:
            json.dump(grant, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(json.dumps({"draft": str(grant_path), "sha256": sha256(grant_path),
                          "jobs": len(grant["whitelist"]), "unexpanded": grant["unexpanded"],
                          "excluded": grant.get("excluded", {})}, indent=2))
        return
    grant = read_json(grant_path)
    out = fixed_location(grant["out"], PROJECT / "runs")
    wait_home = PROJECT / "workspace/tmp/review-handoff"
    if args.action == "status":
        _, seq = locations()
        print(json.dumps({"sequence": read_json(seq / "sequence.json"),
                          "watcher": campaign.optional_json(wait_home / f"{out.name}.json"),
                          "queue": queue_progress(out),
                          **{key: campaign.optional_json(out / f"{key}.json")
                             for key in ("status", "review_execution", "review_release")}}, indent=2))
        return
    if sys.platform != "linux" or args.poll_seconds < 5:
        parser.error("Execution requires Linux; minimum polling interval is five seconds")
    grant = verify_grant(grant_path, args.authorize, out)
    if args.action == "release":
        print(json.dumps(release(grant, args.authorize, out), indent=2))
        return
    wait_home.mkdir(parents=True, exist_ok=True)
    with campaign.controller_lock(wait_home, out.name + ".lock"):
        if (args.action == "resume") != (out / "queue.json").is_file() or (args.action == "watch" and out.exists()):
            parser.error("Use a fresh run ID for watch, or resume an initialized increment")
        watcher = wait_home / f"{out.name}.json"
        state = {"pid": os.getpid(), "grant_sha256": args.authorize, "started_at": timestamp()}
        campaign.atomic_json(watcher, dict(state, status="waiting"))
        try:
            watch(args, grant, out, grant_path, watcher, state)
            if args.auto_release:
                print(json.dumps(release(grant, args.authorize, out), indent=2), flush=True)
        except BaseException as error:
            campaign.atomic_json(watcher, dict(state, status="stopped", error=str(error), ended_at=timestamp()))
            raise
        campaign.atomic_json(watcher, dict(state, status="exited", ended_at=timestamp()))


def watch(args, grant, out, grant_path, watcher, state):
    while True:
        try:
            verify_stop(grant)
        except Waiting as error:
            print(str(error), flush=True)
            sleep(args.poll_seconds)
        else:
            break
    campaign.atomic_json(watcher, dict(state, status="attempting_admission"))
    command = [sys.executable, "-B", "-u", "-m", "pointcloud_lab.campaign", "--continuous",
               "--out", str(out), "--review-grant", str(grant_path), "--authorize-review", args.authorize]
    if args.action == "resume":
        command.append("--resume")
    else:
        command.extend(("--plan", grant["plan"], "--paths", grant["paths"]))
        for group in grant["groups"]:
            command.extend(("--group", group))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run(command, cwd=campaign.ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
