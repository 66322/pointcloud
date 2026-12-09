"""Generate auditable, bounded candidate selections from existing research definitions."""
import argparse
from collections import Counter
from graphlib import TopologicalSorter
import json
from pathlib import Path

from .campaign import ROOT
from .common import read_json, sha256
from .phase4_campaign import expand

PHASE5 = ROOT / "configs/training/phase5_heterogeneous_suite.json"
R02 = ROOT / "configs/training/research_model_r02.json"
R03 = ROOT / "configs/training/research_continuation_r03.json"
R04 = ROOT / "configs/training/research_methods_r04.json"
FOUNDATION = ROOT / "configs/training/phase4_b1_b25_suite.json"
REDESIGN = ROOT / "configs/training/research_redesign_202612.json"
REGION = ROOT / "configs/training/research_region_fusion.json"
ADAPTATION = ROOT / "configs/training/research_adaptation_202612.json"

# Each entry retains its registered train parent and a small set of meaningful evaluations.
A = {
    "STAGE2-IMG-02": (("autonomy_dense_query", "autonomy_sparse_query", "autonomy_uniform_query",
                       "autonomy_geometric_query"), ("clean", "only_front")),
    "EXP-R02-B33-PTV3": (("b9_fresh_lidar", "ptv3_b33_absolute", "ptv3_b33_relative"), ("clean", "point_only")),
    "STAGE2-CORR-01": (("control", "center_select", "local_attention"), ("clean", "clean_shift_p4")),
    "STAGE2-FUS-01": (("autonomy_b_shared", "autonomy_b_oneway", "autonomy_b_bidirectional",
                       "autonomy_b_detach", "autonomy_b_aux"), ("clean", "only_front")),
}
B = {
    "STAGE2-PT-01": ((), ("clean", "point_only", "only_front")),
    "EXP-B-POINT-FM": ((), ("clean",)),
    "STAGE2-IMG-01": ((), ("clean", "only_front")),
    "EXP-R02-C33-ANCHORUP": ((), ("clean", "only_front")),
    "EXP-R02-B3-PROJECTION": ((), ("clean", "only_front")),
}
C = {
    "EXP-R03-INDEPENDENT-GATE": ((), ("clean", "only_front")),
    "EXP-R03-METRIC-OFFSET": ((), ("clean", "only_front", "tx_020")),
    "EXP-R04-CALIBRATION-COVARIANCE": ((), ("clean", "only_front", "tx_020")),
    "EXP-R04-PIXEL-DETAIL": ((), ("clean", "only_front")),
    "EXP-R04-DECODER-ROUTE": ((), ("clean", "only_front")),
    "STAGE4-ARCH-CORE": ((), ("clean", "only_front")),
}
DECEMBER = {
    "REDESIGN-M0-PLACEBO": ((), ("clean",)),
    "REDESIGN-F0-ISOLATED": ((), ("clean", "only_front", "none")),
    "REDESIGN-M1-APPEARANCE": ((), ("clean", "redesign_blur", "only_front", "clean_shift_p4")),
    "REDESIGN-D1-VOTES": ((), ("clean", "only_front", "none")),
    "REDESIGN-P1-LOCAL-STRUCTURE": ((), ("point_only",)),
    "REDESIGN-F2-RESIDUAL": ((), ("clean", "only_front", "none")),
    **A, **B, **C,
    "EXP-R02-B34-PTV3": ((), ("point_only",)),
    "EXP-R02-C36-PMM": ((), ("clean", "only_front", "none")),
    "EXP-R02-HET-VISPROP": ((), ("only_front", "none")),
    "CORE-REGION-FUSION": ((), ("clean", "only_front", "none")),
}
T1 = {"REDESIGN-T1-ADAPTATION": ((), ("clean", "yaw_p3", "blur"))}
P1_SLOTS = {"REDESIGN-P1-SEMANTIC-SLOTS": ((), ("point_only",))}
I1_SUBPATCH = {"REDESIGN-I1-SUBPATCH": ((), ("clean", "only_front"))}
REUSE_REQUIRED = ("b9_fresh_lidar", "ptv3_b33_absolute", "ptv3_b33_relative", "p_asym", "p_center",
                  "p_offset", "autonomy_a_fresh", "autonomy_b_shared", "b1_grid_2x_linear",
                  "b3_freqfusion_pair_control")


def direct_control_dependencies(rows):
    by_cell = {}
    for job in rows:
        for group, comparison in job.get("het_comparisons", {}).items():
            key = (group, job["het_condition"], comparison["method"])
            if key in by_cell:
                raise ValueError(f"Ambiguous registered control cell: {key}")
            by_cell[key] = job
    added = {}
    for (group, condition, method), job in by_cell.items():
        control = job["het_comparisons"][group]["control"]
        if control == method:
            continue
        paired = by_cell.get((group, condition, control))
        if paired is None or bool(paired.get("single_augmentation")) != bool(job.get("single_augmentation")):
            raise ValueError(f"Missing condition-matched control: {group}/{condition}/{method} → {control}")
        added.setdefault(job["id"], set()).add(paired["id"])
        if job["train_job"] != paired["train_job"]:
            added.setdefault(job["train_job"], set()).add(paired["train_job"])
    graph = {job["id"]: {*job["dependencies"], *added.get(job["id"], ())} for job in rows}
    TopologicalSorter(graph).prepare()
    return {key: sorted(value) for key, value in added.items()}


def build(wave, output):
    requested = {"a": A, "b": B, "c": C, "ab": {**A, **B}, "december": DECEMBER,
                 "adaptation": T1, "p1-slots": P1_SLOTS, "i1-subpatch": I1_SUBPATCH}[wave]
    sources = (REDESIGN, PHASE5, R02, FOUNDATION, R03, R04, REGION, ADAPTATION)
    stages = [stage for file in sources for stage in read_json(file)["stages"]
              if stage["id"] in requested]
    if len(stages) != len(requested):
        raise ValueError("Registered core pool groups changed")
    plan = dict(read_json(PHASE5), stages=stages, id=f"core_research_{wave}")
    if wave in {"december", "adaptation", "p1-slots", "i1-subpatch"}:
        plan.update(requires_review_grant=True, qualify_at_dispatch=True, validation_frames=6019,
                    hold_prior_revision=True, admit_available_only=True)
    else:
        plan["require_reused_training"] = REUSE_REQUIRED
    groups = [stage["id"] for stage in stages]
    protocols, jobs, pending = expand(plan, ROOT, output, groups, allow_blocked=True)
    kept = set()
    for job in jobs:
        if job["kind"] != "eval" and not job.get("visual_placebo"):
            continue
        memberships = {group.split("/")[0] for group in job["groups"]}
        for group in memberships & requested.keys():
            methods, conditions = requested[group]
            if ((not methods or job["method"] in methods)
                    and (job.get("het_condition") or job["condition"]) in conditions):
                kept.add(job["id"])
                break
    by_id = {j["id"]: j for j in jobs}
    targets = list(kept)
    while targets:
        for dep in by_id[targets.pop()]["dependencies"]:
            if dep not in kept:
                kept.add(dep)
                targets.append(dep)
    rows = [j for j in jobs if j["id"] in kept]
    represented = {g.split("/")[0] for j in rows for g in j["groups"]}
    if not rows or requested.keys() - represented:
        raise ValueError(f"Pool selection has uncovered groups: {sorted(requested.keys() - represented)}")
    hours = {"low": 0., "high": 0.}
    for job in rows:
        if job["kind"] == "train":
            epochs = protocols[job["phase"]]["epochs"]
            hours["low"] += .6 * epochs
            hours["high"] += 1.2 * epochs
        else:
            hours["low"] += .85
            hours["high"] += 1.2
    if wave in {"a", "b", "ab", "december", "p1-slots", "i1-subpatch"}:
        plan["review_controls"] = direct_control_dependencies(rows)
    plan["require_reused_job_ids"] = [j["id"] for j in rows if j["kind"] == "train" and (
        (j["method"] == "control" and "EXP-R02-C33-ANCHORUP" in j["groups"])
        or (wave == "december" and j["method"] in REUSE_REQUIRED
            and not any(g.startswith("REDESIGN-") for g in j["groups"])))]
    selection = {"groups": groups, "job_ids": [j["id"] for j in rows], "counts": dict(Counter(j["kind"] for j in rows)),
                 "historical_required": [j["id"] for j in rows if j["kind"] == "train"
                                         and (j["method"] in plan.get("require_reused_training", ())
                                              or j["id"] in plan["require_reused_job_ids"])],
                 "nominal_gpu_hours": {k: round(v, 1) for k, v in hours.items()}, "unexpanded": pending,
                 "direct_controls": plan.get("review_controls", {})}
    if wave in {"december", "adaptation", "p1-slots", "i1-subpatch"}:
        selection["first_update_train_job_ids"] = [j["id"] for j in rows if j["kind"] == "train"
                                                   and j["id"] not in selection["historical_required"]]
    return plan, selection, rows


def followup_selection(plan, selection, available, previous):
    registered = {job["id"]: job for job in available}
    prior = set(previous["whitelist"])
    wanted = set(registered) - prior
    todo = list(wanted)
    while todo:
        key = todo.pop()
        dependencies = set(registered[key]["dependencies"]) | set(plan.get("review_controls", {}).get(key, ()))
        added = dependencies - wanted
        wanted.update(added)
        todo.extend(added)
    if not wanted:
        raise ValueError("No newly available registered tasks for a successor grant")
    chosen = [job for job in available if job["id"] in wanted]
    historical = prior & {job["id"] for job in chosen if job["kind"] == "train"}
    plan["require_reused_job_ids"] = sorted(set(plan["require_reused_job_ids"]) | historical)
    selection.update(job_ids=[job["id"] for job in chosen], counts=dict(Counter(job["kind"] for job in chosen)),
                     historical_required=sorted(wanted.intersection(plan["require_reused_job_ids"])),
                     first_update_train_job_ids=[key for key in selection["first_update_train_job_ids"]
                                                 if key in wanted and key not in historical],
                     direct_controls={k: v for k, v in plan.get("review_controls", {}).items() if k in wanted})
    selection.pop("nominal_gpu_hours", None)


def recovery_selection(plan, selection, available, previous, jobs, deliberate_reruns):
    """Recover failed/blocked tasks from a released queue and close dependencies."""
    from .campaign import DONE, TERMINAL

    prior = {job["id"]: job for job in jobs}
    if len(prior) != len(jobs) or not prior or set(prior) - previous["whitelist"].keys():
        raise ValueError("Terminal queue differs from the earlier grant")
    if any(job["status"] not in TERMINAL for job in jobs):
        raise ValueError("Cannot recover from a nonterminal queue")
    index = {job["id"]: job for job in available}
    recoverable = {key for key, job in prior.items() if job["status"] in {"failed", "blocked"}}
    wanted = recoverable & index.keys()
    if not wanted:
        raise ValueError("No failed or blocked tasks remain eligible with the new resources")
    todo = list(wanted)
    while todo:
        key = todo.pop()
        deps = set(index[key]["dependencies"]) | set(plan.get("review_controls", {}).get(key, ()))
        if unavailable := deps - index.keys():
            raise ValueError(f"Unavailable recovery dependencies for {key}: {sorted(unavailable)}")
        todo.extend(deps - wanted)
        wanted.update(deps)
    selected = [job for job in available if job["id"] in wanted]
    done = {key for key in wanted & prior.keys() if prior[key]["status"] in DONE}
    historical = set(plan["require_reused_job_ids"]) | {key for key in done if index[key]["kind"] == "train"}
    reruns = set(deliberate_reruns)
    if reruns - {key for key in wanted & recoverable if index[key]["kind"] == "train"}:
        raise ValueError("Deliberate reruns must be selected failed or blocked training jobs")
    historical -= reruns
    plan["require_reused_job_ids"] = sorted(historical)
    plan["recovery_rerun_job_ids"] = sorted(reruns)
    plan["recovery_completed_job_ids"] = sorted(done)
    selection.update(job_ids=[job["id"] for job in selected], counts=dict(Counter(job["kind"] for job in selected)),
                     historical_required=sorted(wanted & historical),
                     first_update_train_job_ids=[job["id"] for job in selected if job["kind"] == "train"
                                                 and job["id"] not in historical],
                     direct_controls={k: v for k, v in plan.get("review_controls", {}).items() if k in wanted},
                     previously_failed_or_blocked=len(recoverable),
                     unresolved_resource_ids=sorted(recoverable - index.keys()),
                     completed_dependencies_reuse_only=sorted(done), deliberate_reruns=sorted(reruns))
    selection.pop("nominal_gpu_hours", None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave", choices=("a", "b", "c", "ab", "december", "adaptation", "p1-slots", "i1-subpatch"))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--paths", type=Path, help="Read-only check of the available local resource registration")
    parser.add_argument("--followup-of", type=Path, help="Prior December grant. Select new tasks and their dependency closure")
    parser.add_argument("--recover-from", type=Path, help="Prior December grant with a verified terminal release")
    parser.add_argument("--recover-authorize", help="SHA-256 of the prior December grant")
    parser.add_argument("--rerun-historical", action="append", default=[], metavar="TRAIN_ID",
                        help="After reviewing the receipts, permit this failed/blocked training ID to be retrained")
    parser.add_argument("--reuse-evidence", type=Path, help="Per-method cross-revision reuse decisions for recovery")
    args = parser.parse_args()
    if bool(args.plan) != bool(args.selection):
        parser.error("Pass both explicit outputs, or neither for read-only preview")
    if args.followup_of and args.recover_from:
        parser.error("Choose either --followup-of or --recover-from")
    if (args.followup_of or args.recover_from) and (args.wave != "december" or not args.paths):
        parser.error("A December successor requires its current resource registry")
    if bool(args.recover_from) != bool(args.recover_authorize) or (
            (args.rerun_historical or args.reuse_evidence) and not args.recover_from):
        parser.error("Recovery requires both the released grant and its SHA-256")
    if args.plan and (args.plan.exists() or args.selection.exists() or args.plan.resolve() == args.selection.resolve()):
        parser.error("Pool outputs must be distinct and new")
    output = ROOT / "runs/static-preview"
    plan, selection, rows = build(args.wave, output)
    if args.paths:
        from .review_handoff import attach_controls, available_selection, report_rows, restrict

        registry = read_json(args.paths)
        if plan.get("admit_available_only"):
            protocols, _, _ = expand(plan, ROOT, output, selection["groups"], allow_blocked=True)
            usable, excluded, pending, _ = available_selection(plan, registry, output, selection["groups"], protocols, rows)
            missing = sorted(excluded)
            selection["admission_excluded"] = excluded
        else:
            _, expanded, pending = expand(plan, ROOT, output, selection["groups"], registry, allow_blocked=True)
            usable, missing = restrict({"whitelist": report_rows(rows), "out": str(output)}, expanded)
        attach_controls(plan, usable)
        selection["resource_preview"] = {"present_nodes": dict(Counter(j["kind"] for j in usable)),
                                         "missing_ids": missing, "unexpanded": pending,
                                         "missing_control_ids": [j["id"] for j in usable if j["status"] == "blocked"],
                                         "reuse_and_gpu_unverified": True}
        if args.followup_of:
            from .review_handoff import SCHEMA

            previous = read_json(args.followup_of)
            if previous.get("schema") != SCHEMA or set(previous["groups"]) != set(selection["groups"]):
                parser.error("Expected a prior grant for the same December group scope")
            followup_selection(plan, selection, usable, previous)
        if args.recover_from:
            from .review_chain import released
            from .review_handoff import PROJECT, SCHEMA, fixed_location, payload

            previous, digest = payload(args.recover_from)
            if (digest != args.recover_authorize or previous.get("schema") != SCHEMA
                    or set(previous["groups"]) != set(selection["groups"])):
                parser.error("Expected the approved prior grant for the same December group scope")
            prior = fixed_location(previous["out"], PROJECT / "runs")
            if not released(prior, digest):
                parser.error("Wait for the actual December terminal release before building recovery")
            queue, queue_digest = payload(prior / "queue.json")
            if read_json(prior / "review_release.json")["increment_queue_sha256"] != queue_digest:
                parser.error("Released December queue changed during recovery planning")
            recovery_selection(plan, selection, usable, previous, queue["jobs"], args.rerun_historical)
            plan["recovery_origin"] = {"run": str(prior), "grant_sha256": digest, "queue_sha256": queue_digest}
            if args.reuse_evidence:
                import re

                decisions = read_json(args.reuse_evidence)
                trains = {job["id"] for job in usable if job["kind"] == "train"} & set(selection["job_ids"])
                if not isinstance(decisions, dict) or decisions.keys() - trains:
                    parser.error("Reuse evidence must map selected training IDs to their verified historical evidence")
                fields = {"run", "train_id", "historical_source", "target_source", "provenance_sha256",
                          "weight_sha256", "review"}
                for key, decision in decisions.items():
                    if (not isinstance(decision, dict) or set(decision) != fields or not decision["review"].strip()
                            or not Path(decision["run"]).resolve().is_relative_to((PROJECT / "runs").resolve())
                            or any(not re.fullmatch("[0-9a-f]{40}", decision[name])
                                   for name in ("historical_source", "target_source"))
                            or not re.fullmatch("[0-9a-f]{64}", decision["provenance_sha256"])
                            or decision["weight_sha256"] is not None
                            and not re.fullmatch("[0-9a-f]{64}", decision["weight_sha256"])):
                        parser.error(f"Incomplete reviewed historical reuse evidence for {key}")
                plan["recovery_verified_history"] = decisions
    if args.plan:
        with args.plan.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, ensure_ascii=False, indent=2)
        selection["plan_sha256"] = sha256(args.plan)
        with args.selection.open("x", encoding="utf-8") as stream:
            json.dump(selection, stream, ensure_ascii=False, indent=2)
    print(json.dumps(selection, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
