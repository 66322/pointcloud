"""Compose the Phase 4 inventory using the existing campaign controller."""
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import sys

from . import campaign, proposal_queue
from .common import fresh_dir, git_state, load_infos, read_json, timestamp, write_json
from .phase4_methods import DIRECT_CONTROLS, EXTERNAL_METHODS


def expand(suite, root, output, groups=(), resources=None, method=None):
    if (suite["seed"], suite["gpus"], suite["max_jobs_per_gpu"]) != (20261101, [0, 1], 1):
        raise ValueError("Use the registered single seed and one job per physical GPU 0/1")
    stages = {stage["id"]: stage for stage in suite["stages"]}
    if len(stages) != len(suite["stages"]) or set(groups) - stages.keys():
        raise ValueError("Duplicate or unknown suite stage")
    jobs, protocols, pending, terminal, signature, selected = [], {}, {}, {}, {}, set()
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
        selected = set(stages)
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
            if stage.get("task") == "view_coverage" and not method:
                prior = [key for dep in deps for key in terminal.get(dep, ())]
                parts = []
                for outage in ("current-only", "persistent"):
                    key = f"{stage_id}__triple_a_{outage}"
                    parts.append(key)
                    jobs.append({"id": key, "phase": stage_id, "kind": "cpu_diag", "method": "view_coverage",
                                 "condition": "triple_a", "outage": outage, "groups": [stage_id + "/cpu"],
                                 "dependencies": prior, "status": "pending", "output": str(output / "jobs" / key)})
                terminal[stage_id] = parts
                continue
            if not stage.get("config") or any(dep in pending for dep in deps):
                pending[stage_id] = "设计项或存在未接入的依赖"
                continue
            config = read_json(root / stage["config"])
            proposal = config.get("schema") == "proposal_v1"
            master = config["protocol"] if proposal else config["screen_protocol"]
            if (proposal and suite["seed"] not in config["seeds"]) or (
                    not proposal and master["seed"] != suite["seed"]):
                raise ValueError(f"{stage_id} has a different screening seed")
            matched = {master["methods"][0], method} if method else set(master["methods"])
            if method and method.startswith("b8_cross_"):
                matched.add(method.replace("dinov3", "dinov2"))
            requires = {resource for name in matched for resource in EXTERNAL_METHODS.get(name, ())}
            if requires and resources is not None and any(not resources.get(name) for name in requires):
                pending[stage_id] = "缺少本地资源 " + ", ".join(sorted(requires))
                continue
            if method and method not in master["methods"]:
                terminal[stage_id] = []
                continue
            if proposal:
                cells, batch = proposal_queue.schedule(config, output, [suite["seed"]])
            else:
                plan = campaign.validate_plan(config)
                cells = {"screen": master, "medium": dict(
                    master, id=plan["id"] + "_medium", epochs=plan["medium_epochs"])}
                batch = campaign.make_jobs(plan, output)
            if method:
                matched.add(DIRECT_CONTROLS.get(method, master["methods"][0]))
                if method.startswith(("b18_", "b19_")):
                    matched.add("b18_isolated_control")
                batch = [j for j in batch if j["method"] in matched]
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
                                  item.get("camera_count"), item.get("shift_x")), sort_keys=True)
                original = item["id"]
                if key in signature:
                    job = signature[key]
                    group = stage_id + "/" + item["phase"]
                    if group not in job["groups"]:
                        job["groups"].append(group)
                else:
                    job = dict(item, id=stage_id + "__" + original, phase=protocol_name,
                               groups=[stage_id + "/" + item["phase"]], proposal=proposal,
                               control_method=master["methods"][0])
                    job["output"] = str(output / "jobs" / job["id"])
                    job["dependencies"] = [known[d] for d in item["dependencies"]]
                    if job["kind"] == "train":
                        job["dependencies"].extend(j for dep in deps for j in terminal[dep])
                    else:
                        job["train_job"] = known[item["train_job"]]
                    job["dependencies"] = list(dict.fromkeys(job["dependencies"]))
                    signature[key] = job
                    jobs.append(job)
                stage_ids.append(job["id"])
                known[original] = job["id"]
            terminal[stage_id] = list(dict.fromkeys(stage_ids))
        if not progressed:
            raise ValueError("Suite dependencies contain a cycle")
    if method and not any(job["method"] == method for job in jobs):
        raise ValueError(f"Method is unavailable in the selected runnable stages: {method}; {pending}")
    return protocols, jobs, pending


def command(job, output, by_id, frames):
    if job["kind"] == "cpu_diag":
        return [sys.executable, "-u", "-m", "pointcloud_lab.view_coverage", "--paths", str(output / "paths.json"),
                "--tokens", str(output / "tokens.json"), "--condition", job["condition"], "--outage", job["outage"],
                "--out", job["output"]]
    if job["proposal"]:
        return proposal_queue.command(job, output, by_id, frames)
    return campaign.job_command(job, output, by_id, frames)


def report(output, jobs):
    rows = []
    observed = {(group, job["condition"], job["method"]): job.get("summary", {}).get("miou_pct")
                for job in jobs if job["kind"] == "eval" for group in job["groups"]}
    for job in jobs:
        if job["kind"] != "eval":
            continue
        score = job.get("summary", {}).get("miou_pct")
        for group in job["groups"]:
            control = DIRECT_CONTROLS.get(job["method"], job["control_method"])
            base = observed.get((group, job["condition"], control))
            delta = None if base is None or score is None else round(score - base, 4)
            rows.append({"group": group, "method": job["method"], "condition": job["condition"],
                         "status": job["status"], "miou_pct": score, "delta_vs_control_pp": delta,
                         "matched_control": control, "source": job["output"]})
    campaign.atomic_json(output / "summary.json", {"schema": "phase4_suite_v1", "results": rows,
                                                   "status_counts": dict(Counter(j["status"] for j in jobs))})
    proposal_queue.csv_file(output / "comparison.csv", rows)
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


def reuse_prior(output, prior, jobs, paths, tokens):
    old = campaign.optional_json(prior / "queue.json")
    old_paths = campaign.optional_json(prior / "paths.json")
    cache_keys = {"decoded_train_cache", "decoded_val_cache"}
    if not old or not old_paths or ({k: v for k, v in paths.items() if k not in cache_keys}
            != {k: v for k, v in old_paths.items() if k not in cache_keys}):
        return []
    if campaign.optional_json(prior / "tokens.json") != tokens:
        return []
    snapshots = [campaign.optional_json(p / "code/snapshot.json") or {} for p in (output, prior)]
    new, previous = [snapshot.get("source_git", {}) for snapshot in snapshots]
    same_commit = new.get("sha") and new == previous and not new.get("dirty")
    legacy = {"control", "mean", "bilinear", "camera_dropout", "whole_camera_dropout",
              "camera_dropout_half", "uniform_camera_dropout"}
    prior_jobs = [job for job in old["jobs"] if job["status"] in campaign.DONE]
    reused = []
    for train in jobs:
        if train["kind"] != "train" or train["status"] != "pending":
            continue
        method = train["method"]
        if not same_commit and (train["proposal"] or method not in legacy):
            continue
        protocol = read_json(output / (train["phase"] + "_protocol.json"))
        desired = [job for job in jobs if job.get("train_job") == train["id"]]
        for candidate in prior_jobs:
            if (candidate["kind"], candidate["method"]) != ("train", method):
                continue
            source = Path(candidate["output"])
            old_spec = campaign.optional_json(source / "experiment.json")
            receipt = campaign.optional_json(source / "summary.json")
            if not old_spec or not receipt or old_spec["method"] != method or not campaign.same_budget(
                    protocol, old_spec["protocol"]):
                continue
            comparable = {}
            for eval_job in desired:
                for old_eval in prior_jobs:
                    fields = ("kind", "method", "condition", "camera_count", "shift_x")
                    if old_eval.get("train_job") != candidate["id"] or any(
                            old_eval.get(key) != eval_job.get(key) for key in fields):
                        continue
                    evaluated = Path(old_eval["output"])
                    metrics = campaign.optional_json(evaluated / "summary.json")
                    prov = campaign.optional_json(evaluated / "provenance.json")
                    if metrics and prov and prov.get("tokens") == tokens and {
                            "miou_pct", "macc_pct", "oa_pct"}.issubset(metrics):
                        comparable[eval_job["id"]] = (str(evaluated), metrics)
                        break
            weight = (source / "model/model_last.pth").is_file()
            if not weight and len(comparable) != len(desired):
                continue  # Missing evidence would still require inference.
            train.update(status="reused", output=str(source), summary=receipt, weights_available=weight)
            reused.append(train["id"])
            for eval_job in desired:
                if eval_job["id"] in comparable:
                    path, metrics = comparable[eval_job["id"]]
                    eval_job.update(status="reused", output=path, summary=metrics)
                    reused.append(eval_job["id"])
            break
    return reused


def run(args, suite):
    output = Path(args.out or ".").resolve()
    if args.with_stf or (args.seed is not None and args.seed != [suite["seed"]]):
        raise ValueError("Suite uses its registered seed and nuScenes. Use an explicit proposal plan for SemanticSTF.")
    if args.preview:
        _, jobs, pending = expand(suite, campaign.ROOT, output, args.group, method=args.method)
        print(json.dumps({"jobs": dict(Counter(j["kind"] for j in jobs)), "pending": pending,
                          "configured_groups": sorted({g.split("/")[0] for j in jobs for g in j["groups"]})},
                         ensure_ascii=False, indent=2))
        return
    campaign.validate_server_output(output)
    if args.resume:
        if args.method or args.group or args.after:
            raise ValueError("Resume uses the original stage selection and protocol snapshots")
        paths = read_json(output / "paths.json")
        jobs = read_json(output / "queue.json")["jobs"]
        selection = read_json(output / "selection.json")
        tokens = read_json(output / "tokens.json")
    else:
        paths = read_json(args.paths)
        protocols, jobs, pending = expand(suite, campaign.ROOT, output, args.group, paths, args.method)
        if not jobs:
            raise ValueError(f"Selected stages have no runnable jobs: {pending}")
        tokens = [str(row["lidar_token"]) for row in load_infos(paths["info"])]
        selection = {"after": str(Path(args.after).resolve()) if args.after else None,
                     "groups": args.group, "method": args.method, "pending": pending}
        fresh_dir(output)
        (output / "jobs").mkdir()
        (output / "logs").mkdir()
        shutil.copytree(campaign.ROOT / "pointcloud_lab", output / "code/pointcloud_lab",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        experiment = Path("configs/experiments/default_assignment.json")
        (output / "code" / experiment.parent).mkdir(parents=True)
        shutil.copy2(campaign.ROOT / experiment, output / "code" / experiment)
        provenance = {"source_git": git_state(campaign.ROOT), "created_at": timestamp()}
        for name, payload in (("code/snapshot", provenance), ("plan", suite), ("paths", paths),
                              ("tokens", tokens), ("selection", selection), ("provenance", provenance)):
            write_json(output / (name + ".json"), payload)
        for name, protocol in protocols.items():
            write_json(output / (name + "_protocol.json"), protocol)
        campaign.atomic_json(output / "queue.json", {"jobs": jobs, "updated_at": timestamp()})
    with campaign.controller_lock(output):
        campaign.atomic_json(output / "controller.json", {"pid": os.getpid(), "started_at": timestamp()})
        try:
            if selection["after"]:
                campaign.wait_for_prior(Path(selection["after"]), output)
                reused = reuse_prior(output, Path(selection["after"]), jobs, paths, tokens)
                campaign.atomic_json(output / "reuse.json", {"jobs": reused})
            gpu_session = (campaign.project_gpu_lock(output)
                           if any(job["kind"] != "cpu_diag" for job in jobs) else nullcontext())
            with gpu_session:
                campaign.atomic_json(output / "status.json", {"status": "running", "started_at": timestamp()})
                state = campaign.execute_queue(output, jobs, len(tokens), command_builder=command, reporter=report)
            campaign.atomic_json(output / "status.json", {"status": state, "ended_at": timestamp()})
        except BaseException as error:
            campaign.atomic_json(output / "status.json", {
                "status": "failed", "ended_at": timestamp(), "error": str(error)})
            raise
