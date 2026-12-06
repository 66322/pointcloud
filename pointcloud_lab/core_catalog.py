"""Map original job IDs and evidence to the four research priorities."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

from .campaign import ROOT
from .common import read_json
from .core_pool import PHASE5, FOUNDATION, R02, R03, R04
from .dispatch_priority import build_scope
from .phase4_campaign import expand
from .phase4_methods import DIRECT_CONTROLS, EXTERNAL_METHODS
from .review_handoff import BASELINE, POLICY
from .visual_risk_registry import RISK_TASKS

IMAGE, POINT, ALIGN, FUSION, OTHER = ("CORE-IMAGE", "CORE-POINT", "CORE-ALIGN", "CORE-FUSION", "OTHER")
CATEGORIES = (IMAGE, POINT, ALIGN, FUSION, OTHER)
WINDOW = ROOT / "records/server_uploads/continuous_r01_window/20261206_073559_253797_UTC/progress.json"
OBSERVED_RUNNING = {"EXP-L2__seed_20261101_control_train", "EXP-B-IMG__screen_b1_input_518_train"}
FAMILIES = (
    (r"^p_(?:prior|distill|blind)|^(?:uniform_camera_dropout|camera_dropout)|^het_lidar_distill|^b(?:19|2[014689]|35|36)_", OTHER, "训练监督、模态覆盖、时序或诊断"),
    (r"^p_(?:asym|oneway|gate)|^b15_(?:complement|static_evidential)|^b(?:9|10|11|16|17|25|32)_", FUSION, "融合位置、信息交互或监督"),
    (r"^p_(?:center|offset|geom|imgdepth|reject)|^b(?:12|13|14|23|31|37)_|^(?:center_select|local_attention|bilinear|first_visible)", ALIGN, "点像局部/区域候选、遮挡或多视角"),
    (r"^b(?:1|2|3|4|5)_|^p_detail_|^autonomy_(?:dino|.*query|naf)", IMAGE, "视觉骨干、层选择、细节、适配或特征恢复"),
    (r"^b(?:7|8|33|34)_|^ptv3|^b9_(?:fresh_lidar|lidar_only)|^autonomy_lite_only|^vino", POINT, "点云主干、几何、预训练或解码"),
    (r"^b(?:6|27|30)_|^autonomy_|^p_(?:gate|state|range|appearance)", FUSION, "融合、视觉传播或自主网络"),
)
FALLBACK = (
    (("EXP-B-IMG", "EXP-B-UP", "EXP-B-VFM", "STAGE2-IMG", "EXP-P1-Img", "EXP-P1-Freq", "EXP-R02-C33"), IMAGE),
    (("EXP-B-POINT", "EXP-R02-B33", "EXP-R02-B34", "STAGE2-PT", "PTV3-"), POINT),
    (("EXP-L2", "EXP-L-ALIGN", "EXP-B-SE3", "EXP-B-OVERLAP", "STAGE2-CORR", "STAGE2-VIEW"), ALIGN),
    (("EXP-D0", "EXP-B-FUSION", "STAGE2-FUS", "STAGE4-ARCH", "EXP-P2-Path"), FUSION),
)


def classify(method, group):
    if re.match(r"^b9_(?:fresh_lidar|lidar_only)$", method):
        return POINT, FUSION, "纯点独立语义对照"
    if method in ("p_imgdepth", "p_reject"):
        return ALIGN, FUSION, "点像深度一致性或错误对应拒绝"
    if method == "b3_freqfusion_projection_guard":
        return ALIGN, IMAGE, "光轴深度控制与原生 FreqFusion 对照"
    if method == "p_range_context":
        return FUSION, POINT, "有限传播邻域的距离和密度适应"
    for pattern, track, question in FAMILIES:
        if re.search(pattern, method):
            secondary = (ALIGN if track == IMAGE else FUSION if track in (POINT, ALIGN)
                         else ALIGN if track == FUSION else "")
            return track, secondary, question
    for prefixes, track in FALLBACK:
        if group.startswith(prefixes):
            return track, "", "按原实验所属的直接对照读取"
    return OTHER, "", "按原配置及回执阅读专项问题"


def recorded_time(job):
    if job["kind"] == "cpu_diag" or not job.get("started_at") or not job.get("ended_at"):
        return None
    start, end = (datetime.fromisoformat(job[key]) for key in ("started_at", "ended_at"))
    return round((end - start).total_seconds() / 3600, 4)


def base_row(job, source, stages, protocols=None, evidence=None, priority_scope=()):
    evidence = evidence or {}
    group = job["phase"].split("/")[0]
    memberships = sorted({g.split("/")[0] for g in job.get("groups", ())})
    primary, secondary, mechanism = classify(job["method"], memberships[0] if memberships else group)
    method = job["method"]
    protocol = evidence.get("experiment.json", {}).get("protocol") or (protocols or {}).get(job["phase"], {})
    provenance = evidence.get("provenance.json", {})
    summary = evidence.get("summary.json", {})
    direct = DIRECT_CONTROLS.get(method)
    if not direct:
        for member in memberships:
            if direct := stages.get(member, {}).get("pairs", {}).get(method):
                break
    if not direct and method != "control" and protocol.get("methods", [None])[0] == "control":
        direct = "control"
    status = job["status"]
    condition = job.get("het_condition") or job.get("condition")
    dataset = job.get("dataset") or ("SemanticSTF" if condition == "stf_val" else "nuScenes")
    if job["id"] in OBSERVED_RUNNING and source == "frozen":
        reported = "running_user_snapshot_16:32"
    else:
        reported = ""
    plan_priority = ("P0-running-selection" if job["id"] in priority_scope else
                     "hold-visual" if job["id"] in RISK_TASKS else
                     "core-candidate" if primary != OTHER else "auxiliary")
    hours = recorded_time(job)
    if job["kind"] == "train":
        n = protocol.get("epochs")
        estimate = f"{.6*n:.2f}–{1.2*n:.2f}" if n else ""
    elif job["kind"] == "eval":
        estimate = ".85–1.2"
    else:
        estimate = ""
    keys = ("epochs", "batch_size", "seed", "max_lr", "workers", "prefetch_factor", "het_training",
            "initialization", "augmentation", "dropout_policy", "visual_assignment")
    if protocol and job["kind"] == "train":
        comparable = {k: v for k, v in protocol.items() if k not in {"id", "methods", "workers",
                                                                   "prefetch_factor", "profile_steps"}}
        signature = hashlib.sha256(json.dumps([method, dataset, comparable], sort_keys=True).encode()).hexdigest()[:16]
    else:
        signature = ""
    return {"source": source, "id": job["id"], "kind": job["kind"], "method": method,
            "group": "|".join(memberships), "track": primary, "secondary": secondary,
            "question": mechanism, "mechanism": method, "direct_control": direct or "",
            "dataset": dataset, "condition": condition or "", "dependencies": "|".join(job["dependencies"]),
            "initialization": provenance.get("initial_checkpoint") or provenance.get("initialization")
            or protocol.get("initialization") or "", "requested_epochs": protocol.get("epochs"),
            "actual_epochs_recorded": summary.get("epochs"), "updates_recorded": summary.get("actual_updates")
            or summary.get("optimizer_updates"), "batch": protocol.get("batch_size"), "seed": protocol.get("seed"),
            "protocol": json.dumps({k: protocol[k] for k in keys if k in protocol}, ensure_ascii=False),
            "single_augmentation": job.get("single_augmentation"), "camera_count": job.get("camera_count"),
            "resources": "|".join(EXTERNAL_METHODS.get(method, ())), "status": status, "latest_observation": reported,
            "miou_pct": summary.get("miou_pct"), "oa_pct": summary.get("oa_pct"),
            "candidate_signature": signature, "same_definition_candidates": "", "weight_reuse": "",
            "need_new_training": "", "gpu_hours_observed": hours, "gpu_hours_estimate": estimate,
            "priority": plan_priority, "evidence": job.get("evidence_path", "")}


def inventory():
    plans = {p.stem: read_json(p) for p in (FOUNDATION, PHASE5, R02, R03, R04)}
    stages = {stage["id"]: stage for plan in plans.values() for stage in plan["stages"]}
    frozen = read_json(BASELINE)
    _, selected, _ = build_scope(read_json(POLICY), frozen["jobs"], "priority_pool")
    rows = []
    # Reconstruct nominal protocol only for IDs with a matching original configuration.
    proto, jobs, _ = expand(plans[FOUNDATION.stem], ROOT, ROOT / "runs/offline", sorted(
        stage["id"] for stage in plans[FOUNDATION.stem]["stages"]), allow_blocked=True)
    proto_by_id = {j["id"]: proto.get(j["phase"], {}) for j in jobs}
    for source, raw in (("frozen", frozen), ("window", read_json(WINDOW))):
        for job in raw["jobs"]:
            ref = raw["terminal_evidence"].get(job["id"])
            evidence = read_json(ROOT / "records/server_uploads" / ref).get("artifacts", {}) if ref else {}
            reviewed = dict(job, evidence_path=ref)
            rows.append(base_row(reviewed, source, stages, {job["phase"]: proto_by_id.get(job["id"], {})},
                                 evidence, priority_scope=selected if source == "frozen" else ()))
    for suite, plan in plans.items():
        protocols, jobs, pending = expand(plan, ROOT, ROOT / "runs/offline", sorted(
            s["id"] for s in plan["stages"]), allow_blocked=True)
        if suite == FOUNDATION.stem:
            raw_ids = {row["id"] for row in rows if row["source"] == "frozen"}
            jobs = [j for j in jobs if j["id"] not in raw_ids]
        rows.extend(base_row(j, suite, stages, protocols) for j in jobs)
        for stage, why in pending.items():
            j = {"id": stage, "kind": "unexpanded", "method": "", "phase": stage,
                 "groups": [stage], "status": "unexpanded", "dependencies": []}
            rows.append(base_row(dict(j, evidence_path=json.dumps(why, ensure_ascii=False)), suite, stages))
    signatures = defaultdict(list)
    for row in rows:
        if key := row["candidate_signature"]:
            signatures[key].append(row)
    for row in rows:
        peers = signatures.get(row["candidate_signature"], [])
        row["same_definition_candidates"] = "|".join(
            f"{p['source']}/{p['id']}" for p in peers if p is not row)
        completed = [p for p in peers if p["status"] == "completed" and p["source"] in ("frozen", "window")]
        if row["kind"] == "train":
            row["weight_reuse"] = ("candidate; verify SHA, code, effective protocol and point order"
                                   if completed else "no confirmed same-signature source")
            row["need_new_training"] = ("complete" if row["status"] == "completed" else
                                        "hold pending reuse" if completed else "qualification and match required")
    return rows, selected


def summarize(rows, selected):
    def view(items):
        items = list(items)
        counts = {}
        for track in CATEGORIES:
            subset = [row for row in items if row["track"] == track]
            counts[track] = {"tasks": len(subset), "by_kind": dict(Counter(row["kind"] for row in subset)),
                             "by_state": dict(Counter(row["status"] for row in subset)),
                             "train_eval_by_state": dict(Counter(f"{r['kind']}:{r['status']}" for r in subset
                                                                if r["kind"] in ("train", "eval"))),
                             "recorded_gpu_wall_hours": round(sum(r["gpu_hours_observed"] or 0 for r in subset), 2),
                             "gpu_tasks_with_duration": sum(r["gpu_hours_observed"] is not None for r in subset),
                             "distinct_training_methods": len({r["method"] for r in subset if r["kind"] == "train"}),
                             "user_reported_running": sum(bool(r["latest_observation"]) for r in subset),
                             "held_visual": sum(r["id"] in RISK_TASKS and r["source"] == "frozen" for r in subset),
                             "control_train_nodes": sum(r["kind"] == "train" and r["method"] in {"control", "b9_fresh_lidar"}
                                                        for r in subset)}
        return counts
    frozen = [r for r in rows if r["source"] == "frozen"]
    return {"frozen_and_window": view(r for r in rows if r["source"] in ("frozen", "window")),
            "priority_pool_105": view(r for r in frozen if r["id"] in selected
                                      and r["status"] not in ("completed", "reused", "failed", "blocked")),
            "nominal_other_plans": view(r for r in rows if r["source"] not in ("frozen", "window"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true", help="Print the per-job mapping instead of the summary")
    args = parser.parse_args()
    rows, selected = inventory()
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    else:
        print(json.dumps(summarize(rows, selected), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
