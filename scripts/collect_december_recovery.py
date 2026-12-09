"""Read the December stop state and the 14 named historical parent receipts once."""
import argparse
from collections import Counter
from importlib.metadata import PackageNotFoundError, distribution
import json
import os
from pathlib import Path
import subprocess

from pointcloud_lab import campaign
from pointcloud_lab.artifact_cleanup import cleanup_receipts
from pointcloud_lab.common import read_json, sha256, timestamp
from pointcloud_lab.diagnostic_upstream import _git
from pointcloud_lab.review_chain import released
from pointcloud_lab.review_handoff import PROJECT, fixed_location, payload


HISTORICAL = (
    "STAGE2-PT-01__b9_fresh_lidar_train", "STAGE2-PT-01__autonomy_a_fresh_train",
    "STAGE2-PT-01__autonomy_b_shared_train", "EXP-R02-B33-PTV3__ptv3_b33_absolute_train",
    "EXP-R02-B33-PTV3__ptv3_b33_relative_train", "EXP-R02-C33-ANCHORUP__b1_grid_2x_linear_train",
    "EXP-R02-B3-PROJECTION__b3_freqfusion_pair_control_train",
    "EXP-R03-INDEPENDENT-GATE__seed_20261101_p_asym_train",
    "EXP-R03-METRIC-OFFSET__seed_20261101_p_offset_train",
    "EXP-R04-PIXEL-DETAIL__seed_20261101_p_center_train", "EXP-R02-B34-PTV3__ptv3_b34_boundary_train",
    "EXP-R02-HET-VISPROP__autonomy_c_prop_off_train", "EXP-R02-HET-VISPROP__autonomy_c_prop_fixed_train",
    "EXP-R02-HET-VISPROP__autonomy_c_prop_reliable_train",
)


def file_identity(path, *, hash_content=False):
    if not path or not (resolved := Path(path).resolve()).is_file():
        return None
    before = resolved.stat()
    digest = sha256(resolved) if hash_content else None
    after = resolved.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f"Input changed during evidence collection: {resolved}")
    return {"path": str(resolved), "bytes": before.st_size, "mtime_ns": before.st_mtime_ns, "sha256": digest}


def task_receipts(job):
    output = Path(job["output"]).resolve()
    if not output.is_relative_to((PROJECT / "runs").resolve()):
        raise ValueError(f"Historical task output is outside the registered runs: {job['id']}")
    return output, {key: campaign.optional_json(output / f"{key}.json")
                    for key in ("status", "summary", "experiment", "provenance", "point_source", "first_step", "loader")}


def upstream_checkout_evidence(paths):
    recorded = paths.get("ditr_root")
    if not recorded:
        return None
    root = Path(recorded).resolve()
    if not root.is_dir() or not root.is_relative_to(PROJECT.parent.resolve()):
        return {"root": str(root), "inspected": False}
    try:
        top = Path(_git(root, "rev-parse", "--show-toplevel").strip()).resolve()
        if top != root:
            return {"root": str(root), "inspected": False}
        status = _git(root, "status", "--porcelain=v1", "--untracked-files=normal").splitlines()
        diff = _git(root, "diff", "--no-ext-diff", "--no-textconv", "--stat", "HEAD", "--")
        return {"root": str(root), "head_at_collection": _git(root, "rev-parse", "HEAD").strip(),
                "status_at_collection": status[:80], "status_entries": len(status), "tracked_diff_stat": diff.splitlines()}
    except (OSError, subprocess.SubprocessError) as error:
        return {"root": str(root), "inspected": False, "error_type": type(error).__name__}


def collect(run, history, hash_weights):
    queue, queue_digest = payload(run / "queue.json")
    paths = campaign.optional_json(run / "paths.json") or {}
    jobs = queue["jobs"]
    snapshot = campaign.optional_json(run / "code/snapshot.json") or {}
    revision = snapshot.get("source_git", {}).get("sha")
    source_changes = None
    if revision and len(revision) == 40 and all(c in "0123456789abcdef" for c in revision):
        diff = subprocess.run(["git", "diff", "--name-status", revision, "HEAD", "--", "pointcloud_lab", "configs"],
                              cwd=campaign.ROOT, capture_output=True, text=True, timeout=30)
        if diff.returncode == 0:
            source_changes = diff.stdout.splitlines()
    rows = {"run": run.name, "queue_sha256": queue_digest, "observed_queue_at": queue.get("updated_at"),
            "counts": dict(Counter(job["status"] for job in jobs)),
            "source": snapshot, "source_changes_against_checkout": source_changes,
            "source_paths": {key: paths.get(key) for key in ("ditr_root", "data_root", "expected_upstream_commit")},
            "upstream_at_collection": upstream_checkout_evidence(paths),
            "config": file_identity(paths.get("config"), hash_content=True),
            "base_weight": file_identity(paths.get("weight")), "info": file_identity(paths.get("info")),
            "tokens_sha256": file_identity(run / "tokens.json", hash_content=True), "historical": {}}
    methods = {key.split("__", 1)[1].removesuffix("_train").removeprefix("seed_20261101_") for key in history}
    for job in jobs:
        same_method = job["kind"] == "train" and job["status"] in campaign.DONE and job["method"] in methods
        if job["id"] not in history and not same_method:
            continue
        output, receipts = task_receipts(job)
        evaluation = {}
        for dependent in jobs:
            if dependent.get("train_job") == job["id"] and dependent["status"] in campaign.DONE:
                _, measured = task_receipts(dependent)
                evaluation[dependent["id"]] = {"status": measured["status"], "summary": measured["summary"],
                                                "provenance": measured["provenance"]}
        rows["historical"][job["id"]] = {
            "match": "exact_id" if job["id"] in history else "completed_same_method",
            "queue_status": job["status"], "queue_error": job.get("error"), "output": str(output),
            "protocol": campaign.optional_json(run / f"{job['phase']}_protocol.json"),
            "provenance_file": file_identity(output / "provenance.json", hash_content=True),
            "weight": file_identity(output / "model/model_last.pth", hash_content=hash_weights),
            "checkpoint": file_identity(output / "model/model_resume.pth"),
            "cleanup_receipts": sorted(cleanup_receipts(output)),
            "evaluation": evaluation, **receipts}
    return rows


def hf_marker_evidence():
    result = {"environment": {key: os.environ.get(key) for key in
                              ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE")}}
    try:
        transformers = distribution("transformers")
    except PackageNotFoundError:
        return result
    hub = transformers.locate_file("transformers/utils/hub.py")
    result.update(transformers=transformers.version,
                  cache_marker_source=[line.strip() for line in hub.read_text(encoding="utf-8").splitlines()
                                       if "cache_version_file" in line] if hub.is_file() else [])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--december", required=True, type=Path)
    parser.add_argument("--december-authorize", required=True)
    parser.add_argument("--adaptation", required=True, type=Path)
    parser.add_argument("--chain", required=True, type=Path)
    parser.add_argument("--chain-authorize", required=True)
    parser.add_argument("--chain-pid", type=int)
    parser.add_argument("--prior", required=True, type=Path, action="append")
    parser.add_argument("--hash-weights", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    runs = PROJECT / "runs"
    old = fixed_location(args.december, runs)
    t1 = fixed_location(args.adaptation, runs)
    chain = fixed_location(args.chain, PROJECT / "workspace/resources/research-plans")
    if sha256(chain) != args.chain_authorize:
        parser.error("Expected original chain SHA-256")
    if args.chain_pid is not None and args.chain_pid <= 0:
        parser.error("Expected a positive original controller PID")
    output = args.out.resolve()
    if not output.is_relative_to(PROJECT.parent) or output.is_relative_to(runs):
        parser.error("Write the receipt to a new workspace path outside all run directories")
    prior = [run.resolve(strict=True) for run in args.prior]
    if any(not run.is_relative_to(runs.resolve()) or run == runs for run in prior):
        parser.error("History must be explicitly named run directories in the project")
    old_state = collect(old, (), False)
    try:
        valid_release = released(old, args.december_authorize)
    except (ValueError, OSError) as error:
        valid_release = False
        old_state["release_verification_error"] = str(error)
    old_state.update(released=valid_release, release=campaign.optional_json(old / "review_release.json"),
                     execution=campaign.optional_json(old / "review_execution.json"))
    old_state["m0"] = {job["id"]: {"queue_status": job["status"], **task_receipts(job)[1]}
                       for job in read_json(old / "queue.json")["jobs"] if job["id"].startswith("REDESIGN-M0-PLACEBO__")}
    chain_state = PROJECT / "workspace/tmp/review-handoff" / ("chain-" + args.chain_authorize + ".json")
    chain_active = None
    if args.chain_pid:
        try:
            cmdline = Path(f"/proc/{args.chain_pid}/cmdline").read_bytes().split(b"\0")
            chain_active = b"pointcloud_lab.review_chain" in cmdline and str(chain).encode() in cmdline
        except FileNotFoundError:
            chain_active = False
    gpu = subprocess.run(["nvidia-smi", "-i", "0,1", "--query-gpu=index,name,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=20)
    history = [collect(run, HISTORICAL, args.hash_weights) for run in dict.fromkeys(prior)]
    present = {key for row in history for key in row["historical"]}
    with output.open("x", encoding="utf-8") as stream:
        json.dump({"observed_at": timestamp(), "december": old_state,
                   "adaptation": {"queue_exists": (t1 / "queue.json").is_file(),
                                  "status": campaign.optional_json(t1 / "status.json")},
                   "chain": {"recorded_state": campaign.optional_json(chain_state), "original_pid_matches": chain_active},
                   "gpu_0_1": gpu.stdout.splitlines(), "history": history, "hf_marker": hf_marker_evidence(),
                   "spconv_environment": {key: os.environ.get(key) for key in (
                       "SPCONV_ALGO", "SPCONV_DISABLE_JIT", "SPCONV_ALLOW_TF32", "CUMM_DISABLE_JIT",
                       "CUMM_CUDA_ARCH_LIST", "CUDA_MODULE_LOADING")},
                   "historical_ids_absent_from_specified_runs": sorted(set(HISTORICAL) - present)},
                  stream, indent=2, ensure_ascii=False)
    print(output)


if __name__ == "__main__":
    main()
