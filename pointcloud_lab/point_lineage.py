"""Bind the C frozen/joint arms to one completed, matched pure PTv3 parent."""
from pathlib import Path

from .common import read_json, sha256
from .phase4_methods import AUTONOMOUS_PMM


C0_METHODS = frozenset({"autonomy_c_frozen", "autonomy_c_transfer", *AUTONOMOUS_PMM})
PARENT = "b9_fresh_lidar"
BUDGET = ("seed", "epochs", "batch_size", "max_lr", "block_lr_ratio", "gate_hidden", "camera_dropout")


def point_inputs(paths, *, train_info=None):
    root = Path(paths["data_root"]).resolve(strict=True)
    registered = root / "info/nuscenes_infos_10sweeps_train.pkl"
    if train_info is not None and Path(train_info).resolve() != registered.resolve():
        raise ValueError("C0 requires the registered nuScenes single-keyframe training split")
    return {
        "dataset": "nuscenes_lidarseg", "point_features": ["x", "y", "z", "intensity_div_255"],
        "data_root": str(root), "train_info_sha256": sha256(registered),
        "val_info_sha256": sha256(paths["info"]), "config_sha256": sha256(paths["config"]),
        "upstream_commit": paths["expected_upstream_commit"],
    }


def completed_point_receipt(weight, inputs, *, frames, steps):
    return {"inputs": inputs, "train_frames": frames, "steps_per_epoch": steps,
            "weight_bytes": weight.stat().st_size, "weight_sha256": sha256(weight)}


def validate_c0(paths, protocol, *, inputs=None):
    run = Path(paths["autonomy_c0_pt_run"]).resolve(strict=True)
    if run.parent.name != "jobs":
        raise ValueError("C0 must point to the original Phase 5 jobs/<train_id> directory")
    queue = read_json(run.parents[1] / "queue.json")["jobs"]
    parent = next((job for job in queue if job["id"] == run.name), {})
    if (parent.get("kind") != "train" or parent.get("method") != PARENT
            or parent.get("status") != "completed" or Path(parent["output"]).resolve() != run):
        raise ValueError("C0 must be a completed, directly executed b9_fresh_lidar queue job")
    if read_json(run / "status.json").get("status") != "completed":
        raise ValueError("The C0 training child did not complete")
    experiment = read_json(run / "experiment.json")
    provenance = read_json(run / "provenance.json")
    summary = read_json(run / "summary.json")
    point = read_json(run / "point_source.json")
    origin = read_json(run.parents[1] / "code/snapshot.json")["source_git"]
    if (experiment.get("method") != PARENT or provenance.get("method") != PARENT
            or not origin.get("sha") or origin.get("dirty") or
            (provenance.get("source_snapshot") or {}).get("source_git") != origin
            or (provenance.get("diagnostic_upstream") or {}).get("tracked_clean") is not True
            or (provenance.get("diagnostic_upstream") or {}).get("sha") != paths["expected_upstream_commit"]
            or provenance.get("initial_checkpoint", False) is not None
            or provenance.get("point_initialization") != {"kind": "random", "seed": protocol["seed"], "family": "ptv3"}
            or provenance.get("dino_trainable_elements") != 0):
        raise ValueError("C0 provenance must establish clean project source and random, image-free PTv3 initialization")
    parent_protocol = experiment["protocol"]
    if (parent_protocol != provenance.get("protocol") or PARENT not in parent_protocol.get("methods", [])
            or any(parent_protocol.get(key) != protocol[key] for key in BUDGET)
            or any(key in parent_protocol for key in ("het_training", "proposal_inputs", "proposal_training"))):
        raise ValueError("C0 training protocol, seed, or optimization budget does not match the comparison")
    if inputs is None:
        inputs = point_inputs(paths)
    if point["inputs"] != inputs or provenance.get("point_inputs") != inputs:
        raise ValueError("C0 training/validation split, upstream config or data identity differs")
    steps = point["train_frames"] // protocol["batch_size"]
    attempts = steps * protocol["epochs"]
    if (steps <= 0 or steps != point["steps_per_epoch"] or attempts != summary.get("attempts")
            or summary.get("method") != PARENT or summary.get("epochs") != protocol["epochs"]
            or summary.get("kind") != "training_completed_pending_full_validation"
            or summary.get("first_step_passed") is not True
            or not 0 < summary.get("optimizer_updates", 0) <= attempts
            or summary.get("amp_skipped_steps") != attempts - summary["optimizer_updates"]):
        raise ValueError("C0 receipt does not show a complete, effective optimization budget")
    weight = run / "model/model_last.pth"
    if (weight.stat().st_size <= 0 or weight.stat().st_size != point["weight_bytes"]
            or len(point["weight_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in point["weight_sha256"])):
        raise ValueError("C0 terminal weight disagrees with its recorded identity")
    return {
        "run_id": run.parents[1].name, "train_id": run.name, "source_sha": origin["sha"],
        "inputs": inputs, "protocol": parent_protocol, "weight_sha256": point["weight_sha256"],
        "weight_bytes": point["weight_bytes"], "optimizer_updates": summary["optimizer_updates"],
    }


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("configs/training/phase5_autonomous_training.json"))
    args = parser.parse_args()
    paths = read_json(args.paths)
    proof = validate_c0(paths, read_json(args.protocol))
    if sha256(Path(paths["autonomy_c0_pt_run"]) / "model/model_last.pth") != proof["weight_sha256"]:
        raise ValueError("C0 weight bytes differ from its qualified receipt")
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
