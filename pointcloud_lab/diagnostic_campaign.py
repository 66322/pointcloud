"""Expand reproducible diagnostics on pretrained DITR in the existing controller."""
from collections import defaultdict
from pathlib import Path
import argparse
import random
import sys

from .common import fresh_dir, load_infos, read_json, resolve_raw, timestamp, write_json
from .visual_numeric import METHODS as VISUAL_METHODS, STAGE as VISUAL_STAGE


def split_scenes(infos, samples, config, seed):
    by_sample = {s["token"]: s["scene_token"] for s in samples}
    by_scene = defaultdict(list)
    for row in infos:
        by_scene[by_sample[row["token"]]].append(row)
    scenes = sorted(by_scene)
    random.Random(seed).shuffle(scenes)
    n_fit, n_eval = config["fit_scenes"], config["evaluation_scenes"]
    if len(scenes) < n_fit + n_eval or min(n_fit, n_eval, config["frames_per_scene"]) < 1:
        raise ValueError("Calibration needs the registered number of independent scenes and positive frame caps")

    def frames(chosen):
        selected = []
        for scene in chosen:
            rows = sorted(by_scene[scene], key=lambda row: (row["timestamp"], row["lidar_token"]))
            take = min(config["frames_per_scene"], len(rows))
            # Evenly cover the trajectory including both ends when possible.
            for i in range(take):
                index = i * (len(rows) - 1) // max(1, take - 1)
                selected.append((str(rows[index]["lidar_token"]), scene))
        return selected

    fit, evaluation = frames(scenes[:n_fit]), frames(scenes[n_fit:n_fit + n_eval])
    return {"fit": [x for x, _ in fit], "evaluation": [x for x, _ in evaluation],
            "frame_scenes": dict(fit + evaluation)}


def diagnostic_jobs(stage, config, output, prerequisites=(), *, method=None, audit_steps=1):
    jobs = []
    def add(suffix, task, kind, deps=(), **settings):
        identifier = f"{stage}__{suffix}"
        jobs.append(dict(id=identifier, kind=kind, method=task, diagnostic=task,
                         phase=stage, condition=suffix, groups=[f"{stage}/{kind}"],
                         dependencies=list(dict.fromkeys((*prerequisites, *deps))), status="pending",
                         output=str(output / "jobs" / identifier), **settings))
        return identifier

    if stage in {"EXP-HET-D0", "EXP-HET-D1"}:
        add("coverage", "het_coverage", "cpu_diag", dataset="nuscenes" if stage == "EXP-HET-D0" else "semanticstf")
        return jobs
    if stage in {"EXP-HET-D2", "EXP-HET-D2-CLEAN"}:
        from .het_coverage import CONDITIONS

        for condition in CONDITIONS:
            if (condition == "clean") == (stage == "EXP-HET-D2-CLEAN") and method in {None, condition}:
                add(condition, "het_eval", "diag_eval", het_condition=condition)
                jobs[-1]["method"] = condition
        return jobs
    if stage == "STAGE1-DIAG-04":
        for treatment in ("original", "synchronized"):
            if method in {None, "synchronized", treatment}:
                add(treatment, "het_eval", "diag_eval", het_condition="clean", sparse_unpooling=treatment,
                    single_augmentation=True)
                jobs[-1]["method"] = treatment
        return jobs
    if stage == "REDESIGN-M0-PLACEBO":
        from .eval_conditions import VISUAL_PLACEBOS

        for treatment in VISUAL_PLACEBOS:
            if method in {None, treatment}:
                add(treatment, "het_eval", "diag_eval", het_condition="clean", visual_placebo=treatment,
                    scene_confusions=True, propagation_strata=True, single_augmentation=True)
        return jobs
    if stage == "STAGE1-DIAG-05":
        treatments = ("control", "valid_pool", "valid_both")
        if method not in (None, *treatments):
            return jobs
        for treatment in treatments:
            if treatment == "control" or method in (None, treatment):
                add(treatment, "first_update", "gpu_diag")
                jobs[-1]["method"] = treatment
                if treatment != "control":
                    add(treatment + "_legacy_csr", "first_update", "gpu_diag", legacy_visual_csr=True)
                    jobs[-1]["method"] = treatment
        return jobs
    if stage == VISUAL_STAGE:
        if type(audit_steps) is not int or not 1 <= audit_steps <= 3:
            raise ValueError("Visual numeric audit allows one to three attempted updates")
        for treatment in VISUAL_METHODS:
            if method in (None, treatment):
                for variant in ("frozen", "current"):
                    add(f"{treatment}_{variant}", "first_update", "gpu_diag",
                        visual_candidate_audit=True, visual_variant=variant, audit_steps=audit_steps)
                    jobs[-1]["method"] = treatment
        return jobs
    if stage == "EXP-UNI-2-WEIGHTS":
        for treatment in ("control", "valid_pool", "valid_mask", "valid_both",
                          "b33_mean", "b33_masked_mean", "b33_support_mean"):
            if method in {None, treatment}:
                add(treatment, "het_eval", "diag_eval", het_condition="only_front",
                    pool_intervention=treatment)
        return jobs
    if stage == "EXP-D4":
        for outage in ("current-only", "persistent"):
            add(f"triple_a_{outage}", "view_coverage", "cpu_diag", outage=outage)
        return jobs
    if stage in {"EXP-B-INSTANCE-SIZE", "EXP-B-OVERLAP"}:
        task = "instance_size" if stage == "EXP-B-INSTANCE-SIZE" else "overlap_gain"
        add(task, task, "cpu_diag")
        return jobs
    if stage in {"EXP-B-TIME-ONLINE", "EXP-B-MOTION-EMA", "EXP-UNI-5", "EXP-B28-FEATURE"}:
        split = add("order", "ordered_partition", "cpu_diag", diagnostic_config=config)
        for count in config["camera_counts"]:
            add(f"cam{count}", "ordered_memory", "gpu_diag", (split,), partition=split, camera_count=count)
        return jobs
    split = add("partition", "partition", "cpu_diag", diagnostic_config=config, seed=20261101,
                paired_baseline=stage in {"EXP-D0", "EXP-D2"})
    if stage == "EXP-D0":
        for name, options in [("no_vision", ["--injection-stages", "none"]),
                              ("identity_aug", ["--single-augmentation"])] + [
                                  (f"injection_{s}", ["--injection-stages", s]) for s in config["stages"]]:
            inference = add(name, "pretrained_eval", "diag_eval", (split,), partition=split, subset="evaluation",
                            options=options, disposable=True)
            add(f"{name}_strata", "paired_strata", "cpu_diag", (split, inference),
                partition=split, prediction=inference, subset="evaluation", contrast=name)
            if name == "no_vision":
                add("patch_and_quality", "feature_audit", "gpu_diag", (split, inference), partition=split,
                    prediction=inference, subset="evaluation")
    elif stage == "EXP-D2":
        for mode in ("center_erase", "center_texture", "class_erase", "class_texture"):
            options = ["--counterfactual", mode]
            if mode.startswith("class"):
                for train_id in config["counterfactual_classes"]:
                    options += ["--counterfactual-class", str(train_id)]
            inference = add(mode, "pretrained_eval", "diag_eval", (split,), partition=split, subset="evaluation",
                            options=options, disposable=True)
            add(f"{mode}_strata", "paired_strata", "cpu_diag", (split, inference), partition=split,
                prediction=inference, subset="evaluation", contrast=mode)
    elif stage == "EXP-D3":
        partitions = {"fit": [], "evaluation": []}
        for subset, entries in partitions.items():
            for count in config["camera_counts"]:
                options = ["--camera-count", str(count), "--calibration-samples-per-frame",
                           str(config["samples_per_frame"])]
                entries.append(add(f"{subset}_cam{count}", "pretrained_eval", "diag_eval", (split,),
                                   partition=split, subset=subset, options=options, disposable=True))
        add("calibration", "temperature", "cpu_diag", (split, *partitions["fit"], *partitions["evaluation"]),
            partition=split, fit=partitions["fit"], evaluation=partitions["evaluation"])
    else:
        raise ValueError(f"Unknown diagnostic stage {stage}")
    return jobs


def command(job, output, by_id):
    base = [sys.executable, "-u", "-m"]
    task = job["diagnostic"]
    here, run_paths = Path(job["output"]), output / "paths.json"
    if task == "het_coverage":
        return base + ["pointcloud_lab.het_coverage", "--paths", str(run_paths),
                       "--dataset", job["dataset"], "--out", str(here)]
    if task == "first_update":
        from .run_training import training_command

        cmd = training_command(run_paths, output / f"{job['phase']}_protocol.json",
                               job["method"], job["gpu"], here)
        cmd.append("--audit-first-update")
        if job.get("legacy_visual_csr"):
            cmd.append("--legacy-visual-csr")
        if job.get("visual_candidate_audit"):
            cmd.extend(("--visual-candidate-audit", "--audit-steps", str(job["audit_steps"])))
            if job["visual_variant"] == "frozen":
                cmd.append("--frozen-visual-source")
        return cmd
    if task == "het_eval":
        cmd = base + ["pointcloud_lab.evaluate", "--paths", str(run_paths),
                       "--experiment", str(output / "code/configs/experiments/default_assignment.json"),
                       "--tokens", str(output / "tokens.json"), "--expected-frames", "6019", "--gpu", job["gpu"],
                       "--out", str(here), "--metrics-only", "--het-condition", job["het_condition"]]
        if "pool_intervention" in job:
            cmd += ["--visual-pool-intervention", job["pool_intervention"], "--propagation-strata"]
        if "sparse_unpooling" in job:
            cmd += ["--sparse-unpooling", job["sparse_unpooling"], "--propagation-strata"]
        if "visual_placebo" in job:
            cmd += ["--visual-placebo", job["visual_placebo"], "--scene-confusions", "--propagation-strata"]
        if job.get("single_augmentation"):
            cmd.append("--single-augmentation")
        return cmd
    if task == "view_coverage":
        return base + ["pointcloud_lab.view_coverage", "--paths", str(run_paths),
                       "--tokens", str(output / "tokens.json"), "--condition", "triple_a",
                       "--outage", job["outage"], "--out", str(here)]
    if task in {"pretrained_eval", "feature_audit", "ordered_memory"}:
        partition = Path(by_id[job["partition"]]["output"])
        options = job.get("options", [])
        subset = job.get("subset", "ordered_tokens")
        if task == "feature_audit":
            options = ["--feature-audit", str(Path(by_id[job["prediction"]]["output"]) / "result")]
        if task == "ordered_memory":
            options = ["--ordered-memory-config", str(partition / "memory_protocol.json"),
                       "--camera-count", str(job["camera_count"])]
            if job.get("resume_temporal"):
                options.append("--resume-temporal")
        return base + ["pointcloud_lab.evaluate", "--paths", str(run_paths),
                       "--experiment", str(output / "code/configs/experiments/default_assignment.json"),
                       "--tokens", str(partition / (subset + ".json")), "--gpu", job["gpu"],
                       "--out", str(here), *options]
    return base + ["pointcloud_lab.diagnostic_campaign", "--queue", str(output / "queue.json"), "--job", job["id"]]


def run_cpu(root, job, by_id):
    paths = read_json(root / "paths.json")
    output = fresh_dir(job["output"])
    task = job["diagnostic"]
    write_json(output / "status.json", {"status": "running", "started_at": timestamp()})
    try:
        if task == "instance_size":
            from .instance_audit import audit

            result = audit(paths, read_json(root / "tokens.json"))
        elif task == "overlap_gain":
            from .run_diagnostics import overlap_gain

            result = overlap_gain(paths, read_json(root / "tokens.json"))
        elif task in {"partition", "ordered_partition"}:
            source = paths.get("nuscenes_samples") or resolve_raw(paths["data_root"], "v1.0-trainval/sample.json")
            infos, samples = load_infos(paths["info"]), read_json(source)
            if task == "ordered_partition":
                from .ordered_memory import ordered_scene_tokens

                protocol = job["diagnostic_config"]
                tokens = ordered_scene_tokens(infos, samples, protocol)
                write_json(output / "ordered_tokens.json", tokens)
                write_json(output / "memory_protocol.json", protocol)
                result = {"counts": {"ordered_frames": len(tokens)}, "sample_metadata": str(source)}
                write_json(output / "summary.json", result)
                write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
                return
            partition = split_scenes(infos, samples, job["diagnostic_config"], job["seed"])
            if job.get("paired_baseline"):
                directory = Path(paths["baseline_predictions"])
                missing = [token for token in partition["evaluation"] if not (directory / f"{token}_pred.npy").is_file()]
                if missing:
                    raise ValueError(f"The archived complete-modality baseline lacks {len(missing)} paired frames in {directory}")
            for name, payload in partition.items():
                write_json(output / (name + ".json"), payload)
            result = {"counts": {name: len(partition[name]) for name in ("fit", "evaluation")},
                      "seed": job["seed"], "config": job["diagnostic_config"], "sample_metadata": str(source)}
        else:
            split = Path(by_id[job["partition"]]["output"])
            if task == "paired_strata":
                from .run_diagnostics import run_d0_from_predictions
                tokens = read_json(split / (job["subset"] + ".json"))
                pred = Path(by_id[job["prediction"]]["output"]) / "result"
                baseline = Path(paths["baseline_predictions"])
                result = run_d0_from_predictions(paths, tokens, baseline, output / "summary.json", pred)
                result.update(counts={"frames": len(tokens)}, contrast=job["contrast"],
                              comparison="Existing complete modality predictions relative to the intervention",
                              baseline=str(baseline), intervention=str(pred))
                if job["contrast"] != "no_vision":
                    result["intervention_agreement"] = result.pop("oracle", {})
                result["tokens"] = tokens
            elif task == "temperature":
                from .calibration import run
                def shards(ids):
                    return [Path(by_id[x]["output"]) / "calibration" for x in ids]
                result = run(shards(job["fit"]), shards(job["evaluation"]), read_json(split / "frame_scenes.json"))
                result["counts"] = {key: result["partition"][key] for key in ("fit_frames", "eval_frames")}
            else:
                raise ValueError(f"Unknown CPU diagnostic {task}")
        write_json(output / "summary.json", result)
        write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
    except Exception as exc:
        write_json(output / "status.json", {"status": "failed", "error": str(exc), "ended_at": timestamp()})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    jobs = {item["id"]: item for item in read_json(args.queue)["jobs"]}
    job = jobs[args.job]
    root = args.queue.resolve().parent
    if job["kind"] != "cpu_diag" or Path(job["output"]).resolve().parent != root / "jobs":
        raise ValueError("CPU diagnostics can only write their registered output directory")
    run_cpu(root, job, jobs)


if __name__ == "__main__":
    main()
