"""Executable CLI for Phase 4 shared diagnostics (EXP-D0 stratified & oracle, D3 ECE, D4 coverage)."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import load_infos, resolve_raw, select_infos, write_json
from .diagnostics_suite import (
    compute_ece_nll,
    compute_strata_masks,
    fusion_oracle_and_intervention_stats,
    summarize_strata,
)
from .metrics import LEARNING_MAP, confusion
from .proposal_data import camera_geometry


def run_d0_from_predictions(paths, tokens, pred_dir, out_json, lidar_pred_dir=None):
    """Evaluate real saved *_pred.npy files with visibility, distance, density, boundary & oracle strata."""
    from PIL import Image

    infos = select_infos(load_infos(paths["info"]), tokens=tokens)
    overall = np.zeros((16, 16), dtype=np.int64)
    confusions = defaultdict(lambda: np.zeros_like(overall))
    quadrants = defaultdict(Counter)
    other_overall = np.zeros_like(overall)
    other_confusions = defaultdict(lambda: np.zeros_like(overall))
    changed = Counter()
    for info in infos:
        tok = str(info["lidar_token"])
        pred = np.load(Path(pred_dir) / f"{tok}_pred.npy", allow_pickle=False)
        xyz = np.fromfile(resolve_raw(paths["data_root"], info["lidar_path"]), np.float32).reshape(-1, 5)[:, :3]
        raw_lbl = np.fromfile(resolve_raw(paths["data_root"], info["gt_segment_path"]), np.uint8)
        lbl = LEARNING_MAP[raw_lbl]
        first = next(iter(info["cams"].values()))
        with Image.open(resolve_raw(paths["data_root"], first["data_path"])) as im:
            size = im.size[::-1]
        geom = camera_geometry(xyz, info["cams"], size, "clean")
        masks = compute_strata_masks(xyz, geom["image_mask"], depth=geom["lab_depth"], label=lbl)
        masks.update(raw_occlusion_strata(geom, size))
        overall += confusion(pred, lbl)
        for k, mask in masks.items():
            confusions[k] += confusion(pred[mask], lbl[mask])
        if lidar_pred_dir:
            lidar = np.load(Path(lidar_pred_dir) / f"{tok}_pred.npy", allow_pickle=False)
            other_overall += confusion(lidar, lbl)
            differs = (lidar != pred) & (lbl >= 0)
            changed["overall"] += int(differs.sum())
            for key, mask in masks.items():
                other_confusions[key] += confusion(lidar[mask], lbl[mask])
                changed[key] += int((differs & mask).sum())
            evidence = fusion_oracle_and_intervention_stats(lidar, pred, lbl, masks)
            if "overall" in evidence:
                for key, raw in {"overall": evidence["overall"], **evidence["strata"]}.items():
                    quadrants[key].update({name: value for name, value in raw.items() if isinstance(value, int)})
    report = {"stratified": summarize_strata(overall, confusions), "frames": len(infos)}
    if lidar_pred_dir:
        for key, summary in quadrants.items():
            denominator = summary["count"]
            wrong = summary["positive_fusion_cr_rec"] + summary["both_wrong"]
            summary["cr_pct"] = 100 * summary["negative_fusion_cr"] / denominator if denominator else None
            summary["cr_rec_pct"] = 100 * summary["positive_fusion_cr_rec"] / denominator if denominator else None
            summary["recovery_given_lidar_wrong_pct"] = 100 * summary["positive_fusion_cr_rec"] / wrong if wrong else None
            summary["changed_label_count"] = changed[key]
        report["oracle"] = {"overall": dict(quadrants.pop("overall", {})),
                            "strata": {name: dict(values) for name, values in quadrants.items()}}
        report["comparison_stratified"] = summarize_strata(other_overall, other_confusions)
        original = {"overall": report["stratified"]["overall"], **report["stratified"]["strata"]}
        compared = {"overall": report["comparison_stratified"]["overall"],
                    **report["comparison_stratified"]["strata"]}
        report["comparison_minus_original_miou_pp"] = {
            key: compared[key]["miou_pct"] - metrics["miou_pct"]
            if metrics["miou_pct"] is not None and compared[key]["miou_pct"] is not None else None
            for key, metrics in original.items()}
    write_json(out_json, report)
    return report


def propagation_pair(paths, tokens, candidate, baseline):
    from .common import read_json
    from .het_coverage import nuscenes_frame, propagation_masks

    candidate, baseline = Path(candidate), Path(baseline)
    run_metadata = []
    for directory in (baseline, candidate):
        provenance = read_json(directory / "provenance.json")
        if (read_json(directory / "status.json")["status"] != "completed"
                or provenance.get("tokens") != tokens or provenance.get("single_augmentation")
                or not provenance.get("original_point_pred_cache")):
            raise ValueError("Pairing requires terminal full TTA receipts with identical original-point tokens")
        asset_paths = provenance["paths"]
        if any(asset_paths[key] != paths[key] for key in ("data_root", "info", "config")):
            raise ValueError("Pairing inputs differ from the recorded source data and config")
        run_metadata.append((provenance["evaluation_condition"], provenance["upstream_git"]))
    if run_metadata[0] != run_metadata[1]:
        raise ValueError("Pairing requires the same named evaluation condition and upstream checkout")
    counters = defaultdict(Counter)
    for row in select_infos(load_infos(paths["info"]), tokens=tokens):
        xyz, cameras, names, visible, target, _, depth = nuscenes_frame(paths, row, include_depth=True)
        filename = f"{row['lidar_token']}_pred.npy"
        good = np.load(baseline / "result" / filename, allow_pickle=False)
        test = np.load(candidate / "result" / filename, allow_pickle=False)
        # Validate label encoding and alignment before counting any changes.
        confusion(good, target)
        confusion(test, target)
        fixed = propagation_masks(xyz, cameras, names, visible, target, depth)
        for name, mask in fixed.items():
            valid = mask & (target >= 0)
            was, now = good == target, test == target
            counters[name].update(support=int(valid.sum()), baseline_correct=int((valid & was).sum()),
                                  degraded=int((valid & was & ~now).sum()),
                                  recovered=int((valid & ~was & now).sum()))
    result = {}
    for name, counts in counters.items():
        support, correct = counts["support"], counts["baseline_correct"]
        result[name] = {**counts,
                        "degraded_pct": 100 * counts["degraded"] / support if support else None,
                        "recovered_pct": 100 * counts["recovered"] / support if support else None,
                        "degraded_given_baseline_correct_pct": 100 * counts["degraded"] / correct if correct else None}
    return {"frames": len(tokens), "condition": run_metadata[0][0], "groups": result,
            "interpretation": "paired point prediction transitions without source attribution"}


def raw_occlusion_strata(geometry, size, margin=.8):
    """Screen-space depth ordering from every original LiDAR return."""
    from scipy.ndimage import minimum_filter

    height, width = size
    visible = geometry["image_mask"]
    occluded = np.zeros_like(visible)
    for camera in range(visible.shape[1]):
        select = visible[:, camera]
        uv = geometry["image_coord"][select, camera]
        depth = geometry["lab_depth"][select, camera]
        pixels = np.floor(uv + .5).astype(np.int64)
        x = pixels[:, 0].clip(0, width - 1)
        y = pixels[:, 1].clip(0, height - 1)
        canvas = np.full((height, width), np.inf, dtype=np.float32)
        np.minimum.at(canvas, (y, x), depth)
        surface = minimum_filter(canvas, size=3, mode="constant", cval=np.inf)
        occluded[select, camera] = depth - surface[y, x] > margin
    return {"raw_occlusion_any": occluded.any(1),
            "raw_occlusion_all_visible": visible.any(1) & (~visible | occluded).all(1),
            "raw_occlusion_clear_view": (visible & ~occluded).any(1)}


def run_feature_audit(config, model, paths, tokens, no_vision_predictions):
    """Run the frozen DITR encoder on resized raw RGB and its matched darkening."""
    import torch
    from pointcept.datasets import build_dataset
    from pointcept.datasets.transform import TRANSFORMS
    from .diagnostics_suite import visual_patch_diagnostics

    dataset = build_dataset(config)
    dataset.data_list = select_infos(dataset.data_list, tokens=tokens)
    resize = TRANSFORMS.build(next(step for step in config.transform if step.type == "ImageResize"))
    norm = TRANSFORMS.build(next(step for step in config.test_cfg.post_transform if step.type == "ImageNormalize"))
    to_tensor = TRANSFORMS.build({"type": "ToTensor"})
    encoder = (model.module if hasattr(model, "module") else model).backbone.img_enc
    model.eval()
    baseline = Path(paths["baseline_predictions"])
    strata, per_frame = defaultdict(Counter), {}

    def encode(images):
        image = to_tensor(norm({"image": images}))["image"][0].cuda()
        return encoder(image)[0]

    with torch.inference_mode():
        for index, token in enumerate(tokens):
            raw = resize(dataset.get_data(index))
            rgb = raw["image"]
            labels = np.asarray(raw["segment"]).reshape(-1)
            arrays = (raw["image_coord"], raw["image_mask"], labels)
            uv, valid, y = (torch.as_tensor(item, device="cuda") for item in arrays)
            clean, dark = encode(rgb), encode(np.rint(rgb.astype(np.float32) * .25).astype(rgb.dtype))
            stats, masks = visual_patch_diagnostics(clean, uv, valid, y.long(), encoder.patch_size, degraded=dark)
            plain = np.load(no_vision_predictions / f"{token}_pred.npy", allow_pickle=False)
            fused = np.load(baseline / f"{token}_pred.npy", allow_pickle=False)
            confusion(plain, labels)
            confusion(fused, labels)
            masks = {k: v.cpu().numpy() for k, v in masks.items()}
            for key in ("patch_high_norm", "patch_mixed_labels", "patch_high_dark_drift"):
                masks[key + "_complement"] = masks["patch_visible"] & ~masks[key]
            observed = fusion_oracle_and_intervention_stats(plain, fused, labels, masks)
            for name, values in observed.get("strata", {}).items():
                strata[name].update({key: value for key, value in values.items() if isinstance(value, int)})
            per_frame[token] = stats
    return {"counts": {"frames": len(per_frame)}, "per_frame": per_frame,
            "fusion_quadrants_by_visual_stratum": {name: dict(counts) for name, counts in strata.items()},
            "darkening_intensity_factor": .25,
            "note": "Darkening measures token drift. Fusion quadrants compare the original clean predictions."}


def overlap_gain(paths, tokens):
    from PIL import Image

    variants = {key: Path(paths[key + "_predictions"]) for key in ("baseline", "first", "mean")}
    frames = select_infos(load_infos(paths["info"]), tokens=tokens)
    metrics = {key: {region: np.zeros((16, 16), dtype=np.int64) for region in ("one_view", "multi_view")}
               for key in variants}
    switches = defaultdict(Counter)
    for row in frames:
        token = str(row["lidar_token"])
        xyz = np.fromfile(resolve_raw(paths["data_root"], row["lidar_path"]), np.float32).reshape(-1, 5)[:, :3]
        labels = LEARNING_MAP[np.fromfile(resolve_raw(paths["data_root"], row["gt_segment_path"]), np.uint8)]
        first_view = next(iter(row["cams"].values()))
        with Image.open(resolve_raw(paths["data_root"], first_view["data_path"])) as im:
            geometry = camera_geometry(xyz, row["cams"], im.size[::-1], "clean")
        count = geometry["image_mask"].sum(1)
        masks = {"one_view": count == 1, "multi_view": count >= 2}
        pred = {name: np.load(path / f"{token}_pred.npy", allow_pickle=False) for name, path in variants.items()}
        for name, prediction in pred.items():
            confusion(prediction, labels)
            for key, mask in masks.items():
                metrics[name][key] += confusion(prediction[mask], labels[mask])
        paired = fusion_oracle_and_intervention_stats(pred["first"], pred["mean"], labels, masks)
        for name, counts in paired.get("strata", {}).items():
            switches[name].update({key: value for key, value in counts.items() if isinstance(value, int)})
    return {"counts": {"frames": len(frames)},
            "strata": {key: summarize_strata(sum(views.values()), views) for key, views in metrics.items()},
            "first_vs_mean_transitions": {name: dict(values) for name, values in switches.items()},
            "predictions": {key: str(directory) for key, directory in variants.items()},
            "scope": "LiDAR points grouped by geometric camera overlap on matched predictions"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("d0_stratified", "d3_ece", "propagation_pair"), required=True)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--lidar-pred-dir")
    parser.add_argument("--probs-dir")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from .common import read_json
    paths = read_json(args.paths)
    tokens = read_json(args.tokens)
    if args.task == "propagation_pair":
        if not args.lidar_pred_dir or Path(args.out).exists():
            parser.error("Provide a completed baseline run and a fresh paired report path")
        write_json(args.out, propagation_pair(paths, tokens, args.pred_dir, args.lidar_pred_dir))
    elif args.task == "d0_stratified":
        run_d0_from_predictions(paths, tokens, args.pred_dir, args.out, args.lidar_pred_dir)
    elif args.task == "d3_ece":
        if not args.probs_dir:
            raise ValueError("--probs-dir required for d3_ece")
        infos = select_infos(load_infos(paths["info"]), tokens=tokens)
        probs = np.concatenate([np.load(Path(args.probs_dir) / f"{i['lidar_token']}_probs.npy") for i in infos])
        lbls = np.concatenate([
            LEARNING_MAP[np.fromfile(resolve_raw(paths["data_root"], i["gt_segment_path"]), np.uint8)]
            for i in infos
        ])
        write_json(args.out, compute_ece_nll(probs, lbls))


if __name__ == "__main__":
    main()
