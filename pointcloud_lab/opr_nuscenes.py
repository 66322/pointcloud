"""Run bounded, CPU-only OPR analysis on the pinned DITR nuScenes validation pipeline."""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

from .common import git_state, read_json, resolve_raw, sha256
from .diagnostics_suite import SMALL_OBJECT_IDS, compute_strata_masks
from .het_coverage import LEARNING_MAP
from .opr_diagnostic import analyze
from .resource_audit import DITR_PIN
from .sensor_profile import NUSCENES


def mappings(dataset, raw):
    # The configured transform is the same one used before DITR test augmentation.
    first = [op for op in dataset.transform.transforms
             if type(op).__name__ == "GridSample" and op.return_inverse]
    if len(first) != 1 or not np.isclose(first[0].grid_size, .025) or first[0].mode != "train":
        raise ValueError("Expected the pinned 2.5 cm initial GridSample with inverse")
    sample = dataset.transform(raw)
    inverse = np.asarray(sample.pop("inverse")).reshape(-1)
    labels = np.asarray(sample.pop("origin_segment")).reshape(-1)
    sample.pop("segment")
    sample.pop("name")
    if (inverse.dtype.kind not in "iu" or len(inverse) != len(labels) or np.any(inverse < 0)
            or len(inverse) == 0 or not np.array_equal(np.unique(inverse), np.arange(len(sample["coord"])))):
        raise ValueError("The initial inverse must cover every 2.5 cm representative exactly as a group")
    if len(dataset.aug_transform) != 1 or dataset.test_crop is not None:
        raise ValueError("Expected a single identity augmentation and uncropped test voxelization")
    representative_coords = sample["coord"].copy()
    identity = dataset.aug_transform[0](sample)
    if not np.array_equal(identity["coord"], representative_coords):
        raise ValueError("The configured augmentation is not identity")
    voxelizer = deepcopy(dataset.test_voxelize)
    if voxelizer.mode != "test" or not np.isclose(voxelizer.grid_size, .05):
        raise ValueError("Expected the pinned 5 cm test GridSample")
    voxelizer.return_inverse = True
    fragments = voxelizer(identity)
    inverse_5cm = np.asarray(identity["inverse"]).reshape(-1)
    if (inverse_5cm.dtype.kind not in "iu" or len(inverse_5cm) != len(representative_coords)
            or np.any(inverse_5cm < 0) or not fragments):
        raise ValueError("Invalid 5 cm test-voxel mapping")
    fragment_rows = [np.asarray(part["index"]).reshape(-1) for part in fragments]
    if not np.array_equal(np.unique(np.concatenate(fragment_rows)), np.arange(len(inverse_5cm))):
        raise ValueError("Complete fragments do not cover exactly the 2.5 cm representative indices")
    groups = np.unique(inverse_5cm)
    if len(fragment_rows[0]) != len(groups) or not np.array_equal(
            np.unique(inverse_5cm[fragment_rows[0]]), groups):
        raise ValueError("The identity fragment must contain one representative per 5 cm group")
    return labels, {"ditr_2p5_inverse": inverse, "single_5cm_composed": inverse_5cm[inverse]}, len(fragments)


def combine(rows):
    counts = {key: sum(row[key] for row in rows)
              for key in ("raw_points", "valid_points", "groups", "labelled_groups", "mixed_groups")}
    strata = defaultdict(list)
    for row in rows:
        for key, values in row["strata"].items():
            strata[key].append(values)
    counts["strata"] = {}
    for key, parts in strata.items():
        matrix = np.sum([part["confusion"] for part in parts], axis=0, dtype=np.int64)
        intersection = matrix.diagonal()
        union = matrix.sum(0) + matrix.sum(1) - intersection
        present = union > 0
        points = int(matrix.sum())
        counts["strata"][key] = {"valid_points": points, "majority_correct": int(intersection.sum()),
                                  "mixed_group_points": sum(part["mixed_group_points"] for part in parts),
                                  "majority_oa": float(intersection.sum() / points) if points else None,
                                  "majority_miou_reference": float((intersection[present] / union[present]).mean()) if points else None,
                                  "confusion": matrix.tolist()}
    return counts


def selection(infos, scenes, frames, limit, seed):
    by_token = {str(row["lidar_token"]): i for i, row in enumerate(infos)}
    if len(by_token) != len(infos):
        raise ValueError("Validation index has duplicate LiDAR tokens")
    if frames:
        if len(frames) != len(set(frames)) or set(frames) - set(by_token):
            raise ValueError("Expected unique validation LiDAR tokens")
        return [by_token[token] for token in frames]
    grouped = defaultdict(list)
    for i, row in enumerate(infos):
        grouped[scenes[row["token"]]].append(i)
    rng = random.Random(seed)
    chosen = rng.sample(sorted(grouped), min(limit, len(grouped)))
    return [rng.choice(grouped[scene]) for scene in chosen]


def audit(dataset, paths, indices, scenes, seed, *, instance_strata=False):
    instances = None
    if instance_strata:
        from .instance_audit import assign_boxes, instance_annotations, lidar_world_coordinates

        instances, _ = instance_annotations(paths, {dataset.data_list[i]["token"] for i in indices})
    reports = []
    grouped = defaultdict(lambda: defaultdict(list))
    for index in indices:
        info = dataset.data_list[index]
        token = str(info["lidar_token"])
        scene = scenes[info["token"]]
        raw = dataset.get_data(index)
        xyz = NUSCENES.read_points(resolve_raw(paths["data_root"], info["lidar_path"]))[:, :3]
        raw_ids = np.fromfile(resolve_raw(paths["data_root"], info["gt_segment_path"]), dtype=np.uint8)
        if (raw["name"] != token or not np.array_equal(raw["coord"], xyz)
                or raw_ids.shape != (len(xyz),) or np.any(raw_ids >= len(LEARNING_MAP))):
            raise ValueError(f"{token}: original scan order or labels differ")
        reference = LEARNING_MAP[raw_ids]
        visible = raw["image_mask"]
        if visible.shape != (len(xyz), 6):
            raise ValueError(f"{token}: expected six real calibrated cameras")
        masks = compute_strata_masks(xyz, visible, label=reference)
        masks["small_object_classes"] = np.isin(reference, SMALL_OBJECT_IDS)
        if instances is not None:
            small = np.zeros(len(xyz), dtype=bool)
            if frame_boxes := instances.get(info["token"]):
                assigned, volumes = assign_boxes(lidar_world_coordinates(info, xyz), reference, frame_boxes)
                matched = assigned >= 0
                small[matched] = volumes[assigned[matched]] < 1.
            masks["small_instance_below_1m3"] = small
        # Make the chosen 2.5 cm representative independent of ordering in the diagnostic sample.
        np.random.seed(int.from_bytes(hashlib.sha256(f"{seed}:{token}".encode()).digest()[:4], "big"))
        labels, inverse_by_route, fragments = mappings(dataset, raw)
        if not np.array_equal(labels, reference):
            raise ValueError(f"{token}: test transform did not keep original mapped labels")
        frame = {"token": token, "scene": scene, "fragment_count_identity": fragments, "routes": {}}
        for name, inverse in inverse_by_route.items():
            report = analyze(inverse, labels, 16, masks)
            grouped[scene][name].append(report)
            frame["routes"][name] = {**report, "inverse_sha256": hashlib.sha256(
                np.asarray(inverse, dtype="<i8").tobytes()).hexdigest()}
        reports.append(frame)
    totals = {name: combine([row for routes in grouped.values() for row in routes[name]])
              for name in reports[0]["routes"]}
    return {"frames": reports, "global": totals, "scenes": {
        scene: {name: combine(rows) for name, rows in routes.items()} for scene, routes in grouped.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--tokens", type=Path, help="Explicit JSON list of validation LiDAR tokens")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--instance-strata", action="store_true", help="Use official 3D boxes for small instances")
    args = parser.parse_args()
    paths = read_json(args.paths)
    tokens = read_json(args.tokens) if args.tokens else None
    if args.frames < 1 or args.frames > 48 or (tokens is not None and (
            not isinstance(tokens, list) or not tokens or len(tokens) > args.frames
            or not all(isinstance(token, str) for token in tokens))):
        parser.error("Expected a bounded 1–48 frame diagnostic and valid token list")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = Path(paths["ditr_root"]).resolve(strict=True)
    provenance = git_state(root)
    if provenance != {"sha": DITR_PIN, "dirty": ""}:
        parser.error("OPR requires a clean, pinned DITR checkout")
    config = Path(paths["config"]).resolve(strict=True)
    sys.path.insert(0, str(root))
    from pointcept.datasets import build_dataset
    from pointcept.utils.config import Config
    import pointcept
    if not Path(pointcept.__file__).resolve().is_relative_to(root):
        raise ImportError("OPR loaded a different Pointcept package")
    spec = Config.fromfile(str(config)).data.test
    if spec.split != "val" or spec.get("ignore_index", -1) != -1:
        raise ValueError("Expected the official validation split and ignore index")
    spec.data_root = paths["data_root"]
    spec.with_images = True
    spec.test_cfg.aug_transform = [[]]
    dataset = build_dataset(spec)
    actual_index = Path(dataset.get_info_path("val")).resolve(strict=True)
    if actual_index != Path(paths["info"]).resolve(strict=True) or len(dataset.data_list) != 6019:
        raise ValueError("DITR must read the registered 6,019-frame validation index")
    samples = Path(paths.get("nuscenes_samples") or resolve_raw(paths["data_root"], "v1.0-trainval/sample.json"))
    scenes = {row["token"]: row["scene_token"] for row in read_json(samples)}
    indices = selection(dataset.data_list, scenes, tokens, args.frames, args.seed)
    result = audit(dataset, paths, indices, scenes, args.seed, instance_strata=args.instance_strata)
    print(json.dumps({"upstream": provenance, "audit_source": git_state(Path(__file__).resolve().parents[1]),
                      "config_sha256": sha256(config), "val_index": str(actual_index),
                      "official_sample_json": str(samples), "seed": args.seed,
                      "classes": 16, "ignore": -1, "matrix": "true rows; majority prediction columns",
                      "reference": "global OA upper bound for shared group labels; mIoU of the OA-optimal labels",
                      **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
