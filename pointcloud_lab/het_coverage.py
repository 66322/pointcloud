"""Stream Phase 5 geometric coverage and paired original-point measurements."""
import argparse
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
import random

import numpy as np
from PIL import Image

from . import semanticstf
from .common import fresh_dir, git_state, load_infos, read_json, resolve_raw, select_infos, timestamp, write_json
from .eval_conditions import MISSING, RING
from .geometry import group_masks, project
from .metrics import CLASS_NAMES, LEARNING_MAP, LABEL_MAPPING_VERSION, confusion, scores
from .sensor_profile import NUSCENES, SEMANTICSTF
from .view_coverage import projected_views

SEED = 20261101
CONDITIONS = ("clean", "only_front", "only_back", "random_one", "triple_a", "triple_b", "none")
STF_CLASSES = ("car", "bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist",
               "motorcyclist", "road", "parking", "sidewalk", "other-ground", "building", "fence",
               "vegetation", "trunk", "terrain", "pole", "traffic-sign")


def selected_views(names, condition, token, epoch=None):
    if condition == "clean":
        return tuple(names)
    if condition == "random_one":
        return (random.Random(f"{SEED}:{epoch}:{token}").choice(sorted(names)),) if names else ()
    selected = MISSING[condition]
    if set(selected) - set(names):
        raise ValueError(f"{token}: camera set cannot implement {condition}")
    return selected


def frame_masks(xyz, cameras, front, visible, names, chosen):
    selected = visible[:, [names.index(name) for name in chosen]]
    coverage = selected.any(1)
    reference_all = visible.any(1)
    reference_front = visible[:, names.index(front)]
    groups = group_masks(xyz, visible)
    axis = np.asarray(cameras[front]["sensor2lidar_rotation"])[:2, 2]
    heading = np.arctan2(axis[1], axis[0])
    delta = np.arctan2(xyz[:, 1], xyz[:, 0]) - heading
    azimuth = np.floor(((delta + np.pi / 4) % (2 * np.pi)) / (np.pi / 2)).astype(int) % 4
    strata = {"all": groups["all"], "condition_visible": coverage, "condition_invisible": ~coverage,
              "reference_full_visible": reference_all, "reference_full_invisible": ~reference_all,
              "reference_front_visible": reference_front, "reference_front_invisible": ~reference_front,
              "condition_overlap": selected.sum(1) >= 2}
    strata.update((key, mask) for key, mask in groups.items() if key.startswith("range_"))
    for index, name in enumerate(("front", "left", "back", "right")):
        sector = azimuth == index
        strata[f"azimuth_{name}"] = sector
        strata[f"reference_front_invisible_{name}"] = sector & ~reference_front
    return coverage, strata


class Coverage:
    def __init__(self, classes):
        self.classes = classes
        self.counts = defaultdict(lambda: np.zeros((2, len(classes) + 1), dtype=np.int64))
        self.matrices = defaultdict(lambda: np.zeros((len(classes), len(classes)), dtype=np.int64))

    def add(self, xyz, cameras, front, visible, names, chosen, target, pred=None, *, weather=None, common=None):
        if target.shape != (len(xyz),) or np.any((target < -1) | (target >= len(self.classes))):
            raise ValueError("Labels must match the raw scan point order and class dictionary")
        covered, groups = frame_masks(xyz, cameras, front, visible, names, chosen)
        if weather is not None:
            groups[f"weather_{weather}"] = groups["all"]
            groups["common9"] = common
            groups[f"weather_{weather}_common9"] = common
        for name, mask in groups.items():
            indices = target[mask] + 1
            observed = target[mask & covered] + 1
            support = np.bincount(indices, minlength=len(self.classes) + 1)
            present = np.bincount(observed, minlength=len(self.classes) + 1)
            self.counts[name] += np.stack((support, present))
            if pred is not None:
                self.matrices[name] += confusion(pred[mask], target[mask], len(self.classes))

    def result(self):
        def coverage(points, covered):
            return {"points": int(points), "covered": int(covered),
                    "coverage_pct": float(100 * covered / points) if points else None}

        result = {}
        for name, (total, observed) in self.counts.items():
            result[name] = {"all_points": coverage(total.sum(), observed.sum()),
                            "valid_points": coverage(total[1:].sum(), observed[1:].sum()),
                            "classes": {key: coverage(total[i], observed[i])
                                        for i, key in enumerate(self.classes, 1)}}
            if name in self.matrices:
                cm = self.matrices[name]
                metrics = scores(cm)
                result[name]["segmentation"] = {"miou_pct": metrics["miou_fixed16_pct"] if cm.sum() else None,
                                                 "macc_pct": metrics["macc_fixed16_pct"] if cm.sum() else None,
                                                 "miou_present_pct": metrics["miou_present_pct"],
                                                 "oa_pct": metrics["oa_pct"], "confusion": cm.tolist(),
                                                 "class_iou_pct": dict(zip(self.classes, metrics["iou_pct"]))}
        return result


def nuscenes_frame(paths, row):
    root, token = paths["data_root"], row["lidar_token"]
    xyz = NUSCENES.read_points(resolve_raw(root, row["lidar_path"]))[:, :3]
    raw = np.fromfile(resolve_raw(root, row["gt_segment_path"]), dtype=np.uint8)
    if raw.shape != (len(xyz),) or np.any(raw >= len(LEARNING_MAP)):
        raise ValueError(f"{token}: invalid point/label alignment or raw label IDs")
    cameras = row["cams"]
    if set(cameras) != set(RING):
        raise ValueError(f"{token}: incomplete nuScenes source camera metadata")
    names = tuple(cameras)
    visible, _ = projected_views(xyz, cameras, names, root)
    return xyz, cameras, names, visible, LEARNING_MAP[raw]


def nuscenes_statistics(paths, tokens=None, predictions=None):
    rows = select_infos(load_infos(paths["info"]), tokens=tokens)
    if tokens is None and len(rows) != 6019:
        raise ValueError("Full nuScenes validation requires 6,019 frames. Use explicit tokens for a subset.")
    conditions = (*CONDITIONS, *[key for key in MISSING if key.startswith("only_") and key not in CONDITIONS])
    tally = {condition: Coverage(CLASS_NAMES) for condition in conditions}
    counts = defaultdict(Counter)
    for row in rows:
        token = str(row["lidar_token"])
        xyz, cameras, names, visible, target = nuscenes_frame(paths, row)
        pred = None
        if predictions is not None:
            pred = np.load(Path(predictions) / f"{token}_pred.npy", allow_pickle=False)
            if pred.shape != target.shape:
                raise ValueError(f"{token}: baseline cache does not cover every original point")
        for condition, acc in tally.items():
            chosen = selected_views(names, condition, token)
            counts[condition].update(chosen)
            acc.add(xyz, cameras, NUSCENES.front, visible, names, chosen, target,
                    pred if condition == "clean" else None)
    out = {key: {"selected_camera_frames": dict(counts[key]), "groups": acc.result()}
           for key, acc in tally.items()}
    return {"frames": len(rows), "label_mapping": LABEL_MAPPING_VERSION, "conditions": out,
            "baseline_prediction_source": str(predictions) if predictions is not None else None}


def semanticstf_statistics(root):
    tokens = semanticstf.validation_tokens(root)
    weather = semanticstf.manifest(root)
    cameras, hw = semanticstf.calibration(root)
    names, front = SEMANTICSTF.cameras, SEMANTICSTF.front
    acc = Coverage(STF_CLASSES)
    for token in tokens:
        folder = Path(root) / "val"
        xyz = SEMANTICSTF.read_points(folder / "velodyne" / f"{token}.bin")[:, :3]
        raw = semanticstf.raw_labels(root, token)
        with Image.open(folder / "images" / f"{token}.png") as image:
            if image.size[::-1] != hw:
                raise ValueError(f"{token}: image dimensions differ from rectified calibration")
        _, visible = project(xyz, cameras[front], hw)
        target = np.where((raw > 0) & (raw < 20), raw.astype(int) - 1, -1)
        acc.add(xyz, cameras, front, visible[:, None], names, names, target,
                weather=weather[token], common=np.isin(raw, list(semanticstf.COMMON)))
    return {"frames": len(tokens), "weather_frames": dict(Counter(weather.values())),
            "label_mapping": "SemanticSTF native raw 1–19; raw 0 and 20 ignored",
            "camera_image_hw": hw, "groups": acc.result()}


def stream_nuscenes(tester, paths, tokens, condition):
    from .calibration import original_point_scores

    conditions = CONDITIONS if condition == "point_only" else (condition,)
    tallies = {name: Coverage(CLASS_NAMES) for name in conditions}
    selected = defaultdict(Counter)
    rows = select_infos(load_infos(paths["info"]), tokens=tokens)
    for row, score in zip_longest(rows, original_point_scores(tester)):
        if row is None or score is None or str(row["lidar_token"]) != score[1]:
            raise ValueError("TTA output does not match the registered frame order")
        _, token, probabilities, labels = score
        xyz, cameras, names, visible, target = nuscenes_frame(paths, row)
        if not np.array_equal(labels, target):
            raise ValueError(f"{token}: TTA labels differ from the original label order or mapping")
        pred = probabilities.argmax(-1).cpu().numpy()
        for name, acc in tallies.items():
            chosen = selected_views(names, name, token)
            selected[name].update(chosen)
            acc.add(xyz, cameras, NUSCENES.front, visible, names, chosen, target, pred)
    results = {name: {"groups": acc.result(), "selected_camera_frames": dict(selected[name])}
               for name, acc in tallies.items()}
    groups = results["clean" if condition == "point_only" else condition]["groups"]
    result = {**groups["all"]["segmentation"], "frames": len(tokens), "condition": condition,
              "coverage_definition": "original-image positive-depth frustum, without occlusion filtering"}
    if condition == "point_only":
        result.update(actual_image_coverage_pct=0., reference_conditions=results)
    else:
        result.update(results[condition])
    return result


def condition_description(condition):
    return {"het_condition": condition, "selection_seed": SEED,
            "point_order": "original", "image_mask_at": "raw_frame_before_TTA"}


class NamedCameraReader:
    """Remove only the requested image evidence while preserving camera slots and point order."""
    def __init__(self, dataset, reader, condition, epoch=None):
        self.dataset, self.reader, self.condition = dataset, reader, condition
        self.epoch = epoch

    def __call__(self, index):
        frame = self.reader(index)
        names = tuple(self.dataset.data_list[index % len(self.dataset.data_list)]["cams"])
        epoch = self.epoch.value if self.epoch is not None else None
        chosen = selected_views(names, self.condition, str(frame["name"]), epoch)
        if frame["image_mask"].shape[1] != len(names) or set(names) != set(RING):
            raise ValueError("Raw image-mask columns must match the named nuScenes cameras")
        keep = np.array([name in chosen for name in names], dtype=bool)
        return dict(frame, image_mask=frame["image_mask"] & keep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nuscenes", "semanticstf"), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--paths")
    source.add_argument("--stf-root", type=Path)
    parser.add_argument("--tokens", help="Explicit nuScenes subset for smoke tests")
    parser.add_argument("--confirmed-baseline-predictions", type=Path,
                        help="Clean baseline cache whose checkpoint, frames, original point order and TTA were verified")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    paths = read_json(args.paths) if args.paths else {}
    if args.dataset == "nuscenes" and args.paths:
        result = nuscenes_statistics(paths, read_json(args.tokens) if args.tokens else None,
                                     args.confirmed_baseline_predictions)
    elif args.dataset == "semanticstf" and not (args.tokens or args.confirmed_baseline_predictions):
        root = args.stf_root or paths.get("semanticstf_root")
        if not root:
            parser.error("SemanticSTF needs --stf-root or semanticstf_root in --paths")
        result = semanticstf_statistics(root)
    else:
        parser.error("Invalid dataset and source combination")
    result.update(dataset=args.dataset,
                  coverage_definition="original-image positive-depth frustum, without occlusion filtering",
                  seed=SEED, execution=git_state(Path(__file__).resolve().parents[1]))
    out = fresh_dir(args.out)
    write_json(out / "summary.json", result)
    write_json(out / "status.json", {"status": "completed", "ended_at": timestamp()})
    print(out / "summary.json")


if __name__ == "__main__":
    main()
