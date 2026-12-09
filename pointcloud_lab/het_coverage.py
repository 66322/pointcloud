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
from .eval_conditions import (COMPETITIVE_DARK, COMPETITIVE_SHIFT_X, HET_CONDITIONS as CONDITIONS,
                              HET_EXTRA_CONDITIONS, MISSING, REDESIGN_BLUR, RING, UNIMODAL_DARK_CONDITIONS)
from .geometry import group_masks, project
from .metrics import CLASS_NAMES, LEARNING_MAP, LABEL_MAPPING_VERSION, confusion, scores
from .sensor_profile import NUSCENES, SEMANTICSTF
from .view_coverage import image_projections

SEED = 20261101
STF_CLASSES = semanticstf.NATIVE_CLASSES


def selected_views(names, condition, token, epoch=None):
    if condition in {"clean", COMPETITIVE_DARK, REDESIGN_BLUR, *COMPETITIVE_SHIFT_X}:
        return tuple(names)
    if condition == "random_one":
        return (random.Random(f"{SEED}:{epoch}:{token}").choice(sorted(names)),) if names else ()
    if condition == "front_center_50" or condition in UNIMODAL_DARK_CONDITIONS:
        selected = ("CAM_FRONT",)
    elif condition == "front_three":
        selected = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
    else:
        selected = MISSING[condition]
    if set(selected) - set(names):
        raise ValueError(f"{token}: camera set cannot implement {condition}")
    return selected


def center_columns(width):
    """Retain the central half of the original front image on the original canvas."""
    return width // 4, width - width // 4


def fixed_strata(xyz, cameras, front, visible, names):
    reference_all = visible.any(1)
    reference_front = visible[:, names.index(front)]
    groups = group_masks(xyz, visible)
    axis = np.asarray(cameras[front]["sensor2lidar_rotation"])[:2, 2]
    heading = np.arctan2(axis[1], axis[0])
    delta = np.arctan2(xyz[:, 1], xyz[:, 0]) - heading
    azimuth = np.floor(((delta + np.pi / 4) % (2 * np.pi)) / (np.pi / 2)).astype(int) % 4
    strata = {"all": groups["all"],
              "reference_full_visible": reference_all, "reference_full_invisible": ~reference_all,
              "reference_front_visible": reference_front, "reference_front_invisible": ~reference_front}
    strata.update((key, mask) for key, mask in groups.items() if key.startswith("range_"))
    for index, name in enumerate(("front", "left", "back", "right")):
        sector = azimuth == index
        strata[f"azimuth_{name}"] = sector
        strata[f"reference_front_invisible_{name}"] = sector & ~reference_front
    return strata


def frame_masks(xyz, cameras, front, visible, names, chosen, *, references=None, front_crop=None):
    selected = visible[:, [names.index(name) for name in chosen]] if front_crop is None else front_crop[:, None]
    coverage = selected.any(1)
    if references is None:
        references = fixed_strata(xyz, cameras, front, visible, names)
    return coverage, {**references, "condition_visible": coverage, "condition_invisible": ~coverage,
                      "condition_overlap": selected.sum(1) >= 2}


class Coverage:
    def __init__(self, classes):
        self.classes = classes
        self.counts = defaultdict(lambda: np.zeros((2, len(classes) + 1), dtype=np.int64))
        self.matrices = defaultdict(lambda: np.zeros((len(classes), len(classes)), dtype=np.int64))

    def add(self, xyz, cameras, front, visible, names, chosen, target, pred=None, *, weather=None, common=None,
            references=None, front_crop=None):
        if target.shape != (len(xyz),) or np.any((target < -1) | (target >= len(self.classes))):
            raise ValueError("Labels must match the raw scan point order and class dictionary")
        covered, groups = frame_masks(xyz, cameras, front, visible, names, chosen, references=references,
                                      front_crop=front_crop)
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
                predicted = cm.sum(0)
                class_precision = [float(100 * correct / count) if count else None
                                   for correct, count in zip(cm.diagonal(), predicted)]
                result[name]["segmentation"] = {"miou_pct": metrics["miou_fixed16_pct"] if cm.sum() else None,
                                                 "macc_pct": metrics["macc_fixed16_pct"] if cm.sum() else None,
                                                 "miou_present_pct": metrics["miou_present_pct"],
                                                 "oa_pct": metrics["oa_pct"], "confusion": cm.tolist(),
                                                 "class_iou_pct": dict(zip(self.classes, metrics["iou_pct"])),
                                                 "class_precision_pct": dict(zip(self.classes, class_precision))}
        return result


def nuscenes_frame(paths, row, *, include_depth=False):
    root, token = paths["data_root"], row["lidar_token"]
    xyz = NUSCENES.read_points(resolve_raw(root, row["lidar_path"]))[:, :3]
    raw = np.fromfile(resolve_raw(root, row["gt_segment_path"]), dtype=np.uint8)
    if raw.shape != (len(xyz),) or np.any(raw >= len(LEARNING_MAP)):
        raise ValueError(f"{token}: invalid point/label alignment or raw label IDs")
    cameras = row["cams"]
    if set(cameras) != set(RING):
        raise ValueError(f"{token}: incomplete nuScenes source camera metadata")
    names = tuple(cameras)
    visible = np.empty((len(xyz), len(names)), dtype=bool)
    for index, (uv, valid, (_, width)) in enumerate(image_projections(xyz, cameras, names, root)):
        visible[:, index] = valid
        if names[index] == NUSCENES.front:
            left, right = center_columns(width)
            front_crop = valid & (uv[:, 0] >= left) & (uv[:, 0] < right)
    frame = (xyz, cameras, names, visible, LEARNING_MAP[raw], front_crop)
    if include_depth:
        depth = np.stack([
            (xyz - np.asarray(cameras[name]["sensor2lidar_translation"]))
            @ np.asarray(cameras[name]["sensor2lidar_rotation"])[:, 2] for name in names
        ], axis=1)
        return (*frame, depth)
    return frame


def propagation_masks(xyz, cameras, names, visible, target, depth):
    from .diagnostics_suite import compute_strata_masks, SMALL_OBJECT_IDS

    groups = fixed_strata(xyz, cameras, NUSCENES.front, visible, names)
    strata = compute_strata_masks(xyz, visible, depth=depth, label=target)
    depth_support = (visible & np.isfinite(depth) & (depth > 0)).any(1)
    groups.update(semantic_boundary=strata["boundary"], semantic_non_boundary=strata["interior"],
                  depth_jump=strata["depth_jump"], valid_depth_support=depth_support,
                  no_valid_depth_support=~depth_support,
                  small_objects=np.isin(target, SMALL_OBJECT_IDS),
                  far_invisible=groups["reference_front_invisible"] & (np.linalg.norm(xyz, axis=1) >= 40.))
    return groups


def add_semantic_boundary_strata(strata, xyz, visible, target):
    from .diagnostics_suite import compute_strata_masks

    boundary = compute_strata_masks(xyz, visible, label=target)["boundary"]
    strata.update(semantic_boundary=boundary, semantic_non_boundary=~boundary)


def nuscenes_statistics(paths, tokens=None, predictions=None):
    rows = select_infos(load_infos(paths["info"]), tokens=tokens)
    if tokens is None and len(rows) != 6019:
        raise ValueError("Full nuScenes validation requires 6,019 frames. Use explicit tokens for a subset.")
    conditions = (*CONDITIONS, *HET_EXTRA_CONDITIONS,
                  *[key for key in MISSING if key.startswith("only_") and key not in CONDITIONS])
    tally = {condition: Coverage(CLASS_NAMES) for condition in conditions}
    counts = defaultdict(Counter)
    for row in rows:
        token = str(row["lidar_token"])
        xyz, cameras, names, visible, target, front_crop = nuscenes_frame(paths, row)
        references = fixed_strata(xyz, cameras, NUSCENES.front, visible, names)
        pred = None
        if predictions is not None:
            pred = np.load(Path(predictions) / f"{token}_pred.npy", allow_pickle=False)
            if pred.shape != target.shape:
                raise ValueError(f"{token}: baseline cache does not cover every original point")
        for condition, acc in tally.items():
            chosen = selected_views(names, condition, token)
            counts[condition].update(chosen)
            acc.add(xyz, cameras, NUSCENES.front, visible, names, chosen, target,
                    pred if condition == "clean" else None, references=references,
                    front_crop=front_crop if condition == "front_center_50" else None)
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
        xyz, raw, visible = semanticstf.frame_geometry(root, token, cameras, hw)
        target = semanticstf.train_labels(raw, "native19")
        acc.add(xyz, cameras, front, visible[:, None], names, names, target,
                weather=weather[token], common=np.isin(raw, list(semanticstf.COMMON)))
    return {"frames": len(tokens), "weather_frames": dict(Counter(weather.values())),
            "label_mapping": "SemanticSTF native raw 1–19; raw 0 and 20 ignored",
            "camera_image_hw": hw, "groups": acc.result()}


def propagation_transitions(before, after, target, mask):
    """True-class and stable wrong-class changes after same-model propagation."""
    a, b = before.argmax(1), after.argmax(1)
    row = np.arange(len(target))
    valid = mask & (target >= 0)
    was, now = a == target, b == target
    stable_wrong = valid & ~was & (a == b)
    initial_wrong = valid & ~was
    classes = after.shape[1]

    def by_class(selected, weights=None):
        return np.bincount(target[selected], weights=None if weights is None else weights[selected],
                           minlength=classes)

    return np.stack((by_class(valid), by_class(initial_wrong), by_class(initial_wrong & now),
                     by_class(valid & was & ~now), by_class(stable_wrong),
                     by_class(initial_wrong & ~now & (a != b)),
                     by_class(stable_wrong & (after[row, a] > before[row, a])),
                     by_class(initial_wrong, after[row, target] - before[row, target])))


class PropagationEvaluation:
    """Aggregate actual original-point support and same-checkpoint prediction transitions."""

    def __init__(self, classes):
        self.classes = list(classes)
        self.counts = defaultdict(Counter)
        self.transitions = defaultdict(lambda: np.zeros((8, len(self.classes))))

    def add(self, before, after, target, support, strata):
        direct, propagated = support.T
        if direct.shape != target.shape or support.dtype != np.bool_:
            raise ValueError("Expected original-point direct and propagated TTA support")
        for group, mask in strata.items():
            self.counts[group].update(direct_projection_points=int((mask & direct).sum()),
                                      blind_points=int((mask & ~direct).sum()),
                                      propagated_points=int((mask & propagated).sum()),
                                      blind_points_receiving_propagation=int((mask & propagated & ~direct).sum()))
            self.transitions[group] += propagation_transitions(before, after, target, mask)

    def result(self):
        keys = ("support", "initial_wrong", "recovered", "degraded", "same_wrong", "changed_wrong",
                "same_wrong_confidence_increased", "true_class_probability_delta_sum_on_initial_errors")
        return {"reference": "same checkpoint with propagation disabled; one original point counted once per stratum",
                "support_definition": "any TTA fragment with actual direct projection or propagation evidence",
                "classes": self.classes,
                "groups": {group: {"point_counts": dict(self.counts[group]), **dict(zip(keys, values.tolist()))}
                           for group, values in self.transitions.items()}}


def stream_nuscenes(tester, paths, tokens, condition, *, propagation_strata=False, prediction_dir=None,
                   pre_propagation=False, instance_strata=False, point_reference=False, visual_propagation=False,
                   scene_protocol=None):
    from .calibration import original_point_scores

    conditions = (*CONDITIONS, *HET_EXTRA_CONDITIONS) if condition == "point_only" else (condition,)
    tallies = {name: Coverage(CLASS_NAMES) for name in conditions}
    selected = defaultdict(Counter)
    transitions = defaultdict(lambda: np.zeros((8, len(CLASS_NAMES))))
    visual_audit = PropagationEvaluation(CLASS_NAMES) if visual_propagation else None
    rows = select_infos(load_infos(paths["info"]), tokens=tokens)
    scenes = None
    if scene_protocol is not None:
        from .metrics import confusion
        from .scene_metrics import SceneConfusions

        scenes = SceneConfusions(paths, {str(row["lidar_token"]): row for row in rows},
                                 len(rows) == 6019, scene_protocol)
    boxes, missing_instances = None, False
    if instance_strata:
        from .instance_audit import assign_boxes, instance_annotations, lidar_world_coordinates

        try:
            boxes, _ = instance_annotations(paths, {row["token"] for row in rows})
        except FileNotFoundError:
            missing_instances = True
    scorer = (original_point_scores(tester, pre_propagation=True, propagation_support=True) if visual_audit else
              original_point_scores(tester, point_reference=True) if point_reference else
              original_point_scores(tester, pre_propagation=True) if pre_propagation else original_point_scores(tester))
    for row, score in zip_longest(rows, scorer):
        if row is None or score is None or str(row["lidar_token"]) != score[1]:
            raise ValueError("TTA output does not match the registered frame order")
        _, token, probabilities, labels, *prior = score
        xyz, cameras, names, visible, target, front_crop, *extra = nuscenes_frame(
            paths, row, include_depth=propagation_strata,
        )
        if not np.array_equal(labels, target):
            raise ValueError(f"{token}: TTA labels differ from the original label order or mapping")
        pred = probabilities.argmax(-1).cpu().numpy()
        if scenes is not None:
            scenes.add(token, xyz, labels, slice(None), target, confusion(pred, target))
        if prediction_dir is not None:
            np.save(prediction_dir / f"{token}_pred.npy", pred.astype(np.uint8), allow_pickle=False)
        references = (propagation_masks(xyz, cameras, names, visible, target, extra[0])
                      if propagation_strata else fixed_strata(xyz, cameras, NUSCENES.front, visible, names))
        if boxes is not None:
            small = np.zeros(len(xyz), dtype=bool)
            if frame_boxes := boxes.get(row["token"]):
                assigned, volumes = assign_boxes(lidar_world_coordinates(row, xyz), target, frame_boxes)
                match = assigned >= 0
                small[match] = volumes[assigned[match]] < 1.
            references["small_instance_below_1m3"] = small
        if prior:
            chosen = selected_views(names, condition, token)
            _, strata = frame_masks(xyz, cameras, NUSCENES.front, visible, names, chosen, references=references,
                                    front_crop=front_crop if condition == "front_center_50" else None)
            before, after = prior[0].cpu().numpy(), probabilities.cpu().numpy()
            keys = ["all", "reference_front_invisible", "condition_invisible"]
            if pre_propagation:
                keys.extend(key for key in strata if key.startswith("range_"))
                if propagation_strata:
                    keys.extend(("semantic_boundary", "semantic_non_boundary", "depth_jump", "no_valid_depth_support"))
            if visual_audit:
                visual_audit.add(before, after, target, prior[1], {key: strata[key] for key in keys})
            else:
                for key in keys:
                    transitions[key] += propagation_transitions(before, after, target, strata[key])
        for name, acc in tallies.items():
            chosen = selected_views(names, name, token)
            selected[name].update(chosen)
            acc.add(xyz, cameras, NUSCENES.front, visible, names, chosen, target, pred, references=references,
                    front_crop=front_crop if name == "front_center_50" else None)
    results = {name: {"groups": acc.result(), "selected_camera_frames": dict(selected[name])}
               for name, acc in tallies.items()}
    groups = results["clean" if condition == "point_only" else condition]["groups"]
    result = {**groups["all"]["segmentation"], "frames": len(tokens), "condition": condition,
              "coverage_definition": "original-image positive-depth frustum, without occlusion filtering"}
    if condition == "point_only":
        result.update(actual_image_coverage_pct=0., reference_conditions=results)
    else:
        result.update(results[condition])
        if condition == "uni_dark_skip":
            result["actual_image_coverage_pct"] = 0.
    if missing_instances:
        result["instance_strata_unavailable"] = "official nuScenes annotation files missing"
    if visual_audit:
        result["pre_post_propagation"] = visual_audit.result()
    if transitions:
        keys = ("support", "initial_wrong", "recovered", "degraded", "same_wrong", "changed_wrong",
                "same_wrong_confidence_increased", "true_class_probability_delta_sum_on_initial_errors")
        reference = ("same checkpoint point head, joined by original point index" if point_reference else
                     "same checkpoint with the propagation update disabled, aggregated in original point order")
        groups = {group: dict(zip(keys, values.tolist())) for group, values in transitions.items()}
        if point_reference:
            for row in groups.values():
                count = sum(row["support"])
                row.update(cr_pct=100 * sum(row["degraded"]) / count if count else None,
                           cr_rec_pct=100 * sum(row["recovered"]) / count if count else None)
        result["point_head_comparison" if point_reference else "pre_post_propagation"] = {
            "classes": list(CLASS_NAMES), "reference": reference, "groups": groups}
    if scenes is not None:
        result["scene_evidence_payload"] = scenes.result()
    return result


def condition_description(condition):
    result = {"het_condition": condition, "selection_seed": SEED,
              "point_order": "original", "image_mask_at": "raw_frame_before_TTA"}
    if condition == "front_center_50":
        result["raw_rgb"] = "front central columns, outer columns filled with ImageNet RGB mean"
    if condition in COMPETITIVE_SHIFT_X:
        result["post_transform_pixel_shift_x"] = COMPETITIVE_SHIFT_X[condition]
    if condition == COMPETITIVE_DARK:
        result["rgb_degradation"] = "center darkening in every camera"
    if condition == REDESIGN_BLUR:
        result["rgb_degradation"] = "model-space central Gaussian, 31 pixels, sigma 8"
    if condition == "point_only":
        result["reference_conditions"] = [*CONDITIONS, *HET_EXTRA_CONDITIONS]
    return result


class NamedCameraReader:
    """Remove only the requested image evidence while preserving camera slots and point order."""
    def __init__(self, dataset, reader, condition, epoch=None, *, route_cameras=False, camera_metadata=False):
        from .raw_cache import spawn_safe_reader

        self.dataset, self.reader, self.condition = dataset, spawn_safe_reader(dataset, reader), condition
        self.epoch = epoch
        self.route_cameras = route_cameras
        self.camera_metadata = camera_metadata

    def __call__(self, index):
        cameras = self.dataset.data_list[index % len(self.dataset.data_list)]["cams"]
        names = tuple(cameras)
        if self.camera_metadata:
            from pathlib import Path

            from .camera_layout import camera_asset

            for camera in cameras.values():
                camera_asset(Path(self.dataset.data_root) / "raw", camera["data_path"])
        frame = self.reader(index)
        epoch = self.epoch.value if self.epoch is not None else None
        chosen = selected_views(names, self.condition, str(frame["name"]), epoch)
        if frame["image_mask"].shape[1] != len(names):
            raise ValueError("Raw image-mask columns must match the named nuScenes cameras")
        layout = NUSCENES.camera_layout.frame(order=names).select(chosen)
        keep = np.asarray(layout.available, dtype=bool)
        result = dict(frame, image_mask=frame["image_mask"] & keep)
        if self.camera_metadata:
            result["cam_valid_mask"] = keep[None]
        if self.route_cameras:
            result["lab_camera_keep"] = np.broadcast_to(keep, result["image_mask"].shape).copy()
        if self.condition == "front_center_50":
            index = layout.front_index
            images = frame["image"].copy()
            left, right = center_columns(images.shape[2])
            x = frame["image_coord"][:, index, 0]
            result["image_mask"][:, index] &= (x >= left) & (x < right)
            mean = np.asarray([124, 116, 104], dtype=images.dtype)
            images[index, :, :left] = mean
            images[index, :, right:] = mean
            result["image"] = images
        return result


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
    groups = result["conditions"]["clean"]["groups"] if args.dataset == "nuscenes" else result["groups"]
    result["counts"] = {"frames": result["frames"], "points": groups["all"]["all_points"]["points"],
                        "valid_points": groups["all"]["valid_points"]["points"]}
    if args.dataset == "semanticstf":
        result["semanticstf_root"] = str(Path(root).resolve())
    out = fresh_dir(args.out)
    write_json(out / "summary.json", result)
    write_json(out / "status.json", {"status": "completed", "ended_at": timestamp()})
    print(out / "summary.json")


if __name__ == "__main__":
    main()
