"""Original-point scores, named routing strata and true-weather transfer evidence."""
from collections import Counter, defaultdict
from contextlib import closing
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .common import load_infos, resolve_raw, select_infos
from .eval_conditions import ALIGN
from .metrics import CLASS_NAMES, LEARNING_MAP, confusion
from .proposal_data import camera_geometry, retained_indices, route_groups
from . import semanticstf


def describe(cm, classes, names=CLASS_NAMES):
    ids = np.asarray(classes)
    truth = cm.sum(1)[ids]
    correct = cm.diagonal()[ids]
    union = (cm.sum(0) + cm.sum(1) - cm.diagonal())[ids]
    iou = np.divide(100. * correct, union, out=np.zeros(len(ids)), where=union != 0)
    acc = np.divide(100. * correct, truth, out=np.zeros(len(ids)), where=truth != 0)
    return {"miou_pct": float(iou.mean()) if truth.sum() else None,
            "miou_present_pct": float(iou[union > 0].mean()) if union.any() else None,
            "macc_pct": float(acc.mean()) if truth.sum() else None,
            "oa_pct": float(100. * correct.sum() / truth.sum()) if truth.sum() else None,
            "labelled_points": int(truth.sum()), "classes_with_union": int((union > 0).sum()),
            "per_class": {names[c]: {"iou_pct": float(iou[k]) if union[k] else None,
                                          "accuracy_pct": float(acc[k]) if truth[k] else None,
                                          "support": int(truth[k]), "union": int(union[k])}
                          for k, c in enumerate(ids)}}


def semanticstf_metrics(root, tokens, predictions, label_space, *, source, visual_propagation=False):
    """Score original points with fixed calibrated visibility and true weather."""
    from .het_coverage import fixed_strata
    from .sensor_profile import SEMANTICSTF

    weather = semanticstf.manifest(root)
    if (not tokens or len(set(tokens)) != len(tokens) or set(tokens) - weather.keys()
            or label_space not in {"native19", "common9"}):
        raise ValueError("Expected unique SemanticSTF val IDs and an explicit label space")
    cameras, hw = semanticstf.calibration(root)
    camera = SEMANTICSTF.front
    names = semanticstf.NATIVE_CLASSES if label_space == "native19" else CLASS_NAMES
    classes = range(len(names)) if label_space == "native19" else sorted(semanticstf.COMMON.values())
    groups = defaultdict(lambda: np.zeros((len(names), len(names)), dtype=np.int64))
    frame_counts, point_counts = Counter(), Counter()
    if visual_propagation:
        from .het_coverage import PropagationEvaluation, add_semantic_boundary_strata

        propagation = PropagationEvaluation(names)
    for token, row in zip_longest(tokens, predictions):
        if token is None or row is None or row[0] != token:
            raise ValueError("SemanticSTF metrics require each requested frame in manifest order")
        _, pred, original_target, *audit = row
        xyz, raw, visible = semanticstf.frame_geometry(root, token, cameras, hw)
        target = semanticstf.train_labels(raw, label_space)
        if (original_target is not None and not np.array_equal(original_target, target)) or pred.shape != target.shape:
            raise ValueError(f"{token}: SemanticSTF prediction/target must follow original point order and label space")
        # Retain the entire nuScenes prediction dictionary so wrong predictions outside the nine contribute false negatives.
        cm = confusion(pred, target, len(names))
        strata = fixed_strata(xyz, cameras, camera, visible[:, None], SEMANTICSTF.cameras)
        strata = {k: mask for k, mask in strata.items() if k.startswith(("range_", "azimuth_"))}
        strata.update(visible=visible, invisible=~visible)
        if visual_propagation:
            before, after, support = audit
            diagnostic_strata = {"all": np.ones(len(target), dtype=bool), **strata}
            add_semantic_boundary_strata(diagnostic_strata, xyz, visible[:, None], target)
            propagation.add(before, after, target, support, diagnostic_strata)
        matrices = [("all", cm, len(target)), (weather[token], cm, len(target))]
        for key, mask in strata.items():
            segment = confusion(pred[mask], target[mask], len(names))
            count = int(mask.sum())
            matrices.extend(((key, segment, count), (f"{weather[token]}/{key}", segment, count)))
        for key, segment, count in matrices:
            groups[key] += segment
            frame_counts[key] += 1
            point_counts[key] += count
    results = {key: dict(describe(cm, classes, names), frames=frame_counts[key], points=point_counts[key],
                         confusion=cm.tolist()) for key, cm in groups.items()}
    return {**results.pop("all"), "groups": results, "scope": f"SemanticSTF {label_space} val",
            **({"pre_post_propagation": propagation.result()} if visual_propagation else {}),
            "weather_source": "SemanticSTF val manifest", "reference": "fixed rectified left-camera projection",
            "history_used": False, "source": source}


def stream_semanticstf(tester, root, tokens, *, visual_propagation=False):
    from .calibration import original_point_scores

    def predictions():
        for _, token, probabilities, labels, *audit in original_point_scores(
                tester, pre_propagation=visual_propagation, propagation_support=visual_propagation):
            pred = probabilities.argmax(-1).cpu().numpy()
            if visual_propagation:
                prior, support = audit
                yield token, pred, labels, prior.cpu().numpy(), probabilities.cpu().numpy(), support
            else:
                yield token, pred, labels

    return semanticstf_metrics(root, tokens, predictions(), "common9", source="streamed original-point TTA metrics",
                               visual_propagation=visual_propagation)


def stream_extrinsic_scores(tester, paths, tokens):
    from .calibration import original_point_scores

    names = ("all", "range_lt15", "range_15_35", "range_ge35")
    sums = {name: np.zeros((16, 16), dtype=np.int64) for name in names}
    infos = select_infos(load_infos(paths["info"]), tokens=tokens)
    for row, score in zip_longest(infos, original_point_scores(tester)):
        if row is None or score is None:
            raise ValueError("SE(3) validation did not cover every registered frame")
        _, token, probability, labels = score
        if str(row["lidar_token"]) != token:
            raise ValueError("SE(3) validation frames do not match the registered order")
        xyz = np.fromfile(resolve_raw(paths["data_root"], row["lidar_path"]), np.float32).reshape(-1, 5)[:, :3]
        prediction = probability.argmax(-1).cpu().numpy()
        if len(labels) != len(xyz) or prediction.shape != labels.shape:
            raise ValueError(f"SE(3) scores do not cover the original points of {token}")
        distance = np.linalg.norm(xyz, axis=1)
        slices = (slice(None), distance < 15., (distance >= 15.) & (distance < 35.), distance >= 35.)
        for name, indices in zip(names, slices):
            sums[name] += confusion(prediction[indices], labels[indices])
    total = sums.pop("all")
    classes = range(16)
    return {**describe(total, classes), "confusion": total.tolist(), "frames": len(tokens),
            "groups": {name: dict(describe(cm, classes), confusion=cm.tolist()) for name, cm in sums.items()},
            "scope": "nuScenes lidarseg16 val, original points and distance strata",
            "source": "streamed original-point TTA metrics"}


def semanticstf_predictions(directory, tokens):
    directory = Path(directory).resolve(strict=True)
    for token in tokens:
        if token in {"", ".", ".."} or Path(token).name != token or "\\" in token:
            raise ValueError("Unsafe SemanticSTF frame identifier")
        path = directory / (token + "_pred.npy")
        if path.resolve() != path:
            raise ValueError(f"Unsafe SemanticSTF prediction path: {path.name}")
        yield token, np.load(path, allow_pickle=False), None


class NuScenesPredictionMetrics:
    """Accumulate the existing original-point and geometry metrics frame by frame."""
    def __init__(self, paths, tokens, condition, *, scene_protocol=None):
        self.paths, self.condition = paths, condition
        infos = load_infos(paths["info"])
        self.infos = {str(info["lidar_token"]): info for info in select_infos(infos, tokens=tokens)}
        self.sums, self.frame_counts = {}, Counter()
        self.scenes = None
        self.projection_error = np.zeros(5, dtype=np.float64)
        if scene_protocol is not None:
            from .scene_metrics import SceneConfusions

            self.scenes = SceneConfusions(paths, self.infos, len(infos) == len(self.infos) == 6019, scene_protocol)

    def add(self, token, pred, *, evaluated_labels=None):
        from PIL import Image

        info = self.infos[token]
        raw = self.paths["data_root"]
        raw_points = np.fromfile(resolve_raw(raw, info["lidar_path"]), dtype="<f4").reshape(-1, 5)
        all_xyz = raw_points[:, :3]
        raw_labels = np.fromfile(resolve_raw(raw, info["gt_segment_path"]), np.uint8)
        if len(raw_labels) != len(all_xyz):
            raise ValueError(f"Original point/label mismatch in {token}")
        keep = retained_indices(all_xyz, token, self.condition)
        xyz, label = all_xyz[keep], LEARNING_MAP[raw_labels[keep]]
        first = next(iter(info["cams"].values()))
        with Image.open(resolve_raw(raw, first["data_path"])) as im:
            image_hw = im.size[::-1]
        geom = camera_geometry(xyz, info["cams"], image_hw, self.condition)
        if self.scenes is not None and self.condition in ALIGN:
            nominal = camera_geometry(xyz, info["cams"], image_hw, "clean")
            active = np.broadcast_to(geom["lab_keep"], geom["image_mask"].shape)
            before = nominal["image_mask"] & active
            after = geom["image_mask"] & active
            shared = before & after
            residual = np.linalg.norm((geom["image_coord"] - nominal["image_coord"])[shared], axis=-1)
            self.projection_error += [before.sum(), after.sum(), shared.sum(),
                                      residual.sum(dtype=np.float64), np.square(residual).sum(dtype=np.float64)]
        groups = route_groups(geom)
        distance = np.linalg.norm(xyz, axis=1)
        groups.update(range_lt20=distance < 20, range_20_40=(distance >= 20) & (distance < 40),
                      range_ge40=distance >= 40)
        if self.condition == "clean":
            groups["sparse_support"] = retained_indices(xyz, token, "sparse")
        if pred.shape != label.shape:
            raise ValueError(f"Prediction count differs from scored original points in {token}")
        if evaluated_labels is not None and not np.array_equal(label, evaluated_labels):
            raise ValueError(f"Raw mapped labels differ from evaluator original-point order in {token}")
        for group, mask in {"all": slice(None), **groups}.items():
            cm = confusion(pred[mask], label[mask])
            if group not in self.sums:
                self.sums[group] = np.zeros((16, 16), dtype=np.int64)
            self.sums[group] += cm
            self.frame_counts[group] += 1
            if group == "all" and self.scenes is not None:
                self.scenes.add(token, raw_points, raw_labels, keep, label.astype("<i8"), cm)
        return xyz, label

    def result(self, *, include_confusion=False):
        result = {name: dict(describe(cm, range(16)), frames=self.frame_counts[name])
                  for name, cm in self.sums.items()}
        if include_confusion:
            for name, row in result.items():
                row["confusion"] = self.sums[name].tolist()
        summary = {**result.pop("all"), "groups": result,
                   "scope": "nuScenes lidarseg16 val",
                   "source": "original-point confusion counts; absent union contributes zero to fixed-class mIoU"}
        if self.scenes is not None and self.condition in ALIGN:
            before, after, shared, displacement, squared = self.projection_error
            summary["projection_displacement"] = {
                "unit": "raw camera pixels on common geometric support",
                "nominal_point_view_pairs": int(before), "perturbed_point_view_pairs": int(after),
                "common_point_view_pairs": int(shared),
                "mean_px": displacement / shared if shared else None,
                "rmse_px": float(np.sqrt(squared / shared)) if shared else None,
            }
        return summary


def evaluate_predictions(paths, tokens, predictions, condition):
    if condition == "stf_val":
        return semanticstf_metrics(paths["semanticstf_root"], tokens,
                                   semanticstf_predictions(predictions, tokens), "common9",
                                   source="existing original-point predictions")
    metrics = NuScenesPredictionMetrics(paths, tokens, condition)
    for token in metrics.infos:
        metrics.add(token, np.load(Path(predictions) / (token + "_pred.npy"), allow_pickle=False))
    return metrics.result()


def stream_proposal_scores(tester, paths, tokens, condition, protocol):
    from .calibration import original_point_scores

    metric = NuScenesPredictionMetrics(paths, tokens, condition, scene_protocol=protocol)
    model = getattr(tester.model, "module", tester.model)
    fusion = getattr(model, "lab_fusion", None)
    if fusion is not None:
        fusion.reset_diagnostics()
    with closing(original_point_scores(tester)) as stream:
        for _, token, posterior, labels in stream:
            metric.add(token, posterior.argmax(-1).cpu().numpy(), evaluated_labels=labels)
    return metric.result(), metric.scenes.result()
