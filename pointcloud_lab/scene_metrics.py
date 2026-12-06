"""Collect and compare complete registered sets of original-point scene metrics."""
from collections import Counter
import hashlib
import json

import numpy as np

from .common import read_json, resolve_raw
from .metrics import (CLASS_NAMES, LABEL_MAPPING_VERSION, dump_scene_confusions, paired_bootstrap_scene_miou,
                      paired_scene_scenes, scene_miou_delta, scores)

SCENE_CONFUSIONS = "scene_confusions.json"


class SceneConfusions:
    def __init__(self, paths, infos, full_validation, protocol):
        samples = paths.get("nuscenes_samples") or resolve_raw(paths["data_root"], "v1.0-trainval/sample.json")
        rows = read_json(samples)
        scenes = {row["token"]: row["scene_token"] for row in rows}
        if len(scenes) != len(rows):
            raise ValueError("Duplicate sample IDs in nuScenes scene metadata")
        self.scenes = {token: scenes[info["token"]] for token, info in infos.items()}
        if any(not isinstance(scene, str) or not scene for scene in self.scenes.values()):
            raise ValueError("Missing nuScenes scene IDs")
        self.expected = list(infos)
        self.full_validation = full_validation
        self.protocol = protocol
        self.frame_count = Counter()
        self.point_count = Counter()
        self.matrices = {}
        self.frames = []
        self.points = hashlib.sha256()

    def add(self, token, raw_points, raw_labels, retained, mapped, matrix):
        index = len(self.frames)
        if index >= len(self.expected) or token != self.expected[index]:
            raise ValueError("Expected every registered frame in original order")
        self.frames.append(token)
        scene = self.scenes[token]
        selector = ([retained.start, retained.stop, retained.step] if isinstance(retained, slice) else "indices")
        self.points.update(json.dumps([token, scene, selector], separators=(",", ":")).encode())
        arrays = (raw_points, raw_labels, mapped)
        if not isinstance(retained, slice):
            arrays += (retained.astype("<i8"),)
        for array in arrays:
            data = np.ascontiguousarray(array)
            self.points.update(data.nbytes.to_bytes(8, "little"))
            self.points.update(data)
        self.frame_count[scene] += 1
        self.point_count[scene] += len(mapped)
        if scene not in self.matrices:
            self.matrices[scene] = np.zeros_like(matrix)
        self.matrices[scene] += matrix

    def result(self):
        if not self.frames or self.frames != self.expected:
            raise ValueError("Incomplete ordered point evidence")
        ordered = json.dumps(self.frames, separators=(",", ":"), ensure_ascii=False).encode()
        return {
            "schema": "nuscenes_scene_confusion_v1",
            "scope": "full_registered_val" if self.full_validation else "registered_subset",
            "frames": len(self.frames),
            "ordered_frame_sha256": hashlib.sha256(ordered).hexdigest(),
            "original_points_sha256": self.points.hexdigest(),
            "label_mapping_version": LABEL_MAPPING_VERSION,
            "class_names": list(CLASS_NAMES),
            "evaluation": self.protocol,
            "scene_frames": dict(self.frame_count),
            "scene_points": dict(self.point_count),
            "scene_confusions": dump_scene_confusions(self.matrices),
        }


def paired_scene_summary(reference, candidate, *, repeats=2000, seed=20261101, permutations=0):
    """Validate paired evidence before estimating uncertainty conditional on these checkpoints."""
    if reference.get("schema") != "nuscenes_scene_confusion_v1":
        raise ValueError("Unsupported scene evidence schema")
    for key in ("schema", "scope", "frames", "ordered_frame_sha256", "original_points_sha256",
                "label_mapping_version", "class_names", "evaluation", "scene_frames", "scene_points"):
        if not reference.get(key) or reference[key] != candidate.get(key):
            raise ValueError(f"Scene evidence mismatch: {key}")
    if (reference["label_mapping_version"] != LABEL_MAPPING_VERSION
            or reference["class_names"] != list(CLASS_NAMES)
            or reference["scope"] not in {"full_registered_val", "registered_subset"}):
        raise ValueError("Unsupported metric scope or label mapping")
    matrices = reference["scene_confusions"], candidate["scene_confusions"]
    a, b = paired_scene_scenes(*matrices, classes=len(CLASS_NAMES))
    scene_frames, scene_points = reference["scene_frames"], reference["scene_points"]
    if (scene_frames.keys() != matrices[0].keys() or scene_points.keys() != matrices[0].keys()
            or sum(scene_frames.values()) != reference["frames"]
            or any(a[i].sum() > scene_points[name] for i, name in enumerate(sorted(scene_points)))):
        raise ValueError("Inconsistent scene frame counts or original-point support")
    a_total, b_total = a.sum(0), b.sum(0)
    delta = scene_miou_delta(a_total, b_total)
    result = {
        "scope": reference["scope"], "frames": reference["frames"], "scenes": len(a),
        "reference_miou_pct": scores(a_total)["miou_fixed16_pct"],
        "candidate_miou_pct": scores(b_total)["miou_fixed16_pct"], "delta_miou_pp": delta,
        "ci95_pp": paired_bootstrap_scene_miou(a, b, repeats=repeats, seed=seed),
        "bootstrap_repeats": repeats, "seed": seed,
        "uncertainty": "validation-scene resampling conditional on the trained checkpoints",
    }
    if permutations < 0:
        raise ValueError("Expected nonnegative paired permutation count")
    if permutations:
        rng = np.random.default_rng(seed)
        differences = b - a
        extreme = 0
        for _ in range(permutations):
            move = differences[rng.integers(0, 2, len(a), dtype=bool)].sum(0)
            value = scene_miou_delta(a_total + move, b_total - move)
            extreme += abs(value) >= abs(delta) - 1e-12
        result.update(permutation_p_two_sided=(1 + extreme) / (1 + permutations),
                      permutation_repeats=permutations,
                      permutation_assumption="within-scene exchangeability under the sharp null")
    return result
