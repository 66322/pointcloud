"""Evaluate causal score memory after complete TTA and restore the exact frame cursor."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax

from .common import load_infos, read_json, resolve_raw, select_infos
from .metrics import confusion, scores

MODES = ("frame", "ema", "static_gated_ema", "attention", "fast_weights")
UNIMODAL_MODES = ("ema_box_free_proxy", "ema_reliable_source", "ema_confident_write", "raw_short", "raw_long")
DYNAMIC_CAPABLE = (1, 2, 3, 4, 5, 6, 8, 9)
QUALITY_COUNTERS = ("matched", "changed", "recovered_dynamic_class", "introduced_dynamic_class_error",
                    "recovered_other", "introduced_other_error")
MOTION_SCOPES = ("tracked_moving", "vacated_tracked_region")


def ordered_scene_tokens(infos, samples, config):
    metadata = {sample["token"]: sample for sample in samples}
    by_scene = defaultdict(list)
    for row in infos:
        by_scene[metadata[row["token"]]["scene_token"]].append(row)
    scenes = sorted(by_scene)
    random.Random(20261101).shuffle(scenes)
    take = config["scenes"]
    if not 1 <= take <= len(scenes):
        raise ValueError("Ordered memory needs the registered number of available scenes")
    result = []
    for scene in scenes[:take]:
        rows = sorted(by_scene[scene], key=lambda r: r["timestamp"])
        for before, after in zip(rows, rows[1:]):
            if (metadata[after["token"]]["prev"] != before["token"] or before["timestamp"] >= after["timestamp"]):
                raise ValueError("Ordered validation expects complete chronological scene keyframes")
        result.extend(str(row["lidar_token"]) for row in rows)
    return result


class OrderedScoreMemory:
    def __init__(self, config, classes):
        self.config = config
        self.classes = classes
        self.previous, self.history = None, []
        self.fast = np.zeros((classes, classes), dtype=np.float32)
        self.motion = bool(config.get("motion_compensation"))
        self.unimodal = bool(config.get("unimodal_controls"))
        self.modes = MODES + (("motion_ema",) if self.motion else ()) + (UNIMODAL_MODES if self.unimodal else ())
        self.confusions = np.zeros((len(self.modes), classes, classes), dtype=np.int64)
        self.counts = np.zeros((len(self.modes), len(QUALITY_COUNTERS)), dtype=np.int64)
        self.motion_stats = np.zeros((len(self.modes), len(MOTION_SCOPES), 3), dtype=np.int64)
        self.matched_tracks = 0
        self.cursor = 0
        if (classes != 16 or not 0 < config["ema_weight"] < 1 or not 0 < config["match_radius_m"]
                or not 1 <= config["history_frames"] <= 3 or not 0 <= config["fast_decay"] < 1
                or not 0 < config["fast_strength"] <= 1 or not 0 < config["attn_temperature"]):
            raise ValueError("Invalid nuScenes temporal-score protocol")
        if self.motion and not (0 <= config["tracking_min_confidence"] <= 1 and config["moving_speed_mps"] > 0):
            raise ValueError("Invalid motion-compensation confidence or speed threshold")

    def _reset(self):
        self.history.clear()
        self.fast.fill(0)

    def update(self, xyz, posterior, frame, labels):
        """Consume one original point array after all fragments, using no labels in the update."""
        if xyz.shape != (len(posterior), 3) or posterior.shape != (len(labels), self.classes):
            raise ValueError("TTA, raw point coordinates and labels must have the same original index")
        if not len(xyz) or not np.isfinite(xyz).all() or not np.isfinite(posterior).all():
            raise ValueError("Expected finite, nonempty original point coordinates and probabilities")
        t = frame["time"]
        if self.previous and frame["scene"] == self.previous["scene"]:
            if t <= self.previous["time"] or frame["prev"] != self.previous["sample"]:
                raise ValueError("Temporal memory requires a unique next keyframe in the current scene")
        else:
            self._reset()
        radius, alpha = self.config["match_radius_m"], self.config["ema_weight"]
        base = posterior.argmax(1)
        active = np.zeros(len(xyz), dtype=bool)
        ema, gated = posterior.copy(), posterior.copy()
        numerator = posterior.copy()
        denominator = np.ones((len(xyz), 1), dtype=np.float32)
        for position, item in enumerate(reversed(self.history)):
            distance, index = cKDTree(item["coord"]).query(xyz, distance_upper_bound=radius)
            matched = np.flatnonzero(np.isfinite(distance))
            source = index[matched]
            if position == 0:
                active[matched] = True
                weight = alpha * np.exp(-distance[matched, None] / radius)
                ema[matched] += weight * (item["ema"][source] - posterior[matched])
                dynamic_now = posterior[matched][:, DYNAMIC_CAPABLE].sum(1) >= .5
                dynamic_before = item["gated"][source][:, DYNAMIC_CAPABLE].sum(1) >= .5
                weight *= (~(dynamic_now | dynamic_before))[:, None]
                gated[matched] += weight * (item["gated"][source] - posterior[matched])
            prior = item["base"][source]
            similarity = np.sqrt(prior * posterior[matched]).sum(1, keepdims=True)
            weight = np.exp((similarity - 1) / self.config["attn_temperature"]
                            - distance[matched, None] / radius - (t - item["time"]))
            numerator[matched] += weight * prior
            denominator[matched] += weight
        query = posterior - 1 / self.classes
        fast = softmax(np.log(posterior.clip(1e-12)) + self.config["fast_strength"] * (query @ self.fast), axis=1)
        supported = (np.zeros(len(xyz), dtype=bool), active, active, denominator[:, 0] > 1,
                     np.full(len(xyz), bool(self.history)))
        outputs = (posterior, ema, gated, numerator / denominator, fast)
        if self.motion:
            from .tracked_motion import motion_neighbors

            moved, vacated = np.zeros(len(xyz), dtype=bool), np.zeros(len(xyz), dtype=bool)
            motion_valid, motion_ema = np.zeros(len(xyz), dtype=bool), posterior.copy()
            if self.history:
                last = self.history[-1]
                dt = t - self.previous["time"]
                distance, src, moved, vacated, pairs = motion_neighbors(
                    xyz, last["coord"], frame["tracks"], self.previous["tracks"],
                    radius, dt, self.config["moving_speed_mps"])
                self.matched_tracks += pairs
                motion_valid = src >= 0
                weight = alpha * np.exp(-distance[motion_valid, None] / radius)
                # Dynamic objects only use the latest observation. Background
                # retains its recursively accumulated longer-horizon estimate.
                index = src[motion_valid]
                prev = np.where(moved[motion_valid, None], last["base"][index], last["motion_ema"][index])
                motion_ema[motion_valid] += weight * (prev - posterior[motion_valid])
            supported += (motion_valid,)
            outputs += (motion_ema,)
        if self.unimodal:
            candidates, available = self.unimodal_updates(xyz, posterior, radius, alpha)
            supported += available
            outputs += candidates
        dynamic = np.isin(labels, DYNAMIC_CAPABLE)
        valid = labels >= 0
        for i, (mode, prob) in enumerate(zip(supported, outputs)):
            pred = prob.argmax(1)
            self.confusions[i] += confusion(pred, labels, self.classes)
            recovered = valid & (base != labels) & (pred == labels)
            harmed = valid & (base == labels) & (pred != labels)
            self.counts[i] += [mode.sum(), ((pred != base) & valid).sum(), (recovered & dynamic).sum(),
                               (harmed & dynamic).sum(), (recovered & ~dynamic).sum(), (harmed & ~dynamic).sum()]
            if self.motion and i < len(MODES) + 1:
                for j, mask in enumerate((moved, vacated)):
                    self.motion_stats[i, j] += [(valid & mask).sum(), (recovered & mask).sum(), (harmed & mask).sum()]
        # Retrieval and scoring above use past observations only. Confidence-weighted
        # associative updates are written once with the current TTA posterior.
        write = posterior.max(1) >= self.config["min_write_confidence"]
        if write.any():
            keys = query[write]
            update = keys.T @ keys / len(keys)
            decay = self.config["fast_decay"]
            self.fast = decay * self.fast + (1 - decay) * update
        entry = {"coord": xyz, "base": posterior, "ema": ema, "gated": gated, "time": t}
        if self.motion:
            entry["motion_ema"] = motion_ema
        if self.unimodal:
            entry.update(zip(UNIMODAL_MODES[:3], candidates[:3]))
        self.history.append(entry)
        self.history = self.history[-self.config["history_frames"]:]
        self.previous = frame
        self.cursor += 1

    def unimodal_updates(self, xyz, posterior, radius, alpha):
        """Apply independent gates to past evidence, without labels or external tracks."""
        variants = [posterior.copy() for _ in UNIMODAL_MODES]
        valid = [np.zeros(len(xyz), bool) for _ in UNIMODAL_MODES]
        if not self.history:
            return tuple(variants), tuple(valid)
        numerator = np.zeros_like(posterior)
        mass = np.zeros((len(xyz), 1), dtype=posterior.dtype)
        for age, entry in enumerate(reversed(self.history)):
            dist, index = cKDTree(entry["coord"]).query(xyz, distance_upper_bound=radius)
            rows = np.flatnonzero(np.isfinite(dist))
            source = index[rows]
            weight = np.exp(-dist[rows, None] / radius)
            prev = entry["base"][source]
            numerator[rows] += weight * prev
            mass[rows] += weight
            if age:
                continue
            # Small reciprocal displacement is a static-compatible proxy after ego alignment.
            _, reverse = cKDTree(xyz).query(entry["coord"][source])
            static = (reverse == rows) & (dist[rows] <= radius * .5)
            compatible = (np.sqrt(prev * posterior[rows]).sum(1) >= .8)
            # The original frame is retained for other arms. This arm admits to its
            # logical memory only points whose confidence was available at write time.
            write = prev.max(1) >= self.config["min_write_confidence"]
            for j, admitted in enumerate((static, compatible, write)):
                selected = rows[admitted]
                valid[j][selected] = True
                variants[j][selected] += alpha * weight[admitted] * (
                    entry[UNIMODAL_MODES[j]][source[admitted]] - posterior[selected])
            valid[3][rows] = True
            variants[3][rows] += alpha * weight * (prev - posterior[rows])
        rows = np.flatnonzero(mass[:, 0] > 0)
        valid[4][rows] = True
        variants[4][rows] += alpha * np.minimum(mass[rows], 1.) * (
            numerator[rows] / mass[rows] - posterior[rows])
        return tuple(variants), tuple(valid)

    def save(self, path, signature):
        state = {"cursor": self.cursor, "previous": self.previous, "signature": signature,
                 "times": [row["time"] for row in self.history], "matched_tracks": self.matched_tracks}
        fields = {f"{name}_{i}": row[name] for i, row in enumerate(self.history)
                  for name in row if name != "time"}
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez(stream, state=json.dumps(state), confusions=self.confusions, counts=self.counts,
                     fast=self.fast, motion_stats=self.motion_stats, **fields)
        os.replace(tmp, path)

    def restore(self, path, signature):
        with np.load(path, allow_pickle=False) as snapshot:
            state = json.loads(snapshot["state"].item())
            if state["signature"] != signature:
                raise ValueError("Resume requires the same checkpoint, code, ordered inputs and protocol")
            self.cursor, self.previous = state["cursor"], state["previous"]
            self.confusions, self.counts, self.fast, self.motion_stats = (
                snapshot[k] for k in ("confusions", "counts", "fast", "motion_stats"))
            self.matched_tracks = state["matched_tracks"]
            fields = ("coord", "base", "ema", "gated") + (("motion_ema",) if self.motion else ())
            if self.unimodal:
                fields += UNIMODAL_MODES[:3]
            self.history = [{**{key: snapshot[f"{key}_{i}"] for key in fields}, "time": time}
                            for i, time in enumerate(state["times"])]

    def summary(self):
        base = scores(self.confusions[0])
        results = {}
        for mode, cm, pairs in zip(self.modes, self.confusions, self.counts):
            metrics = scores(cm)
            results[mode] = {**metrics, "delta_vs_frame_miou_pp": metrics["miou_fixed16_pct"] - base["miou_fixed16_pct"],
                             "count": dict(zip(QUALITY_COUNTERS, map(int, pairs)))}
        summary = {"counts": {"frames": self.cursor}, "results": results, "dynamic_scope": "semantic classes capable of motion"}
        if self.motion:
            summary["counts"]["matched_track_pairs"] = self.matched_tracks
            for name, stats in zip(self.modes[:len(MODES) + 1], self.motion_stats):
                results[name]["tracking_strata"] = {
                    scope: dict(zip(("labelled_points", "recovered", "introduced_error"), map(int, row)))
                    for scope, row in zip(MOTION_SCOPES, stats)}
        return summary


def prepare(paths, tokens, output, config, condition, resume):
    sample_path = paths.get("nuscenes_samples") or resolve_raw(paths["data_root"], "v1.0-trainval/sample.json")
    metadata = {row["token"]: row for row in read_json(sample_path)}
    infos = select_infos(load_infos(paths["info"]), tokens=tokens)
    seen, previous = set(), None
    for info in infos:
        sample = metadata[info["token"]]
        scene = sample["scene_token"]
        if previous and metadata[previous["token"]]["scene_token"] == scene:
            if sample["prev"] != previous["token"] or info["timestamp"] <= previous["timestamp"]:
                raise ValueError("Ordered input contains a gap or an out-of-order keyframe")
        elif scene in seen:
            raise ValueError("Ordered input visits the same scene in two disjoint blocks")
        seen.add(scene)
        previous = info
    weight = Path(paths["weight"]).resolve()
    files = [weight, Path(paths["config"]), Path(paths["info"]), Path(sample_path)]
    tracks = None
    if config.get("motion_compensation"):
        from .tracked_motion import read_tracking

        if paths.get("nuscenes_tracking_causal") is not True:
            raise ValueError("Set nuscenes_tracking_causal only after verifying per-frame, past-only tracker output")
        track_path = Path(paths["nuscenes_tracking_predictions"])
        files.append(track_path)
        tracks = read_tracking(track_path, (row["token"] for row in infos), config["tracking_min_confidence"])
    identity = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    sources = ("ordered_memory.py", "tracked_motion.py", "calibration.py", "evaluate.py")
    spatial = "spatial_features" in config
    if spatial:
        if resume:
            raise ValueError("B28 feature replay restart requires a fresh chronological run")
        sources += ("spatial_feature_eval.py", "temporal_memory.py")
    source_hashes = [hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in sources]
    signature = hashlib.sha256(json.dumps([tokens, config, condition, identity, source_hashes,
                                           paths["data_root"], paths["ditr_root"]], sort_keys=True).encode()).hexdigest()
    memory = config if spatial else OrderedScoreMemory(config, classes=16)
    state = output / "temporal_state.npz"
    if resume:
        memory.restore(state, signature)
        if not 1 <= memory.cursor <= len(infos) or infos[memory.cursor - 1]["token"] != memory.previous["sample"]:
            raise ValueError("Saved temporal cursor disagrees with ordered samples")
    return memory, signature, state, infos, metadata, tracks


def evaluate(tester, prepared, paths, tokens):
    from .calibration import original_point_scores

    memory, signature, state, infos, metadata, tracks = prepared
    if isinstance(memory, dict):
        from .spatial_feature_eval import evaluate as compare_features

        result = compare_features(tester, infos, metadata, tokens, memory["spatial_features"], DYNAMIC_CAPABLE)
        return {**result, "protocol": memory, "checkpoint_signature": signature}
    for index, token, posterior, labels in original_point_scores(tester, start=memory.cursor):
        if token != tokens[index]:
            raise ValueError("Ordered tester returned an unexpected lidar frame")
        info = infos[index]
        sample = metadata[info["token"]]
        global_to_lidar = np.asarray(info["ref_from_car"]) @ np.asarray(info["car_from_global"])
        pose = np.linalg.inv(global_to_lidar)
        raw = np.fromfile(resolve_raw(paths["data_root"], info["lidar_path"]), np.float32).reshape(-1, 5)[:, :3]
        xyz = (raw @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)
        frame = {"scene": sample["scene_token"], "sample": sample["token"],
                 "prev": sample["prev"], "time": info["timestamp"]}
        if tracks is not None:
            frame["tracks"] = tracks[sample["token"]]
        memory.update(xyz, posterior.cpu().numpy(), frame, labels)
        memory.save(state, signature)
    if memory.cursor != len(tokens):
        raise ValueError("Temporal evaluator did not process all registered frames")
    return {**memory.summary(), "protocol": memory.config, "checkpoint_signature": signature}
