"""Causal rigid alignment between predicted nuScenes tracking boxes."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .common import read_json


def read_tracking(path, lidar_samples, min_confidence):
    payload = read_json(path)
    meta, results = payload["meta"], payload["results"]
    if not meta.get("use_lidar") or any(meta.get(k) for k in ("use_camera", "use_radar", "use_map")):
        raise ValueError("Motion comparison across camera outages requires a LiDAR-only tracker")
    lidar_samples = tuple(lidar_samples)
    missing = set(lidar_samples) - results.keys()
    if missing:
        raise ValueError(f"Tracking export lacks {len(missing)} evaluation sample tokens")
    filtered = {}
    for name in lidar_samples:
        seen, rows = set(), []
        for row in results[name]:
            key = row["tracking_id"]
            score = float(row["tracking_score"])
            if (row["sample_token"] != name or not isinstance(key, str) or not key
                    or key in seen or not 0 <= score <= 1):
                raise ValueError(f"Invalid tracking entries for source sample {name}")
            seen.add(key)
            if score >= min_confidence:
                center, size, rotation = (np.asarray(row[k], dtype=np.float64) for k in ("translation", "size", "rotation"))
                if (center.shape != (3,) or size.shape != (3,) or rotation.shape != (4,)
                        or not np.isfinite(center).all() or not np.isfinite(size).all()
                        or not np.isfinite(rotation).all() or (size <= 0).any() or np.linalg.norm(rotation) < 1e-6):
                    raise ValueError(f"Invalid predicted box dimensions or pose in {name}")
                rows.append({"id": key, "class": row["tracking_name"], "center": center.tolist(),
                             "extent": (size[[1, 0, 2]] / 2).tolist(), "quaternion": rotation[[1, 2, 3, 0]].tolist(),
                             "score": score})
        filtered[name] = sorted(rows, key=lambda r: (-r["score"], np.prod(r["extent"]), r["id"]))
    return filtered


def owners(xyz, tracks):
    index = np.full(len(xyz), -1, dtype=np.int32)
    if tracks:
        tree = cKDTree(xyz)
        for i, track in enumerate(tracks):
            center, extent = track["center"], track["extent"]
            candidates = np.asarray(tree.query_ball_point(center, np.linalg.norm(extent)), dtype=np.int64)
            candidates = candidates[index[candidates] == -1]
            if len(candidates):
                local = Rotation.from_quat(track["quaternion"]).inv().apply(xyz[candidates] - center)
                index[candidates[(np.abs(local) <= extent).all(1)]] = i
    return index


def motion_neighbors(current, old, current_tracks, old_tracks, radius, age, speed_threshold):
    """Only allow same-track local matches or background-to-background matches."""
    current_owner = owners(current, current_tracks)
    old_owner = owners(old, old_tracks)
    distances = np.full(len(current), np.inf)
    source = np.full(len(current), -1, dtype=np.int64)
    moving = np.zeros(len(current), dtype=bool)
    vacated = np.zeros(len(current), dtype=bool)
    old_by_id = {track["id"]: (i, track) for i, track in enumerate(old_tracks)}
    moved_boxes = []
    matched_tracks = 0

    def nearest(query_idx, key_idx, positions):
        if len(query_idx) and len(key_idx):
            distance, index = cKDTree(positions).query(current[query_idx], distance_upper_bound=radius)
            valid = np.isfinite(distance)
            distances[query_idx[valid]] = distance[valid]
            source[query_idx[valid]] = key_idx[index[valid]]

    bg_current, bg_old = np.flatnonzero(current_owner == -1), np.flatnonzero(old_owner == -1)
    nearest(bg_current, bg_old, old[bg_old])
    for i, track in enumerate(current_tracks):
        previous = old_by_id.get(track["id"])
        if previous is None or previous[1]["class"] != track["class"]:
            continue
        j, before = previous
        shift = np.linalg.norm(np.asarray(track["center"]) - before["center"])
        matched_tracks += 1
        if shift / age >= speed_threshold:
            moving[current_owner == i] = True
            moved_boxes.append(before)
        old_rows = np.flatnonzero(old_owner == j)
        if len(old_rows):
            pose_a = Rotation.from_quat(before["quaternion"])
            pose_b = Rotation.from_quat(track["quaternion"])
            rebase = pose_b.apply(pose_a.inv().apply(old[old_rows] - before["center"])) + track["center"]
            nearest(np.flatnonzero(current_owner == i), old_rows, rebase)
    if moved_boxes:
        vacated = (owners(current, moved_boxes) >= 0) & (current_owner == -1)
    return distances, source, moving, vacated, matched_tracks
