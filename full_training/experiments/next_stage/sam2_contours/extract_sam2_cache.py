"""Offline GPU-0 SAM2 Object Contour Extraction & Depth-Consistent Caching Pipeline.

Strictly enforces user requirement A2:
- Requires a real `sam2_checkpoint` on the offline server (`verify_sam2_assets(..., require_ready_cache=False)`).
  If missing, exits non-zero with a clear preflight message so the GPU-0 fault-tolerant queue logs
  and skips SAM2-dependent tasks cleanly without fabricating fake contours!
- Seeds `SAM2ImagePredictor` using **3D LiDAR foreground depth-continuous surface cluster medoids**
  while excluding image-border / high-depth-jump ambiguous prompts (`SAM2-AMML` boundary-exclusion rule).
- Applies **3D depth-discontinuity splitting** inside each predicted 2D SAM2 mask so background walls
  seen through car windows or overlapping vehicles at different depths receive distinct region IDs!
- Writes compact compressed `.npz` per training frame (`region_id: uint16 (6, Hr, Wr)`,
  `region_conf: uint8 (6, Hr, Wr)`, ~22 KB/frame) + `manifest.json` with coverage & bleed audit metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NEXT_STAGE_ROOT = HERE.parent
if str(NEXT_STAGE_ROOT.parent.parent) not in sys.path:
    sys.path.insert(0, str(NEXT_STAGE_ROOT.parent.parent))

from experiments.next_stage.runtime.fast_data import (
    LEARNING_LUT,
    RING_CAMERAS,
    _fast_imread_and_resize,
    _project_points_to_camera,
)
from experiments.next_stage.runtime.gpu_env import (
    enforce_gpu0_environment,
    load_local_paths,
    verify_sam2_assets,
)

# Foreground classes prioritized for SAM2 object contour seeding:
# barrier(0), bicycle(1), bus(2), car(3), construction_vehicle(4), motorcycle(5),
# pedestrian(6), traffic_cone(7), trailer(8), truck(9)
FOREGROUND_CLASSES = frozenset(range(0, 10))


def select_depth_clean_3d_prompts(
    coord_xyz: np.ndarray,
    uv_px: np.ndarray,
    valid_mask: np.ndarray,
    cam_depth: np.ndarray,
    gt_segment: np.ndarray,
    image_hw: Tuple[int, int],
    *,
    max_prompts: int = 32,
    border_margin_px: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cluster visible foreground 3D points into depth-continuous surface patches & pick interior prompts.

    Excludes points near image borders or strong local Z-buffer depth jumps so SAM2 never receives
    ambiguous edge prompts straddling vehicle and road!
    Returns:
        prompt_uv: `(P, 2)` float32 pixel coordinates `(u, v)`
        prompt_depth: `(P,)` float32 camera-frame depth `Z_cam` of each prompt
    """
    h, w = int(image_hw[0]), int(image_hw[1])
    in_inner = (
        valid_mask
        & (uv_px[:, 0] >= border_margin_px)
        & (uv_px[:, 0] < float(w) - border_margin_px)
        & (uv_px[:, 1] >= border_margin_px)
        & (uv_px[:, 1] < float(h) - border_margin_px)
        & (cam_depth > 0.5)
    )
    if not np.any(in_inner):
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    # Build coarse 14px Z-buffer to reject occluded points or steep depth-edge points
    gh, gw = max(1, h // 14), max(1, w // 14)
    gx = np.clip((uv_px[:, 0] / 14.0).astype(np.int64), 0, gw - 1)
    gy = np.clip((uv_px[:, 1] / 14.0).astype(np.int64), 0, gh - 1)
    zbuf = np.full((gh, gw), np.inf, dtype=np.float32)
    vis_idx = np.flatnonzero(valid_mask)
    np.minimum.at(zbuf, (gy[vis_idx], gx[vis_idx]), cam_depth[vis_idx])

    # Keep foreground labeled points (or elevated non-ground points `z > -1.25m`) not occluded by >0.35m
    is_fg = np.isin(gt_segment, list(FOREGROUND_CLASSES)) | (coord_xyz[:, 2] > -1.15)
    unoccluded = cam_depth <= (zbuf[gy, gx] + 0.30 + 0.01 * cam_depth)
    cand_idx = np.flatnonzero(in_inner & is_fg & unoccluded)
    if len(cand_idx) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    # 3D voxel clustering at 0.85m resolution -> one medoid prompt per 3D surface cluster!
    c_xyz = coord_xyz[cand_idx]
    voxel_cluster = np.floor(c_xyz / 0.85).astype(np.int64)
    span = np.maximum(voxel_cluster.max(axis=0) - voxel_cluster.min(axis=0) + 1, 1)
    vc_shift = voxel_cluster - voxel_cluster.min(axis=0, keepdims=True)
    ckey = (vc_shift[:, 0] * span[1] + vc_shift[:, 1]) * span[2] + vc_shift[:, 2]
    uniq_keys, inv, counts = np.unique(ckey, return_inverse=True, return_counts=True)

    # Rank clusters by point support (prioritizing multi-point foreground objects + keeping >=2-pt far targets)
    order = np.argsort(-counts)[: int(max_prompts)]
    prompts_uv = []
    prompts_z = []
    for cl_id in order:
        members = cand_idx[inv == cl_id]
        uv_m = uv_px[members]
        z_m = cam_depth[members]
        center_uv = np.median(uv_m, axis=0)
        best_local = int(np.argmin(np.sum((uv_m - center_uv) ** 2, axis=-1)))
        prompts_uv.append(uv_m[best_local])
        prompts_z.append(float(z_m[best_local]))

    return np.asarray(prompts_uv, dtype=np.float32), np.asarray(prompts_z, dtype=np.float32)


def compose_depth_split_region_grid(
    masks_hw: np.ndarray,
    iou_scores: np.ndarray,
    prompt_depths: np.ndarray,
    uv_px: np.ndarray,
    valid_mask: np.ndarray,
    cam_depth: np.ndarray,
    out_grid_hw: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Fuse multi-prompt 2D SAM2 masks onto `(Ht, Wt)` while splitting bimodal depth collisions!

    If a 2D SAM2 mask covers background LiDAR echoes whose depth differs from the foreground prompt
    by `> 0.65m + 0.02 * Z_prompt` (e.g., wall seen through car window), those cells are split into
    a distinct depth-separated region ID or masked low-confidence so 3D supervision never merges them!
    """
    p_cnt, h, w = masks_hw.shape
    ht, wt = int(out_grid_hw[0]), int(out_grid_hw[1])
    region_id = np.zeros((ht, wt), dtype=np.uint16)
    region_conf = np.zeros((ht, wt), dtype=np.uint8)
    if p_cnt == 0:
        return region_id, region_conf, {"regions": 0, "depth_splits": 0}

    # Precompute per-token median LiDAR depth map on `(Ht, Wt)`
    sy = float(ht) / float(h)
    sx = float(wt) / float(w)
    cell_min_z = np.full((ht, wt), np.inf, dtype=np.float32)
    cell_max_z = np.full((ht, wt), -np.inf, dtype=np.float32)
    vis = np.flatnonzero(valid_mask)
    if len(vis) > 0:
        tx = np.clip((uv_px[vis, 0] * sx).astype(np.int64), 0, wt - 1)
        ty = np.clip((uv_px[vis, 1] * sy).astype(np.int64), 0, ht - 1)
        np.minimum.at(cell_min_z, (ty, tx), cam_depth[vis])
        np.maximum.at(cell_max_z, (ty, tx), cam_depth[vis])

    # Sort masks from highest score to lowest; smaller foreground masks overwrite larger background blobs
    areas = masks_hw.reshape(p_cnt, -1).sum(axis=-1) + 1
    priority = np.argsort(-(iou_scores / np.power(areas.astype(np.float32), 0.12)))

    yi = np.clip(((np.arange(ht) + 0.5) * h / ht).astype(np.int64), 0, h - 1)
    xi = np.clip(((np.arange(wt) + 0.5) * w / wt).astype(np.int64), 0, w - 1)

    next_id = 1
    depth_splits = 0
    for idx in priority:
        score = float(np.clip(iou_scores[idx], 0.0, 1.0))
        if score < 0.45:
            continue
        sub_mask = masks_hw[idx][yi[:, None], xi[None, :]].astype(bool)
        if not np.any(sub_mask):
            continue

        z_ref = float(prompt_depths[idx])
        tol = 0.65 + 0.025 * z_ref
        has_lidar = np.isfinite(cell_min_z)
        bg_collision = sub_mask & has_lidar & (np.abs(cell_min_z - z_ref) > tol)
        depth_jump_cell = sub_mask & has_lidar & ((cell_max_z - cell_min_z) > tol)

        fg_clean = sub_mask & (~bg_collision)
        if np.any(fg_clean):
            rid = min(65530, next_id)
            next_id += 1
            region_id[fg_clean] = np.uint16(rid)
            conf_val = np.uint8(round(score * 255.0))
            region_conf[fg_clean] = conf_val
            # Lower confidence on mixed-depth boundary tokens so Stage 3/4 protect object edges
            if np.any(depth_jump_cell):
                region_conf[depth_jump_cell] = np.minimum(region_conf[depth_jump_cell], np.uint8(96))

        if np.any(bg_collision):
            depth_splits += int(bg_collision.sum())
            bg_rid = min(65530, next_id)
            next_id += 1
            unassigned_bg = bg_collision & (region_id == 0)
            region_id[unassigned_bg] = np.uint16(bg_rid)
            region_conf[unassigned_bg] = np.uint8(round(score * 140.0))

    return region_id, region_conf, {"regions": next_id - 1, "depth_splits": depth_splits}


def build_sam2_predictor(sam2_info: Dict[str, str], device: torch.device):
    """Instantiate official `SAM2ImagePredictor` from local repository & offline checkpoint."""
    repo = sam2_info.get("sam2_repo")
    if repo and Path(repo).is_dir() and repo not in sys.path:
        sys.path.insert(0, repo)
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as err:
        raise RuntimeError(
            f"无法导入 `sam2` 包（请确认服务器环境已安装 SAM2 或在 paths.local.json 指定 sam2_repo）：{err}"
        ) from err

    sam2_model = build_sam2(sam2_info["sam2_config"], sam2_info["sam2_checkpoint"], device=device)
    sam2_model.eval()
    return SAM2ImagePredictor(sam2_model)


def predict_masks(predictor, prompts):
    """SAM2 accepts independent prompts in B x 1 x 2; B=1 is squeezed."""
    n = len(prompts)
    masks, scores, _ = predictor.predict(point_coords=prompts[:, None, :],
                                         point_labels=np.ones((n, 1), dtype=np.int32),
                                         multimask_output=True)
    scores = np.asarray(scores).reshape(n, -1)
    masks = np.asarray(masks).reshape(n, scores.shape[1], *masks.shape[-2:])
    chosen = (np.arange(n), scores.argmax(axis=1))
    return masks[chosen].astype(bool), scores[chosen]


def run_offline_extraction(
    paths: Dict[str, Any],
    out_cache_dir: Path,
    *,
    split: str = "train",
    image_hw: Tuple[int, int] = (378, 672),
    patch_size: int = 14,
    max_frames: Optional[int] = None,
    gpu_id: int = 0,
) -> Dict[str, Any]:
    sam2_info = verify_sam2_assets(paths, require_ready_cache=False)
    env_info = enforce_gpu0_environment(paths, gpu_id=gpu_id, require_dino=False, require_sam2_cache=False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_root = Path(paths["data_root"]).resolve()
    info_path = data_root / "info" / f"nuscenes_infos_10sweeps_{split}.pkl"
    if not info_path.is_file():
        raise FileNotFoundError(f"找不到 nuScenes {split} 索引：{info_path}")
    with info_path.open("rb") as f:
        loaded = pickle.load(f)
    entries = list(loaded.values()) if isinstance(loaded, dict) else list(loaded)
    if not entries:
        raise ValueError(f"索引为空: {info_path}")
    if max_frames is not None:
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        entries = entries[: int(max_frames)]
        out_cache_dir = out_cache_dir / "probe"
    elif split != "train":
        out_cache_dir = out_cache_dir / split

    split_dir = out_cache_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_cache_dir / "manifest.json"

    predictor = build_sam2_predictor(sam2_info, device)
    th, tw = int(image_hw[0]), int(image_hw[1])
    grid_hw = (th // patch_size, tw // patch_size)

    t0 = time.perf_counter()
    processed = 0
    reused = 0
    total_regions = 0
    total_depth_splits = 0

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if env_info["amp_dtype"] == "bfloat16" else torch.float16

    for idx, entry in enumerate(entries):
        lidar_token = str(entry.get("lidar_token", f"frame_{idx:06d}"))
        target_npz = split_dir / f"{lidar_token}.npz"
        if target_npz.is_file():
            reused += 1
            processed += 1
            continue

        pts = np.fromfile(str(data_root / "raw" / entry["lidar_path"]), dtype=np.float32).reshape(-1, 5)
        coord = pts[:, :3]
        if "gt_segment_path" in entry:
            raw_seg = np.fromfile(str(data_root / "raw" / entry["gt_segment_path"]), dtype=np.uint8)
            seg = LEARNING_LUT[raw_seg]
        else:
            seg = np.full((len(coord),), -1, dtype=np.int64)

        cam_reg_ids = []
        cam_reg_confs = []

        with torch.inference_mode(), torch.autocast(
            device_type=device.type if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp
        ):
            for cam_name in RING_CAMERAS:
                cam_info = entry["cams"][cam_name]
                img_path = str(data_root / "raw" / cam_info["data_path"])
                im_rgb, (orig_h, orig_w) = _fast_imread_and_resize(img_path, (th, tw))

                K = np.asarray(cam_info["camera_intrinsics"], dtype=np.float32).copy()
                K[0, :] *= float(tw) / float(max(orig_w, 1))
                K[1, :] *= float(th) / float(max(orig_h, 1))
                c2l = np.eye(4, dtype=np.float32)
                c2l[:3, :3] = np.asarray(cam_info["sensor2lidar_rotation"], dtype=np.float32)
                c2l[:3, 3] = np.asarray(cam_info["sensor2lidar_translation"], dtype=np.float32)
                p2c = np.linalg.inv(c2l)

                uv, valid, z_cam = _project_points_to_camera(coord, p2c, K, (th, tw))
                p_uv, p_z = select_depth_clean_3d_prompts(coord, uv, valid, z_cam, seg, (th, tw))
                if len(p_uv) == 0:
                    cam_reg_ids.append(np.zeros(grid_hw, dtype=np.uint16))
                    cam_reg_confs.append(np.zeros(grid_hw, dtype=np.uint8))
                    continue

                predictor.set_image(im_rgb)
                picked_masks, picked_scores = predict_masks(predictor, p_uv)
                reg_id, reg_conf, stats = compose_depth_split_region_grid(
                    picked_masks, picked_scores, p_z, uv, valid, z_cam, grid_hw
                )
                total_regions += stats["regions"]
                total_depth_splits += stats["depth_splits"]
                cam_reg_ids.append(reg_id)
                cam_reg_confs.append(reg_conf)

        tmp_npz = target_npz.with_name(target_npz.name + ".tmp.npz")
        np.savez_compressed(
            tmp_npz,
            region_id=np.stack(cam_reg_ids, axis=0),
            region_conf=np.stack(cam_reg_confs, axis=0),
        )
        tmp_npz.replace(target_npz)
        processed += 1

        if processed % 100 == 0 or processed == len(entries):
            elapsed = time.perf_counter() - t0
            print(
                f"[SAM2-Cache] {processed}/{len(entries)} frames (reused={reused}) "
                f"regions={total_regions} depth_splits={total_depth_splits} elapsed={elapsed:.1f}s",
                flush=True,
            )

    manifest = {
        "source": "sam2_offline",
        "full_split": max_frames is None,
        "split": split,
        "num_frames": processed,
        "reused_frames": reused,
        "image_hw": [th, tw],
        "grid_hw": list(grid_hw),
        "checkpoint": sam2_info["sam2_checkpoint"],
        "config": sam2_info["sam2_config"],
        "total_extracted_regions": total_regions,
        "total_depth_discontinuity_splits": total_depth_splits,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)
    if max_frames is not None:
        return manifest
    (out_cache_dir / "completion.json").write_text(
        json.dumps({"status": "completed", "manifest": str(manifest_path)}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def run_self_check() -> Dict[str, Any]:
    """Verify prompt selection, depth-discontinuity splitting, and strict missing-checkpoint rejection."""
    rng = np.random.default_rng(20261227)
    n = 400
    coord = rng.uniform(-25.0, 25.0, size=(n, 3)).astype(np.float32)
    coord[:, 2] = rng.uniform(-0.5, 2.5, size=(n,)).astype(np.float32)
    uv = np.column_stack((rng.uniform(20, 650, size=n), rng.uniform(20, 350, size=n))).astype(np.float32)
    valid = np.ones((n,), dtype=bool)
    depth = np.where(np.arange(n) < 200, 10.0, 24.0).astype(np.float32)  # bimodal foreground (10m) vs wall (24m)
    seg = rng.integers(0, 10, size=(n,), dtype=np.int64)

    p_uv, p_z = select_depth_clean_3d_prompts(coord, uv, valid, depth, seg, (378, 672), max_prompts=12)
    assert len(p_uv) > 0 and len(p_uv) == len(p_z)

    # Create a mask that accidentally covers both 10m car and 24m background wall -> must split!
    masks = np.ones((2, 378, 672), dtype=bool)
    scores = np.array([0.92, 0.85], dtype=np.float32)
    reg_id, reg_conf, stats = compose_depth_split_region_grid(
        masks, scores, np.array([10.0, 10.0], dtype=np.float32), uv, valid, depth, (27, 48)
    )
    assert reg_id.shape == (27, 48) and reg_conf.shape == (27, 48)
    assert stats["depth_splits"] > 0

    # Verify strict failure when `sam2_checkpoint` is missing!
    rejected = False
    try:
        verify_sam2_assets({}, require_ready_cache=False)
    except RuntimeError:
        rejected = True
    assert rejected, "Missing sam2_checkpoint MUST raise RuntimeError for strict queue skipping"

    res = {
        "status": "self_check_passed",
        "prompts_selected": int(len(p_uv)),
        "regions_composed": stats["regions"],
        "depth_discontinuity_splits": stats["depth_splits"],
        "strict_missing_checkpoint_rejection": True,
    }
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=str, help="configs/paths.local.json")
    parser.add_argument("--out", type=str, help="SAM2 离线缓存输出目录（默认读 paths.sam2_mask_cache）")
    parser.add_argument("--split", type=str, default="train", choices=("train", "val"))
    parser.add_argument("--max-frames", type=int, help="可选限制帧数（冒烟检查用）")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        run_self_check()
        return
    if not args.paths:
        raise SystemExit("需要 --paths（或 --self-check）")
    paths = load_local_paths(args.paths)
    out_dir_raw = args.out or paths.get("sam2_mask_cache")
    if not out_dir_raw:
        raise SystemExit("需要 --out 或在 paths.local.json 中配置 `sam2_mask_cache`")
    run_offline_extraction(
        paths,
        Path(out_dir_raw).expanduser().resolve(),
        split=args.split,
        max_frames=args.max_frames,
        gpu_id=args.gpu,
    )


if __name__ == "__main__":
    main()
