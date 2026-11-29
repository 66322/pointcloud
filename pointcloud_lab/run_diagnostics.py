"""Executable CLI for Phase 4 shared diagnostics (EXP-D0 stratified & oracle, D3 ECE, D4 coverage)."""
import argparse
from pathlib import Path

import numpy as np

from .common import load_infos, resolve_raw, select_infos, write_json
from .diagnostics_suite import (
    compute_ece_nll,
    compute_strata_masks,
    fusion_oracle_and_intervention_stats,
    stratified_eval,
)
from .metrics import LEARNING_MAP
from .proposal_data import camera_geometry


def run_d0_from_predictions(paths, tokens, pred_dir, out_json, lidar_pred_dir=None):
    """Evaluate real saved *_pred.npy files with visibility, distance, density, boundary & oracle strata."""
    from PIL import Image

    infos = select_infos(load_infos(paths["info"]), tokens=tokens)
    all_pred, all_lbl, all_lidar = [], [], []
    all_masks = {}
    for info in infos:
        tok = str(info["lidar_token"])
        pred = np.load(Path(pred_dir) / f"{tok}_pred.npy", allow_pickle=False)
        xyz = np.fromfile(resolve_raw(paths["data_root"], info["lidar_path"]), np.float32).reshape(-1, 5)[:, :3]
        raw_lbl = np.fromfile(resolve_raw(paths["data_root"], info["gt_segment_path"]), np.uint8)
        lbl = LEARNING_MAP[raw_lbl]
        first = next(iter(info["cams"].values()))
        with Image.open(resolve_raw(paths["data_root"], first["data_path"])) as im:
            geom = camera_geometry(xyz, info["cams"], im.size[::-1], "clean")
        masks = compute_strata_masks(xyz, geom["image_mask"], depth=geom["lab_depth"], label=lbl)
        all_pred.append(pred)
        all_lbl.append(lbl)
        for k, m in masks.items():
            all_masks.setdefault(k, []).append(m)
        if lidar_pred_dir:
            all_lidar.append(np.load(Path(lidar_pred_dir) / f"{tok}_pred.npy", allow_pickle=False))

    pred_cat = np.concatenate(all_pred)
    lbl_cat = np.concatenate(all_lbl)
    masks_cat = {k: np.concatenate(v) for k, v in all_masks.items()}
    report = {"stratified": stratified_eval(pred_cat, lbl_cat, masks_cat)}
    if lidar_pred_dir:
        report["oracle"] = fusion_oracle_and_intervention_stats(np.concatenate(all_lidar), pred_cat, lbl_cat, masks_cat)
    write_json(out_json, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("d0_stratified", "d3_ece"), required=True)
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
    if args.task == "d0_stratified":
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
