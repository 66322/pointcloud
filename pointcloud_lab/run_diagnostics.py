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
        overall += confusion(pred, lbl)
        for k, mask in masks.items():
            confusions[k] += confusion(pred[mask], lbl[mask])
        if lidar_pred_dir:
            lidar = np.load(Path(lidar_pred_dir) / f"{tok}_pred.npy", allow_pickle=False)
            confusion(lidar, lbl)  # Verify the two runs use identical original point indexing and train IDs.
            evidence = fusion_oracle_and_intervention_stats(lidar, pred, lbl, masks)
            if "overall" in evidence:
                for key, raw in {"overall": evidence["overall"], **evidence["strata"]}.items():
                    quadrants[key].update({name: value for name, value in raw.items() if isinstance(value, int)})
    report = {"stratified": summarize_strata(overall, confusions), "frames": len(infos)}
    if lidar_pred_dir:
        for summary in quadrants.values():
            denominator = summary["count"]
            wrong = summary["positive_fusion_cr_rec"] + summary["both_wrong"]
            summary["cr_pct"] = 100 * summary["negative_fusion_cr"] / denominator if denominator else None
            summary["cr_rec_pct"] = 100 * summary["positive_fusion_cr_rec"] / denominator if denominator else None
            summary["recovery_given_lidar_wrong_pct"] = 100 * summary["positive_fusion_cr_rec"] / wrong if wrong else None
        report["oracle"] = {"overall": dict(quadrants.pop("overall", {})),
                            "strata": {name: dict(values) for name, values in quadrants.items()}}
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
