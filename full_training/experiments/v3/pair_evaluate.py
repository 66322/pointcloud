"""Replay two completed clean evaluations together and accumulate original-point transitions."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from .data_wiring import configure_evaluation_dataset
from .latency import restore_rng, rng_state
from .pairing import PairAccumulator, verify_pair_against_matrices
from .replay import load_runtime, load_weights
from .reports import atomic_write_json, ingest_eval_summary


def load_side(config, run_dir, paths_file, output, device):
    from experiments.fusion._ditr_base import pipeline, record

    protocol, paths, cfg, model, _ = load_runtime(config, paths_file, output)
    identity = load_weights(model, protocol, run_dir)
    from pointcept.datasets import build_dataset

    cfg.data.test.test_cfg.aug_transform = record.tta_pipelines(protocol, 1)
    dataset = configure_evaluation_dataset(build_dataset(cfg.data.test), protocol, "clean", pipeline=pipeline)
    names = [str(dataset.get_data_name(index)) for index in range(len(dataset))]
    scenes = record.frame_scene_map(paths, names)
    family = protocol["v3"]["family"]
    head = "fused" if family == "point_independent_correction" else "main"
    receipt = ingest_eval_summary(run_dir / "eval/last/tta1/clean" / head / "summary.json")
    if (identity["weight_hash"] != receipt.weight_hash or identity["protocol_hash"] != receipt.protocol_hash
            or identity["run_id"] != receipt.run_id or len(names) != receipt.frames):
        raise RuntimeError("配对回放与正式 clean 评测的身份或帧数不符")
    return {"model": model, "dataset": dataset, "names": names, "scenes": scenes, "head": head,
            "identity": identity, "receipt": receipt, "rng": rng_state(device)}


def read_prediction(side, index, device):
    from experiments.fusion._ditr_base import record

    restore_rng(side["rng"], device)
    dataset = side["dataset"]
    frame = dataset[index]
    reader = dataset.get_data
    if side["head"] == "fused":
        from experiments.fusion.point_independent_correction.evaluate import frame_outputs

        frame.update(original_mask=reader.original[1], original_views=reader.origin_legal_views)
        probability = frame_outputs(side["model"], frame, device, camera_names=reader.camera_names)["fused"]
    else:
        probability = record.frame_probabilities(side["model"], frame, device, with_loss=False)[0]
    prediction = probability.argmax(-1).cpu().numpy()
    side["rng"] = rng_state(device)
    token = side["names"][index]
    return {"data_version": "nuScenes-v1.0-trainval", "scene_token": side["scenes"][token],
            "lidar_frame_token": token, "original_index": reader.origin_index,
            "labels": np.asarray(reader.original[2]).reshape(-1), "raw6": reader.raw6,
            "prediction": prediction, "condition": "clean"}


def run(reference, candidate, paths, output):
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    ref = load_side(*reference, paths, output / "reference_config", device)
    cand = load_side(*candidate, paths, output / "candidate_config", device)
    if ref["names"] != cand["names"] or ref["scenes"] != cand["scenes"] or len(ref["names"]) != 6019:
        raise RuntimeError("配对要求两侧使用完全相同的 6019 帧及场景")
    accumulator = PairAccumulator(max_examples=0)
    with torch.inference_mode():
        for index in range(len(ref["names"])):
            accumulator.add_frame(read_prediction(ref, index, device), read_prediction(cand, index, device))
            if (index + 1) % 100 == 0:
                print(f"[pair] {index + 1}/{len(ref['names'])}", flush=True)
    pair = accumulator.result()
    verify_pair_against_matrices(pair, ref["receipt"].matrix, cand["receipt"].matrix)
    result = {"pair_kind": "candidate_vs_d0", "pair_id": f"{cand['identity']['run_id']}__{ref['identity']['run_id']}",
              "candidate_run_id": cand["identity"]["run_id"], "reference_run_id": ref["identity"]["run_id"],
              "identities": {"candidate": cand["identity"], "reference": ref["identity"]},
              "role": "last", "tta": 1, "condition": "clean", "head": cand["head"],
              "seed": cand["receipt"].seed, "pair": pair}
    atomic_write_json(output / "pair.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, nargs=2, type=Path, metavar=("CONFIG", "RUN_DIR"))
    parser.add_argument("--candidate", required=True, nargs=2, type=Path, metavar=("CONFIG", "RUN_DIR"))
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("V3 配对只使用物理 GPU 0")
    run([path.resolve() for path in args.reference], [path.resolve() for path in args.candidate],
        args.paths.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
