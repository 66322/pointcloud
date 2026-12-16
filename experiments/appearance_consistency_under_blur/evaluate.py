"""M1 评测入口：本实验 checkpoint → 16 类混淆矩阵与逐类 IoU。

    python experiments/appearance_consistency_under_blur/evaluate.py \
        --checkpoint runs/_m1_smoke/checkpoint.pth --backend mock --out runs/_m1_smoke/eval
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(HERE))

import torch

import _runtime as rt
import model as m1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--paths")
    parser.add_argument("--backend", choices=("mock", "upstream"), default="mock")
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.backend != "mock":
        parser.error("upstream evaluation is not implemented here; use the documented real-data evaluation entry")

    state = torch.load(args.checkpoint, map_location="cpu")
    config, arm = state["config"], state["arm"]

    if args.backend == "mock":
        network, api = rt.build_mock(config)
    else:
        if not args.paths:
            parser.error("upstream 后端需要 --paths")
        paths = rt.read_json(ROOT / args.paths)
        network, api, _, _ = rt.build_upstream(paths, config)
        if torch.cuda.is_available():
            network = network.cuda(int(args.gpu))

    m1.install(network, api, arm, point_validity=rt.point_validity,
               blur_probability=config["blur_probability"],
               weight=config["consistency_weight"], seed=config["seed"])
    network.load_state_dict(state["model"])

    batches = rt.mock_batches(config, config["seed"] + 991)
    metrics = rt.evaluate_batches(network, batches, args.batches)
    metrics.update({"backend": "mock", "data_source": "synthetic", "synthetic_data": True, "valid_scientific_result": False})
    metrics.update({"experiment": "appearance_consistency_under_blur", "arm": arm,
                    "checkpoint": str(args.checkpoint), "batches": args.batches,
                    "note": "mock 后端数字只证明链路连通，不是科研结果" if args.backend == "mock" else ""})
    rt.write_json(Path(args.out) / "metrics.json", metrics)
    print(f"{arm}: mIoU={metrics['miou_pct']:.2f} mAcc={metrics['macc_pct']:.2f} "
          f"OA={metrics['oa_pct']:.2f} labelled={metrics['labelled_points']}")


if __name__ == "__main__":
    main()
