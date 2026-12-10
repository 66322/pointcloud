"""B33 有效视觉池化 训练入口：本目录机制 + experiments/_runtime 的训练循环。

    python experiments/decoder/visual_pooling/train.py \
        --config experiments/decoder/visual_pooling/configs/b33_pooling_2ep.json \
        --backend mock --steps 2 --out runs/_b33_smoke
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(HERE))

import torch

import _runtime as rt
import hook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths")
    parser.add_argument("--backend", choices=("mock", "upstream"), default="mock")
    parser.add_argument("--arm", choices=hook.POOL_INTERVENTIONS)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config = rt.read_json(args.config)
    arm = args.arm or config["arm"]
    seed = args.seed if args.seed is not None else config["seed"]
    torch.manual_seed(seed)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    if args.backend == "mock":
        network, api = rt.build_mock(config)
        batches = rt.mock_batches(config, seed)
        steps = args.steps or config.get("mock_steps_per_epoch", 6) * config["epochs"]
    else:
        if not args.paths:
            parser.error("upstream 后端需要 --paths")
        paths = rt.read_json(ROOT / args.paths)
        network, api, cfg, dataset = rt.build_upstream(paths, config)
        if torch.cuda.is_available():
            network = network.cuda(int(args.gpu))
        raise SystemExit("upstream 后端的 DataLoader 需在服务器侧接入（见 README）")

    hook.install(network, api, arm)
    stats = rt.train_steps(network, batches, config, steps)

    torch.save({"model": network.state_dict(), "config": config, "arm": arm}, output / "checkpoint.pth")
    receipt = {"experiment": "b33_visual_pooling", "arm": arm, "backend": args.backend,
               "seed": seed, "steps": steps, "config": config, **stats,
               "loss_first": stats["losses"][0] if stats["losses"] else None,
               "loss_last": stats["losses"][-1] if stats["losses"] else None}
    rt.write_json(output / "receipt.json", receipt)
    print(f"{arm}: {steps} 步，loss {receipt['loss_first']:.6f} → {receipt['loss_last']:.6f}，"
          f"变更参数 {stats['changed_parameters']} 个")


if __name__ == "__main__":
    main()
