"""VINO 在线视觉残差 训练入口（本目录自有，经 experiments/_runtime 的循环）。"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(HERE))

import torch

import _runtime as rt
import model as vino


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths")
    parser.add_argument("--backend", choices=("mock", "upstream"), default="mock")
    parser.add_argument("--arm", choices=vino.ARMS)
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
        raise SystemExit("upstream 后端需要真实 VINO 权重与 GPU（见 README）")

    vino.install(network, api, arm, size=config["image_size"], views=config["cameras"],
                 num_features=config["visual_features"])
    stats = rt.train_steps(network, batches, config, steps)
    parameters = (sum(p.numel() for p in network.lab_vino.project.parameters())
                  if hasattr(network, "lab_vino") else 0)
    torch.save({"model": network.state_dict(), "config": config, "arm": arm}, output / "checkpoint.pth")
    receipt = {"experiment": "vino_online_residual", "arm": arm, "backend": args.backend,
               "seed": seed, "steps": steps, "config": config, **stats,
               "projection_parameters": parameters,
               "loss_first": stats["losses"][0] if stats["losses"] else None,
               "loss_last": stats["losses"][-1] if stats["losses"] else None}
    rt.write_json(output / "receipt.json", receipt)
    print(f"{arm}: {steps} 步，loss {receipt['loss_first']:.6f} → {receipt['loss_last']:.6f}，"
          f"投影参数 {parameters} 个")


if __name__ == "__main__":
    main()
