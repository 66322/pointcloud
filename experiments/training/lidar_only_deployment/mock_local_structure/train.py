"""P1 训练入口（纯点，无图像）：读本目录配置 → 构建后端 → 装局部结构残差 → 训练。

    # 本机链路验证
    python experiments/training/lidar_only_deployment/mock_local_structure/train.py \
        --config experiments/training/lidar_only_deployment/mock_local_structure/configs/p1_10ep.json \
        --backend mock --steps 3 --out runs/_p1_smoke

    # 服务器真实训练（两臂）
    python experiments/training/lidar_only_deployment/mock_local_structure/train.py --config .../p1_10ep.json \
        --paths configs/paths.local.json --backend upstream --arm ptv3_redesign_lss --out runs/p1_lss
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]   # mock 工具区：仓库根在四层之上
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(HERE))

import torch

import _runtime as rt
import model as p1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths")
    parser.add_argument("--backend", choices=("mock", "upstream"), default="mock")
    parser.add_argument("--arm", choices=p1.ARMS)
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

    p1.install(network, api, arm, cell_size=config["cell_size"])
    stats = rt.train_steps(network, batches, config, steps)
    parameters = sum(p.numel() for p in network.lab_local_structure.parameters())

    torch.save({"model": network.state_dict(), "config": config, "arm": arm}, output / "checkpoint.pth")
    receipt = {"experiment": "local_structure_residual", "arm": arm, "backend": args.backend,
               "seed": seed, "steps": steps, "config": config, **stats,
               "local_structure_parameters": parameters,
               "loss_first": stats["losses"][0] if stats["losses"] else None,
               "loss_last": stats["losses"][-1] if stats["losses"] else None}
    rt.write_json(output / "receipt.json", receipt)
    print(f"{arm}: {steps} 步，loss {receipt['loss_first']:.6f} → {receipt['loss_last']:.6f}，"
          f"局部结构参数 {parameters} 个，变更参数 {stats['changed_parameters']} 个")


if __name__ == "__main__":
    main()
