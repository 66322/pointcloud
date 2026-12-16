"""M1 训练入口：读本目录配置 → 构建后端 → 装 M1 → 训练 → 存权重与回执。

    # 本机链路验证（CPU、无数据）
    python experiments/appearance_consistency_under_blur/train.py \
        --config experiments/appearance_consistency_under_blur/configs/m1_6ep.json \
        --backend mock --steps 3 --out runs/_m1_smoke

    # 服务器真实训练（三臂分别跑）
    python experiments/appearance_consistency_under_blur/train.py --config .../m1_6ep.json \
        --paths configs/paths.local.json --backend upstream --arm redesign_blur_consistency --out runs/m1_*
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
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths")
    parser.add_argument("--backend", choices=("mock", "upstream"), default="mock")
    parser.add_argument("--arm", choices=m1.ARMS)
    parser.add_argument("--steps", type=int, help="只跑这么多步（冒烟）")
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
        batches = None
        steps = args.steps or config["epochs"] * (len(dataset) // config["batch_size"])
        if torch.cuda.is_available():
            network = network.cuda(int(args.gpu))
        if batches is None:
            raise SystemExit("upstream 后端的 DataLoader 构造必须在服务器侧完成（见 README）")

    m1.install(network, api, arm, point_validity=rt.point_validity,
               blur_probability=config["blur_probability"],
               weight=config["consistency_weight"], seed=seed)
    stats = rt.train_steps(network, batches, config, steps)

    torch.save({"model": network.state_dict(), "config": config, "arm": arm,
                "token_residual": "lab_token_residual" in network._modules}, output / "checkpoint.pth")
    receipt = {
        "experiment": "appearance_consistency_under_blur",
        "arm": arm,
        "backend": args.backend,
        "seed": seed,
        "steps": steps,
        "config": config,
        **stats,
        "loss_first": stats["losses"][0] if stats["losses"] else None,
        "loss_last": stats["losses"][-1] if stats["losses"] else None,
    }
    rt.write_json(output / "receipt.json", receipt)
    print(f"{arm}: {steps} 步，loss {receipt['loss_first']:.6f} → {receipt['loss_last']:.6f}，"
          f"变更参数 {stats['changed_parameters']} 个，新增参数 {len(stats['added_parameters'])} 个")
    if stats["extra_losses"]:
        print(f"  额外损失（一致性）: {stats['extra_losses'][-1]}")


if __name__ == "__main__":
    main()
