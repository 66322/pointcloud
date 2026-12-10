"""F2 训练入口：读配置 → 构建后端 → 装残差头 → 梯度探针 → 训练。

    # 本机链路验证
    python experiments/residual_head_gradient_isolation/train.py \
        --config experiments/residual_head_gradient_isolation/configs/f2_10ep.json \
        --backend mock --steps 2 --out runs/_f2_smoke

    # 服务器真实训练（两臂）
    python experiments/residual_head_gradient_isolation/train.py --config .../f2_10ep.json \
        --paths configs/paths.local.json --backend upstream --arm autonomy_redesign_residual_isolated --out runs/f2_iso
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
import model as f2


def gradient_probe(network, config, seed):
    """量一次梯度：几何分支从"融合 logits"收到多少梯度。两臂应显著不同。"""
    generator = torch.Generator().manual_seed(seed + 17)
    data = rt.synthetic_batch(config, generator)
    output = network(data)
    output["loss"].backward()
    backbone = sum(float(p.grad.norm()) for p in network.backbone.parameters() if p.grad is not None)
    head = sum(float(p.grad.norm()) for p in network.lab_residual_head.parameters()
               if p.grad is not None)
    network.zero_grad(set_to_none=True)

    # 精确判据：只对"可见点的融合 logits"反传
    # joint 臂 -> 几何分支收到梯度 (>0)；isolated 臂 -> 恒为零
    fused = network(data)
    fused["lab_visible_logits"].sum().backward()
    fused_backbone = sum(float(p.grad.norm()) for p in network.backbone.parameters()
                         if p.grad is not None)
    network.zero_grad(set_to_none=True)
    return {"backbone_grad_norm": backbone, "residual_head_grad_norm": head,
            "fused_path_backbone_grad": fused_backbone,
            "visible_points": int(fused["lab_visible_points"].item())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths")
    parser.add_argument("--backend", choices=("mock", "upstream"), default="mock")
    parser.add_argument("--arm", choices=f2.ARMS)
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

    f2.install(network, api, arm, point_validity=rt.point_validity)
    probe = gradient_probe(network, config, seed)
    stats = rt.train_steps(network, batches, config, steps)

    torch.save({"model": network.state_dict(), "config": config, "arm": arm}, output / "checkpoint.pth")
    receipt = {"experiment": "residual_head_gradient_isolation", "arm": arm, "backend": args.backend,
               "seed": seed, "steps": steps, "config": config, **probe, **stats,
               "loss_first": stats["losses"][0] if stats["losses"] else None,
               "loss_last": stats["losses"][-1] if stats["losses"] else None}
    rt.write_json(output / "receipt.json", receipt)
    print(f"{arm}: backbone 梯度范数 {probe['backbone_grad_norm']:.4f}，"
          f"{steps} 步 loss {receipt['loss_first']:.6f} → {receipt['loss_last']:.6f}")


if __name__ == "__main__":
    main()
