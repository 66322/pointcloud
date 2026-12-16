"""F0 训练入口：读本目录配置 → 构建后端 → 装 F0 → 训练 → 存权重与回执。

与 pointcloud_lab.train 的区别：
  - 配置由**本目录**的 ``configs/*.json`` 决定（epochs/batch_size/seed/max_lr 都是本实验自己的，
    不受全局 Batch 6 / 单种子 20261101 / 两轮的限制）；
  - 方法就是 F0 本身，不经过任何全局方法注册表；
  - 只有"真实依赖"：基线权重（可选 ``--init``）与本实验自己的 checkpoint。

用法（本机可跑通的是 mock 后端）：
    python experiments/invalid_visual_feature_isolation/train.py \
        --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \
        --backend mock --steps 2 --out runs/_f0_smoke

服务器真实训练：
    python experiments/invalid_visual_feature_isolation/train.py \
        --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \
        --paths configs/paths.local.json --backend upstream --gpu 0 --out runs/f0_<date>
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import torch
import torch.nn.functional as F

import backends
from backends import (mock_loader, read_json, synthetic_batch, trainable_snapshot,
                      write_json)
import model as f0

TREATMENTS = (*f0.TREATMENTS, "plain")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--paths", help="paths.local.json（upstream 后端必填）")
    parser.add_argument("--backend", choices=("mock", "upstream"), default="mock")
    parser.add_argument("--treatment", choices=TREATMENTS)
    parser.add_argument("--steps", type=int, help="只跑这么多步（冒烟用）；默认按 epochs × 全量")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--init", help="初始权重（真实依赖：从这里热启动）")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config = read_json(args.config)
    treatment = args.treatment or config["treatment"]
    seed = args.seed if args.seed is not None else config["seed"]
    torch.manual_seed(seed)

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    # ---- 构建后端（mock 本机可跑；upstream 需要服务器上的固定 DITR 源码与数据）
    if args.backend == "mock":
        network, api = backends.build_mock(config)
        batches = mock_loader(config, seed)
        steps_per_epoch = config.get("mock_steps_per_epoch", 8)
        total_steps = args.steps or steps_per_epoch * config["epochs"]
    else:
        if not args.paths:
            parser.error("upstream 后端需要 --paths")
        paths = read_json(ROOT / args.paths if not Path(args.paths).is_absolute() else args.paths)
        network, api, cfg, dataset = backends.build_upstream(paths, config)
        network = network.cuda(int(args.gpu)) if torch.cuda.is_available() else network
        batches = None
        steps_per_epoch = len(dataset) // config["batch_size"]
        total_steps = args.steps or steps_per_epoch * config["epochs"]

    if args.init:
        state = torch.load(args.init, map_location="cpu")
        network.load_state_dict(state.get("model", state), strict=False)
        print(f"已从 {args.init} 热启动（strict=False，缺键=本实验新增模块）")

    if treatment != "plain":
        f0.install(network, api, treatment)
    else:
        print("treatment=plain：不装 F0，作为纯基线")

    before = trainable_snapshot(network)
    network.train()
    optimizer = torch.optim.AdamW([p for p in network.parameters() if p.requires_grad],
                                  lr=config["max_lr"])
    losses, first_batch = [], None
    for step in range(total_steps):
        data = next(batches) if args.backend == "mock" else None
        if data is None:
            raise SystemExit("upstream 后端的批次构造需要真实数据加载器；请用服务器入口运行")
        if first_batch is None:
            first_batch = {key: (list(value.shape) if torch.is_tensor(value) else value)
                           for key, value in data.items()}
        logits = network(data)["seg_logits"]
        targets = data["segment"]
        valid = targets >= 0
        loss = (F.cross_entropy(logits[valid].float(), targets[valid])
                if valid.any() else logits.float().sum() * 0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step == 0 or step + 1 == total_steps:
            print(f"step {step + 1}/{total_steps} loss={losses[-1]:.6f}")

    # ---- 证明"机制真的参与计算"：统计被 F0 改变的可训练参数
    after = trainable_snapshot(network)
    changed = sum(1 for name, value in before.items()
                  if name in after and not torch.equal(value, after[name]))
    added = sorted(set(after) - set(before))

    torch.save({"model": network.state_dict(), "config": config, "treatment": treatment},
               output / "checkpoint.pth")
    receipt = {
        "experiment": "invalid_visual_feature_isolation",
        "treatment": treatment,
        "backend": args.backend,
        "config": config,
        "seed": seed,
        "steps": total_steps,
        "losses": losses,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "changed_parameters": changed,
        "added_parameters": added,
        "first_batch_shapes": first_batch,
        "device": "cuda" if torch.cuda.is_available() and args.backend == "upstream" else "cpu",
    }
    write_json(output / "receipt.json", receipt)
    print(f"完成：{total_steps} 步，loss {receipt['loss_first']:.6f} → {receipt['loss_last']:.6f}，"
          f"变更参数 {changed} 个，新增参数 {len(added)} 个")
    print(f"权重 {output / 'checkpoint.pth'}，回执 {output / 'receipt.json'}")


if __name__ == "__main__":
    main()
