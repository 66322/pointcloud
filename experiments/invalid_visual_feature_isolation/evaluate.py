"""F0 无效视觉特征隔离 —— 真实评测入口（nuScenes 完整验证集，三种相机条件）。

条件与协议一致：``clean`` / ``only_front`` / ``none``，完整验证集 **6019 帧**。
评测口径：逐帧 16 类混淆矩阵（忽略 ignore_index），输出 mIoU / mAcc / OA 与逐类 IoU。

用法（服务器）：

    python experiments/invalid_visual_feature_isolation/evaluate.py \\
        --paths configs/paths.local.json --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \\
        --checkpoint runs/f0_valid_isolated/model/model_resume.pth \\
        --treatment valid_isolated --gpu 0 --out runs/f0_valid_isolated/eval
"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch

CLASS_NAMES = ("barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
               "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
               "other_flat", "sidewalk", "terrain", "manmade", "vegetation")
CLASSES = 16


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="model_resume.pth（含 state_dict）")
    parser.add_argument("--treatment", choices=("valid_both", "valid_isolated"), required=True)
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow-subset", action="store_true", help="允许验证帧数少于协议登记值")
    return parser.parse_args()


def confusion(rows):
    """把逐帧 (target, pred) 累加成 16×16 混淆矩阵。"""
    matrix = torch.zeros(CLASSES, CLASSES, dtype=torch.int64)
    for target, pred in rows:
        valid = (target >= 0) & (target < CLASSES)
        if valid.any():
            index = CLASSES * target[valid].long() + pred[valid].long()
            matrix += torch.bincount(index, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    return matrix


def scores(matrix):
    support = matrix.sum(1)
    intersection = matrix.diagonal()
    union = support + matrix.sum(0) - intersection
    iou = torch.where(union > 0, intersection / union.clamp_min(1), torch.zeros(CLASSES))
    accuracy = torch.where(support > 0, intersection / support.clamp_min(1), torch.zeros(CLASSES))
    return {
        "miou_pct": float(100 * iou.mean()),
        "macc_pct": float(100 * accuracy.mean()),
        "oa_pct": float(100 * intersection.sum() / support.sum().clamp_min(1)),
        "labelled_points": int(support.sum()),
        "per_class": {name: {"iou_pct": float(100 * iou[i]), "support": int(support[i])}
                      for i, name in enumerate(CLASS_NAMES) if support[i] > 0},
    }


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    import timm
    from pointcept.engines.defaults import default_config_parser
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, point_collate_fn

    import pipeline
    import real_model
    import setup

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = json.loads(Path(args.paths).read_text(encoding="utf-8"))
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    conditions = args.conditions or protocol["tests"]

    overrides = {"weight": paths["weight"], "resume": False, "seed": protocol["seed"],
                 "epoch": protocol["epochs"], "wandb_project": None, "evaluate": True,
                 "model.backbone.dinov2_frozen": False}
    cfg = default_config_parser(paths["config"], overrides)
    for split in ("train", "val", "test"):
        cfg.data[split].data_root = paths["data_root"]
    cfg.data.test.test_cfg.aug_transform = [[]]        # 评测用恒等增强（单次前向，非 TTA）
    cfg.hooks = []

    dataset = build_dataset(cfg.data.test)
    frames = len(dataset)
    expected = protocol.get("validation_frames")
    if expected and frames != expected and not args.allow_subset:
        raise SystemExit(f"验证集帧数 {frames} 与协议登记值 {expected} 不一致（确需子集请加 --allow-subset）")
    raw_reader = pipeline.spawn_safe_reader(dataset, dataset.get_data)

    with setup.checkpoint_only_dino_init(timm):
        model = build_model(cfg.model)
    image_module = __import__("pointcept.models.point_transformer_v3.point_transformer_v3m1_image",
                              fromlist=["x"])
    real_model.install(model, image_module, args.treatment)
    image_module.assign_image_feat = pipeline.ValidityAssignment(model.backbone,
                                                                 image_module.assign_image_feat)
    pipeline.install_forward(model.backbone, image_module, args.treatment)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state["state_dict"].items()},
                          strict=True)
    model.cuda().eval()

    report = {"treatment": args.treatment, "checkpoint": str(args.checkpoint),
              "frames": frames, "protocol": protocol, "conditions": {}}
    for condition in conditions:
        dataset.get_data = pipeline.NamedCameraReader(dataset, raw_reader, condition)
        loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                                             pin_memory=True, collate_fn=point_collate_fn)
        rows = []
        with torch.no_grad(), torch.autocast("cuda", enabled=cfg.enable_amp):
            for batch in loader:
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        batch[key] = value.cuda(non_blocking=True)
                logits = model(batch)["seg_logits"]
                rows.append((batch["segment"].reshape(-1).cpu(), logits.argmax(-1).reshape(-1).cpu()))
        matrix = confusion(rows)
        report["conditions"][condition] = {"frames": len(rows), **scores(matrix)}
        print(f"[{args.treatment}/{condition}] frames={len(rows)} "
              f"mIoU={report['conditions'][condition]['miou_pct']:.2f} "
              f"mAcc={report['conditions'][condition]['macc_pct']:.2f} "
              f"OA={report['conditions'][condition]['oa_pct']:.2f}")

    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    print(f"已写入 {output / 'summary.json'}")


if __name__ == "__main__":
    main()
