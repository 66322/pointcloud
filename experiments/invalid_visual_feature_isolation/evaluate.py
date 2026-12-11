"""F0 无效视觉特征隔离 —— 真实评测入口（DITR 测试片段 + 原始点级指标）。

关键点（与原版 `calibration.original_point_scores` 同口径）：

- DITR 的测试帧带 ``fragment_list``；必须**逐片段**前向，用片段里的 ``index`` 把概率累加回帧。
- 概率按总质量归一化，覆盖不全即报错（不能静默跳过点）。
- 若帧带 ``origin_segment`` / ``inverse``，指标必须**还原到原始点**再计算。
- 评测条件 ``clean`` / ``only_front`` / ``none``；完整验证集 6019 帧；scene confusions 按协议输出。
- 治疗默认取检查点里记录的治疗，避免用同一参数结构但不同计算方式的权重误评。

用法（服务器）：

    python experiments/invalid_visual_feature_isolation/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \\
        --checkpoint runs/f0_valid_isolated/model/model_resume.pth \\
        --gpu 0 --out runs/f0_valid_isolated/eval
"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch

CLASS_NAMES = ("barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
               "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
               "other_flat", "sidewalk", "terrain", "manmade", "vegetation")
CLASSES = 16
IGNORE = 255


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="model_resume.pth（含 lab.treatment）")
    parser.add_argument("--treatment", choices=("valid_both", "valid_isolated"),
                        help="默认取检查点记录的治疗；显式给出时必须与之一致")
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--no-scene-confusions", action="store_true")
    return parser.parse_args()


def scores(matrix):
    support = matrix.sum(1)
    intersection = matrix.diagonal()
    union = support + matrix.sum(0) - intersection
    iou = np.where(union > 0, intersection / np.maximum(union, 1), 0.0)
    accuracy = np.where(support > 0, intersection / np.maximum(support, 1), 0.0)
    return {
        "miou_pct": float(100 * iou.mean()),
        "macc_pct": float(100 * accuracy.mean()),
        "oa_pct": float(100 * intersection.sum() / max(int(support.sum()), 1)),
        "labelled_points": int(support.sum()),
        "per_class": {name: {"iou_pct": float(100 * iou[i]), "support": int(support[i])}
                      for i, name in enumerate(CLASS_NAMES) if support[i] > 0},
    }


def frame_probabilities(model, frame, device, classes=CLASSES):
    """逐片段前向 -> 概率累加回帧 -> 还原原始点（原版 original_point_scores 口径）。"""
    from pointcept.datasets.utils import collate_fn

    labels = frame["segment"]
    probabilities = torch.zeros((len(labels), classes), device=device)
    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"测试帧缺少 fragment_list：{frame.get('name')}")
    for fragment in fragments:
        collated = collate_fn([fragment])
        data = {key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value)
                for key, value in collated.items()}
        logits = model(data)["seg_logits"].float()
        probabilities.index_add_(0, data["index"].long(), logits.softmax(-1))
    masses = probabilities.sum(-1, keepdim=True)
    if not bool(masses.gt(0).all()):
        raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
    probabilities = probabilities / masses
    if "origin_segment" in frame:
        labels = frame["origin_segment"]
        inverse = np.asarray(frame["inverse"])
        if (inverse.shape != (len(labels),) or not np.issubdtype(inverse.dtype, np.integer)
                or (inverse < 0).any() or (inverse >= len(probabilities)).any()):
            raise ValueError(f"原始点 inverse 映射非法：{frame.get('name')}")
        probabilities = probabilities[inverse]
    return probabilities, np.asarray(labels, dtype=np.int64).reshape(-1)


def accumulate(matrix, probabilities, labels):
    predicted = probabilities.argmax(-1).cpu().numpy()
    valid = (labels >= 0) & (labels < CLASSES) & (labels != IGNORE)
    matrix += np.bincount(CLASSES * labels[valid] + predicted[valid],
                          minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    return matrix


def scene_lookup(paths, infos_tokens):
    """nuScenes token -> scene_token（用于 scene confusions）。"""
    source = paths.get("nuscenes_samples")
    if not source:
        source = str(Path(paths["data_root"]) / "v1.0-trainval/sample.json")
    rows = json.loads(Path(source).read_text(encoding="utf-8"))
    scenes = {row["token"]: row["scene_token"] for row in rows}
    missing = [token for token in infos_tokens if token not in scenes]
    if missing:
        raise ValueError(f"scene confusions 缺少 {len(missing)} 个样本的 scene 映射")
    return scenes


def resolve_treatment(state, override=None):
    """评测治疗以检查点记录为准；显式 override 必须与之一致（防止用不同计算方式的权重误评）。"""
    recorded = (state.get("lab") or {}).get("treatment")
    if recorded not in {"valid_both", "valid_isolated"}:
        raise SystemExit("检查点未记录有效治疗（lab.treatment），无法判断该用哪种计算方式")
    if override and override != recorded:
        raise SystemExit(f"--treatment {override} 与检查点记录的 {recorded} 不一致")
    return recorded


def main():
    try:
        _main()
    except BaseException as error:
        out = Path(parse_args().out).resolve()
        out.mkdir(parents=True, exist_ok=True)
        (out / "status.json").write_text(json.dumps(
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise


def _main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = json.loads(Path(args.paths).read_text(encoding="utf-8"))
    for key in ("config", "weight", "data_root", "ditr_root", "hf_cache"):
        if key in paths and isinstance(paths[key], str) and paths[key]:
            paths[key] = str(Path(paths[key]).resolve())
    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    status_path.write_text(json.dumps({"status": "running", "gpu": args.gpu},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 治疗以检查点为准，避免误评
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    treatment = resolve_treatment(state, args.treatment)
    conditions = args.conditions or protocol["tests"]

    import timm
    from pointcept.engines.defaults import default_config_parser
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset

    import pipeline
    import real_model
    import setup

    overrides = {"weight": paths["weight"], "resume": False, "seed": protocol["seed"],
                 "epoch": protocol["epochs"], "wandb_project": None, "evaluate": True,
                 "model.backbone.dinov2_frozen": False}
    cfg = default_config_parser(paths["config"], overrides)
    for split in ("train", "val", "test"):
        cfg.data[split].data_root = paths["data_root"]
    cfg.data.test.test_cfg.aug_transform = [[]]        # 单次恒等增强（非 TTA）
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
    real_model.install(model, image_module, treatment)
    image_module.assign_image_feat = pipeline.ValidityAssignment(image_module.assign_image_feat,
                                                                 treatment)
    pipeline.install_forward(model.backbone, image_module, treatment)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state["state_dict"].items()},
                          strict=True)
    device = torch.device("cuda")
    model.to(device).eval()

    use_scenes = protocol.get("scene_confusions", False) and not args.no_scene_confusions
    scenes = scene_lookup(paths, [str(frame["name"]) for frame in dataset.data_list]) if use_scenes else {}

    report = {"treatment": treatment, "checkpoint": str(args.checkpoint), "frames": frames,
              "protocol": protocol, "conditions": {},
              "propagation_strata": "not_emitted_by_treatment",
              "point_level": "fragment_index_accumulation_then_origin_inverse"}
    for condition in conditions:
        dataset.get_data = pipeline.NamedCameraReader(dataset, raw_reader, condition)
        matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
        scene_matrices, strata_points = {}, {"direct": 0, "propagated": 0}
        with torch.inference_mode():
            for index in range(frames):
                frame = dataset[index]
                probabilities, labels = frame_probabilities(model, frame, device)
                matrix = accumulate(matrix, probabilities, labels)
                if use_scenes:
                    scene = scenes[str(frame["name"])]
                    scene_matrices.setdefault(scene, np.zeros((CLASSES, CLASSES), dtype=np.int64))
                    scene_matrices[scene] = accumulate(scene_matrices[scene], probabilities, labels)
                if "lab_direct_support" in frame:
                    strata_points["direct"] += int(np.asarray(frame["lab_direct_support"]).sum())
                    strata_points["propagated"] += int(np.asarray(frame["lab_propagated_support"]).sum())
        entry = {"frames": frames, **scores(matrix)}
        if scene_matrices:
            entry["scenes"] = len(scene_matrices)
            entry["scene_confusions"] = {scene: matrix_.ravel().tolist()
                                         for scene, matrix_ in sorted(scene_matrices.items())}
        if strata_points["direct"] or strata_points["propagated"]:
            entry["propagation_strata"] = strata_points
            report["propagation_strata"] = "emitted"
        report["conditions"][condition] = entry
        print(f"[{treatment}/{condition}] frames={frames} mIoU={entry['miou_pct']:.2f} "
              f"mAcc={entry['macc_pct']:.2f} OA={entry['oa_pct']:.2f}")

    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    (output / "status.json").write_text(json.dumps({"status": "completed", "treatment": treatment},
                                                   ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"已写入 {output / 'summary.json'}")


if __name__ == "__main__":
    main()
