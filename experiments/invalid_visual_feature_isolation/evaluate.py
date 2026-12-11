"""F0 无效视觉特征隔离 —— 真实评测入口（DITR 测试片段 + 原始点级指标 + 几何分层）。

口径（对齐原版 `calibration.original_point_scores` / `het_coverage.Coverage`）：

- 测试帧带 ``fragment_list``：逐片段前向，用片段 ``index`` 把概率累加回帧，按总质量归一化。
- 带 ``origin_segment``/``inverse`` 时指标必须还原到**原始点**再计算。
- 标签只允许 0..15 与 -1/255，异常类别直接报错（不静默丢弃）。
- 分层评测：可见/盲区、相机数、距离、密度、语义边界（定义见 ``strata.py``）。
  F0 管线没有逐点相机深度，depth_jump 与传播前后对照不实现（输出中注明）。
- scene confusions：帧名是 lidar_token，需经 info 文件映射 lidar_token→sample_token→scene_token。
- 评测组别默认取检查点记录值，避免用同一参数结构但不同计算方式的权重误评。

用法（服务器）：

    python experiments/invalid_visual_feature_isolation/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \\
        --train-out runs/f0_valid_isolated --gpu 0 --out runs/f0_valid_isolated/eval \\
        --gpu 0 --out runs/f0_valid_isolated/eval
"""
import argparse
import json
import os
import pickle
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch

import strata

CLASS_NAMES = ("barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
               "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
               "other_flat", "sidewalk", "terrain", "manmade", "vegetation")
CLASSES = 16

_STATUS_DIR = None       # main() 里在 chdir 之前解析好的绝对输出目录


def absolute_path(path):
    """相对路径以**调用者当前目录**为准解析；必须在 os.chdir(ditr_root) 之前调用。"""
    path = Path(path).expanduser()
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", help="默认 <out>/model/model_best.pth（旧运行可显式给 model_resume.pth）")
    parser.add_argument("--treatment", choices=("valid_both", "valid_isolated"),
                        help="默认取检查点记录值；显式给出时必须与之一致")
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--train-out",
                        help="训练输出目录；默认检查点为 <train-out>/model/model_best.pth")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--no-scene-confusions", action="store_true")
    return parser.parse_args()


def resolve_treatment(state, override=None):
    """评测组别以检查点记录为准；显式 override 必须与之一致。"""
    recorded = (state.get("lab") or {}).get("treatment")
    if recorded not in {"valid_both", "valid_isolated"}:
        raise SystemExit("检查点未记录有效组别（lab.treatment），无法判断该用哪种计算方式")
    if override and override != recorded:
        raise SystemExit(f"--treatment {override} 与检查点记录的 {recorded} 不一致")
    return recorded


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
    """逐片段前向 -> 概率累加回帧 -> 还原原始点。

    返回 ``(概率, 标签, 变换点概率, 变换点标签)``；后两项供几何分层使用。
    """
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
    transformed_probabilities = probabilities
    transformed_labels = strata.check_labels(np.asarray(labels).reshape(-1))
    if "origin_segment" in frame:
        labels = frame["origin_segment"]
        inverse = np.asarray(frame["inverse"])
        if (inverse.shape != (len(labels),) or not np.issubdtype(inverse.dtype, np.integer)
                or (inverse < 0).any() or (inverse >= len(probabilities)).any()):
            raise ValueError(f"原始点 inverse 映射非法：{frame.get('name')}")
        probabilities = probabilities[inverse]
    labels = strata.check_labels(np.asarray(labels).reshape(-1))
    if len(labels) != len(probabilities):
        raise ValueError(f"原始点标签与概率数量不一致：{frame.get('name')}")
    return probabilities, labels, transformed_probabilities, transformed_labels


def validation_miou(model, dataset, device):
    """训练期验证（clean 条件）：逐片段累加 -> 原始点还原 -> 16 类指标。

    与正式评测同一口径，只是不做相机条件与分层，用于选最佳权重。
    """
    model.eval()
    matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    with torch.inference_mode():
        for index in range(len(dataset)):
            probabilities, labels, _, _ = frame_probabilities(model, dataset[index], device)
            predicted = probabilities.argmax(-1).cpu().numpy()
            keep = (labels >= 0) & (labels < CLASSES)
            matrix += np.bincount(CLASSES * labels[keep] + predicted[keep],
                                  minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    return {"frames": len(dataset), **scores(matrix)}


def transformed_coords(frame):
    """把各片段的坐标按 index 还原成帧级（变换点）坐标，供分层使用。"""
    coords = np.zeros((len(frame["segment"]), 3), dtype=np.float64)
    for fragment in frame["fragment_list"]:
        index = np.asarray(fragment["index"], dtype=np.int64).reshape(-1)
        coords[index] = np.asarray(fragment["coord"], dtype=np.float64).reshape(-1, 3)
    return coords


def frame_scene_map(paths, frame_names):
    """lidar_token -> scene_token：经 info 文件取 sample_token，再由 sample.json 取 scene_token。"""
    with Path(paths["info"]).open("rb") as stream:
        infos = pickle.load(stream)
    rows = infos.values() if isinstance(infos, dict) else infos
    lidar_to_sample = {str(row["lidar_token"]): str(row["token"]) for row in rows}
    source = paths.get("nuscenes_samples") or str(
        Path(paths["data_root"]) / "v1.0-trainval/sample.json")
    samples = json.loads(Path(source).read_text(encoding="utf-8"))
    sample_to_scene = {str(row["token"]): str(row["scene_token"]) for row in samples}
    mapping = {}
    for name in frame_names:
        name = str(name)
        sample = lidar_to_sample.get(name)
        if sample is None:
            raise ValueError(f"info 文件里找不到该 lidar_token：{name}")
        scene = sample_to_scene.get(sample)
        if scene is None:
            raise ValueError(f"sample.json 里找不到 sample_token：{sample}")
        mapping[name] = scene
    return mapping


def main():
    global _STATUS_DIR
    args = parse_args()
    # 输出目录在 chdir 之前解析成绝对路径；异常状态也写同一个目录
    _STATUS_DIR = absolute_path(args.out)
    _STATUS_DIR.mkdir(parents=True, exist_ok=True)
    status_path = _STATUS_DIR / "status.json"
    status_path.write_text(json.dumps({"status": "running", "gpu": args.gpu},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    try:
        treatment = _main(args, _STATUS_DIR)
    except BaseException as error:
        status_path.write_text(json.dumps(
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise
    status_path.write_text(json.dumps({"status": "completed", "treatment": treatment},
                                      ensure_ascii=False) + "\n", encoding="utf-8")


def _main(args, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = json.loads(Path(args.paths).read_text(encoding="utf-8"))
    # 外部输入路径同样在 chdir 之前解析
    if args.checkpoint:
        checkpoint_path = absolute_path(args.checkpoint)
    else:
        if not args.train_out:
            raise SystemExit("需要 --train-out（训练目录）或显式 --checkpoint")
        checkpoint_path = absolute_path(args.train_out) / "model/model_best.pth"
    if not checkpoint_path.is_file():
        raise SystemExit(f"找不到检查点：{checkpoint_path}（新策略评测读取 model_best.pth）")
    for key in ("config", "weight", "data_root", "ditr_root", "hf_cache", "info", "nuscenes_samples"):
        if key in paths and isinstance(paths[key], str) and paths[key]:
            paths[key] = str(Path(paths[key]).resolve())

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    treatment = resolve_treatment(state, args.treatment)
    conditions = args.conditions or protocol["tests"]

    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    import timm
    from pointcept.engines.defaults import default_config_parser, default_setup
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset
    from pointcept.utils.env import set_seed

    import pipeline
    import real_model
    import setup

    overrides = {"save_path": str(output), "weight": paths["weight"], "resume": False,
                 "seed": protocol["seed"],
                 "epoch": protocol["epochs"], "wandb_project": None, "evaluate": True,
                 "model.backbone.dinov2_frozen": False}
    cfg = default_config_parser(paths["config"], overrides)
    for split in ("train", "val", "test"):
        cfg.data[split].data_root = paths["data_root"]
    cfg.data.test.test_cfg.aug_transform = [[]]        # 单次恒等增强（非 TTA）
    cfg.hooks = []
    cfg = default_setup(cfg)                           # 与原版评测一致：建 logger 等
    set_seed(protocol["seed"])                         # 评测随机种子与协议一致
    cfg.dump(str(output / "eval_config.py"))           # 留档实际生效的评测配置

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
    scenes = frame_scene_map(paths, [str(frame["name"]) for frame in dataset.data_list]) if use_scenes else {}

    report = {"treatment": treatment, "checkpoint": str(checkpoint_path), "frames": frames,
              "protocol": protocol, "conditions": {},
              "point_level": "fragment_index_accumulation_then_origin_inverse",
              "strata": "visible/invisible, cam_0/1/multi, dist_0_15/15_35/35_plus, "
                        "density_sparse/medium/dense, boundary/interior",
              "strata_not_implemented": ["depth_jump", "pre/post-propagation comparison"]}
    for condition in conditions:
        dataset.get_data = pipeline.NamedCameraReader(dataset, raw_reader, condition)
        matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
        strata_matrices, scene_matrices = {}, {}
        with torch.inference_mode():
            for index in range(frames):
                frame = dataset[index]
                probabilities, labels, transformed, transformed_labels = frame_probabilities(
                    model, frame, device)
                predicted = probabilities.argmax(-1).cpu().numpy()
                matrix += np.bincount(CLASSES * labels[(labels >= 0) & (labels < CLASSES)]
                                      + predicted[(labels >= 0) & (labels < CLASSES)],
                                      minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
                masks = strata.compute_strata(transformed_coords(frame),
                                              np.asarray(frame["image_mask"], dtype=bool),
                                              transformed_labels)
                strata.accumulate(strata_matrices, masks,
                                  transformed.argmax(-1).cpu().numpy(), transformed_labels)
                if use_scenes:
                    scene = scenes[str(frame["name"])]
                    scene_matrix = scene_matrices.setdefault(
                        scene, np.zeros((CLASSES, CLASSES), dtype=np.int64))
                    keep = (labels >= 0) & (labels < CLASSES)
                    scene_matrix += np.bincount(CLASSES * labels[keep] + predicted[keep],
                                                minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
        entry = {"frames": frames, **scores(matrix)}
        entry["strata"] = {name: scores(matrix_) for name, matrix_ in sorted(strata_matrices.items())}
        if scene_matrices:
            entry["scenes"] = len(scene_matrices)
            entry["scene_confusions"] = {scene: matrix_.ravel().tolist()
                                         for scene, matrix_ in sorted(scene_matrices.items())}
        report["conditions"][condition] = entry
        blind = entry["strata"].get("invisible", {}).get("miou_pct")
        print(f"[{treatment}/{condition}] frames={frames} mIoU={entry['miou_pct']:.2f} "
              f"mAcc={entry['macc_pct']:.2f} OA={entry['oa_pct']:.2f} "
              f"invisible_mIoU={blind if blind is None else round(blind, 2)}")

    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    print(f"已写入 {output / 'summary.json'}")
    return treatment


if __name__ == "__main__":
    main()
