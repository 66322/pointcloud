"""纯 CPU 自检：不读真实数据、不建 DINOv2、不训练（不代替服务器上的真实训练/评测）。

逐项断言（每条都打印 ``[ok]``，失败直接非零退出）：

1. 协议：``configs/rgb_sparse_50ep.json`` 与 ``paths.py`` 常量逐项一致；改坏的协议必须被拒。
2. 稀疏标签：最近正深度、深度并列且类别冲突 → 忽略、同类别并列 → 保留、越界/无标签忽略、
   空图规则、连续坐标保留、原图→输入栅格的坐标映射、计数自洽。
3. 每图平均口径：``pipeline.image_mean_ce`` 是「先按图平均、再按有效图平均」，空图不产生监督。
4. 稀疏 mIoU 手算：``record.accumulate`` + ``record.scores`` 与手算的 IoU/mAcc/OA/TP/FP/FN 一致，
   并区分「有支持类平均」与「16 类等权」两种 mIoU。
5. 回采：``model.sample_at`` 在连续原像素坐标上双线性回采 27×48 粗 logits；粗块中心取值精确，
   与「同一 FOV 的更高分辨率粗 logits」在同一批评测点上给出相同值（分辨率无关）。
6. 翻转同步：``labels.augment_uv`` 后归一化坐标严格取负；翻转两次还原。
7. 冻结审计：构造 + 优化器两次审计通过；人为解冻编码器必须被拒。
8. 接口桩：§4.2 三个变体构造即 ``NotImplementedError`` 并指出由后续包实现。
9. 记录：``epochs.csv`` 字段、TP/FP/FN 由矩阵推出、场景矩阵键与类型。
10. ``--limit`` 必须配 ``--allow-subset``。
11. 训练入口能记录离线缓存配置并进入索引读取（模拟单卡环境，不创建模型）。
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import checkpoint                                            # noqa: E402
import labels as labmod                                      # noqa: E402
import model as modelmod                                     # noqa: E402
import paths as pathmod                                      # noqa: E402
import pipeline                                              # noqa: E402
import record                                                # noqa: E402
import setup                                                 # noqa: E402

PASSED = []
NATIVE_HW = (900, 1600)
FOCAL, CENTER_X, CENTER_Y = 100.0, 800.0, 450.0
SCALE = pathmod.INPUT_HW[1] / NATIVE_HW[1]


def ok(name, detail=""):
    PASSED.append(name)
    print(f"[ok] {name}" + (f" — {detail}" if detail else ""))


def expect(condition, message):
    if not condition:
        raise SystemExit(f"[自检失败] {message}")


def synthetic_camera():
    return {"sensor2lidar_rotation": np.eye(3), "sensor2lidar_translation": np.zeros(3),
            "camera_intrinsics": np.array([[FOCAL, 0.0, CENTER_X], [0.0, FOCAL, CENTER_Y],
                                           [0.0, 0.0, 1.0]], dtype=np.float64),
            "data_path": "samples/CAM_FRONT/synthetic.jpg"}


def xyz_at(u, v, z):
    """原图像素坐标 (u, v) + 深度 z → 雷达坐标系点（本相机是单位外参）。"""
    return [(u - CENTER_X) * z / FOCAL, (v - CENTER_Y) * z / FOCAL, z]


def native_for_canonical(cu, cv):
    """输入栅格连续坐标 → 原图连续坐标（``canonical_uv`` 的逆映射）。"""
    return (cu + 0.5) / SCALE - 0.5, (cv + 0.5) / (pathmod.INPUT_HW[0] / NATIVE_HW[0]) - 0.5


def targets(points, labels):
    return labmod.frame_targets(np.asarray(points, dtype=np.float64), np.asarray(labels),
                                synthetic_camera(), NATIVE_HW, pathmod.INPUT_HW)


# ---------------------------------------------------------------- 1 协议
def check_protocol():
    config = json.loads(pathmod.PROTOCOL_CONFIG.read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(config)
    ok("协议常量与 configs/rgb_sparse_50ep.json 一致",
       f"epochs={values['epochs']} batch={values['batch_size']} seed={values['seed']} "
       f"lr={values['max_lr']} wd={values['weight_decay']} warmup={values['warmup_ratio']} "
       f"final={values['final_lr']} input={values['input_hw']} frames="
       f"{values['train_frames']}/{values['validation_frames']}")
    broken = json.loads(json.dumps(config))
    broken["protocol"]["epochs"] = 10
    try:
        pathmod.verify_protocol(broken)
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] 协议被改后 verify_protocol 未报错")
    expect(pathmod.AUGMENTATION == {"brightness": 0.4, "contrast": 0.4, "saturation": 0.2,
                                    "hue": 0.1, "flip": 0.5}, "增强幅度与 §4.1 不一致")
    ok("改坏协议被拒绝 + 增强幅度与 §4.1 一致")


# ---------------------------------------------------------------- 2 稀疏标签
def check_labels():
    # 2.1 最近正深度：同像素一近一远，保留近的类别
    near = native_for_canonical(100.0, 200.0)
    far = native_for_canonical(100.2, 200.1)
    result = targets([xyz_at(*near, 10.0), xyz_at(*far, 20.0)], [17, 23])
    expect(len(result["cls"]) == 1 and int(result["cls"][0]) == 3,
           f"同像素应只保留最近点（car=3），实际 {result['cls'].tolist()}")
    expect(result["stats"]["pixels_occupied"] == 1 and result["stats"]["points_farther"] == 1,
           f"覆盖计数不对：{result['stats']}")
    ok("同像素冲突只保留最近正深度点",
       f"近点 z=10 car 保留，远点 z=20 truck 丢弃；连续坐标 "
       f"u={float(result['uv'][0, 0]):.4f}（不是整像素）")

    # 2.2 深度并列且类别冲突 → 整个像素忽略
    same = native_for_canonical(300.0, 150.0)
    tie = native_for_canonical(300.1, 150.1)
    result = targets([xyz_at(*same, 10.0), xyz_at(*tie, 10.0)], [17, 23])
    expect(len(result["cls"]) == 0, "深度并列且类别冲突应忽略该像素")
    expect(result["stats"]["pixels_tie_ignored"] == 1
           and result["stats"]["points_tie_ignored"] == 2,
           f"并列冲突计数不对：{result['stats']}")
    ok("深度并列且类别冲突 → 忽略该像素",
       f"pixels_tie_ignored={result['stats']['pixels_tie_ignored']} "
       f"points_tie_ignored={result['stats']['points_tie_ignored']}")

    # 2.3 并列但同类别 → 保留一个
    result = targets([xyz_at(*same, 10.0), xyz_at(*tie, 10.0)], [17, 17])
    expect(len(result["cls"]) == 1 and int(result["cls"][0]) == 3,
           f"同类别并列应保留一个点，实际 {result['cls'].tolist()}")
    expect(result["stats"]["points_tie_dropped"] == 1,
           f"同类别并列丢弃计数不对：{result['stats']}")
    ok("深度并列但同类别 → 只保留一个（points_tie_dropped=1）")

    # 2.4 容差：差 0.5 mm 算并列，差 2 mm 不算
    result = targets([xyz_at(*same, 10.0), xyz_at(*tie, 10.0005)], [17, 23])
    expect(len(result["cls"]) == 0, "0.5 mm 内的深度差应判为并列（容差 1 mm）")
    result = targets([xyz_at(*same, 10.0), xyz_at(*tie, 10.002)], [17, 23])
    expect(len(result["cls"]) == 1 and int(result["cls"][0]) == 3,
           "2 mm 深度差不是并列，应保留最近点")
    ok("深度并列容差 1 mm 生效（0.5 mm 判并列，2 mm 不判）",
       f"depth_tie_tolerance_m={pathmod.DEPTH_TIE_TOLERANCE_M}")

    # 2.5 越界与无标签
    outside = native_for_canonical(-5.0, 100.0)
    ignored = native_for_canonical(400.0, 250.0)
    valid = native_for_canonical(500.0, 260.0)
    result = targets([xyz_at(*outside, 10.0), xyz_at(*ignored, 10.0), xyz_at(*valid, 10.0)],
                     [17, 0, 30])
    expect(len(result["cls"]) == 1 and int(result["cls"][0]) == 15,
           f"越界/无标签点应被忽略，实际 {result['cls'].tolist()}")
    expect(result["stats"]["points_outside"] >= 1, "越界点未计入 points_outside")
    expect(result["stats"]["points_ignored_label"] == 1, "无标签点未计入 points_ignored_label")
    ok("越界与无标签区域被忽略",
       f"points_outside={result['stats']['points_outside']} "
       f"points_ignored_label={result['stats']['points_ignored_label']}")

    # 2.6 空图：全部无可监督点
    result = targets([xyz_at(*ignored, 10.0)], [0])
    expect(len(result["cls"]) == 0 and result["stats"]["frames_empty"] == 1,
           "空图规则不成立（应 frames_empty=1）")
    expect(result["uv"].shape == (0, 2), "空图应返回 (0,2) 的空坐标")
    ok("空图规则：无有效点 → frames_empty=1，uv 形状 (0,2)")

    # 2.7 原图→输入栅格坐标映射与像素号
    canvas = labmod.canonical_uv(np.asarray([[CENTER_X, CENTER_Y]]), NATIVE_HW, pathmod.INPUT_HW)
    expect(np.allclose(canvas, [[(pathmod.INPUT_HW[1] - 1) / 2, (pathmod.INPUT_HW[0] - 1) / 2]],
                       atol=0.35),
           f"原图中心映射到输入栅格中心失败：{canvas}")
    flat, col, row, inside = labmod.pixel_index(np.asarray([[100.4, 200.6]]), pathmod.INPUT_HW)
    expect(inside[0] and col[0] == 100 and row[0] == 201,
           f"像素号应为 (100, 201)，实际 ({int(col[0])}, {int(row[0])})")
    ok("坐标映射与像素号", "原图中心→(335.5, 188.5)；round(u), round(v) 决定同像素")

    # 2.8 计数自洽（frame 内部已断言；这里再核对一次总数）
    points = [xyz_at(*native_for_canonical(50.0 + 3 * k, 80.0 + k), 10.0 + k) for k in range(6)]
    result = targets(points, [17] * 6)
    stats = result["stats"]
    expect(stats["pixels_kept"] == len(result["cls"]), "pixels_kept 与返回点数不一致")
    expect(stats["points_labelled"] == stats["pixels_kept"] + stats["points_tie_dropped"]
           + stats["points_tie_ignored"] + stats["points_farther"], "标签计数不自洽")
    ok("标签计数自洽", f"points_labelled={stats['points_labelled']} = kept+tie+farther")


# ---------------------------------------------------------------- 3 每图平均口径
def check_loss():
    logits = torch.zeros(2, 4, 3, dtype=torch.float32)
    # 图 A：两点目标概率 0.5（CE=ln2）；图 B：四点目标概率 0.25（CE=ln4）
    logits[0, :2] = torch.log(torch.tensor([0.5, 0.5, 0.0]))
    logits[1, :4] = torch.log(torch.tensor([0.25, 0.25, 0.25]))
    cls = torch.tensor([[0, 0, -1, -1], [1, 1, 1, 1]])
    mask = torch.tensor([[True, True, False, False], [True, True, True, True]])
    per_pixel = pipeline.pixel_ce(logits, cls)
    loss, info = pipeline.image_mean_ce(per_pixel, mask)
    per_image, valid = pipeline.per_image_ce(per_pixel, mask)
    image_mean = float(((per_image * 1.0)[valid].mean()))
    pixel_mean = float((per_pixel * mask).sum() / mask.sum())
    expect(abs(float(loss) - image_mean) < 1e-6, f"每图平均口径不对：{float(loss)} vs {image_mean}")
    expect(abs(float(loss) - pixel_mean) > 0.05, "每图平均退化成了逐像素平均")
    expect(info["empty_images"] == 0 and info["valid_pixels"] == 6,
           f"有效像素统计不对：{info}")
    ok("每图先平均再按有效图平均",
       f"loss={float(loss):.6f}（逐像素平均会是 {pixel_mean:.6f}）")

    empty = pipeline.image_mean_ce(per_pixel, torch.zeros_like(mask))
    expect(empty[0] is None and empty[1]["valid_images"] == 0,
           "整批没有有效像素时应返回 None（不产生监督）")
    partial = pipeline.image_mean_ce(per_pixel, torch.tensor([[False, False, False, False],
                                                             [True, True, True, True]]))
    expect(abs(float(partial[0]) - float(per_image[1])) < 1e-6 and partial[1]["empty_images"] == 1,
           "空图不应参与平均")
    ok("空图不产生监督", f"全空批 → loss=None；单张空图 → empty_images=1")


# ---------------------------------------------------------------- 4 稀疏 mIoU 手算
def check_metrics():
    matrix = record.new_matrix()
    label = np.array([0] * 12 + [1] * 9 + [2] * 4, dtype=np.int64)
    predicted = np.array([0] * 10 + [1] * 2 + [0] * 1 + [1] * 5 + [2] * 3 + [2] * 4, dtype=np.int64)
    counted = record.accumulate(matrix, predicted, label)
    expected = np.zeros((16, 16), dtype=np.int64)
    expected[0, 0], expected[0, 1] = 10, 2
    expected[1, 0], expected[1, 1], expected[1, 2] = 1, 5, 3
    expected[2, 2] = 4
    expect(counted == 25 and np.array_equal(matrix, expected), "混淆矩阵累加与手算不一致")
    metrics = record.scores(matrix)
    iou = [10 / 13, 5 / 11, 4 / 7]
    expect(abs(metrics["sparse_miou_pct"] - float(100 * np.mean(iou))) < 1e-9,
           f"稀疏 mIoU 不一致：{metrics['sparse_miou_pct']}")
    expect(abs(metrics["miou_all16_pct"] - float(100 * sum(iou) / 16)) < 1e-9,
           f"16 类等权 mIoU 不一致：{metrics['miou_all16_pct']}")
    expect(abs(metrics["macc_pct"] - float(100 * (10 / 12 + 5 / 9 + 4 / 4) / 16)) < 1e-9,
           "mAcc 不一致")
    expect(abs(metrics["oa_pct"] - float(100 * 19 / 25)) < 1e-9, "OA 不一致")
    expect([metrics["per_class"][name]["tp"] for name in record.CLASS_NAMES[:3]] == [10, 5, 4],
           "TP 不一致")
    expect([metrics["per_class"][name]["fp"] for name in record.CLASS_NAMES[:3]] == [1, 2, 3],
           "FP 不一致")
    expect([metrics["per_class"][name]["fn"] for name in record.CLASS_NAMES[:3]] == [2, 4, 0],
           "FN 不一致")
    expect(metrics["classes_scored"] == 3, "有支持类数应为 3")
    ok("稀疏 mIoU / mAcc / OA / TP-FP-FN 手算一致",
       f"25 个评测点；有支持类平均 {metrics['sparse_miou_pct']:.4f}%、"
       f"16 类等权 {metrics['miou_all16_pct']:.4f}%")
    try:
        record.check_labels(np.array([17]))
    except ValueError:
        pass
    else:
        raise SystemExit("[自检失败] 非法类别 17 未报错")
    columns = record.epoch_columns()
    required = ["epoch", "train_images", "train_valid_pixels", "train_empty_images",
                "train_batches", "train_updates", "amp_skipped", "train_loss_total",
                "lr_first", "lr_last", "lr_min", "lr_max", "val_loss", "val_sparse_miou",
                "val_miou_all16", "val_macc", "val_oa", "val_eval_points",
                "val_classes_scored", "best_epoch", "best_val_sparse_miou", "train_seconds",
                "val_seconds", "train_peak_gpu_mb", "val_peak_gpu_mb", "scene_confusion",
                "scene_frames", "scene_source"]
    required += [f"{prefix}_{name}" for name in record.CLASS_NAMES
                 for prefix in ("val_iou", "val_support", "val_tp", "val_fp", "val_fn",
                                "train_support")]
    missing = [column for column in required if column not in columns]
    expect(not missing, f"epochs.csv 缺少字段：{missing}")
    row = record.epoch_row(
        epoch=1,
        training={"images": 12, "valid_pixels": 900, "empty_images": 1, "batches": 2,
                  "updates": 2, "amp_skipped": 0, "loss": 1.25,
                  "class_support": [1] * record.CLASSES},
        lr={"first": 0.001, "last": 0.00099, "min": 0.00099, "max": 0.001},
        validation=record.public_metrics(metrics),
        best={"epoch": 1, "validation": {"sparse_miou_pct": metrics["sparse_miou_pct"]}},
        timings={"train_seconds": 1.0, "val_seconds": 2.0, "train_peak_bytes": 1024 ** 3,
                 "val_peak_bytes": 512 * 1024 ** 2, "scene_confusion": "scene_confusion.npz",
                 "scene_frames": 25, "scene_source": "self-check"})
    expect(set(row) == set(columns), "epoch_row 字段与表头不对齐")
    ok("epochs.csv 字段完整", f"{len(columns)} 列（含逐类 IoU/TP/FP/FN/支持数与覆盖列）")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "scene_confusion.npz"
        record.write_scene_confusion(path, ["scene-0001", "scene-0002"], [matrix, matrix],
                                     [10, 15], 3, "self-check")
        with np.load(path, allow_pickle=False) as data:
            expect({"scene_id", "matrix", "epoch", "frame_count"} <= set(data.files)
                   and data["matrix"].dtype == np.uint64
                   and data["matrix"].shape == (2, 16, 16)
                   and int(data["epoch"]) == 3
                   and data["frame_count"].tolist() == [10, 15],
                   "scene_confusion.npz 键/类型/形状不符")
    ok("scene_confusion.npz 键与类型", "scene_id / matrix(uint64,2×16×16) / epoch / frame_count")
    ids, source = record.scene_ids([{"scene_token": "scene-0001"}, {"scene_token": "scene-0002"}])
    expect(ids == ["scene-0001", "scene-0002"] and "scene_token" in source, "scene_token 未识别")
    missing_ids, reason = record.scene_ids([{"lidar_token": "a"}])
    expect(missing_ids is None and "缺少" in reason, "场景标识缺失时未显式降级")
    ok("场景标识缺失时显式降级", reason)


# ---------------------------------------------------------------- 5 回采
def check_sampling():
    rows, columns = pathmod.GRID
    height, width = pathmod.INPUT_HW
    ramp = torch.arange(columns, dtype=torch.float32).reshape(1, 1, 1, columns).repeat(1, 1, rows, 1)
    centers = torch.tensor([[[14 * k + 6.5, 14 * j + 6.5] for j in (0, 2) for k in (0, 1, 2)]],
                           dtype=torch.float32)
    sampled = modelmod.sample_at(ramp, centers)
    expect(torch.allclose(sampled[..., 0], torch.arange(3, dtype=torch.float32).repeat(2),
                          atol=1e-4),
           f"粗块中心应取到列号本身，实际 {sampled[0, :, 0].tolist()}")
    positions = torch.tensor([[[0.0, 0.0], [335.5, 188.5], [671.0, 377.0], [123.4, 250.7]]])
    first = modelmod.sample_at(ramp, positions)
    # padding_mode="border"：越界位置取边缘值，所以解析式的粗列坐标要夹到 [0, 47]
    expected = ((positions[..., 0] + 0.5) / 14.0 - 0.5).clamp(0.0, columns - 1.0)
    expect(torch.allclose(first[..., 0], expected, atol=1e-4),
           f"双线性回采与解析式不符：{first[..., 0].tolist()} vs {expected.tolist()}")
    ok("粗 logits 在连续原像素坐标上双线性回采",
       f"u=335.5 → 粗列坐标 {float(first[0, 1, 0]):.4f}")

    # 分辨率无关：同一 FOV 的 54×96 粗 logits 在同一批评测点给出同一个值。
    # 细网格每格 7 个输入像素，第 c 格中心的连续坐标是 7c+3.0，代进粗网格解析式
    # (u+0.5)/14-0.5 得 c/2-0.25 —— 两张图表示的是同一个「粗列坐标」函数，回采值必须一致。
    fine = torch.arange(2 * columns, dtype=torch.float32) / 2.0 - 0.25
    fine = fine.reshape(1, 1, 1, 2 * columns).repeat(1, 1, 2 * rows, 1)
    interior = positions[:, [1, 3]]          # 图边界的点会被 padding_mode="border" 各自夹住
    second = modelmod.sample_at(fine, interior)
    expect(torch.allclose(modelmod.sample_at(ramp, interior), second, atol=1e-4),
           f"同一批评测点在不同分辨率预测上取值不同："
           f"{modelmod.sample_at(ramp, interior).tolist()} vs {second.tolist()}")
    ok("同一批评测点回采不同分辨率的预测（27×48 vs 54×96 一致）")

    # 归一化坐标与翻转严格对应
    grid = modelmod.normalize_coords(positions)
    expect(abs(float(grid[0, 1, 0])) < 1e-5 and abs(float(grid[0, 1, 1])) < 1e-5,
           f"图像中心应归一化到 (0,0)，实际 {grid[0, 1].tolist()}")
    flipped = labmod.augment_uv(positions[0].numpy(), True, pathmod.INPUT_HW)
    flipped_grid = modelmod.normalize_coords(torch.from_numpy(flipped))
    expect(torch.allclose(flipped_grid[..., 0], -grid[0, ..., 0], atol=1e-6),
           "水平翻转后归一化横坐标应严格取负")
    back = labmod.augment_uv(flipped, True, pathmod.INPUT_HW)
    expect(np.allclose(back, positions[0].numpy(), atol=1e-4), "水平翻转两次应还原")
    ok("翻转同步映射：u -> (W-1)-u，归一化横坐标取负，两次翻转还原")


# ---------------------------------------------------------------- 6 模型与冻结审计
class FakeEncoder(torch.nn.Module):
    """CPU 用的假编码器（不加载 timm）：把图像池化到 27×48×C，只用于结构与审计检查。"""

    def __init__(self, channels=8):
        super().__init__()
        self.name = "fake-dino"
        self.channels = int(channels)
        self.patch = pathmod.PATCH
        self.grid = tuple(pathmod.GRID)
        self.input_hw = tuple(pathmod.INPUT_HW)
        self.stem = torch.nn.Conv2d(3, self.channels, kernel_size=1)

    def train(self, mode=True):
        return super().train(False)

    def forward(self, image):
        pooled = torch.nn.functional.adaptive_avg_pool2d(self.stem(image), self.grid)
        return pooled

    def fingerprint(self):
        return "fake-encoder"


def check_model():
    expect(modelmod.VARIANT_MESSAGES["multilayer_equal_capacity"].find("_rgb_multilayer") > 0,
           "接口桩注释未写明由哪个后续包实现")
    for name in pathmod.VARIANTS:
        try:
            modelmod.RGBSparseSegmentor.build_variant(name)
        except NotImplementedError as error:
            expect("_rgb_multilayer" in str(error), f"变体 {name} 的提示未写明实现方")
        else:
            raise SystemExit(f"[自检失败] 变体 {name} 未抛 NotImplementedError")
    for module in (modelmod.MultilayerEqualCapacity, modelmod.SemanticDetail,
                   modelmod.IntraPatchRGB):
        try:
            module()
        except NotImplementedError:
            pass
        else:
            raise SystemExit("[自检失败] 接口桩构造未抛 NotImplementedError")
    ok("§4.2 三个变体接口桩（NotImplementedError + 注明由 _rgb_multilayer 实现）")

    model = modelmod.RGBSparseSegmentor(FakeEncoder())
    setup.freeze_encoder(model.encoder)
    audit = setup.audit_frozen(model)
    head_parameters = sum(value.numel() for value in model.head.parameters())
    expect(audit["passed"] and audit["trainable_parameters"] == head_parameters,
           f"冻结审计/可训练参数量不对：{audit}")
    ok("冻结审计通过（编码器不可训练、不进优化器）",
       f"可训练={audit['trainable_parameters']} 冻结={audit['encoder_parameters']}")

    optimizer = setup.build_optimizer(model, {"max_lr": 0.001, "weight_decay": 0.01})
    audit = setup.audit_frozen(model, optimizer, warmup_steps=10)
    expect(audit["passed"] and not audit["optimizer_contains_frozen"], "优化器审计未通过")
    model.encoder.stem.weight.requires_grad_(True)
    try:
        setup.audit_frozen(model, optimizer)
    except RuntimeError:
        pass
    else:
        raise SystemExit("[自检失败] 人为解冻编码器后审计未报错")
    model.encoder.stem.weight.requires_grad_(False)
    ok("人为解冻编码器会被审计拒绝")

    image = torch.randn(2, 3, *pathmod.INPUT_HW)
    uv = torch.tensor([[[10.0, 20.0], [300.0, 150.0], [671.0, 377.0]],
                       [[5.0, 5.0], [100.0, 100.0], [400.0, 200.0]]])
    features = model.features(image)
    expect(tuple(features.shape) == (2, 8, *pathmod.GRID), f"编码器特征形状 {features.shape}")
    logits = model.logits_from_features(features, uv)
    expect(tuple(logits.shape) == (2, 3, pathmod.CLASSES), f"回采 logits 形状 {logits.shape}")
    cls = torch.tensor([[3, 10, 15], [3, 3, 3]])
    loss, info = pipeline.image_mean_ce(pipeline.pixel_ce(logits, cls),
                                        torch.ones(2, 3, dtype=torch.bool))
    loss.backward()
    expect(model.head.classify.weight.grad is not None
           and float(model.head.classify.weight.grad.abs().sum()) > 0,
           "反传没有到达分类头")
    expect(model.encoder.stem.weight.grad is None, "反传不该穿过冻结编码器")
    ok("前向/回采/反传：梯度只到分类头，冻结编码器无梯度",
       f"loss={float(loss):.4f} valid_pixels={info['valid_pixels']}")

    # 调度：预热 5% 线性到峰值，再余弦到 1e-5
    total = 1000
    values = {"max_lr": 0.001, "weight_decay": 0.01, "warmup_ratio": 0.05, "final_lr": 0.00001}
    warmup = max(1, round(total * values["warmup_ratio"]))
    peak = setup.learning_rate(warmup - 1, total, 0.001, 0.05, 0.00001)
    first = setup.learning_rate(0, total, 0.001, 0.05, 0.00001)
    last = setup.learning_rate(total - 1, total, 0.001, 0.05, 0.00001)
    expect(abs(peak - 0.001) < 1e-12 and first < peak and abs(last - 0.00001) < 2e-7,
           f"预热/余弦端点不对：first={first} peak={peak} last={last}")
    optimizer = setup.build_optimizer(model, values)
    scheduler = setup.build_scheduler(optimizer, total, values)
    strict = [round(optimizer.param_groups[0]["lr"], 12)]
    optimizer.step()                 # 只为让 torch 不再警告「先 step 调度器」（无梯度，不改参数）
    for _ in range(total - 1):
        scheduler.step()
        strict.append(round(optimizer.param_groups[0]["lr"], 12))
    expect(abs(min(strict) - 0.00001) < 2e-7 and abs(max(strict) - 0.001) < 1e-12
           and strict[0] < strict[warmup - 1],
           f"调度器实际 LR 极值不对：min={min(strict)} max={max(strict)}")
    ok("AdamW + 前 5% 线性预热 + 余弦到 1e-5",
       f"first={strict[0]:.6g} peak={max(strict):.6g} last={strict[-1]:.6g}")

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model_best.pth"
        protocol = {"config": {"epochs": 50}, "values": {"seed": 1}}
        checkpoint.save_best(path, model, protocol=protocol, epoch=7,
                             validation={"sparse_miou_pct": 1.0})
        metadata = checkpoint.load_best_metadata(path)
        expect(metadata["epoch"] == 7 and metadata["validation"]["sparse_miou_pct"] == 1.0,
               "最佳权重元信息不符")
        expect("encoder." not in " ".join(metadata["lab"].keys()), "身份信息不该含编码器权重")
        size = path.stat().st_size
        expect(size < 1024 * 1024, f"检查点应只有可训练头（实际 {size} 字节）")
        other = modelmod.RGBSparseSegmentor(FakeEncoder())
        epoch, validation, _ = checkpoint.load_best(path, other, protocol=protocol)
        expect(epoch == 7, "最佳权重回读失败")
    ok("检查点只存可训练头 + 身份核对", f"{size} 字节；回读 epoch={epoch}")


# ---------------------------------------------------------------- 7 批处理与子集闸门
def check_pipeline():
    samples = [{"image": torch.zeros(3, *pathmod.INPUT_HW), "uv": torch.tensor([[1.0, 2.0]]),
                "cls": torch.tensor([3]), "index": 0, "name": "a", "native_hw": (900, 1600),
                "stats": labmod.new_stats()},
               {"image": torch.zeros(3, *pathmod.INPUT_HW), "uv": torch.zeros((0, 2)),
                "cls": torch.zeros(0, dtype=torch.long), "index": 1, "name": "b",
                "native_hw": (900, 1600), "stats": labmod.new_stats()}]
    batch = pipeline.collate(samples)
    expect(batch["cls"].shape == (2, 1) and int(batch["cls"][1, 0]) == pathmod.IGNORE,
           "批处理填充未使用 IGNORE")
    expect(batch["mask"].tolist() == [[True], [False]], "批处理掩码不对")
    expect(batch["counts"].tolist() == [1, 0], "批处理有效点数不对")
    ok("变长稀疏点补零成批", f"counts={batch['counts'].tolist()} ignore={pathmod.IGNORE}")

    augment = {"brightness": 0.4, "contrast": 0.4, "saturation": 0.2, "hue": 0.1}
    image = (np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3) * 3)
    factors = pipeline.jitter_factors(augment, np.random.default_rng(0))
    changed = pipeline.apply_jitter(image, factors)
    expect(changed.shape == image.shape and changed.dtype == np.uint8, "颜色抖动形状/类型不对")
    expect(np.array_equal(pipeline.apply_jitter(image, {"brightness": 0.0, "contrast": 0.0,
                                                        "saturation": 0.0, "hue": 0.0}), image),
           "零幅度抖动应恒等")
    ok("亮度/对比度/饱和度/色调增强只改图像（零幅度恒等）")

    expect(pathmod.check_subset(None, False) is None, "无 --limit 时不应报错")
    expect(pathmod.check_subset(5, True) == 5, "--allow-subset 时 --limit 应生效")
    try:
        pathmod.check_subset(5, False)
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] --limit 未配 --allow-subset 时未拒绝")
    ok("--limit 必须配 --allow-subset（调试子集闸门）")

    np.random.seed(3)
    state_before = np.random.get_state()[1].copy()
    first_factors = pipeline.jitter_factors(
        augment, np.random.default_rng(pipeline.sample_seed(7, 0, 5)))
    expect(np.array_equal(state_before, np.random.get_state()[1]),
           "每帧随机流不应改动全局 RNG")
    again = pipeline.jitter_factors(
        augment, np.random.default_rng(pipeline.sample_seed(7, 0, 5)))
    other_epoch = pipeline.jitter_factors(
        augment, np.random.default_rng(pipeline.sample_seed(7, 1, 5)))
    expect(again == first_factors and other_epoch != first_factors,
           "同一 (seed, epoch, index) 必须复现，换 epoch 必须变")
    ok("增强随机流与全局 RNG 解耦且按 (seed, epoch, index) 复现",
       f"factors={ {key: round(value, 4) for key, value in first_factors.items()} }")


def check_training_startup():
    """走正式入口到第一份索引，覆盖编码器预检不会执行的配置记录。"""
    import os
    from unittest.mock import patch

    import train

    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ):
        root = Path(directory).resolve()
        (root / "hub").mkdir()
        index = root / "empty.pkl"
        index.touch()
        config = root / "paths.json"
        record.write_json(config, {"hf_cache": str(root), "data_root": str(root),
                                   "train_info": str(index), "val_info": str(index)})
        output = root / "out"
        argv = ["train.py", "--paths", str(config), "--out", str(output)]
        with patch.object(sys, "argv", argv), patch.object(train, "make_logger"), \
                patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=1):
            try:
                train.main()
            except EOFError:  # 空索引让真实入口在构建 DataLoader 和模型之前退出
                pass
            else:
                raise AssertionError("空索引应终止训练")
        snapshot = (output / "config.py").read_text(encoding="utf-8")
        offline = json.loads(snapshot.split("CONFIG = ", 1)[1])["offline_environment"]
        expect(offline["hf_hub_cache"] == str(root / "hub") and offline["hf_hub_offline"],
               "训练未记录实际离线缓存")
    ok("训练入口离线缓存和配置记录")


def main():
    print(f"RGB 独立语义分割底座自检（Python {sys.version.split()[0]}，"
          f"torch {torch.__version__}，CPU；不读真实数据、不建 DINOv2、不训练）")
    if "pointcept" in sys.modules:
        raise SystemExit("[自检失败] 本自检不应导入上游 pointcept")
    check_protocol()
    check_training_startup()
    check_labels()
    check_loss()
    check_metrics()
    check_sampling()
    check_model()
    check_pipeline()
    print(f"自检通过：{len(PASSED)} 项（结构与规则检查，不代替服务器真实训练/评测）")


if __name__ == "__main__":
    main()
