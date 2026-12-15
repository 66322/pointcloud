"""§4.4 图像质量退化实验（三组：clean / blur / blur_consistency）—— 退化模块 + 一致性损失 + 双前向封装。

**本包不改底座网络。** 复用 ``experiments/image/_rgb_base`` 的冻结 DINOv2-L/14 + 线性头整网
（``RGBSparseSegmentor``，分类头初值 ``HEAD_SEED=24549500``、连续坐标回采、检查点身份全部沿用）。
本文件只加三类东西：

1. **退化模块**（``central_gaussian_blur`` / ``horizontal_motion_blur`` / ``darken`` /
   ``apply_condition``）：训练期 50% 批次的中央半宽半高 31×31、σ=8 高斯模糊（§4.4 第四行，
   区域与 ``pointcloud_lab.proposal_data.corrupt_image`` 一致），以及评测用的
   ``seen_blur`` / ``unseen_motion`` / ``unseen_dark`` 三个退化条件。所有条件**只改图像**，
   评测点（连续原像素坐标）与标签完全不参与。
2. **一致性损失**（``supervised_block_consistency``）：只在含有效监督点的 14×14 粗块
   （27×48 网格）上，对模糊分支与干净分支的分类头 logits 求 Smooth L1（beta=1，块级等权）。
   目标分支 ``detach``，不进梯度。
3. **双前向封装**（``DualForward``）：一次调用完成「模糊图前向（学生，回传梯度）+ 干净图前向
   （教师，no_grad）」两次共享同一冻结 DINOv2 的前向，返回模糊分支 logits、一致性原值、
   0.25 加权值与监督块数。

**为什么一致性作用在分类头 logits 的粗块上**：底座把图像分成 14×14 的 patch（27×48 token），
「有监督块」正好是含有效监督点的 token；块级等权避免某块点多的图像被放大权重，也不需要额外
可训练残差模块（旧 M1 的 ``TokenResidual``），因此三组之间只差退化暴露与损失项，不差容量。
另一种「逐监督点」的读法未实现，写在 README「需决策的偏差」。

**数值口径**
    - 模糊核：31×31 可分离高斯，坐标 -15..15，``exp(-x²/(2σ²))``，σ=8，归一化；
      区域做反射填充后卷积（与历史 ``cv2.GaussianBlur`` 的 BORDER_REFLECT_101 同口径）。
    - 区域：行 ``[h//4, 3*h//4)``、列 ``[w//4, 3*w//4)``，即中央半宽半高（378 → 94:283，
      672 → 168:504）。
    - 模糊判定：每批一次，``mix_seed(seed, epoch, batch, SALT)`` 派生 private Generator，
      不占全局随机流、与 DataLoader worker 数无关；概率 0.5。
    - 暗光：在归一化空间做 ``z' = 0.2 z + (0.2-1) * mean/std``，等价于原图像素 ×0.2 后归一化
      （不含 uint8 截断）。
    - 运动模糊：长度 15 的均匀水平核、反射填充（未见退化，训练中从未出现）。

不建立真实 DINOv2 的 CPU 自检见 ``smoke.py``；本文件 import 底座模块但不触发 timm 建网。
"""
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
IMAGE_DIR = HERE.parent                                     # full_training/experiments/image
BASE_DIR = IMAGE_DIR / "_rgb_base"

# 底座以平铺模块名（paths / model / labels ...）互相 import；必须让 BASE_DIR 排在搜索路径
# 最前面，否则 ``import model`` 会命中本文件的 ``model``。本包自己的模块用包名
# ``rgb_quality_consistency.model`` 导入（见 train.py / evaluate.py / smoke.py 的 bootstrap）。
if str(IMAGE_DIR) not in sys.path:
    sys.path.insert(0, str(IMAGE_DIR))
if str(BASE_DIR) in sys.path:
    sys.path.remove(str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR))

import model as basemodel                                    # noqa: E402  底座整网（不改）
import paths as pathmod                                      # noqa: E402  底座协议常量

PATCH = int(pathmod.PATCH)                                   # 14
INPUT_HW = tuple(pathmod.INPUT_HW)                           # (378, 672)

# ---------------------------------------------------------------- 协议常量（与 config 互校）
VARIANTS = ("clean", "blur", "blur_consistency")
CONDITIONS = ("clean", "seen_blur", "unseen_motion", "unseen_dark")

BLUR_KERNEL = 31                 # §4.4：31×31
BLUR_SIGMA = 8.0                 # §4.4：σ=8
BLUR_PROBABILITY = 0.5           # §4.4：50% 批次
BLUR_REGION = "central_half"     # 中央半宽半高（h//4:3h//4, w//4:3w//4）
BLUR_PADDING = "reflect"         # 与历史 cv2.GaussianBlur 默认 BORDER_REFLECT_101 同口径

CONSISTENCY_WEIGHT = 0.25        # §4.4：0.25 倍
CONSISTENCY_LOSS = "smooth_l1"
CONSISTENCY_BETA = 1.0
CONSISTENCY_GRANULARITY = "supervised_block"

MOTION_LENGTH = 15               # §4.4：15 像素水平运动模糊
MOTION_PADDING = "reflect"
DARK_FACTOR = 0.2                # §4.4：亮度 ×0.2

IMAGENET_MEAN = (0.485, 0.456, 0.406)     # 与底座 pipeline.normalize_image 同值（smoke 断言）
IMAGENET_STD = (0.229, 0.224, 0.225)
DECISION_SALT = 0x5B1F                    # 模糊判定 RNG 的固定盐


def treatment(variant):
    """检查点/记录里用的组名：``rgb_quality_<variant>``。"""
    return f"rgb_quality_{verify_variant(variant)}"


def verify_variant(variant):
    if variant not in VARIANTS:
        raise SystemExit(f"未知变体 {variant!r}（可选 {VARIANTS}）")
    return str(variant)


def mix_seed(*parts):
    """确定性混合整数（与底座 ``pipeline.sample_seed`` 同一算法，独立实现以便模块自足）。"""
    value = 0xA511E9B3
    for part in parts:
        value = (value * 1664525 + int(part) + 1013904223) & 0xFFFFFFFF
    return value


# ---------------------------------------------------------------- 配置校验（config ↔ 常量）
def _expect_equal(found, wanted, what):
    if found != wanted:
        raise SystemExit(f"quality 参数与 model.py 常量不一致：{what} 配置={found!r} 常量={wanted!r}"
                         "（改协议必须两边同时改）")


def quality_settings(config):
    """把 ``configs/rgb_quality_50ep.json`` 的 ``quality`` 块与常量逐项核对后摊平。"""
    block = config.get("quality")
    if not isinstance(block, dict):
        raise SystemExit("配置缺少 quality 块：本包只按已核对的退化参数运行")
    blur = block.get("blur") or {}
    consistency = block.get("consistency") or {}
    conditions = block.get("conditions") or {}
    settings = {
        "blur": {
            "condition": str(blur.get("condition")),
            "region": str(blur.get("region")),
            "kernel_size": int(blur.get("kernel_size")),
            "sigma": float(blur.get("sigma")),
            "batch_probability": float(blur.get("batch_probability")),
            "padding": str(blur.get("padding")),
        },
        "consistency": {
            "weight": float(consistency.get("weight")),
            "loss": str(consistency.get("loss")),
            "beta": float(consistency.get("beta")),
            "granularity": str(consistency.get("granularity")),
            "student": str(consistency.get("student")),
            "target": str(consistency.get("target")),
        },
        "conditions": {name: str(conditions.get(name) or "") for name in CONDITIONS},
    }
    _expect_equal(settings["blur"]["condition"], "seen_blur", "blur.condition")
    _expect_equal(settings["blur"]["region"], BLUR_REGION, "blur.region")
    _expect_equal(settings["blur"]["kernel_size"], BLUR_KERNEL, "blur.kernel_size")
    _expect_equal(settings["blur"]["sigma"], BLUR_SIGMA, "blur.sigma")
    _expect_equal(settings["blur"]["batch_probability"], BLUR_PROBABILITY, "blur.batch_probability")
    _expect_equal(settings["blur"]["padding"], BLUR_PADDING, "blur.padding")
    _expect_equal(settings["consistency"]["weight"], CONSISTENCY_WEIGHT, "consistency.weight")
    _expect_equal(settings["consistency"]["loss"], CONSISTENCY_LOSS, "consistency.loss")
    _expect_equal(settings["consistency"]["beta"], CONSISTENCY_BETA, "consistency.beta")
    _expect_equal(settings["consistency"]["granularity"], CONSISTENCY_GRANULARITY,
                  "consistency.granularity")
    _expect_equal(settings["consistency"]["student"], "blur_branch", "consistency.student")
    _expect_equal(settings["consistency"]["target"], "clean_branch_detached",
                  "consistency.target")
    if tuple(config.get("evaluation", {}).get("conditions") or ()) != CONDITIONS:
        raise SystemExit(f"evaluation.conditions 必须是 {CONDITIONS}（四条件完全一致）")
    if not all(settings["conditions"].values()):
        raise SystemExit(f"quality.conditions 缺少说明：{settings['conditions']}")
    return settings


# ---------------------------------------------------------------- 退化模块（只改图像）
def central_bounds(height, width):
    """中央半宽半高区域：行 ``[h//4, 3h//4)``、列 ``[w//4, 3w//4)``。

    与 ``pointcloud_lab.proposal_data.corrupt_image`` 的
    ``image[h // 4:3 * h // 4, w // 4:3 * w // 4]`` 完全同口径。
    """
    height, width = int(height), int(width)
    if height <= 0 or width <= 0:
        raise ValueError(f"图像尺寸必须为正：{height}×{width}")
    return (height // 4, 3 * height // 4, width // 4, 3 * width // 4)


def gaussian_kernel(size=BLUR_KERNEL, sigma=BLUR_SIGMA):
    """一维高斯核（长 ``size``，标准差 ``sigma``，和为 1）；两维可分离卷积用。"""
    size, sigma = int(size), float(sigma)
    if size < 3 or size % 2 == 0:
        raise ValueError(f"高斯核长度必须是 >=3 的奇数：{size}")
    if sigma <= 0:
        raise ValueError(f"σ 必须为正：{sigma}")
    offset = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    kernel = torch.exp(-(offset ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def central_gaussian_blur(images, size=BLUR_KERNEL, sigma=BLUR_SIGMA):
    """对 ``[B,3,H,W]`` 的中央半宽半高区域施加 31×31、σ=8 高斯模糊（反射填充）。

    - 区域外像素**逐位不变**（训练增强只动中央区域；标签/评测点不在此函数里出现）。
    - 可分离实现：先水平后垂直，等价于 31×31 二维核；区域先用 reflect 填充 15 像素，
      因此区域边界会把区域内侧内容卷进边缘（与历史 ``cv2.GaussianBlur`` 一致）。
    - 输入可以是任意浮点 dtype（内部 float32 计算后 cast 回原 dtype）。
    """
    if images.dim() != 4:
        raise ValueError(f"期望 [B,3,H,W]，实际 {tuple(images.shape)}")
    height, width = int(images.shape[-2]), int(images.shape[-1])
    top, bottom, left, right = central_bounds(height, width)
    region_h, region_w = bottom - top, right - left
    pad = int(size) // 2
    if min(region_h, region_w) <= pad:
        raise ValueError(f"中央区域 {region_h}×{region_w} 不足以做 {size}×{size} 高斯模糊"
                         f"（需要宽度和高度都 > {pad}）")
    channels = int(images.shape[-3])
    region = images[..., top:bottom, left:right]
    flat = region.reshape(-1, channels, region_h, region_w).float()
    kernel = gaussian_kernel(size, sigma)
    padded = F.pad(flat, (pad, pad, pad, pad), mode=BLUR_PADDING)
    horizontal = kernel.reshape(1, 1, 1, size).expand(channels, 1, 1, size)
    vertical = kernel.reshape(1, 1, size, 1).expand(channels, 1, size, 1)
    blurred = F.conv2d(padded, horizontal, groups=channels)
    blurred = F.conv2d(blurred, vertical, groups=channels)
    output = images.clone()
    output[..., top:bottom, left:right] = blurred.reshape_as(region).to(images.dtype)
    return output


def horizontal_motion_blur(images, length=MOTION_LENGTH):
    """未见退化：长度 ``length`` 的均匀水平运动模糊（反射填充），只沿列方向混叠。

    任务只给「15 像素水平运动模糊、反射填充」，这里取最直接读法：单方向匀速拖影 =
    长度 15 的均匀核。核形状/方向/长度与真实相机运动模糊的差异写在 README「未验证」。
    """
    length = int(length)
    if length < 3 or length % 2 == 0:
        raise ValueError(f"运动模糊长度必须是 >=3 的奇数：{length}")
    if images.dim() != 4:
        raise ValueError(f"期望 [B,3,H,W]，实际 {tuple(images.shape)}")
    channels = int(images.shape[-3])
    pad = length // 2
    if int(images.shape[-1]) <= pad:
        raise ValueError(f"图像宽度 {images.shape[-1]} 不足以做 {length} 像素水平模糊")
    kernel = torch.full((1, 1, 1, length), 1.0 / length, dtype=torch.float32)
    padded = F.pad(images.float(), (pad, pad, 0, 0), mode=MOTION_PADDING)
    blurred = F.conv2d(padded, kernel.expand(channels, 1, 1, length), groups=channels)
    return blurred.to(images.dtype)


def darken(images, factor=DARK_FACTOR):
    """未见退化：亮度 ×``factor``，在归一化空间按 ImageNet 均值/方差精确换算。

    ``z = (x/255 - mean) / std`` → ``factor*x/255`` 对应
    ``z' = factor*z + (factor-1) * mean/std``。等价于原图像素先 ×factor 再归一化，
    只是不含历史 uint8 截断。
    """
    if images.dim() != 4 or int(images.shape[-3]) != 3:
        raise ValueError(f"期望 [B,3,H,W]，实际 {tuple(images.shape)}")
    factor = float(factor)
    if not 0.0 < factor <= 1.0:
        raise ValueError(f"亮度因子应在 (0,1]：{factor}")
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    offset = (factor - 1.0) * mean / std
    offset = offset.to(device=images.device, dtype=images.dtype)
    return images * factor + offset


def apply_condition(images, condition):
    """把评测/训练退化作用到同一批图像上；**只接收图像、不接收评测点或标签**。

    四条件（``CONDITIONS``）：
        ``clean``          原图（不施加任何退化）
        ``seen_blur``      训练同参数：中央半宽半高 31×31、σ=8 高斯模糊
        ``unseen_motion``  15 像素水平运动模糊（反射填充）
        ``unseen_dark``    亮度 ×0.2
    """
    condition = str(condition)
    if condition == "clean":
        return images
    if condition == "seen_blur":
        return central_gaussian_blur(images)
    if condition == "unseen_motion":
        return horizontal_motion_blur(images)
    if condition == "unseen_dark":
        return darken(images)
    raise ValueError(f"未知条件 {condition!r}（可选 {CONDITIONS}）")


# ---------------------------------------------------------------- 模糊判定（50% 批次，确定性）
def batch_blur_decision(seed, epoch, batch, probability=BLUR_PROBABILITY):
    """第 (epoch, batch) 批是否施加训练模糊：确定性、独立于全局 RNG 与 worker 数。"""
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"模糊概率应在 [0,1]：{probability}")
    if probability <= 0.0:
        return False
    if probability >= 1.0:
        return True
    generator = torch.Generator().manual_seed(mix_seed(seed, epoch, batch, DECISION_SALT))
    return bool(torch.rand((), generator=generator).item() < probability)


# ---------------------------------------------------------------- 有监督块一致性
def block_index(uv, rows, columns, patch=PATCH):
    """连续输入栅格坐标 ``[B,N,2]`` → 粗块号 ``(y, x)``（27×48 网格；越界夹到边界）。

    粗块 k 覆盖输入像素 ``[14k, 14k+14)``，中心 ``14k+6.5``——与 ``model.sample_at`` 的
    ``grid_sample(align_corners=False)`` 回采口径一致。
    """
    if uv.dim() != 3 or uv.shape[-1] != 2:
        raise ValueError(f"期望 uv [B,N,2]，实际 {tuple(uv.shape)}")
    patch = int(patch)
    rows, columns = int(rows), int(columns)
    x = torch.floor(uv[..., 0] / patch).long().clamp(0, columns - 1)
    y = torch.floor(uv[..., 1] / patch).long().clamp(0, rows - 1)
    return y, x


def supervised_block_consistency(clean_map, blur_map, uv, mask, patch=PATCH, beta=CONSISTENCY_BETA):
    """有监督块 Smooth L1：只在含有效监督点的粗块上对齐模糊分支与干净分支的 logits。

    - ``clean_map``/``blur_map``：分类头输出的粗 logits ``[B,C,R,W]``（27×48）。
    - ``uv`` ``[B,N,2]``、``mask`` ``[B,N]``：底座同一批稀疏监督点（连续坐标 + 有效位）。
    - 同一块内多个监督点只计一次（块级等权）；目标分支 ``detach``，不回流梯度。
    - 返回 ``(loss 或 None, {"blocks": 块数, "elements": 标量数})``；整批没有有监督块时
      ``loss=None``（该批不产生一致性项）。
    """
    if clean_map.dim() != 4 or blur_map.dim() != 4:
        raise ValueError(f"期望粗 logits [B,C,R,W]，实际 {tuple(clean_map.shape)} / "
                         f"{tuple(blur_map.shape)}")
    if tuple(clean_map.shape) != tuple(blur_map.shape):
        raise ValueError(f"两分支粗 logits 形状必须一致：{tuple(clean_map.shape)} vs "
                         f"{tuple(blur_map.shape)}")
    batch, channels, rows, columns = clean_map.shape
    if uv.shape[0] != batch or mask.shape[0] != batch:
        raise ValueError(f"uv/mask 批大小 {uv.shape[0]}/{mask.shape[0]} 与 logits {batch} 不一致")
    mask = mask.to(device=uv.device, dtype=torch.bool)
    y, x = block_index(uv.to(clean_map.device), rows, columns, patch)
    flat = (y * columns + x).reshape(batch, -1)
    mask = mask.reshape(batch, -1)
    total_blocks = 0
    total = None
    for row in range(batch):
        index = flat[row][mask[row]].unique()
        if index.numel() == 0:
            continue
        clean = clean_map[row].reshape(channels, -1)[:, index]
        blur = blur_map[row].reshape(channels, -1)[:, index]
        term = F.smooth_l1_loss(blur.float(), clean.detach().float(), reduction="sum", beta=beta)
        total = term if total is None else total + term
        total_blocks += int(index.numel())
    info = {"blocks": total_blocks, "elements": total_blocks * int(channels)}
    if total is None:
        return None, info
    return total / max(info["elements"], 1), info


# ---------------------------------------------------------------- 双前向封装
class DualForward:
    """模糊/干净两次前向的封装（两次共享同一冻结 DINOv2，只有模糊分支回传梯度）。

    用法（train.py）::

        dual = DualForward(weight=0.25, autocast=lambda: setup.autocast(device="cuda"))
        result = dual(model, blur_image, clean_image, uv, mask)
        total = ce_loss + result["weighted"]

    - 学生分支：``blur_image`` → 冻结编码器（no_grad）→ 分类头（回传梯度）→ 回采 logits；
      一致性也用同一份模糊分支粗 logits，所以 ``blur_consistency`` 组每步只多一次编码器前向。
    - 教师分支：``clean_image`` → 冻结编码器 → 分类头，全程 no_grad 并 detach。
    - ``result["weighted"]`` 是 ``weight × consistency`` 或 ``None``（整批无有监督块时）。
    """

    def __init__(self, weight=CONSISTENCY_WEIGHT, patch=PATCH, autocast=None):
        weight = float(weight)
        if weight < 0:
            raise ValueError(f"一致性权重必须非负：{weight}")
        self.weight = weight
        self.patch = int(patch)
        self.autocast = autocast or (lambda: nullcontext())

    def __call__(self, segmentor, blur_image, clean_image, uv, mask):
        encoder = segmentor.encoder
        input_hw = tuple(getattr(encoder, "input_hw", INPUT_HW))
        with torch.no_grad():
            with self.autocast():
                blur_features = segmentor.features(blur_image)
                clean_features = segmentor.features(clean_image)
        blur_map = segmentor.head(blur_features.float())
        logits = basemodel.sample_at(blur_map, uv, input_hw)
        with torch.no_grad():
            clean_map = segmentor.head(clean_features.float())
        # 一致性必须在 no_grad 之外算：它要对模糊分支（学生）回传梯度，目标侧在函数内 detach。
        consistency, info = supervised_block_consistency(
            clean_map, blur_map, uv, mask, patch=self.patch)
        weighted = None if consistency is None else self.weight * consistency
        return {"logits": logits, "consistency": consistency, "weighted": weighted,
                "blocks": int(info["blocks"]), "elements": int(info["elements"])}


# ---------------------------------------------------------------- 整网（不改底座）
def build_model(variant="clean", hidden=None, classes=None):
    """建底座整网（冻结 DINOv2 + 线性头），只校验变体名；结构与参数完全由底座决定。"""
    verify_variant(variant)
    hidden = pathmod.HIDDEN if hidden is None else int(hidden)
    classes = pathmod.CLASSES if classes is None else int(classes)
    return basemodel.RGBSparseSegmentor.build(hidden=hidden, classes=classes)


def describe(variant, quality):
    """summary 用的实验描述（不冒充底座 describe，只补本包的三组差异）。"""
    return {
        "variant": verify_variant(variant),
        "treatment": treatment(variant),
        "groups": list(VARIANTS),
        "conditions": list(CONDITIONS),
        "changes_vs_base": {
            "clean": "无（同底座协议/seed/分类头初值）",
            "blur": "训练期按批 50% 概率对中央半宽半高区域做 31×31、σ=8 高斯模糊",
            "blur_consistency": "blur 之上，模糊批再加 0.25 倍干净/模糊双前向有监督块 Smooth L1",
        }[verify_variant(variant)],
        "new_trainable_parameters": 0,
        "quality": quality,
        "metric_scope": pathmod.METRIC_SCOPE,
    }
