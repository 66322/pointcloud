"""纯 CPU 自检：不读真实数据、不建 DINOv2、不训练（不代替服务器真实训练/评测）。

逐项断言（每条打印 ``[ok]``，失败直接非零退出）：

1. 协议：``configs/rgb_quality_50ep.json`` 通过底座 ``paths.verify_protocol``（与 §4.1 逐项一致），
   ``quality`` 块与 ``model.py`` 常量逐项一致；改坏任一退化参数必须被拒。
2. 模糊核与区域：31×31、σ=8、归一化、对称、峰在中心；区域 = 中央半宽半高（378×672 →
   94:283/168:504，与 ``proposal_data.corrupt_image`` 同口径）；区域外逐位不变；与独立的 31×31
   二维核卷积一致（验证可分离实现）；小图拒绝。
3. 未见运动模糊：15 像素水平均匀核、反射填充、只沿列混叠；与 numpy 反射滑窗手算一致。
4. 暗光：``z' = 0.2z + (0.2-1)·mean/std``，与「原图像素 ×0.2 后再归一化」在 float 下等价；
   非法因子被拒。
5. 50% 批次判定：同 (seed, epoch, batch) 恒同结果；不同批不同；概率 0/1 边界；不占全局
   torch/numpy 随机流；与底座 ``pipeline.sample_seed`` 同一混合算法；2000 批的模糊比例接近 50%。
6. 有监督块一致性手算：块号映射（14k+6.5 → 块 k）、单块/多块/重复点去重/空 mask、
   Smooth L1（beta=1）逐元素手算一致；目标分支 detach（干净侧无梯度，模糊侧梯度等于手算值）。
7. 双前向封装：桩编码器 + 真实底座分类头；两次编码器前向都在 no_grad 下、返回形状正确、
   一致性 = 手算、加权 = 0.25×原值、监督块数正确、梯度只到分类头。
8. 四条件不改评测点：``apply_condition`` 只接收图像（签名断言），作用于同一批图像后
   uv/cls/mask 逐位不变；``clean`` 返回原值；四条件互不相同；条件名与配置一致。
9. 记录与身份：``train.epoch_columns()`` = 底座 127 列 + 本包 8 列；三组的检查点身份互不相同；
   组名 ``rgb_quality_<variant>``。
10. 条件收益表手算：``evaluate.build_analysis`` 的绝对分/退化增量/条件收益/正常输入变化与
    手工数一致；缺对照时不产生收益表；训练与评测的检查点身份同构。
11. 检查点装载：本包权重按 variant 身份装载；``clean`` 标签回退接受底座 ``_rgb_base`` 身份，
    ``blur`` 标签不接受底座权重（不会把别的组的权重静默当本组）。
"""
import copy
import inspect
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
IMAGE_DIR = HERE.parent                                     # full_training/experiments/image
BASE_DIR = IMAGE_DIR / "_rgb_base"
# 与 train.py / evaluate.py 相同的 bootstrap：BASE_DIR 排最前（底座模块平铺 import），
# 本包模块用包名 rgb_quality_consistency.* 导入，避免与底座 model.py 撞名。
if str(IMAGE_DIR) not in sys.path:
    sys.path.insert(0, str(IMAGE_DIR))
if str(BASE_DIR) in sys.path:
    sys.path.remove(str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR))

import model as basemodel                                    # noqa: E402  底座（不改）
import paths as pathmod                                      # noqa: E402
import pipeline                                              # noqa: E402
import record                                                # noqa: E402
import checkpoint                                            # noqa: E402
from rgb_quality_consistency import model as qmodel          # noqa: E402  本包
from rgb_quality_consistency import evaluate as evaluatemod   # noqa: E402  本包
from rgb_quality_consistency import train as trainmod        # noqa: E402  本包（只为查表头）

PASSED = []
CONFIG_PATH = HERE / "configs/rgb_quality_50ep.json"


def ok(name, detail=""):
    PASSED.append(name)
    print(f"[ok] {name}" + (f" — {detail}" if detail else ""))


def expect(condition, message):
    if not condition:
        raise SystemExit(f"[自检失败] {message}")


def expects_exit(function, message):
    try:
        function()
    except SystemExit:
        return
    raise SystemExit(f"[自检失败] {message}")


def expect_raises(error_type, function, message):
    try:
        function()
    except error_type:
        return
    raise SystemExit(f"[自检失败] {message}")


# ---------------------------------------------------------------- 1 协议与退化参数
def check_protocol():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(config)                 # 底座协议逐项核对（不许悄悄改协议）
    base_config = json.loads(pathmod.PROTOCOL_CONFIG.read_text(encoding="utf-8"))
    base_values = pathmod.verify_protocol(base_config)
    expect(values == base_values, "本包 values 与底座不一致：协议必须同底座")
    quality = qmodel.quality_settings(config)
    expect(tuple(config["evaluation"]["conditions"]) == qmodel.CONDITIONS,
           f"四条件必须是 {qmodel.CONDITIONS}")
    ok("协议与底座逐项一致 + 四条件顺序一致",
       f"epochs={values['epochs']} batch={values['batch_size']} seed={values['seed']} "
       f"input={values['input_hw']} conditions={list(qmodel.CONDITIONS)}")

    broken = copy.deepcopy(config)
    broken["quality"]["consistency"]["weight"] = 0.5
    expects_exit(lambda: qmodel.quality_settings(broken), "一致性权重被改后未报错")
    broken = copy.deepcopy(config)
    broken["quality"]["blur"]["sigma"] = 4.0
    expects_exit(lambda: qmodel.quality_settings(broken), "σ 被改后未报错")
    broken = copy.deepcopy(config)
    broken["quality"]["conditions"] = {"clean": "x"}
    expects_exit(lambda: qmodel.quality_settings(broken), "条件缺失未被拒")
    broken = copy.deepcopy(config)
    broken["evaluation"]["conditions"] = ["clean", "seen_blur"]
    expects_exit(lambda: qmodel.quality_settings(broken), "四条件被改后未报错")
    broken = copy.deepcopy(config)
    broken["protocol"]["epochs"] = 10
    expects_exit(lambda: pathmod.verify_protocol(broken), "训练轮次被改后未被底座协议拒绝")
    expect(quality["consistency"]["weight"] == qmodel.CONSISTENCY_WEIGHT == 0.25,
           "一致性权重应为 0.25")
    expect(quality["blur"]["batch_probability"] == qmodel.BLUR_PROBABILITY == 0.5,
           "模糊概率应为 50% 批次")
    ok("退化参数与常量互校 + 改坏必被拒",
       "weight=0.25 sigma=8 kernel=31 probability=0.5 motion=15 dark=0.2")


# ---------------------------------------------------------------- 2 模糊核与区域
def check_blur():
    top, bottom, left, right = qmodel.central_bounds(378, 672)
    expect((top, bottom, left, right) == (94, 283, 168, 504),
           f"中央区域不对：{(top, bottom, left, right)}")
    expect((top, bottom, left, right) == (378 // 4, 3 * 378 // 4, 672 // 4, 3 * 672 // 4),
           "区域必须与 corrupt_image 的 h//4:3h//4 同口径")
    expect((bottom - top) * 2 in (378, 379) and (right - left) * 2 in (672, 673),
           "区域应是中央半宽半高")
    ok("模糊区域 = 中央半宽半高",
       f"rows {top}:{bottom}（{bottom - top}/378）cols {left}:{right}（{right - left}/672）")

    kernel = qmodel.gaussian_kernel(31, 8.0)
    expect(kernel.shape == (31,), f"核长度应为 31，实际 {tuple(kernel.shape)}")
    expect(abs(float(kernel.sum()) - 1.0) < 1e-6, "核必须归一化")
    expect(torch.allclose(kernel, kernel.flip(0), atol=1e-7), "核必须对称")
    expect(float(kernel[15]) == float(kernel.max()), "峰必须在中心")
    ratio = float(kernel[16] / kernel[15])
    expect(abs(ratio - float(torch.exp(torch.tensor(-1.0 / 128.0)))) < 1e-6,
           f"相邻权重比应等于 exp(-1/(2σ²))，实际 {ratio}")
    # 由相邻权重比反解 σ（精确，不受 ±15 截断影响）；二阶矩会被截断压低，只作诊断打印
    sigma_fit = float((-1.0 / (2.0 * torch.log(torch.tensor(ratio)))).sqrt())
    expect(7.999 < sigma_fit < 8.001, f"由权重比反解的 σ 偏离 8：{sigma_fit}")
    coords = torch.arange(31, dtype=torch.float32) - 15
    sigma_moment = float((kernel * coords.square()).sum().sqrt())
    ok("高斯核 31×31、σ=8、归一化、对称",
       f"ratio={ratio:.6f} σ_fit={sigma_fit:.4f}（二阶矩 {sigma_moment:.4f}，"
       f"被 ±15 截断压低属正常）")

    generator = torch.Generator().manual_seed(7)
    image = torch.rand((2, 3, 128, 128), generator=generator)
    blurred = qmodel.central_gaussian_blur(image)
    top, bottom, left, right = qmodel.central_bounds(128, 128)
    outside = torch.ones_like(image, dtype=torch.bool)
    outside[..., top:bottom, left:right] = False
    expect(torch.equal(image[outside], blurred[outside]), "区域外像素必须逐位不变")
    expect(not torch.equal(image[..., top:bottom, left:right],
                           blurred[..., top:bottom, left:right]), "区域必须真的被模糊")
    # 独立实现：31×31 二维核 + 反射填充，验证可分离实现
    region = image[..., top:bottom, left:right]
    padded = F.pad(region, (15, 15, 15, 15), mode="reflect")
    two_d = (kernel[:, None] * kernel[None, :]).reshape(1, 1, 31, 31)
    expected_region = F.conv2d(padded, two_d.expand(3, 1, 31, 31), groups=3)
    expect(torch.allclose(expected_region, blurred[..., top:bottom, left:right], atol=1e-5),
           "可分离卷积结果与独立二维核卷积不一致")
    constant = torch.ones((1, 3, 64, 64))
    preserved = qmodel.central_gaussian_blur(constant)
    expect(torch.allclose(preserved, constant, atol=1e-6), "常量图模糊后应保持不变")
    single = qmodel.central_gaussian_blur(image[:1])
    expect(torch.allclose(single, blurred[:1], atol=1e-6), "批内各图应独立模糊")
    expect(blurred.dtype == image.dtype and blurred.shape == image.shape,
           "模糊必须保持形状与 dtype")
    expect_raises(ValueError, lambda: qmodel.central_gaussian_blur(torch.zeros((1, 3, 20, 20))),
                  "中央区域太小应报错")
    ok("模糊只改中央区域、区域外不变、可分离实现与二维核一致",
       f"outside 逐位相同；常量图保持；batch 独立；小图被拒")


# ---------------------------------------------------------------- 3 未见运动模糊
def check_motion():
    height, width = 5, 20
    rows = torch.arange(1, height + 1, dtype=torch.float32).reshape(1, 1, height, 1)
    image = rows.expand(2, 1, height, width).clone()          # 每行常数 → 水平模糊应不变
    blurred = qmodel.horizontal_motion_blur(image, 15)
    expect(blurred.shape == image.shape, "运动模糊必须保持形状")
    expect(torch.allclose(blurred, image, atol=1e-6), "逐行常数的图像水平模糊后应不变")

    ramp = torch.arange(width, dtype=torch.float32).reshape(1, 1, 1, width)
    image = ramp.expand(1, 1, 3, width).clone() + torch.arange(3, dtype=torch.float32).reshape(
        1, 1, 3, 1)
    blurred = qmodel.horizontal_motion_blur(image, 15)
    # 独立手算：numpy 反射填充 + 长度 15 滑动平均
    array = image[0, 0].numpy()
    expected = np.empty_like(array)
    for row in range(array.shape[0]):
        padded = np.pad(array[row], 7, mode="reflect")
        expected[row] = np.convolve(padded, np.ones(15) / 15.0, mode="valid")
    expect(np.allclose(blurred[0, 0].numpy(), expected, atol=1e-6),
           "运动模糊与 numpy 反射滑窗手算不一致")
    expect_raises(ValueError, lambda: qmodel.horizontal_motion_blur(image, 14),
                  "偶数长度核应被拒")
    ok("运动模糊 = 15 像素水平均匀核 + 反射填充（与手算一致）",
       "逐行常数保持、只沿列混叠、列边界反射")


# ---------------------------------------------------------------- 4 暗光条件
def check_dark():
    raw = np.random.default_rng(11).integers(0, 256, size=(2, 3, 8, 8)).astype(np.float64)
    mean = np.asarray(qmodel.IMAGENET_MEAN, dtype=np.float64).reshape(1, 3, 1, 1)
    std = np.asarray(qmodel.IMAGENET_STD, dtype=np.float64).reshape(1, 3, 1, 1)
    pixels = raw / 255.0
    normalized = torch.from_numpy(((pixels - mean) / std).astype(np.float32))
    expected = torch.from_numpy((((0.2 * pixels) - mean) / std).astype(np.float32))
    darkened = qmodel.darken(normalized, 0.2)
    expect(torch.allclose(darkened, expected, atol=1e-6),
           "暗光换算与「原图像素×0.2 再归一化」不等价")
    expect(torch.allclose(qmodel.apply_condition(normalized, "unseen_dark"), darkened),
           "apply_condition(unseen_dark) 必须等于 darken")
    expect_raises(ValueError, lambda: qmodel.darken(normalized, 1.5), "亮度因子 >1 应被拒")
    expect_raises(ValueError, lambda: qmodel.darken(normalized, 0.0), "亮度因子 0 应被拒")
    ok("亮度 ×0.2 = 原图像素×0.2 后归一化（float 等价）",
       f"factor={qmodel.DARK_FACTOR} 通道均值/方差换算一致")


# ---------------------------------------------------------------- 5 50% 批次判定
def check_decision():
    seed = 24549500
    first = qmodel.batch_blur_decision(seed, 3, 7, 0.5)
    expect(all(qmodel.batch_blur_decision(seed, 3, 7, 0.5) is first for _ in range(5)),
           "同 (seed, epoch, batch) 的判定必须恒定")
    values = [qmodel.batch_blur_decision(seed, epoch, batch, 0.5)
              for epoch in range(50) for batch in range(40)]
    rate = sum(values) / len(values)
    expect(0.40 <= rate <= 0.60, f"2000 批的模糊比例应接近 50%，实际 {rate:.3f}")
    expect(len(set(values)) == 2, "判定必须既出现模糊批也出现干净批")
    expect(qmodel.batch_blur_decision(seed, 0, 0, 0.0) is False, "概率 0 必须恒不模糊")
    expect(qmodel.batch_blur_decision(seed, 0, 0, 1.0) is True, "概率 1 必须恒模糊")
    expect_raises(ValueError, lambda: qmodel.batch_blur_decision(seed, 0, 0, 1.2),
                  "概率越界应被拒")
    torch_state = torch.get_rng_state().clone()
    numpy_state = np.random.get_state()[1].copy()
    qmodel.batch_blur_decision(seed, 1, 2, 0.5)
    expect(torch.equal(torch_state, torch.get_rng_state()), "判定必须不消耗全局 torch 随机流")
    expect(np.array_equal(numpy_state, np.random.get_state()[1]),
           "判定必须不消耗全局 numpy 随机流")
    expect(qmodel.mix_seed(seed, 3, 7) == pipeline.sample_seed(seed, 3, 7),
           "mix_seed 必须与底座 pipeline.sample_seed 同一算法")
    ok("50% 批次判定：确定性、无全局随机流、边界正确",
       f"2000 批比例={rate:.3f}；mix_seed 与底座同算法")


# ---------------------------------------------------------------- 6 一致性损失手算
def check_consistency():
    y, x = qmodel.block_index(torch.tensor([[[6.5, 6.5], [13.9, 13.9], [14.0, 14.0],
                                             [671.99, 377.99]]]), 27, 48)
    expect(int(y[0, 0]) == 0 and int(x[0, 0]) == 0, "块中心 6.5 应落在块 0")
    expect(int(x[0, 1]) == 0, "13.9 应仍在块 0")
    expect(int(x[0, 2]) == 1, "14.0 应进入块 1")
    expect(int(x[0, 3]) == 47 and int(y[0, 3]) == 26, "越界坐标应夹到最后一个块")
    ok("连续坐标 → 14×14 粗块号（27×48）映射正确",
       "6.5→0, 13.9→0, 14.0→1, 边界夹紧")

    clean = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[10.0, 20.0], [30.0, 40.0]]]).unsqueeze(0)
    blur = clean.clone()
    blur[0, 0, 0, 0] += 0.5
    blur[0, 1, 0, 0] -= 2.0
    blur[0, 0, 1, 1] += 1.5
    uv = torch.tensor([[[6.5, 6.5], [20.5, 20.5]]])
    mask = torch.ones((1, 2), dtype=torch.bool)
    loss, info = qmodel.supervised_block_consistency(clean, blur, uv, mask, patch=14)
    # 手算（beta=1：|d|<1 用 0.5d²，|d|>=1 用 |d|-0.5）：
    # 0.5→0.125, 2→1.5, 1.5→1.0, 0→0，和=2.625，元素数=2 块×2 通道=4
    expected = (0.125 + 1.5 + 1.0 + 0.0) / 4.0
    expect(abs(float(loss) - expected) < 1e-6, f"一致性手算不符：{float(loss)} != {expected}")
    expect(info == {"blocks": 2, "elements": 4}, f"块/元素计数不对：{info}")
    ok("有监督块 Smooth L1 手算一致（块级等权、beta=1）",
       f"loss={float(loss):.6f} blocks={info['blocks']} elements={info['elements']}")

    duplicate_uv = torch.tensor([[[6.5, 6.5], [7.0, 7.0]]])   # 两个点同一块
    loss_dup, info_dup = qmodel.supervised_block_consistency(clean, blur, duplicate_uv,
                                                             mask, patch=14)
    expected_dup = (0.125 + 1.5) / 2.0                         # 单块 × 2 通道
    expect(info_dup == {"blocks": 1, "elements": 2}, f"同块多点应去重：{info_dup}")
    expect(abs(float(loss_dup) - expected_dup) < 1e-6, "同块多点的损失应块级等权")
    empty_loss, empty_info = qmodel.supervised_block_consistency(
        clean, blur, uv, torch.zeros((1, 2), dtype=torch.bool), patch=14)
    expect(empty_loss is None and empty_info["blocks"] == 0, "无有效监督块时应返回 None")
    partial_loss, partial_info = qmodel.supervised_block_consistency(
        clean, blur, uv, torch.tensor([[True, False]]), patch=14)
    expect(partial_info["blocks"] == 1, "部分 mask 只应计入有效点所在块")
    expect(abs(float(partial_loss) - (0.125 + 1.5) / 2.0) < 1e-6, "部分 mask 的损失不对")
    ok("同块点去重、空 mask 返回 None、部分 mask 只算有效块")

    clean_grad = clean.clone().requires_grad_(True)
    blur_grad = blur.clone().requires_grad_(True)
    loss, _ = qmodel.supervised_block_consistency(clean_grad, blur_grad, uv, mask, patch=14)
    loss.backward()
    expect(clean_grad.grad is None, "目标分支必须 detach（干净侧不应有梯度）")
    expect(blur_grad.grad is not None, "学生分支必须有梯度")
    expected_grad = torch.zeros_like(blur_grad)
    expected_grad[0, 0, 0, 0] = 0.5 / 4.0
    expected_grad[0, 1, 0, 0] = -1.0 / 4.0                     # |d|>=1 的梯度是 sign(d)
    expected_grad[0, 0, 1, 1] = 1.0 / 4.0                      # |d|>=1 的梯度是 sign(d)
    expect(torch.allclose(blur_grad.grad, expected_grad, atol=1e-6),
           f"学生梯度的 Smooth L1 手算不符：{blur_grad.grad}")
    ok("目标分支 detach + 学生梯度 = Smooth L1 手算值")


# ---------------------------------------------------------------- 7 双前向封装
class TinyEncoder(nn.Module):
    """桩编码器：patch=14 的步幅卷积，形状与冻结 DINOv2 token 网格同构（不建真实权重）。"""

    def __init__(self, channels=8, input_hw=(56, 56), patch=14):
        super().__init__()
        self.channels = int(channels)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.patch = int(patch)
        self.grid = (self.input_hw[0] // self.patch, self.input_hw[1] // self.patch)
        self.name = "smoke-tiny-encoder"
        self.calls = 0
        self.grad_enabled = []
        self.project = nn.Conv2d(3, self.channels, kernel_size=self.patch, stride=self.patch)

    def forward(self, image):
        self.calls += 1
        self.grad_enabled.append(bool(torch.is_grad_enabled()))
        return self.project(image)


def check_dual_forward():
    torch.manual_seed(0)
    encoder = TinyEncoder()
    model = basemodel.RGBSparseSegmentor(encoder, hidden=4, classes=3)
    generator = torch.Generator().manual_seed(3)
    clean_image = torch.rand((1, 3, 56, 56), generator=generator)
    blur_image = qmodel.central_gaussian_blur(clean_image)
    uv = torch.tensor([[[6.5, 6.5], [34.5, 34.5]]])
    mask = torch.ones((1, 2), dtype=torch.bool)

    dual = qmodel.DualForward(weight=qmodel.CONSISTENCY_WEIGHT)
    result = dual(model, blur_image, clean_image, uv, mask)
    expect(encoder.calls == 2, f"双前向必须恰好两次编码器前向，实际 {encoder.calls}")
    expect(encoder.grad_enabled == [False, False],
           f"两次编码器前向都必须在 no_grad 下：{encoder.grad_enabled}")
    expect(tuple(result["logits"].shape) == (1, 2, 3), f"logits 形状不对：{result['logits'].shape}")
    expect(result["logits"].requires_grad, "学生分支 logits 必须带梯度")
    expect(result["blocks"] == 2, f"监督块应为 2（两点两块），实际 {result['blocks']}")

    with torch.no_grad():
        clean_map = model.head(model.features(clean_image).float())
        blur_map = model.head(model.features(blur_image).float())
        expected, expected_info = qmodel.supervised_block_consistency(
            clean_map, blur_map, uv, mask, patch=14)
    expect(abs(float(result["consistency"]) - float(expected)) < 1e-6,
           f"封装内一致性应与手算一致：{float(result['consistency'])} != {float(expected)}")
    expect(abs(float(result["weighted"]) - 0.25 * float(expected)) < 1e-6,
           "加权一致性应等于 0.25 × 原值")
    result["weighted"].backward()
    expect(model.head.classify.weight.grad is not None, "梯度必须回传到分类头")
    expect(encoder.project.weight.grad is None, "冻结编码器（桩）不应有梯度")
    ok("双前向封装：两次共享编码器前向、no_grad、一致性手算、0.25 加权、梯度只到分类头",
       f"consistency={float(result['consistency']):.6f} blocks={result['blocks']}")

    empty = dual(model, blur_image, clean_image, uv, torch.zeros((1, 2), dtype=torch.bool))
    expect(empty["consistency"] is None and empty["weighted"] is None,
           "整批无监督块时封装的 consistency/weighted 必须是 None")
    expect_raises(ValueError, lambda: qmodel.DualForward(weight=-0.1), "负权重应被拒")
    ok("空监督批的一致性为 None + 负权重被拒")


# ---------------------------------------------------------------- 8 四条件不改评测点
def check_conditions():
    signature = inspect.signature(qmodel.apply_condition)
    expect(tuple(signature.parameters) == ("images", "condition"),
           f"apply_condition 只允许 (images, condition)，实际 {tuple(signature.parameters)}")
    generator = torch.Generator().manual_seed(5)
    image = torch.rand((2, 3, 128, 128), generator=generator)
    uv = torch.rand((2, 6, 2), generator=generator) * 100.0
    cls = torch.randint(0, 16, (2, 6), generator=generator)
    mask = torch.ones((2, 6), dtype=torch.bool)
    uv_before, cls_before, mask_before = uv.clone(), cls.clone(), mask.clone()
    outputs = {}
    for condition in qmodel.CONDITIONS:
        outputs[condition] = qmodel.apply_condition(image, condition)
        expect(torch.equal(uv, uv_before) and torch.equal(cls, cls_before)
               and torch.equal(mask, mask_before),
               f"{condition} 之后评测点/标签被改动（条件必须只作用于图像）")
        expect(outputs[condition].shape == image.shape
               and outputs[condition].dtype == image.dtype,
               f"{condition} 的输出形状/dtype 变了")
        expect(torch.equal(outputs[condition], qmodel.apply_condition(image, condition)),
               f"{condition} 必须确定性")
    expect(torch.equal(outputs["clean"], image), "clean 条件必须返回原图")
    expect(torch.equal(outputs["seen_blur"], qmodel.central_gaussian_blur(image)),
           "seen_blur 必须等于训练同参数模糊")
    expect(torch.equal(outputs["unseen_motion"], qmodel.horizontal_motion_blur(image)),
           "unseen_motion 必须等于 15 像素水平运动模糊")
    expect(torch.equal(outputs["unseen_dark"], qmodel.darken(image)),
           "unseen_dark 必须等于亮度 ×0.2")
    names = list(qmodel.CONDITIONS)
    pairs = [(a, b) for index, a in enumerate(names) for b in names[index + 1:]]
    expect(all(not torch.equal(outputs[a], outputs[b]) for a, b in pairs),
           f"四个条件必须产生互不相同的图像（否则退化条件重复）：{pairs}")
    expect_raises(ValueError, lambda: qmodel.apply_condition(image, "rain"),
                  "未知条件应被拒")
    ok("四条件只改图像、不改评测点/标签；clean 原值；四条件互不相同",
       f"{list(qmodel.CONDITIONS)}")


# ---------------------------------------------------------------- 9 记录列与检查点身份
def check_records():
    base_columns = record.epoch_columns()
    columns = trainmod.epoch_columns()
    expect(len(base_columns) == 127, f"底座表头应为 127 列，实际 {len(base_columns)}")
    expect(len(columns) == len(base_columns) + len(trainmod.QUALITY_COLUMNS),
           "本包表头必须是底座列 + 质量列")
    expect(len(trainmod.QUALITY_COLUMNS) == 8,
           f"质量列应为 8 个，实际 {trainmod.QUALITY_COLUMNS}")
    for name in ("variant", "train_blur_batches", "train_loss_ce",
                 "train_loss_consistency_raw", "train_loss_consistency_weighted"):
        expect(name in columns, f"epochs.csv 缺少质量字段 {name}")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(config)
    identities = {variant: trainmod.protocol_identity(config, values, variant, None)
                  for variant in qmodel.VARIANTS}
    expect(identities["clean"] != identities["blur"]
           and identities["blur"] != identities["blur_consistency"],
           "三组检查点身份必须互不相同（否则错误续训/评测会被接受）")
    expect(identities["blur"]["values"]["variant"] == "blur", "身份里必须记录 variant")
    expect(qmodel.treatment("blur_consistency") == "rgb_quality_blur_consistency",
           "组名格式不对")
    expect_raises(SystemExit, lambda: qmodel.verify_variant("rain"), "未知变体应被拒")
    # 表头 + 一行记录的落盘往返：确认 135 列（127 + 8）能真的写读，不只在常量里对齐
    matrix = record.new_matrix()
    record.accumulate(matrix, np.array([0, 1, 2]), np.array([0, 1, 2]))
    validation = record.scores(matrix)
    validation.update(images=3, valid_pixels=3, empty_images=0, loss=0.5)
    training = {"images": 3, "valid_pixels": 3, "empty_images": 0, "batches": 1,
                "updates": 1, "amp_skipped": 0, "loss": 0.5,
                "class_support": [1] + [0] * (len(record.CLASS_NAMES) - 1)}
    best = {"epoch": 1, "validation": record.public_metrics(validation)}
    row = record.epoch_row(
        epoch=1, training=training,
        lr={"first": 1e-3, "last": 1e-3, "min": 1e-3, "max": 1e-3},
        validation=validation, best=best,
        timings={"train_seconds": 1.0, "val_seconds": 0.5, "train_peak_bytes": 1024,
                 "val_peak_bytes": 2048, "scene_confusion": "scene_confusion.npz",
                 "scene_frames": 3, "scene_source": "smoke"})
    row.update({"variant": "blur_consistency", "train_blur_batches": 1, "train_clean_batches": 0,
                "train_consistency_batches": 1, "train_consistency_blocks": 2,
                "train_loss_ce": 0.5, "train_loss_consistency_raw": 0.01,
                "train_loss_consistency_weighted": 0.0025})
    with tempfile.TemporaryDirectory() as folder:
        csv_path = Path(folder) / "epochs.csv"
        record.write_epoch_row(csv_path, row, columns)
        lines = csv_path.read_text(encoding="utf-8").splitlines()
    expect(len(lines) == 2, f"epochs.csv 应有表头 + 1 行，实际 {len(lines)} 行")
    expect(all(len(line.split(",")) == len(columns) == 135 for line in lines),
           f"epochs.csv 每行应为 {len(columns)} 列（含表头）")
    ok("epochs.csv 底座 127 列 + 本包 8 列 = 135 列；落盘往返正确",
       "variant/blur_batches/loss_ce/consistency_raw/consistency_weighted 均在表头")


# ---------------------------------------------------------------- 10 条件收益表手算
def fake_group(scores):
    """构造一组 metrics（只留 build_analysis 用到的字段），数值全部可控以便手算。"""
    return {condition: {"sparse_miou_pct": scores[condition],
                        "miou_all16_pct": scores[condition] - 1.0,
                        "macc_pct": scores[condition] + 1.0,
                        "oa_pct": scores[condition] + 2.0,
                        "eval_points": 1000}
            for condition in qmodel.CONDITIONS}


def check_analysis():
    groups = {
        "clean": fake_group({"clean": 50.0, "seen_blur": 50.0,
                             "unseen_motion": 50.0, "unseen_dark": 50.0}),
        "blur": fake_group({"clean": 50.0, "seen_blur": 45.0,
                            "unseen_motion": 46.0, "unseen_dark": 40.0}),
        "blur_consistency": fake_group({"clean": 50.0, "seen_blur": 46.5,
                                        "unseen_motion": 47.5, "unseen_dark": 41.0}),
    }
    analysis = evaluatemod.build_analysis(groups, "blur", "blur_consistency")
    expect(len(analysis["table"]) == 12, "三组×四条件应有 12 行绝对分")
    expect(len(analysis["condition_gain"]) == 3, "应有三条新方法条件收益（三个退化条件）")
    expect(analysis["degradation"]["blur"]["seen_blur"]["increment_vs_own_clean_pct"] == -5.0,
           "退化增量 = 条件分 − 本组 clean 分，应为 −5")
    expect(analysis["degradation"]["blur"]["seen_blur"]["drop_vs_own_clean_pct"] == 5.0,
           "退化下降应为 +5")
    expect(analysis["degradation"]["clean"]["seen_blur"]["increment_vs_own_clean_pct"] == 0.0,
           "clean 组无退化，增量应为 0")
    expect(analysis["normal_increment_pct"] == {"clean": 0.0, "blur": 0.0,
                                                "blur_consistency": 0.0},
           f"正常输入变化应全为 0：{analysis['normal_increment_pct']}")
    gains = {row["condition"]: row for row in analysis["condition_gain"]}
    expected_gain = {"seen_blur": 1.5, "unseen_motion": 1.5, "unseen_dark": 1.0}
    for condition, wanted in expected_gain.items():
        row = gains[condition]
        expect(abs(row["condition_gain_pct"] - wanted) < 1e-9,
               f"{condition} 条件收益手算不符：{row['condition_gain_pct']} != {wanted}")
        expect(abs(row["condition_gain_pct"]
                   - (row["relative_degraded_pct"] - row["normal_input_change_pct"])) < 1e-12,
               "条件收益必须等于 (new_D − control_D) − 正常差")
        expect(abs(row["condition_gain_pct"]
                   - (row["control_degradation_drop_pct"]
                      - row["new_degradation_drop_pct"])) < 1e-12,
               "条件收益必须等于 control 退化下降 − new 退化下降")
    ok("条件收益表手算一致（退化增量、正常差单列、两种等价写法）",
       "gains=seen_blur 1.5 / unseen_motion 1.5 / unseen_dark 1.0（pp）")

    # 正常输入变化必须单列、不能被算成鲁棒性：new 的 clean 分降 1 分时，收益变成 2.5 而不是 1.5
    groups["blur_consistency"] = fake_group({"clean": 49.0, "seen_blur": 46.5,
                                             "unseen_motion": 47.5, "unseen_dark": 41.0})
    analysis = evaluatemod.build_analysis(groups, "blur", "blur_consistency")
    row = [item for item in analysis["condition_gain"] if item["condition"] == "seen_blur"][0]
    expect(abs(row["normal_input_change_pct"] + 1.0) < 1e-12, "正常输入变化应为 −1")
    expect(abs(row["relative_degraded_pct"] - 1.5) < 1e-12, "退化下的相对差应仍为 1.5")
    expect(abs(row["condition_gain_pct"] - 2.5) < 1e-12,
           f"条件收益应为 2.5（正常差被单列而不是被忽略）：{row['condition_gain_pct']}")
    expect(evaluatemod.build_analysis({"clean": groups["clean"]}, "blur",
                                      "blur_consistency")["condition_gain"] == [],
           "缺少对照/新方法时不应产生条件收益表")
    ok("正常输入变化单列、不并入条件收益；缺对照时不产生收益表")


# ---------------------------------------------------------------- 11 检查点身份与装载
def check_checkpoints():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(config)
    for variant in qmodel.VARIANTS:
        expect(trainmod.protocol_identity(config, values, variant, None)
               == evaluatemod.protocol_identity(config, values, variant, None),
               f"{variant} 的训练/评测检查点身份必须同构")
    torch.manual_seed(1)
    model = basemodel.RGBSparseSegmentor(TinyEncoder(), hidden=4, classes=3)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        ours, base = folder / "ours.pth", folder / "base.pth"
        checkpoint.save_best(ours, model, epoch=3,
                             protocol=trainmod.protocol_identity(config, values, "clean", None),
                             validation={"sparse_miou_pct": 11.0})
        checkpoint.save_best(base, model, epoch=4,
                             protocol=evaluatemod.base_identity(None, values),
                             validation={"sparse_miou_pct": 12.0})
        epoch, _, _, source = evaluatemod.load_weight(ours, "clean", model, config, values, None)
        expect(epoch == 3 and source == "rgb_quality_consistency",
               f"本包 clean 权重应按本包身份装载：epoch={epoch} source={source}")
        epoch, _, _, source = evaluatemod.load_weight(base, "clean", model, config, values, None)
        expect(epoch == 4 and source == "rgb_base",
               f"clean 标签应回退接受底座权重：epoch={epoch} source={source}")
        expect_raises(ValueError,
                      lambda: evaluatemod.load_weight(base, "blur", model, config, values, None),
                      "blur 标签不能接受底座/别的组的权重")
    ok("检查点装载：本包身份按 variant、clean 回退底座身份、blur 拒绝底座权重")


def main():
    checks = (check_protocol, check_blur, check_motion, check_dark, check_decision,
              check_consistency, check_dual_forward, check_conditions, check_records,
              check_analysis, check_checkpoints)
    for check in checks:
        check()
    print(f"\n[smoke] 全部通过：{len(PASSED)} 项断言（纯 CPU；未读数据、未建 DINOv2、未训练）")
    print("[smoke] 注意：本自检不代替服务器真实训练/评测；四条件真实分数与显存仍需 GPU 实测。")


if __name__ == "__main__":
    main()
