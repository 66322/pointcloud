"""V3 视觉/语义条件与压力/TTA 入口的本地 CPU 测试（零真值、零训练、零服务器）。

被测文件（写范围仅这三份新文件）::

    full_training/experiments/v3/conditions/visual_conditions.py
    full_training/experiments/v3/conditions/stress.py
    full_training/tests/test_v3_conditions_visual.py   ← 本文件

运行（无需 pytest；纯 assert，可被 pytest 收集，也可直接执行）::

    python -B full_training/tests/test_v3_conditions_visual.py
    # 或从 full_training 目录：
    python -B tests/test_v3_conditions_visual.py

覆盖要点
--------
- 默认全关：``build_visual_condition()`` / ``PIComposition()`` 无参数、零增量等价。
- 连续浅层 RGB：两层 3×3/stride2/pad1 3→16→32、95×168、卷积中心连续采样、[S,S−L]
  与同宽复制 [S,S] 首对照（同参数量）、64 维隐层、零末投影；实际换图/换 UV 换输出；
  梯度到达卷积/隐层/末投影；非法/NaN UV 行严格零输出且不产生梯度。
- I08a：DINO 第 12/18 块各降 64、3×3 复制边界低通 L 与 R−L、1×1 压回 64、拼层投影、
  [R,R] 同宽首对照（同参数量）；冻结编码器 hook 抓取、去非空间 token、27×48 核实、
  每层调用次数；两层特征各自影响输出、梯度到达两层。
- 分层供给：24 块末层→40 cm、12 块→5 cm、20/10 cm 不变；both24 首对照两级均 24 块、
  投影宽度/参数量一致；仅相应块影响相应层；梯度路径；DINO 抓取次数（hierarchical
  {12:1,24:1}；both24 {24:1}）。
- F04b ``coarse_semantic_fine_detail``：默认入口与旧 model.py 的计划逐项一致；组合
  视觉条件不改变计划、5 cm 仍受跨块目标行门控；``combine_f04b_*`` 不让非目标行收到
  视觉增量。
- PI：四组开关、默认零增量、只开一侧只调用一侧、两侧相加（张量/同键字典）、关闭侧
  不注册参数；与默认关闭视觉条件组合保持零增量等价。
- 无真值推理：公开前向/入口签名不含标签/类别/目标真值参数，且只凭图像/特征/UV 可跑。
- 边界：``u=671.99``、``v=377.99`` 合法；``u=672``、``v=378``、负值、NaN/Inf 非法；
  yaw 0° 逐位还原；偏航出界分解与 UV 位移；反射边界高斯模糊与过曝区域外逐位不变。
- TTA：``tta=1`` 显式恒等组（transforms=()、pipelines=[[]]）；``tta=10`` 十组唯一
  五尺度×原/翻清单、恒等几何组 index=2、非法数量报错。
- 掉线：六路单路掉线各自只关一列；连续 5 帧随机 2 路按种子/场景/段号确定、尾段不跨
  场景、打乱全局帧序不变、掩码只改对应列。
- 压力清单：13 个条件与 v3_protocol.json 参数逐项一致。
- 实际计时入口：warmup 不计入 timed 统计但确实被调用；逐次样本可复算；按条件逐个真实
  调用并记录 CPU/CUDA 同步事实。

环境说明：本机 torch 2.7.1+cpu 在 ``grid_sample`` 反向遇到 NaN 坐标时会触发访问冲突
（0xC0000005）。被测采样器已把非法/不可见行的 UV 先替换为安全值再送 ``grid_sample``、
输出由掩码严格置零；本测试因此同时验证含 NaN/Inf 行的反向能正常完成。测试进程使用
单线程（``torch.set_num_threads(1)``）保证 CPU 数值/耗时稳定，不改变被测模块行为。
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# CPU 单测：固定单线程，避免多线程调度引入的耗时抖动；对结果数值无影响。
torch.set_num_threads(1)

FULL_TRAINING = Path(__file__).resolve().parents[1]
REPO_ROOT = FULL_TRAINING.parent
CONDITIONS_DIR = FULL_TRAINING / "experiments" / "v3" / "conditions"
PROTOCOL_FILE = FULL_TRAINING / "experiments" / "v3" / "v3_protocol.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# 独立模块名：即使被 pytest 与其他 V3 测试收集在同一进程也不与 condpoint 的模块名冲突。
vc = _load_module("_test_v3_conditions_visual_module", CONDITIONS_DIR / "visual_conditions.py")
stress = _load_module("_test_v3_stress_module", CONDITIONS_DIR / "stress.py")
_OLD_F04B = _load_module("_test_v3_old_scale_division_model",
                         FULL_TRAINING / "experiments" / "fusion" / "scale_division" / "model.py")


# ===========================================================================
# 公共测试辅助
# ===========================================================================
def _seed(value: int = 0) -> None:
    torch.manual_seed(value)
    np.random.seed(value)


def _randomize_outputs(module: nn.Module, seed: int = 1, scale: float = 0.05) -> None:
    """把零初始化末投影改为非零（仅测试梯度/真实换输入；默认零末投影由专门测试检查）。"""
    torch.manual_seed(seed)
    projections = module.output_projections()
    assert projections, f"{type(module).__name__} 应有可训练末投影"
    with torch.no_grad():
        for projection in projections:
            projection.weight.normal_(0.0, scale)
            projection.bias.normal_(0.0, scale * 0.5)


def _uv_batch(batch: int = 2) -> torch.Tensor:
    """[B,5,2]：前三行合法（含 671.99/377.99 边界），后两行非法（u=672、NaN）。"""
    row = [[100.2, 50.7], [336.0, 189.0], [671.99, 377.99], [672.0, 0.0], [float("nan"), 1.0]]
    return torch.tensor([row for _ in range(batch)], dtype=torch.float32)


def _features(batch: int = 2, channels: int = 8, seed: int = 1,
              blocks: tuple[int, ...] = (12, 18, 24)) -> dict[int, torch.Tensor]:
    generator = torch.Generator().manual_seed(int(seed))
    return {block: torch.randn(batch, channels, 27, 48, generator=generator) for block in blocks}


class _FakeBlock(nn.Module):
    """假 ViT block：逐通道乘一个固定 scale（让每层输出不同且依赖输入）。"""

    def __init__(self, channels: int, index: int):
        super().__init__()
        self.register_buffer("scale", torch.linspace(1.0, 1.5, channels) * (1.0 + 0.03 * index))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens * self.scale


class _FakeViT(nn.Module):
    def __init__(self, blocks: int = 24, channels: int = 8, prefix: int = 5):
        super().__init__()
        self.blocks = nn.ModuleList([_FakeBlock(channels, index) for index in range(blocks)])
        self.num_prefix_tokens = int(prefix)
        self.norm = nn.LayerNorm(channels)


class _FakeEncoder(nn.Module):
    """与冻结 DINOv2 同接口的轻量假编码器：vit.blocks / num_prefix_tokens / norm / grid /
    channels / input_hw；输出 [B, prefix+1296, C] token，前缀 token 填 7.0 以验证被去掉。"""

    def __init__(self, blocks: int = 24, channels: int = 8, grid: tuple[int, int] = (27, 48),
                 prefix: int = 5, input_hw: tuple[int, int] = (378, 672)):
        super().__init__()
        self.vit = _FakeViT(blocks, channels, prefix)
        self.embed = nn.Conv2d(3, channels, kernel_size=14, stride=14)
        self.grid = tuple(grid)
        self.channels = int(channels)
        self.input_hw = tuple(input_hw)
        self.prefix = int(prefix)
        generator = torch.Generator().manual_seed(11)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(self.embed.weight.shape, generator=generator) * 0.1)
            self.embed.bias.zero_()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def prefix_tokens(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(images).flatten(2).transpose(1, 2)          # [B, 27*48, C]
        prefix = torch.full((int(images.shape[0]), self.prefix, self.channels), 7.0)
        return torch.cat((prefix, tokens), dim=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.prefix_tokens(images)
        for block in self.vit.blocks:
            tokens = block(tokens)
        return tokens


class _BypassEncoder(_FakeEncoder):
    """有 blocks 但 forward 不经过它们：用于验证 tap 抓不到层时明确报错。"""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.zeros(int(images.shape[0]), self.prefix + 27 * 48, self.channels)


class _DummyPoint(nn.Module):
    def __init__(self, width: int = 4, fill: float = 2.0):
        super().__init__()
        self.gain = nn.Parameter(torch.full((width,), float(fill)))
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return x * self.gain


class _DummyVisual(nn.Module):
    def __init__(self, width: int = 4, fill: float = 3.0):
        super().__init__()
        self.gain = nn.Parameter(torch.full((width,), float(fill)))
        self.calls = 0

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return torch.ones(int(uv.shape[0]), int(uv.shape[1]), int(self.gain.numel())) * self.gain


class _ContainerPoint(nn.Module):
    """模拟无可用 forward 的点侧容器（如 condpoint.PointConditions）：只暴露代理方法。"""

    def __init__(self, fill: float = 2.5):
        super().__init__()
        self.gain = nn.Parameter(torch.full((4,), float(fill)))
        self.calls = 0

    def forward(self, *args, **kwargs):  # pragma: no cover - 被调用即测试失败
        raise AssertionError("容器自身不可直接调用；PIComposition 应通过 point_method 调用代理方法")

    def p10c_residual(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return x * self.gain


class _DummyDictPoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.calls = 0

    def forward(self, out: torch.Tensor) -> dict[str, torch.Tensor]:
        self.calls += 1
        return {"40cm": out * 1.0, "5cm": out * self.scale}


class _PlainContainerPoint:
    """非 nn.Module 的代理容器：不能被直接调用，但暴露 p10c_residual 方法。"""

    def __init__(self, fill: float = 4.0):
        self.fill = float(fill)
        self.calls = 0

    def p10c_residual(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return x * self.fill


def _dense_reflect_blur_reference(images: torch.Tensor, kernel_size: int = 11,
                                  sigma: float = 2.0) -> torch.Tensor:
    """整幅图 reflect 补边 + 稠密二维高斯核 + 只取中心区域替换的独立参考实现（float64）。"""
    work = images.double()
    batch, channels, height, width = work.shape
    pad = kernel_size // 2
    kernel_1d = stress.gaussian_kernel_1d(kernel_size, sigma).double()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    padded = F.pad(work, (pad, pad, pad, pad), mode="reflect")
    flat = padded.reshape(1, batch * channels, height + 2 * pad, width + 2 * pad)
    weight = kernel_2d.reshape(1, 1, kernel_size, kernel_size).expand(
        batch * channels, 1, kernel_size, kernel_size).contiguous()
    blurred = F.conv2d(flat, weight, groups=batch * channels).reshape(batch, channels, height, width)
    top, bottom, left, right = stress.front_region_bounds(height, width)
    output = work.clone()
    output[..., top:bottom, left:right] = blurred[..., top:bottom, left:right]
    return output.float()


def _front_camera_geometry():
    """合成前视相机：相机到自车位姿（nuScenes 自车 x 前/y 左/z 上），378×672 内参。"""
    # 相机系 x 右→自车 -y，y 下→自车 -z，z 前→自车 +x；相机中心在自车前上方。
    rotation = np.array([[0.0, 0.0, 1.0],
                         [-1.0, 0.0, 0.0],
                         [0.0, -1.0, 0.0]], dtype=np.float64)
    translation = np.array([1.0, 0.0, 1.5], dtype=np.float64)
    fx = fy = 350.0
    cx, cy = 336.0, 189.0
    intrinsic = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rotation, translation, intrinsic, fx, fy, cx, cy


def _ego_from_uv(u: float, v: float, *, z: float = 10.0) -> np.ndarray:
    rotation, translation, _, fx, fy, cx, cy = _front_camera_geometry()
    camera = np.array([(u - cx) / fx * z, (v - cy) / fy * z, z], dtype=np.float64)
    return rotation @ camera + translation


def _chunk_reference_order(seed: int, scene: str, chunk: int) -> tuple[str, ...]:
    """测试内独立复算段随机顺序（文档化派生：sha256 前 8 字节 + SeedSequence + PCG64）。"""
    text = f"v3-chunk-drop|{int(seed)}|{scene}|{int(chunk)}|6"
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    sequence = np.random.SeedSequence([int(seed), int.from_bytes(digest[:8], "big"), int(chunk), 6])
    permutation = np.random.Generator(np.random.PCG64(sequence)).permutation(6)
    return tuple(stress.RING[int(index)] for index in permutation)


# ===========================================================================
# 一、默认关闭 / 工厂 / 无真值接口
# ===========================================================================
def test_default_off_is_parameter_free_and_zero_increment():
    _seed(0)
    image = torch.rand(2, 3, 378, 672)
    uv = torch.tensor([[[10.0, 20.0], [671.99, 377.99]], [[336.0, 189.0], [672.0, 0.0]]])
    for spec in (None, "off", "OFF", "", "none"):
        module = vc.build_visual_condition(spec) if spec != "OFF" else vc.build_visual_condition("OFF")
        assert isinstance(module, vc.OffVisualCondition), spec
        assert vc.count_parameters(module) == 0 and len(list(module.parameters())) == 0
        info = module.describe()
        assert info["enabled"] is False and info["condition"] == "off" and info["parameter_count"] == 0
        assert module.output_projections() == ()
        out_a = module(image=image, uv=uv)
        out_b = module(image=torch.zeros_like(image), uv=uv)
        assert tuple(out_a.shape) == (2, 2, 1024) and out_a.dtype == torch.float32
        assert torch.equal(out_a, torch.zeros_like(out_a)) and torch.equal(out_a, out_b)
        # 直接调用 build_condition 别名同样默认关闭
        assert isinstance(vc.build_condition(), vc.OffVisualCondition)
    # 关闭条件不接受变体；未知条件明确失败
    for args in (("off", "split"), ("bogus", None), ("shallow_rgb", "rr"), ("i08a", "copy"),
                 ("hierarchy", "split"), ("shallow_rgb", "both24")):
        try:
            vc.build_visual_condition(*args)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"应拒绝非法条件/变体 {args}")
    # build_visual_condition 的默认参数就是关闭
    assert inspect.signature(vc.build_visual_condition).parameters["visual"].default is None


def test_factory_variants_construct_expected_classes_and_validate():
    _seed(0)
    expected_classes = {"shallow_rgb": vc.ShallowRGBIncrement, "i08a": vc.I08aIncrement,
                        "hierarchy": vc.HierarchicalIncrement}
    for name, variants in vc.VARIANTS.items():
        assert variants == vc.VARIANTS[name]
        for variant in variants:
            kwargs = {"encoder_channels": 8} if name in ("i08a", "hierarchy") else {}
            module = vc.build_visual_condition(name, variant, **kwargs)
            assert isinstance(module, expected_classes[name])
            info = module.describe()
            assert info["condition"] == name and info["variant"] == variant and info["enabled"] is True
            assert info["parameter_count"] == vc.count_parameters(module) > 0
            assert torch.count_nonzero(module.output_projections()[-1].weight) == 0
            assert torch.count_nonzero(module.output_projections()[-1].bias) == 0
    # 默认变体
    assert vc.build_visual_condition("shallow_rgb").variant == "split"
    assert vc.build_visual_condition("i08a", encoder_channels=8).variant == "split"
    assert vc.build_visual_condition("hierarchy", encoder_channels=8).variant == "hierarchical"
    # hierarchy 只有 1×1 降维 + 线性回投，不接受 hidden
    try:
        vc.build_visual_condition("hierarchy", "hierarchical", hidden=64, encoder_channels=8)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("hierarchy 不应接受 hidden")
    # build_f04b_entry 也默认关闭
    assert inspect.signature(vc.build_f04b_entry).parameters["visual"].default is None
    # PIComposition 默认全关
    assert vc.PIComposition().p_enabled is False and vc.PIComposition().i_enabled is False


def test_public_inference_interfaces_have_no_truth_inputs():
    exact_forbidden = {"label", "labels", "segment", "segments", "target", "targets", "gt",
                       "ground_truth", "truth", "class", "classes", "category", "categories",
                       "semantic", "miou", "confusion", "eval_points"}
    substring_forbidden = ("label", "segment", "ground_truth")

    def parameter_names(fn) -> list[str]:
        return [p.name.lower() for p in inspect.signature(fn).parameters.values()
                if p.name != "self"
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                              inspect.Parameter.POSITIONAL_OR_KEYWORD,
                              inspect.Parameter.KEYWORD_ONLY)]

    functions = [
        vc.ShallowRGBIncrement.forward, vc.I08aIncrement.forward, vc.HierarchicalIncrement.forward,
        vc.OffVisualCondition.forward, vc.PIComposition.forward,
        vc.build_visual_condition, vc.build_f04b_entry, vc.combine_f04b_fine_residual,
        vc.combine_f04b_coarse_features, vc.add_increments,
        stress.apply_camera_condition, stress.chunked_camera_dropout, stress.chunk_camera_order,
        stress.ego_vertical_yaw_matrix, stress.yaw_extrinsic, stress.project_ego_points,
        stress.yaw_projection_report, stress.front_central_gaussian_blur,
        stress.front_central_overexposure, stress.apply_front_stress, stress.region_change_report,
        stress.tta_plan, stress.timed_benchmark, stress.benchmark_stress,
    ]
    for fn in functions:
        names = parameter_names(fn)
        assert not (set(names) & exact_forbidden), (fn.__qualname__, names)
        for name in names:
            assert not any(token in name for token in substring_forbidden), (fn.__qualname__, name)
    # forward 签名只含可前向获得的输入；实际调用不需要任何真值
    assert parameter_names(vc.ShallowRGBIncrement.forward) == ["image", "uv", "valid"]
    assert parameter_names(vc.I08aIncrement.forward) == ["features", "uv", "valid"]
    assert parameter_names(vc.HierarchicalIncrement.forward) == ["features", "uv", "valid"]
    assert parameter_names(vc.PIComposition.forward) == ["point_inputs", "visual_inputs"]
    module = vc.build_visual_condition("shallow_rgb")
    _randomize_outputs(module)
    output = module(torch.rand(1, 3, 378, 672), torch.tensor([[[100.0, 100.0]]]))
    assert tuple(output.shape) == (1, 1, 1024) and torch.isfinite(output).all()


# ===========================================================================
# 二、连续浅层 RGB
# ===========================================================================
def test_shallow_rgb_architecture_shape_and_zero_init():
    _seed(0)
    assert vc.shallow_feature_hw() == (95, 168)
    assert vc.shallow_feature_hw((378, 672)) == (95, 168)
    assert vc.conv_output_size(378) == 189 and vc.conv_output_size(672) == 336
    assert vc.conv_output_size(189) == 95 and vc.conv_output_size(336) == 168
    assert vc.SHALLOW_TOTAL_STRIDE == 4
    for variant in ("split", "copy"):
        module = vc.build_visual_condition("shallow_rgb", variant)
        assert isinstance(module, vc.ShallowRGBIncrement) and module.variant == variant
        assert (module.conv1.in_channels, module.conv1.out_channels) == (3, 16)
        assert (module.conv1.kernel_size, module.conv1.stride, module.conv1.padding) == ((3, 3), (2, 2), (1, 1))
        assert (module.conv2.in_channels, module.conv2.out_channels) == (16, 32)
        assert (module.conv2.kernel_size, module.conv2.stride, module.conv2.padding) == ((3, 3), (2, 2), (1, 1))
        # 64 维隐层 + 零初始化末投影（Linear 64→1024）
        assert (module.hidden.in_features, module.hidden.out_features) == (64, 64)
        assert (module.out_proj.in_features, module.out_proj.out_features) == (64, 1024)
        assert torch.count_nonzero(module.out_proj.weight) == 0
        assert torch.count_nonzero(module.out_proj.bias) == 0
        assert module.output_projections() == (module.out_proj,)
        # 参数量：conv1 448 + conv2 4640 + hidden 4160 + out_proj 66560 = 75808
        assert vc.count_parameters(module) == 448 + 4640 + 4160 + 66560 == 75808
        image = torch.rand(2, 3, 378, 672)
        shallow = module.shallow_map(image)
        assert tuple(shallow.shape) == (2, 32, 95, 168) and shallow.dtype == torch.float32
        assert bool(torch.isfinite(shallow).all()) and float(shallow.std()) > 0.0
        uv = _uv_batch(2)
        out = module(image, uv)
        assert tuple(out.shape) == (2, 5, 1024)
        assert torch.equal(out, torch.zeros_like(out))  # 零末投影 → 严格零增量
        info = module.describe()
        assert info["shallow_hw"] == [95, 168] and info["out_proj"]["zero_init"] is True
        assert info["hidden"] == {"in": 64, "out": 64, "activation": "GELU"}
        assert info["parameter_count"] == 75808
        # 形状/输入错误明确报错
        for bad in (torch.rand(2, 4, 378, 672), torch.rand(2, 3, 378, 670)):
            try:
                module(bad, uv)
            except ValueError:
                pass
            else:  # pragma: no cover
                raise AssertionError("应拒绝非法图像形状")
        try:
            module(image, uv[:1])
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("应拒绝 uv batch 不一致")
        try:
            module(image, uv, valid=torch.ones(2, 4, dtype=torch.bool))
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("应拒绝 valid 形状不一致")


def test_lowpass_3x3_replicate_matches_manual_mean():
    _seed(5)
    features = torch.randn(2, 4, 7, 9)
    low = vc.lowpass_3x3(features)
    padded = F.pad(features, (1, 1, 1, 1), mode="replicate")
    manual = sum(padded[..., dy:dy + 7, dx:dx + 9] for dy in range(3) for dx in range(3)) / 9.0
    assert low.shape == features.shape
    assert torch.allclose(low, manual, atol=1e-6)
    # 复制边界：左上角像素的 3×3 邻域把角点重复计入，而不是补零/反射
    corner = (features[:, :, 0, 0] * 4 + features[:, :, 0, 1] * 2 + features[:, :, 1, 0] * 2
              + features[:, :, 1, 1]) / 9.0
    assert torch.allclose(low[:, :, 0, 0], corner, atol=1e-6)
    for bad_mode in ("zeros", "constant"):
        try:
            vc.lowpass_3x3(features, padding_mode=bad_mode)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("低通只允许 replicate/reflect")


def test_shallow_rgb_split_and_copy_controls_share_parameters_but_differ_in_input():
    _seed(2)
    split = vc.build_visual_condition("shallow_rgb", "split")
    copy = vc.build_visual_condition("shallow_rgb", "copy")
    assert vc.count_parameters(split) == vc.count_parameters(copy) == 75808
    assert [tuple(p.shape) for p in split.parameters()] == [tuple(p.shape) for p in copy.parameters()]
    for projection in split.output_projections() + copy.output_projections():
        assert torch.count_nonzero(projection.weight) == 0 and torch.count_nonzero(projection.bias) == 0
    # 同一组权重（含非零末投影）下比较两种拼层输入
    _randomize_outputs(split)
    copy.load_state_dict(split.state_dict())
    image = torch.rand(1, 3, 378, 672)
    uv = torch.tensor([[[4.0 * 25.0, 4.0 * 30.0], [100.0, 100.0], [671.99, 377.99]]])
    shallow = split.shallow_map(image)
    low = vc.lowpass_3x3(shallow)
    sampled = vc.sample_conv_center(shallow, uv)
    sampled_low = vc.sample_conv_center(low, uv)
    split_band = split.band_inputs(shallow, uv)
    copy_band = copy.band_inputs(shallow, uv)
    assert tuple(split_band.shape) == (1, 3, 64) and tuple(copy_band.shape) == (1, 3, 64)
    assert torch.allclose(split_band, torch.cat((sampled, sampled - sampled_low), dim=-1), atol=1e-5)
    assert torch.allclose(copy_band, torch.cat((sampled, sampled), dim=-1), atol=1e-6)
    assert float((sampled - sampled_low).abs().max()) > 1e-4  # 残差槽真实非零
    assert not torch.allclose(split_band, copy_band, atol=1e-6)
    out_split = split(image, uv)
    out_copy = copy(image, uv)
    assert torch.isfinite(out_split).all() and torch.isfinite(out_copy).all()
    assert float(out_split.abs().sum()) > 0 and float(out_copy.abs().sum()) > 0
    assert not torch.allclose(out_split, out_copy, atol=1e-6)
    # 理论上 out_split/out_copy 与手工前向逐位一致
    manual_split = split.out_proj(F.gelu(split.hidden(split_band)))
    manual_copy = copy.out_proj(F.gelu(copy.hidden(copy_band)))
    assert torch.allclose(out_split, manual_split, atol=1e-6)
    assert torch.allclose(out_copy, manual_copy, atol=1e-6)


def test_shallow_rgb_conv_center_continuous_sampling_exact_and_midpoint():
    _seed(0)
    height, width = 95, 168
    feature = torch.arange(height * width, dtype=torch.float32).reshape(1, 1, height, width)
    # 卷积中心口径：输出栅格 (row,col) 的卷积中心在原图 (4*col, 4*row)
    centers = [(0, 0), (37, 11), (167, 94)]
    uv = torch.tensor([[[4.0 * col, 4.0 * row] for col, row in centers]])
    sampled = vc.sample_conv_center(feature, uv, stride=4)
    expected = torch.tensor([[feature[0, 0, row, col] for col, row in centers]]).unsqueeze(-1)
    assert tuple(sampled.shape) == (1, 3, 1) and tuple(expected.shape) == (1, 3, 1)
    assert torch.allclose(sampled, expected, atol=1e-4)
    # 两个中心正中间 → 双线性为两邻值平均（连续采样，不是 14px 块取整/最近邻）
    uv_mid = torch.tensor([[[4.0 * 10.5, 4.0 * 20.0]]])
    mid = vc.sample_conv_center(feature, uv_mid, stride=4)
    expect_mid = 0.5 * (feature[0, 0, 20, 10] + feature[0, 0, 20, 11])
    assert torch.allclose(mid, expect_mid.reshape(1, 1, 1), atol=1e-4)
    # 边界连续坐标：671.99/377.99 落在特征图末列/末行内部，有限且不等于越界点
    uv_edge = torch.tensor([[[671.99, 377.99], [668.0, 376.0]]])
    edge = vc.sample_conv_center(feature, uv_edge, stride=4)
    assert torch.isfinite(edge).all()
    # 671.99/377.99 在特征图末像素内部/边缘：border 口径下结果落在末行末列附近（有限，不越界）
    assert torch.allclose(edge[0, 0], feature[0, 0, 94, 167].reshape(1), atol=1e-3)
    assert torch.allclose(edge[0, 1], feature[0, 0, 94, 167].reshape(1), atol=1e-3)
    # dino 像素中心口径：patch k 中心在 14k+6.5
    patch_map = torch.arange(27 * 48, dtype=torch.float32).reshape(1, 1, 27, 48)
    uv_centers = torch.tensor([[[14.0 * 5 + 6.5, 14.0 * 3 + 6.5]]])
    patch_sampled = vc.sample_dino(patch_map, uv_centers)
    assert torch.allclose(patch_sampled, patch_map[0, 0, 3, 5].reshape(1, 1, 1), atol=1e-4)


def test_shallow_rgb_real_input_swap_valid_mask_and_gradient_path():
    _seed(0)
    module = vc.build_visual_condition("shallow_rgb", "split")
    _randomize_outputs(module, seed=3, scale=0.05)
    uv = _uv_batch(2)
    image_a = torch.rand(2, 3, 378, 672)
    image_b = torch.rand(2, 3, 378, 672)
    out_a = module(image_a, uv)
    out_b = module(image_b, uv)
    assert torch.isfinite(out_a).all() and torch.isfinite(out_b).all()
    # 真实换输入：不同图像 → 不同增量；同一输入重复 → 相同输出
    assert not torch.allclose(out_a, out_b, atol=1e-6)
    assert torch.equal(out_a, module(image_a, uv))
    # 合法行非零；非法行（u=672、NaN）严格为 0
    for row in (0, 1, 2):
        assert float(out_a[0, row].abs().sum()) > 0 and float(out_b[0, row].abs().sum()) > 0
    for row in (3, 4):
        assert torch.count_nonzero(out_a[0, row]) == 0 and torch.count_nonzero(out_a[1, row]) == 0
    # 显式 valid=False 即使 UV 合法也严格置零
    valid_mask = torch.tensor([[True, True, False, False, False], [True, True, True, False, False]])
    out_valid = module(image_a, uv, valid_mask)
    assert torch.count_nonzero(out_valid[0, 2]) == 0
    assert torch.allclose(out_valid[1, 2], out_a[1, 2], atol=1e-7)
    # 梯度路径：随机化末投影后，反传到两层卷积、隐层、末投影与输入图像
    image = image_a.clone().requires_grad_(True)
    output = module(image, uv)
    output.sum().backward()
    for name, parameter in (("conv1", module.conv1.weight), ("conv2", module.conv2.weight),
                            ("hidden", module.hidden.weight), ("hidden_bias", module.hidden.bias),
                            ("out_proj", module.out_proj.weight)):
        assert parameter.grad is not None and float(parameter.grad.abs().sum()) > 0, name
    assert image.grad is not None and float(image.grad.abs().sum()) > 0
    # 非法行不贡献梯度：只对 u=672 行求和，反传到图像的梯度与全部参数梯度都是 0
    module.zero_grad(set_to_none=True)
    image2 = image_a.detach().clone().requires_grad_(True)
    module(image2, uv)[0, 3].sum().backward()
    assert image2.grad is not None and float(image2.grad.abs().sum()) == 0.0
    for parameter in module.parameters():
        assert parameter.grad is None or float(parameter.grad.abs().sum()) == 0.0
    # 关闭条件时无梯度、无参数
    off = vc.build_visual_condition()
    assert tuple(off(image=image_a, uv=uv).shape) == (2, 5, 1024)


def test_boundary_half_open_uv_and_invalid_rows_zero_for_all_branches():
    _seed(0)
    uv = torch.tensor([[[0.0, 0.0], [671.99, 377.99], [672.0, 0.0], [0.0, 378.0],
                        [-0.01, 10.0], [10.0, -0.001], [float("inf"), 1.0],
                        [float("nan"), 1.0], [336.0, 189.0]]])
    mask = vc.legal_uv_mask(uv)
    expected = torch.tensor([[True, True, False, False, False, False, False, False, True]])
    assert torch.equal(mask, expected)
    valid_rows = mask[0]
    # 浅层 RGB：合法边界行有非零增量，非法/NaN 行严格 0（含反向可完成）
    shallow = vc.build_visual_condition("shallow_rgb")
    _randomize_outputs(shallow)
    image = torch.rand(1, 3, 378, 672)
    out = shallow(image, uv)
    assert torch.isfinite(out).all()
    assert float(out[0, 1].abs().sum()) > 0  # (671.99, 377.99)
    assert float(out[0, 0].abs().sum()) > 0 and float(out[0, 8].abs().sum()) > 0
    for row in range(len(expected[0])):
        if not bool(valid_rows[row]):
            assert torch.count_nonzero(out[0, row]) == 0, row
    # 含 NaN/Inf 行的反向必须正常（验证采样器已先替换安全 UV）
    shallow.zero_grad(set_to_none=True)
    out.sum().backward()
    assert shallow.conv1.weight.grad is not None and float(shallow.conv1.weight.grad.abs().sum()) > 0
    assert torch.isfinite(shallow.conv1.weight.grad).all()
    # I08a 与 hierarchy：相同边界/NaN 行
    features = _features(1, 8, seed=4)
    i08a = vc.build_visual_condition("i08a", encoder_channels=8)
    _randomize_outputs(i08a)
    out_i = i08a(features, uv)
    assert torch.isfinite(out_i).all() and float(out_i[0, 1].abs().sum()) > 0
    for row in range(len(expected[0])):
        if not bool(valid_rows[row]):
            assert torch.count_nonzero(out_i[0, row]) == 0, row
    out_i.sum().backward()
    assert i08a.reduce["12"].weight.grad is not None and torch.isfinite(i08a.reduce["12"].weight.grad).all()
    hierarchy = vc.build_visual_condition("hierarchy", encoder_channels=8)
    _randomize_outputs(hierarchy)
    out_h = hierarchy(features, uv)
    assert torch.isfinite(out_h["40cm"]).all() and torch.isfinite(out_h["5cm"]).all()
    assert float(out_h["40cm"][0, 1].abs().sum()) > 0 and float(out_h["5cm"][0, 1].abs().sum()) > 0
    for row in range(len(expected[0])):
        if not bool(valid_rows[row]):
            assert torch.count_nonzero(out_h["40cm"][0, row]) == 0, row
            assert torch.count_nonzero(out_h["5cm"][0, row]) == 0, row
    # 空点集
    assert tuple(shallow(image, uv[:, :0]).shape) == (1, 0, 1024)
    empty_i = i08a(features, uv[:, :0])
    assert tuple(empty_i.shape) == (1, 0, 1024)
    empty_h = hierarchy(features, uv[:, :0])
    assert {key: tuple(value.shape) for key, value in empty_h.items()} == {"40cm": (1, 0, 1024), "5cm": (1, 0, 1024)}


# ===========================================================================
# 三、I08a（DINO 中层频带细节）与 [R,R] 对照
# ===========================================================================
def test_i08a_architecture_bands_rr_control_and_parameter_match():
    _seed(0)
    split = vc.build_visual_condition("i08a", "split", encoder_channels=8)
    rr = vc.build_visual_condition("i08a", "rr", encoder_channels=8)
    assert isinstance(split, vc.I08aIncrement) and isinstance(rr, vc.I08aIncrement)
    assert split.blocks == (12, 18) == vc.I08A_BLOCKS and split.required_blocks() == (12, 18)
    assert rr.blocks == (12, 18) and rr.required_blocks() == (12, 18)
    for block in (12, 18):
        key = str(block)
        assert (split.reduce[key].in_channels, split.reduce[key].out_channels) == (8, 64)
        assert split.reduce[key].kernel_size == (1, 1)
        assert (split.merge[key].in_channels, split.merge[key].out_channels) == (128, 64)
        assert split.merge[key].kernel_size == (1, 1)
    assert (split.hidden.in_features, split.hidden.out_features) == (128, 64)
    assert (split.out_proj.in_features, split.out_proj.out_features) == (64, 1024)
    for projection in (split.out_proj, rr.out_proj):
        assert torch.count_nonzero(projection.weight) == 0 and torch.count_nonzero(projection.bias) == 0
    # split 与 rr 逐参数同形同量（只换送入 merge 的 128 维频带）
    assert [tuple(p.shape) for p in split.parameters()] == [tuple(p.shape) for p in rr.parameters()]
    assert vc.count_parameters(split) == vc.count_parameters(rr) > 0
    features = _features(2, 8, seed=1, blocks=(12, 18))
    uv = _uv_batch(2)
    zero_out = split(features, uv)
    assert tuple(zero_out.shape) == (2, 5, 1024) and torch.equal(zero_out, torch.zeros_like(zero_out))
    # 同一组权重下比较频带与最终输出
    _randomize_outputs(split)
    rr.load_state_dict(split.state_dict())
    for block in (12, 18):
        feature = features[block]
        released = split.reduce[str(block)](feature)
        low = vc.lowpass_3x3(released)
        band_split = split.band_inputs(feature, block)
        band_rr = rr.band_inputs(feature, block)
        assert tuple(band_split.shape) == (2, 128, 27, 48)
        assert torch.allclose(band_split, torch.cat((low, released - low), dim=1), atol=1e-6)
        assert torch.allclose(band_rr, torch.cat((released, released), dim=1), atol=1e-6)
        assert float((released - low).abs().max()) > 1e-4
        assert not torch.allclose(band_split, band_rr, atol=1e-6)
        merged = split.merged_map(feature, block)
        assert tuple(merged.shape) == (2, 64, 27, 48)
        assert torch.allclose(merged, split.merge[str(block)](band_split), atol=1e-6)
        assert torch.allclose(rr.merged_map(feature, block), rr.merge[str(block)](band_rr), atol=1e-6)
    out_split = split(features, uv)
    out_rr = rr(features, uv)
    assert out_split.shape == (2, 5, 1024) and out_rr.shape == (2, 5, 1024)
    assert torch.isfinite(out_split).all() and torch.isfinite(out_rr).all()
    assert float(out_split.abs().sum()) > 0 and float(out_rr.abs().sum()) > 0
    assert not torch.allclose(out_split, out_rr, atol=1e-6)
    # 非法行严格 0
    for out in (out_split, out_rr):
        for row in (3, 4):
            assert torch.count_nonzero(out[0, row]) == 0 and torch.count_nonzero(out[1, row]) == 0
    info_split, info_rr = split.describe(), rr.describe()
    assert info_split["variant"] == "split" and info_rr["variant"] == "rr"
    assert "[L, R−L]" in info_split["band"] and "[R, R]" in info_rr["band"]
    assert info_split["parameter_count"] == info_rr["parameter_count"] == vc.count_parameters(split)


def test_i08a_each_block_changes_output_and_validation_errors():
    _seed(1)
    module = vc.build_visual_condition("i08a", "split", encoder_channels=8)
    _randomize_outputs(module, seed=5)
    features = _features(2, 8, seed=7, blocks=(12, 18))
    uv = _uv_batch(2)
    base = module(features, uv)
    assert torch.equal(base, module(features, uv))
    altered_12 = dict(features)
    altered_12[12] = torch.randn_like(features[12])
    changed_12 = module(altered_12, uv)
    assert not torch.allclose(base, changed_12, atol=1e-6)  # 第 12 块真的参与
    altered_18 = dict(features)
    altered_18[18] = torch.randn_like(features[18])
    changed_18 = module(altered_18, uv)
    assert not torch.allclose(base, changed_18, atol=1e-6)  # 第 18 块真的参与
    # 无关改动：换成字符串键的等价输入
    as_strings = {str(key): value for key, value in features.items()}
    assert torch.equal(base, module(as_strings, uv))
    # 缺层
    try:
        module({12: features[12]}, uv)
    except ValueError as error:
        assert "18" in str(error)
    else:  # pragma: no cover
        raise AssertionError("缺第 18 块应报错")
    # 空间不是 27×48
    bad_spatial = dict(features)
    bad_spatial[12] = torch.randn(2, 8, 28, 48)
    try:
        module(bad_spatial, uv)
    except ValueError as error:
        assert "27" in str(error) and "48" in str(error)
    else:  # pragma: no cover
        raise AssertionError("空间尺寸不是 27×48 应报错")
    # 通道不是编码器通道
    bad_channel = dict(features)
    bad_channel[18] = torch.randn(2, 7, 27, 48)
    try:
        module(bad_channel, uv)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("通道数不符应报错")
    # batch 不一致
    try:
        module(features, uv[:1])
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("batch 不一致应报错")


def test_i08a_gradient_path_reaches_both_blocks_and_branch_parameters():
    _seed(0)
    module = vc.build_visual_condition("i08a", "split", encoder_channels=8)
    _randomize_outputs(module, seed=2, scale=0.05)
    features = {block: torch.randn(2, 8, 27, 48, requires_grad=True) for block in (12, 18)}
    uv = _uv_batch(2)
    output = module(features, uv)
    output.sum().backward()
    for block in (12, 18):
        key = str(block)
        assert features[block].grad is not None and float(features[block].grad.abs().sum()) > 0
        for name, parameter in (("reduce", module.reduce[key].weight), ("reduce_bias", module.reduce[key].bias),
                                ("merge", module.merge[key].weight), ("merge_bias", module.merge[key].bias)):
            assert parameter.grad is not None and float(parameter.grad.abs().sum()) > 0, (block, name)
    for name, parameter in (("hidden", module.hidden.weight), ("hidden_bias", module.hidden.bias),
                            ("out_proj", module.out_proj.weight)):
        assert parameter.grad is not None and float(parameter.grad.abs().sum()) > 0, name
    # 非法行不贡献梯度
    module.zero_grad(set_to_none=True)
    features2 = {block: torch.randn(2, 8, 27, 48, requires_grad=True) for block in (12, 18)}
    module(features2, uv)[0, 4].sum().backward()  # NaN 行
    assert features2[12].grad is not None and float(features2[12].grad.abs().sum()) == 0.0
    assert features2[18].grad is not None and float(features2[18].grad.abs().sum()) == 0.0
    for parameter in module.parameters():
        assert parameter.grad is None or float(parameter.grad.abs().sum()) == 0.0


# ===========================================================================
# 四、冻结 DINO 中间层抓取（hook、去非空间 token、27×48、调用次数）
# ===========================================================================
def test_dino_tap_strips_prefix_tokens_checks_27x48_and_counts_calls():
    _seed(7)
    encoder = _FakeEncoder(blocks=24, channels=8, grid=(27, 48), prefix=5).eval()
    images = torch.rand(2, 3, 378, 672)
    tap = vc.DinoIntermediateTap(encoder, (12, 18), grid=(27, 48), channels=8, input_hw=(378, 672))
    assert tap.layers == (12, 18) and tap.indices == (11, 17) and tap.calls == {12: 0, 18: 0}
    with torch.no_grad():
        features = tap.run(images)
    assert set(features) == {12, 18} and tap.calls == {12: 1, 18: 1}
    for block in (12, 18):
        assert tuple(features[block].shape) == (2, 8, 27, 48)
        assert features[block].dtype == torch.float32
    # 独立复算每层期望：前缀 token 必须被去掉，norm 后按行优先 reshape 回 27×48
    with torch.no_grad():
        tokens = encoder.prefix_tokens(images)
        expected = {}
        for index, block in enumerate(encoder.vit.blocks):
            tokens = block(tokens)
            if index + 1 in (12, 18):
                spatial = encoder.vit.norm(tokens[:, encoder.vit.num_prefix_tokens:].float())
                expected[index + 1] = spatial.reshape(2, 27, 48, 8).permute(0, 3, 1, 2).contiguous()
        for block in (12, 18):
            assert torch.allclose(features[block], expected[block], atol=1e-6)
        assert not torch.allclose(features[12], features[18], atol=1e-6)
        # 前缀是 7.0；若没去掉则形状不符/数值不符
        assert float(features[12].abs().max()) < 6.0
    # 便利入口
    extracted, calls = vc.extract_dino_intermediates(encoder, images, (12, 18), channels=8)
    assert calls == {12: 1, 18: 1}
    for block in (12, 18):
        assert torch.allclose(extracted[block], features[block], atol=1e-6)
    # 层号超界在构造时报错
    for bad_layers in ((12, 30), (0, 12), (12, 12)):
        try:
            vc.DinoIntermediateTap(encoder, bad_layers, grid=(27, 48), channels=8)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"非法层号应报错：{bad_layers}")
    # 编码器自报 grid/channels/input_hw 与期望不符时报错
    for kwargs in ({"grid": (26, 48)}, {"channels": 8192}, {"input_hw": (384, 672)}):
        try:
            vc.DinoIntermediateTap(encoder, (12, 18), **{**{"grid": (27, 48), "channels": 8,
                                                           "input_hw": (378, 672)}, **kwargs})
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"编码器属性不一致应报错：{kwargs}")
    # 去掉前缀后不是 27×48=1296 个 token → 明确报错
    tampered = vc.DinoIntermediateTap(encoder, (12, 18), grid=(27, 48), channels=8)
    tampered.grid = (28, 48)
    try:
        with torch.no_grad():
            tampered.run(images)
    except ValueError as error:
        assert "28" in str(error) and "48" in str(error)
    else:  # pragma: no cover
        raise AssertionError("空间 token 数不是 27×48 应报错")


def test_dino_tap_reports_missing_or_multiple_block_calls():
    _seed(0)
    images = torch.rand(1, 3, 378, 672)
    bypass = _BypassEncoder(blocks=24, channels=8)
    tap = vc.DinoIntermediateTap(bypass, (12, 18), grid=(27, 48), channels=8)
    try:
        with torch.no_grad():
            tap.run(images)
    except RuntimeError as error:
        assert "没有抓到" in str(error)
    else:  # pragma: no cover
        raise AssertionError("前向未经过目标 block 应报错")
    # 同一抓取里编码器被调用两次 → 调用次数 !=1，报错
    encoder = _FakeEncoder(blocks=24, channels=8)
    tap2 = vc.DinoIntermediateTap(encoder, (12, 18), grid=(27, 48), channels=8)
    with torch.no_grad():
        with tap2.capture() as store:
            encoder(images)
            encoder(images)
        assert tap2.calls == {12: 2, 18: 2}
        try:
            tap2.read(store, 1)
        except RuntimeError as error:
            assert "2 次" in str(error)
        else:  # pragma: no cover
            raise AssertionError("重复调用应报错")


# ===========================================================================
# 五、分层语义供给（24→40cm / 12→5cm；both24 首对照）
# ===========================================================================
def test_hierarchy_supply_blocks_widths_and_both24_control():
    _seed(0)
    full = vc.build_visual_condition("hierarchy", "hierarchical", encoder_channels=8, out_width=128)
    control = vc.build_visual_condition("hierarchy", "both24", encoder_channels=8, out_width=128)
    assert isinstance(full, vc.HierarchicalIncrement) and isinstance(control, vc.HierarchicalIncrement)
    # 供给层位：24 块末层 → 40 cm；12 块 → 5 cm；20/10 cm 不变
    assert (full.coarse_block, full.fine_block) == (24, 12) == (vc.HIERARCHY_COARSE_BLOCK, vc.HIERARCHY_FINE_BLOCK)
    assert full.level_blocks() == {"40cm": 24, "5cm": 12}
    assert full.required_blocks() == (12, 24)
    assert full.describe()["untouched_levels"] == ["20cm", "10cm"]
    assert full.describe()["level_blocks"] == {"40cm": 24, "5cm": 12}
    # both24 首对照：粗 24 / 细 24，只抓 24 块；投影宽度一致、参数同量
    assert (control.coarse_block, control.fine_block) == (24, 24)
    assert control.level_blocks() == {"40cm": 24, "5cm": 24}
    assert control.required_blocks() == (24,)
    assert control.describe()["level_blocks"] == {"40cm": 24, "5cm": 24}
    assert vc.count_parameters(full) == vc.count_parameters(control)
    for module in (full, control):
        assert (module.coarse_proj.in_features, module.coarse_proj.out_features) == (64, 128)
        assert (module.fine_proj.in_features, module.fine_proj.out_features) == (64, 128)
        assert module.reduce_coarse.kernel_size == (1, 1) and module.reduce_coarse.out_channels == 64
        assert module.reduce_fine.kernel_size == (1, 1) and module.reduce_fine.out_channels == 64
        assert torch.count_nonzero(module.coarse_proj.weight) == 0
        assert torch.count_nonzero(module.coarse_proj.bias) == 0
        assert torch.count_nonzero(module.fine_proj.weight) == 0
        assert torch.count_nonzero(module.fine_proj.bias) == 0
        assert module.output_projections() == (module.coarse_proj, module.fine_proj)
    # 零末投影 → 两级增量严格为 0
    features = _features(2, 8, seed=3, blocks=(12, 24))
    uv = _uv_batch(2)
    zero_out = full(features, uv)
    assert set(zero_out) == {"40cm", "5cm"} and set(zero_out) == set(vc.LEVEL_NAMES[::3])
    for increment in zero_out.values():
        assert tuple(increment.shape) == (2, 5, 128) and torch.equal(increment, torch.zeros_like(increment))
    # 同一组权重下：只有相应块影响相应层
    _randomize_outputs(full, seed=4)
    control.load_state_dict(full.state_dict())
    out_full = full(features, uv)
    out_control = control(features, uv)
    assert torch.isfinite(out_full["40cm"]).all() and torch.isfinite(out_full["5cm"]).all()
    assert torch.isfinite(out_control["40cm"]).all() and torch.isfinite(out_control["5cm"]).all()
    assert tuple(out_full["40cm"].shape) == tuple(out_full["5cm"].shape) == (2, 5, 128)  # 同宽
    assert tuple(out_control["40cm"].shape) == tuple(out_control["5cm"].shape) == (2, 5, 128)
    assert float(out_full["40cm"].abs().sum()) > 0 and float(out_full["5cm"].abs().sum()) > 0
    # 改 block12：hierarchical 只有 5 cm 变；both24 两级都不变（不消费 block12）
    changed_12 = dict(features)
    changed_12[12] = torch.randn_like(features[12])
    out_full_12 = full(changed_12, uv)
    out_control_12 = control(changed_12, uv)
    assert torch.allclose(out_full["40cm"], out_full_12["40cm"], atol=1e-7)
    assert not torch.allclose(out_full["5cm"], out_full_12["5cm"], atol=1e-6)
    assert torch.allclose(out_control["40cm"], out_control_12["40cm"], atol=1e-7)
    assert torch.allclose(out_control["5cm"], out_control_12["5cm"], atol=1e-7)
    # 改 block24：hierarchical 只有 40 cm 变（5 cm 仍来自 block12）；both24 两级都变
    changed_24 = dict(features)
    changed_24[24] = torch.randn_like(features[24])
    out_full_24 = full(changed_24, uv)
    out_control_24 = control(changed_24, uv)
    assert not torch.allclose(out_full["40cm"], out_full_24["40cm"], atol=1e-6)
    assert torch.allclose(out_full["5cm"], out_full_24["5cm"], atol=1e-7)
    assert not torch.allclose(out_control["40cm"], out_control_24["40cm"], atol=1e-6)
    assert not torch.allclose(out_control["5cm"], out_control_24["5cm"], atol=1e-6)
    # 输出两级都只含 {"40cm","5cm"}；非法行严格 0
    for out in (out_full, out_control):
        assert set(out) == {"40cm", "5cm"}
        for increment in out.values():
            for row in (3, 4):
                assert torch.count_nonzero(increment[0, row]) == 0 and torch.count_nonzero(increment[1, row]) == 0
    # both24 不要求/不接受 block12 缺失以外的东西：只给 {24: ...} 即可
    only24 = control({24: features[24]}, uv)
    assert set(only24) == {"40cm", "5cm"} and float(only24["40cm"].abs().sum()) > 0
    # hierarchical 缺 block12 报错
    try:
        full({24: features[24]}, uv)
    except ValueError as error:
        assert "12" in str(error)
    else:  # pragma: no cover
        raise AssertionError("hierarchical 缺 block12 应报错")


def test_hierarchy_gradient_paths_full_and_both24():
    _seed(0)
    full = vc.build_visual_condition("hierarchy", "hierarchical", encoder_channels=8, out_width=64)
    _randomize_outputs(full, seed=2, scale=0.05)
    features = {block: torch.randn(2, 8, 27, 48, requires_grad=True) for block in (12, 24)}
    uv = _uv_batch(2)
    output = full(features, uv)
    (output["40cm"].sum() + output["5cm"].sum()).backward()
    for block in (12, 24):
        assert features[block].grad is not None and float(features[block].grad.abs().sum()) > 0, block
    for name, parameter in (("reduce_coarse", full.reduce_coarse.weight), ("reduce_fine", full.reduce_fine.weight),
                            ("reduce_coarse_bias", full.reduce_coarse.bias), ("reduce_fine_bias", full.reduce_fine.bias),
                            ("coarse_proj", full.coarse_proj.weight), ("fine_proj", full.fine_proj.weight),
                            ("coarse_bias", full.coarse_proj.bias), ("fine_bias", full.fine_proj.bias)):
        assert parameter.grad is not None and float(parameter.grad.abs().sum()) > 0, name
    # 非法行不贡献梯度
    full.zero_grad(set_to_none=True)
    features2 = {block: torch.randn(2, 8, 27, 48, requires_grad=True) for block in (12, 24)}
    out2 = full(features2, uv)
    (out2["40cm"][0, 3].sum() + out2["5cm"][0, 3].sum()).backward()
    for block in (12, 24):
        assert features2[block].grad is not None and float(features2[block].grad.abs().sum()) == 0.0
    # both24：同一 block24 同时供两级；block12 未参与也不产生梯度
    control = vc.build_visual_condition("hierarchy", "both24", encoder_channels=8, out_width=64)
    _randomize_outputs(control, seed=6, scale=0.05)
    feature24 = torch.randn(2, 8, 27, 48, requires_grad=True)
    output = control({24: feature24}, uv)
    (output["40cm"].sum() + output["5cm"].sum()).backward()
    assert feature24.grad is not None and float(feature24.grad.abs().sum()) > 0
    for name, parameter in (("reduce_coarse", control.reduce_coarse.weight), ("reduce_fine", control.reduce_fine.weight),
                            ("coarse_proj", control.coarse_proj.weight), ("fine_proj", control.fine_proj.weight)):
        assert parameter.grad is not None and float(parameter.grad.abs().sum()) > 0, name


def test_branches_from_fake_frozen_encoder_and_actual_dino_call_counts():
    _seed(5)
    encoder = _FakeEncoder(blocks=24, channels=8, grid=(27, 48), prefix=5).eval()
    images = torch.rand(2, 3, 378, 672)
    uv = _uv_batch(2)
    # I08a：冻结编码器单次前向；抓 12、18 各一次
    branch = vc.build_visual_condition("i08a", "split", encoder_channels=8)
    _randomize_outputs(branch, seed=3)
    output = branch.forward_from_encoder(encoder, images, uv)
    assert tuple(output.shape) == (2, 5, 1024) and branch.last_tap_calls == {12: 1, 18: 1}
    features, calls = vc.extract_dino_intermediates(encoder, images, (12, 18), channels=8)
    assert calls == {12: 1, 18: 1}
    manual = branch(features, uv)
    assert torch.allclose(output, manual, atol=1e-6)
    # 编码器无梯度，但分支参数拿到梯度（冻结 DINO 前向 no_grad；分支可训练）
    branch.zero_grad(set_to_none=True)
    branch.forward_from_encoder(encoder, images, uv).sum().backward()
    for name, parameter in (("out_proj", branch.out_proj.weight), ("hidden", branch.hidden.weight),
                            ("reduce12", branch.reduce["12"].weight), ("merge18", branch.merge["18"].weight)):
        assert parameter.grad is not None and float(parameter.grad.abs().sum()) > 0, name
    # 换图真的换特征/增量
    other = branch.forward_from_encoder(encoder, torch.rand(2, 3, 378, 672), uv)
    assert not torch.allclose(output, other, atol=1e-6)
    # hierarchy：抓 12、24 各一次；both24 只抓 24 一次（同一末层供两级）
    hierarchy = vc.build_visual_condition("hierarchy", "hierarchical", encoder_channels=8, out_width=64)
    _randomize_outputs(hierarchy, seed=4)
    result = hierarchy.forward_from_encoder(encoder, images, uv)
    assert set(result) == {"40cm", "5cm"} and hierarchy.last_tap_calls == {12: 1, 24: 1}
    features_h, calls_h = vc.extract_dino_intermediates(encoder, images, (12, 24), channels=8)
    assert calls_h == {12: 1, 24: 1}
    manual_h = hierarchy(features_h, uv)
    for level in ("40cm", "5cm"):
        assert torch.allclose(result[level], manual_h[level], atol=1e-6)
    control = vc.build_visual_condition("hierarchy", "both24", encoder_channels=8, out_width=64)
    _randomize_outputs(control, seed=4)
    result_control = control.forward_from_encoder(encoder, images, uv)
    assert control.last_tap_calls == {24: 1}
    features_24, calls_24 = vc.extract_dino_intermediates(encoder, images, (24,), channels=8)
    assert calls_24 == {24: 1}
    manual_control = control(features_24, uv)
    for level in ("40cm", "5cm"):
        assert torch.allclose(result_control[level], manual_control[level], atol=1e-6)
    # 显式传入层数不匹配的 tap → 报错
    wrong_tap = vc.DinoIntermediateTap(encoder, (12,), grid=(27, 48), channels=8)
    try:
        branch.forward_from_encoder(encoder, images, uv, tap=wrong_tap)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("tap 层数不匹配应报错")


# ===========================================================================
# 六、F04b coarse_semantic_fine_detail 可组合入口与跨块门控
# ===========================================================================
def test_f04b_default_entry_matches_existing_model_plan():
    entry = vc.build_f04b_entry()
    assert entry.treatment == vc.F04B_TREATMENT == "coarse_semantic_fine_detail"
    assert entry.plan == ("upstream", "none", "none", "detail") == vc.F04B_PLAN
    # 与现有 F04b model.py 的 TREATMENT_PLANS 逐项一致（只读参照，不改旧模型）
    assert _OLD_F04B.TREATMENT_PLANS["coarse_semantic_fine_detail"] == entry.plan
    assert entry.visual == "off" and entry.variant is None
    assert entry.i_enabled is False and entry.p_enabled is False and entry.visual_levels() == ()
    slots = {slot.level: slot for slot in entry.slots}
    assert [slot.level for slot in entry.slots] == list(vc.LEVEL_NAMES) == ["40cm", "20cm", "10cm", "5cm"]
    assert (slots["40cm"].mode, slots["40cm"].row_selection, slots["40cm"].f04b_residual) == (
        "upstream", "valid_rows", True)
    for level in ("20cm", "10cm"):
        assert (slots[level].mode, slots[level].row_selection, slots[level].f04b_residual) == ("none", "none", False)
    assert (slots["5cm"].mode, slots["5cm"].row_selection, slots["5cm"].f04b_residual) == (
        "detail", "cross_block_rows", True)
    assert all(slot.visual_sources == () for slot in entry.slots)
    info = entry.as_dict()
    assert info["plan"] == ["upstream", "none", "none", "detail"]
    assert info["pi"] == {"p_enabled": False, "i_enabled": False}
    assert "跨块" in info["row_gate"]
    json.dumps(info, ensure_ascii=False)
    # 显式关闭的别名；P 单独开关不改 F04b 视觉槽位
    for visual in (None, "off", "OFF", "", "none"):
        closed = vc.build_f04b_entry(visual)
        assert closed.plan == vc.F04B_PLAN and closed.visual == "off" and not closed.i_enabled
        assert closed.visual_levels() == ()
    only_p = vc.build_f04b_entry(p_enabled=True)
    assert only_p.p_enabled is True and only_p.i_enabled is False and only_p.plan == vc.F04B_PLAN
    assert only_p.visual_levels() == () and only_p.slot("5cm").mode == "detail"
    assert only_p.as_dict()["pi"] == {"p_enabled": True, "i_enabled": False}
    # 非法条件/变体直接报错
    for args in (("bogus", None), ("shallow_rgb", "rr"), ("i08a", "copy"), ("hierarchy", "split")):
        try:
            vc.build_f04b_entry(*args)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"应拒绝 {args}")
    # f04b_entry 别名
    assert vc.f04b_entry().plan == vc.F04B_PLAN


def test_f04b_visual_composition_keeps_plan_and_cross_block_gate():
    expectations = [
        ("shallow_rgb", None, ("5cm",)),
        ("shallow_rgb", "split", ("5cm",)),
        ("shallow_rgb", "copy", ("5cm",)),
        ("i08a", None, ("5cm",)),
        ("i08a", "split", ("5cm",)),
        ("i08a", "rr", ("5cm",)),
        ("hierarchy", None, ("40cm", "5cm")),
        ("hierarchy", "hierarchical", ("40cm", "5cm")),
        ("hierarchy", "both24", ("40cm", "5cm")),
    ]
    for visual, variant, levels in expectations:
        entry = vc.build_f04b_entry(visual, variant)
        assert entry.plan == vc.F04B_PLAN == _OLD_F04B.TREATMENT_PLANS["coarse_semantic_fine_detail"]
        assert entry.visual == visual and entry.variant == (variant or vc.DEFAULT_VARIANTS[visual])
        assert entry.i_enabled is True and entry.p_enabled is False
        assert entry.visual_levels() == levels
        # F04b 原 40/20/10/5 注入计划不变
        assert entry.slot("40cm").mode == "upstream" and entry.slot("40cm").row_selection == "valid_rows"
        assert entry.slot("20cm").mode == "none" and entry.slot("20cm").visual_sources == ()
        assert entry.slot("10cm").mode == "none" and entry.slot("10cm").visual_sources == ()
        # 5 cm 仍是 F04b 跨块 detail，视觉增量只能挂在同一跨块目标行上
        assert entry.slot("5cm").mode == "detail" and entry.slot("5cm").f04b_residual is True
        assert entry.slot("5cm").row_selection == "cross_block_rows"
        assert len(entry.slot("5cm").visual_sources) == 1
        if visual in ("shallow_rgb", "i08a"):
            assert entry.slot("40cm").visual_sources == ()
            assert entry.slot("5cm").visual_sources[0].startswith(f"{visual}:")
        else:
            coarse_source = entry.slot("40cm").visual_sources[0]
            fine_source = entry.slot("5cm").visual_sources[0]
            assert "coarse=block24" in coarse_source
            if entry.variant == "hierarchical":
                assert "fine=block12" in fine_source
            else:
                assert "fine=block24" in fine_source
        info = entry.as_dict()
        assert info["plan"] == list(vc.F04B_PLAN) and info["pi"] == {"p_enabled": False, "i_enabled": True}
        assert [slot["level"] for slot in info["slots"] if slot["visual_sources"]] == list(levels)
        json.dumps(info, ensure_ascii=False)
    # P 与 I 同时登记
    both = vc.build_f04b_entry("hierarchy", "both24", p_enabled=True)
    assert both.p_enabled is True and both.i_enabled is True
    assert both.as_dict()["pi"] == {"p_enabled": True, "i_enabled": True}


def test_combine_f04b_fine_residual_never_bypasses_cross_block_gate():
    _seed(0)
    rows, width = 8, 6
    target = torch.tensor([False, True, False, True, True, False, False, True])
    valid = torch.tensor([True, True, True, True, True, True, False, True])
    detail = torch.zeros(rows, width)
    detail[target & valid] = torch.randn(int((target & valid).sum()), width)
    increment = torch.randn(rows, width)          # 每一行（含非目标有效行、无效行）都非零
    detail_before, increment_before = detail.clone(), increment.clone()
    composed = vc.combine_f04b_fine_residual(detail, increment, target, valid_rows=valid)
    selected = target & valid
    assert composed.shape == detail.shape and composed.dtype == detail.dtype
    for row in range(rows):
        if bool(selected[row]):
            assert torch.allclose(composed[row], detail[row] + increment[row], atol=1e-6)
        else:
            # 非目标行（即使 valid 且有非零视觉增量）逐位保持原 detail 残差：视觉增量不生效
            assert torch.equal(composed[row], detail[row]), row
    # 特定检查：行 0、行 5 是有效但非 F04b 跨块目标行 → 视觉增量被门控挡住
    assert bool(valid[0]) and not bool(target[0]) and torch.equal(composed[0], detail[0])
    assert bool(valid[5]) and not bool(target[5]) and torch.equal(composed[5], detail[5])
    # 行 6 非目标且 valid_rows=False → 不加增量；行 7 既是目标又有效 → 在循环中已核对为 detail+increment
    assert not bool(selected[6]) and torch.equal(composed[6], detail[6])
    assert bool(selected[7]) and torch.allclose(composed[7], detail[7] + increment[7], atol=1e-6)
    # 不修改输入
    assert torch.equal(detail, detail_before) and torch.equal(increment, increment_before)
    # 目标行上增量确实生效（真实非空，不是恒等）
    assert any(not torch.equal(composed[row], detail[row]) for row in range(rows) if bool(selected[row]))
    # valid_rows 缺省：只看 target_rows
    target2 = target.clone()
    target2[6] = True                              # 无效行如果被选为目标，无 valid_rows 时仍会相加
    composed2 = vc.combine_f04b_fine_residual(detail, increment, target2)
    assert torch.allclose(composed2[6], detail[6] + increment[6], atol=1e-6)
    assert torch.equal(composed2[0], detail[0])    # 非目标行仍严格不变
    assert torch.allclose(composed2[1], detail[1] + increment[1], atol=1e-6)
    # 全程零增量等价：increment=0 → 输出逐位等于原 detail
    zero = torch.zeros_like(increment)
    assert torch.equal(vc.combine_f04b_fine_residual(detail, zero, target, valid_rows=valid), detail)
    # 形状/掩码错误
    try:
        vc.combine_f04b_fine_residual(detail, increment[:, :3], target)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("形状不一致应报错")
    try:
        vc.combine_f04b_fine_residual(detail, increment, target[:7])
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("target_rows 长度不符应报错")


def test_combine_f04b_coarse_features_valid_rows_only():
    _seed(1)
    features = torch.randn(5, 12)
    increment = torch.randn(5, 12)
    valid = torch.tensor([True, False, True, True, False])
    before_features, before_increment = features.clone(), increment.clone()
    composed = vc.combine_f04b_coarse_features(features, increment, valid)
    for row in range(5):
        if bool(valid[row]):
            assert torch.allclose(composed[row], features[row] + increment[row], atol=1e-6)
        else:
            assert torch.equal(composed[row], features[row]), row
    assert torch.equal(features, before_features) and torch.equal(increment, before_increment)
    # 所有行有效（缺省 valid_rows=None）
    composed_all = vc.combine_f04b_coarse_features(features, increment)
    assert torch.allclose(composed_all, features + increment, atol=1e-6)
    # 零增量等价
    assert torch.equal(vc.combine_f04b_coarse_features(features, torch.zeros_like(increment), valid), features)
    for bad in ((features, increment[:, :4], valid), (features, increment, valid[:4])):
        try:
            vc.combine_f04b_coarse_features(*bad)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("形状/掩码不符应报错")


# ===========================================================================
# 七、PI 组合开关
# ===========================================================================
def test_pi_composition_default_off_and_four_switch_states():
    _seed(0)
    x = torch.ones(2, 3, 4)                       # 与视觉增量 [B,N,width] 同形，便于 total=P+I
    uv = torch.zeros(2, 3, 2)
    point_inputs = {"x": x}
    visual_inputs = {"uv": uv}
    # 全关（默认）：无参数、不调用任何子模块、total=None（零增量等价）
    default = vc.PIComposition()
    assert default.p_enabled is False and default.i_enabled is False
    assert vc.count_parameters(default) == 0 and default.point_condition is None and default.visual_condition is None
    result = default(point_inputs, visual_inputs)
    assert result == {"point": None, "visual": None, "total": None,
                      "enabled": {"P": False, "I": False}}
    info = default.describe()
    assert info["enabled"] == {"P": False, "I": False} and info["parameter_count"] == 0
    # 只开 P
    point = _DummyPoint(width=4, fill=2.0)
    p_only = vc.PIComposition(point_condition=point)
    assert p_only.p_enabled is True and p_only.i_enabled is False
    result_p = p_only(point_inputs, visual_inputs)
    assert point.calls == 1 and result_p["visual"] is None and result_p["enabled"] == {"P": True, "I": False}
    assert torch.allclose(result_p["point"], torch.full((2, 3, 4), 2.0))
    assert torch.equal(result_p["total"], result_p["point"])
    assert vc.count_parameters(p_only) == 4
    # 只开 I
    visual = _DummyVisual(width=4, fill=3.0)
    i_only = vc.PIComposition(visual_condition=visual)
    assert i_only.p_enabled is False and i_only.i_enabled is True
    result_i = i_only(point_inputs, visual_inputs)
    assert visual.calls == 1 and result_i["point"] is None and result_i["enabled"] == {"P": False, "I": True}
    assert torch.allclose(result_i["visual"], torch.full((2, 3, 4), 3.0))
    assert torch.equal(result_i["total"], result_i["visual"])
    assert vc.count_parameters(i_only) == 4
    # 两侧都开：各调用一次，total = P + I 广播相加
    point = _DummyPoint(width=4, fill=2.0)
    visual = _DummyVisual(width=4, fill=3.0)
    both = vc.PIComposition(point, visual)
    result_both = both(point_inputs, visual_inputs)
    assert point.calls == 1 and visual.calls == 1
    assert result_both["enabled"] == {"P": True, "I": True}
    assert torch.allclose(result_both["point"], torch.full((2, 3, 4), 2.0))
    assert torch.allclose(result_both["visual"], torch.full((2, 3, 4), 3.0))
    assert torch.allclose(result_both["total"], torch.full((2, 3, 4), 5.0))
    assert vc.count_parameters(both) == 8
    # 显式关闭已传入的一侧：不注册参数、不调用
    point = _DummyPoint(width=4, fill=2.0)
    visual = _DummyVisual(width=4, fill=3.0)
    p_off = vc.PIComposition(point, visual, enable_point=False, enable_visual=True)
    assert p_off.p_enabled is False and p_off.i_enabled is True
    assert p_off.point_condition is None and vc.count_parameters(p_off) == 4
    result_p_off = p_off(point_inputs, visual_inputs)
    assert point.calls == 0 and visual.calls == 1 and result_p_off["point"] is None
    assert torch.allclose(result_p_off["total"], result_p_off["visual"])
    point = _DummyPoint(width=4, fill=2.0)
    visual = _DummyVisual(width=4, fill=3.0)
    i_off = vc.PIComposition(point, visual, enable_point=True, enable_visual=False)
    assert i_off.p_enabled is True and i_off.i_enabled is False and i_off.visual_condition is None
    result_i_off = i_off(point_inputs, visual_inputs)
    assert point.calls == 1 and visual.calls == 0 and result_i_off["visual"] is None
    assert torch.equal(result_i_off["total"], result_i_off["point"])
    # 参数校验
    for kwargs in ({"enable_point": True}, {"enable_visual": True},
                   {"point_condition": "not-callable"}, {"visual_condition": 3}):
        try:
            vc.PIComposition(**kwargs)
        except (ValueError, TypeError):
            pass
        else:  # pragma: no cover
            raise AssertionError(f"应拒绝 {kwargs}")
    # describe 给出两侧类型/描述
    info_both = both.describe()
    assert info_both["enabled"] == {"P": True, "I": True}
    assert info_both["point"]["type"] == "_DummyPoint" and info_both["visual"]["type"] == "_DummyVisual"
    assert info_both["parameter_count"] == 8


def test_pi_with_default_off_visual_is_zero_increment_and_dict_composition():
    _seed(0)
    # P 开启 + 默认关闭视觉条件：I 无参数、零输出；total 与 P 输出逐位相同
    off_visual = vc.build_visual_condition()
    point = _DummyPoint(width=1024, fill=2.0)
    composition = vc.PIComposition(point_condition=point, visual_condition=off_visual)
    assert composition.i_enabled is True and vc.count_parameters(composition) == 1024
    image = torch.rand(1, 3, 378, 672)
    uv = torch.tensor([[[100.0, 100.0]]])
    x = torch.randn(1, 1, 1024)
    result = composition(point_inputs={"x": x}, visual_inputs={"image": image, "uv": uv})
    assert torch.equal(result["total"], result["point"])  # P + 0 逐位等于 P
    assert torch.equal(result["visual"], torch.zeros_like(result["visual"]))
    assert point.calls == 1
    # 仅默认关闭视觉条件（I 开关开但条件关）：total 严格零
    only_off = vc.PIComposition(visual_condition=vc.build_visual_condition())
    result_zero = only_off(visual_inputs={"image": image, "uv": uv})
    assert result_zero["point"] is None and torch.equal(result_zero["total"], torch.zeros_like(result_zero["total"]))
    assert vc.count_parameters(only_off) == 0
    # hierarchy 字典输出 + P 同键字典：按结构相加
    hierarchy = vc.build_visual_condition("hierarchy", encoder_channels=8, out_width=6)
    _randomize_outputs(hierarchy, seed=3)
    point_dict = _DummyDictPoint()
    composition = vc.PIComposition(point_condition=point_dict, visual_condition=hierarchy)
    features = _features(1, 8, seed=2, blocks=(12, 24))
    point_out = torch.randn(1, 5, 6)
    result_dict = composition(point_inputs={"out": point_out},
                              visual_inputs={"features": features, "uv": _uv_batch(1)})
    assert set(result_dict["total"]) == {"40cm", "5cm"}
    assert torch.allclose(result_dict["total"]["40cm"], point_out + result_dict["visual"]["40cm"], atol=1e-6)
    assert torch.allclose(result_dict["total"]["5cm"], point_out * 0.5 + result_dict["visual"]["5cm"], atol=1e-6)
    assert point_dict.calls == 1
    # add_increments 的边界
    assert vc.add_increments(None, None) is None
    tensor = torch.ones(2, 3)
    assert vc.add_increments(tensor, None) is tensor and vc.add_increments(None, tensor) is tensor
    assert torch.equal(vc.add_increments(tensor, tensor), torch.full((2, 3), 2.0))
    try:
        vc.add_increments(torch.ones(2, 3), torch.ones(2, 4))
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("形状不一致应报错")
    try:
        vc.add_increments({"40cm": tensor}, {"5cm": tensor})
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("字典键不一致应报错")
    try:
        vc.add_increments(tensor, {"40cm": tensor})
    except TypeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("类型不匹配应报错")


def test_pi_point_method_adapter_for_point_side_containers():
    _seed(0)
    point = _ContainerPoint(fill=2.5)
    visual = _DummyVisual(width=4, fill=3.0)
    composition = vc.PIComposition(point_condition=point, point_method="p10c_residual",
                                   visual_condition=visual)
    assert composition.p_enabled is True and composition.i_enabled is True
    assert composition.describe()["point_method"] == "p10c_residual"
    assert vc.count_parameters(composition) == 8
    x = torch.ones(2, 3, 4)
    uv = torch.zeros(2, 3, 2)
    result = composition({"x": x}, {"uv": uv})
    # 只调用容器上的代理方法（不是容器 forward）；P=2.5、I=3.0、total=5.5
    assert point.calls == 1 and visual.calls == 1
    assert torch.allclose(result["point"], torch.full((2, 3, 4), 2.5))
    assert torch.allclose(result["visual"], torch.full((2, 3, 4), 3.0))
    assert torch.allclose(result["total"], torch.full((2, 3, 4), 5.5))
    # 代理方法不存在 / 关闭点侧却指定 point_method → 明确报错
    try:
        vc.PIComposition(point_condition=_ContainerPoint(), point_method="no_such_method")
    except TypeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("不存在的代理方法应报 TypeError")
    try:
        vc.PIComposition(point_condition=_ContainerPoint(), enable_point=False,
                         point_method="p10c_residual")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("关闭点侧却指定 point_method 应报 ValueError")
    try:
        vc.PIComposition(visual_condition=visual, point_method="p10c_residual")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("未提供点侧容器却指定 point_method 应报 ValueError")
    # 点侧关闭时不注册容器参数；视觉侧照常
    closed = vc.PIComposition(point_condition=_ContainerPoint(), enable_point=False,
                              visual_condition=visual)
    assert closed.p_enabled is False and vc.count_parameters(closed) == 4
    assert closed(visual_inputs={"uv": uv})["point"] is None
    # 非 nn.Module 的代理容器同样可用：point_method 生效、不要求容器自身可调用
    plain = _PlainContainerPoint(fill=4.0)
    plain_visual = _DummyVisual(width=4, fill=1.0)
    plain_comp = vc.PIComposition(point_condition=plain, point_method="p10c_residual",
                                  visual_condition=plain_visual)
    assert vc.count_parameters(plain_comp) == 4  # 只有视觉侧参数
    plain_result = plain_comp({"x": x}, {"uv": uv})
    assert plain.calls == 1 and plain_visual.calls == 1
    assert torch.allclose(plain_result["point"], torch.full((2, 3, 4), 4.0))
    assert torch.allclose(plain_result["total"], torch.full((2, 3, 4), 5.0))


# ===========================================================================
# 八、TTA：tta=1 显式恒等 / tta=10 十组显式清单
# ===========================================================================
def test_tta_one_is_explicit_identity_not_empty_list():
    plan = stress.tta_plan(1)
    assert plan.tta == 1 and plan.count == 1 and plan.explicit_identity is True
    assert plan.identity_index == 0 and plan.scales == (1.0,) and plan.flips == (False,)
    group = plan.groups[0]
    assert group.index == 0 and group.name == "identity" and group.identity is True
    assert group.scale == 1.0 and group.flip is False and group.transforms == ()
    assert plan.pipelines() == [[]]
    assert stress.tta_pipelines(1) == [[]]
    info = plan.as_dict()
    assert info["tta"] == 1 and info["test_aug_count"] == 1 and info["explicit_identity"] is True
    assert info["groups"][0]["name"] == "identity" and info["groups"][0]["transforms"] == []
    assert info["groups"][0]["identity"] is True and info["pipelines"] == [[]]
    json.dumps(info, ensure_ascii=False)
    # 与 tta=10 的恒等几何组不同：tta=1 是显式单组恒等（无任何 transform 字典）
    ten = stress.tta_plan(10)
    assert ten.groups[ten.identity_index].transforms != ()
    assert ten.groups[ten.identity_index].identity is True


def test_tta_ten_explicit_groups_unique_scales_flips_and_order():
    plan = stress.tta_plan(10)
    assert plan.tta == 10 and plan.count == 10 and plan.explicit_identity is False
    assert plan.scales == (0.9, 0.95, 1.0, 1.05, 1.1) and plan.flips == (False, True)
    assert [group.scale for group in plan.groups] == [0.9, 0.95, 1.0, 1.05, 1.1] * 2
    assert [group.flip for group in plan.groups] == [False] * 5 + [True] * 5
    assert [(group.scale, group.flip) for group in plan.groups] == [
        (scale, flip) for flip in (False, True) for scale in (0.9, 0.95, 1.0, 1.05, 1.1)]
    assert len({(group.scale, group.flip) for group in plan.groups}) == 10
    for index, group in enumerate(plan.groups):
        assert group.index == index and group.identity == (False if group.flip else abs(group.scale - 1.0) < 1e-12)
        expected_length = 2 if group.flip else 1
        assert len(group.transforms) == expected_length
        assert group.transforms[0] == {"type": "RandomScale", "scale": [group.scale, group.scale]}
        if group.flip:
            assert group.transforms[1] == {"type": "RandomFlip", "p": 1}
    # 恒等几何组：scale=1.0 原向，index=2，唯一
    assert plan.identity_index == 2
    identity_group = plan.groups[2]
    assert identity_group.name == "scale1_orig" and identity_group.identity is True
    assert identity_group.transforms == ({"type": "RandomScale", "scale": [1.0, 1.0]},)
    assert sum(1 for group in plan.groups if group.identity) == 1
    assert len({group.name for group in plan.groups}) == 10
    # 与旧 record.tta_pipelines 同序同形（显式十组，不依赖配置继承）
    expected_pipelines = [[{"type": "RandomScale", "scale": [scale, scale]}]
                          for scale in (0.9, 0.95, 1.0, 1.05, 1.1)]
    expected_pipelines += [[{"type": "RandomScale", "scale": [scale, scale]}, {"type": "RandomFlip", "p": 1}]
                           for scale in (0.9, 0.95, 1.0, 1.05, 1.1)]
    assert plan.pipelines() == expected_pipelines
    assert stress.tta_pipelines(10) == expected_pipelines
    info = plan.as_dict()
    assert info["test_aug_count"] == 10 and info["identity_index"] == 2 and len(info["groups"]) == 10
    assert [group["name"] for group in info["groups"]] == [
        "scale0.9_orig", "scale0.95_orig", "scale1_orig", "scale1.05_orig", "scale1.1_orig",
        "scale0.9_flip", "scale0.95_flip", "scale1_flip", "scale1.05_flip", "scale1.1_flip"]
    json.dumps(info, ensure_ascii=False)
    # 非 1/10 一律报错，不静默回退
    for bad in (0, 2, 5, 11, -1, 100, True, False, "10", 10.0, None):
        try:
            stress.tta_plan(bad)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"非法 TTA 数应报错：{bad!r}")
    # 自定义协议：十组清单随协议尺度/翻转变化，但仍要求 5 尺度且唯一
    custom = {"eval": {"tta10_scales": [0.8, 0.9, 1.0, 1.1, 1.2], "tta10_flip": [False, True]}}
    custom_plan = stress.tta_plan(10, custom)
    assert [group.scale for group in custom_plan.groups] == [0.8, 0.9, 1.0, 1.1, 1.2] * 2
    assert custom_plan.identity_index == 2
    bad_protocol = {"eval": {"tta10_scales": [0.9, 1.0, 1.1], "tta10_flip": [False, True]}}
    try:
        stress.tta_plan(10, bad_protocol)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("尺度不是 5 个应报错")


# ===========================================================================
# 九、压力条件清单、相机掉线、连续 5 帧随机 2 路
# ===========================================================================
def test_stress_constants_and_catalog_match_protocol_file():
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    stress_block, eval_block = protocol["stress"], protocol["eval"]
    assert stress.STRESS_SEED == stress_block["seed"] == 24549500
    assert stress.STRESS_ROLE == stress_block["role"] == "last"
    assert stress.STRESS_TTA == stress_block["tta"] == 1
    assert stress.STRESS_SLOT_PAIR == tuple(stress_block["slot_pair"]) == ("E01", "locked_candidate_s1")
    assert stress.YAW_DEGREES == tuple(float(v) for v in stress_block["yaw_degrees"]) == (-1.0, -0.5, 0.5, 1.0)
    assert stress.SINGLE_CAMERA_OUTAGES == stress_block["single_camera_outages"] == 6
    assert stress.CHUNK_FRAMES == stress_block["repeat_drop_chunk_frames"] == 5
    assert stress.CHUNK_DROP_CAMERAS == stress_block["drop_cameras"] == 2
    assert stress.FRONT_RECT_FRACTION == tuple(stress_block["front_central_rect_hw_fraction"]) == (0.5, 0.5)
    assert stress.BLUR_KERNEL == stress_block["blur_kernel"] == 11
    assert stress.BLUR_SIGMA == float(stress_block["blur_sigma"]) == 2.0
    assert stress.EXPOSURE_MULTIPLIER == float(stress_block["exposure_multiplier"]) == 1.8
    assert stress.EXPOSURE_ADD == float(stress_block["exposure_add"]) == 0.1
    assert stress.TTA_SCALES == tuple(float(v) for v in eval_block["tta10_scales"])
    assert stress.TTA_FLIPS == tuple(bool(v) for v in eval_block["tta10_flip"])
    assert stress.EXPLORATION_TTA == eval_block["exploration_tta"] == 1
    assert stress.FINAL_TTA == eval_block["final_tta"] == 10
    assert stress.RING == ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK",
                           "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
    assert stress.FRONT_VIEW == "CAM_FRONT" and stress.FRONT_INDEX == 0
    assert stress.REUSED_CONDITIONS == ("clean", "only_front", "none")
    # 13 个固定压力条件：6 + 1 + 4 + 1 + 1
    catalog = stress.STRESS_CONDITIONS
    assert isinstance(catalog, tuple) and len(catalog) == 13 and catalog == stress.stress_conditions()
    assert len(stress.STRESS_BY_NAME) == 13 and set(stress.STRESS_BY_NAME) == {c.name for c in catalog}
    families = {family: [c for c in catalog if c.family == family] for family in stress.STRESS_FAMILIES}
    assert set(families) == set(stress.STRESS_FAMILIES)
    assert {family: len(items) for family, items in families.items()} == {
        "single_outage": 6, "chunk_dropout": 1, "yaw": 4, "front_blur": 1, "front_exposure": 1}
    assert len({c.name for c in catalog}) == 13
    # 单路掉线：各固定一路，六路全覆盖
    assert [c.name for c in families["single_outage"]] == [f"outage_{name}" for name in stress.RING]
    assert [c.params["dropped_camera"] for c in families["single_outage"]] == list(stress.RING)
    assert all(c.params["dropped"] == (c.params["dropped_camera"],) for c in families["single_outage"])
    # 连续 5 帧随机 2 路
    chunk = families["chunk_dropout"][0]
    assert chunk.name == "chunk5_drop2" and chunk.params["seed"] == 24549500
    assert chunk.params["chunk_frames"] == 5 and chunk.params["drop_cameras"] == 2
    assert tuple(chunk.params["camera_names"]) == stress.RING
    # 偏航：±1 / ±0.5，约定写清
    yaw = families["yaw"]
    assert [c.name for c in yaw] == ["yaw_m1", "yaw_m0.5", "yaw_p0.5", "yaw_p1"]
    assert [c.params["yaw_deg"] for c in yaw] == [-1.0, -0.5, 0.5, 1.0]
    assert all(c.params["ego_vertical_axis"] == "z" for c in yaw)
    assert all("Rz(yaw) @ R_c2e" in c.params["rotation"] for c in yaw)
    # 模糊 / 过曝参数与区域
    blur = families["front_blur"][0]
    assert blur.name == "front_blur" and blur.params["view"] == "CAM_FRONT"
    assert (blur.params["kernel_size"], blur.params["sigma"], blur.params["padding"]) == (11, 2.0, "reflect")
    assert (blur.params["half_h"], blur.params["half_w"]) == (0.5, 0.5)
    exposure = families["front_exposure"][0]
    assert exposure.name == "front_exposure" and exposure.params["view"] == "CAM_FRONT"
    assert (exposure.params["multiplier"], exposure.params["add"]) == (1.8, 0.1)
    assert (exposure.params["half_h"], exposure.params["half_w"]) == (0.5, 0.5)
    assert "[0,1]" in blur.params["input"] and "[0,1]" in exposure.params["input"]
    # JSON 可序列化
    serialized = [condition.as_dict() for condition in catalog]
    assert all("name" in entry and "family" in entry and "description" in entry for entry in serialized)
    json.dumps(serialized, ensure_ascii=False)


def test_single_camera_outages_and_reused_masks_only_flip_columns():
    mask = np.ones((3, 6), dtype=bool)
    mask[:, 4] = False  # 已有掉线（CAM_BACK_LEFT）必须保留
    original = mask.copy()
    outages = [c for c in stress.STRESS_CONDITIONS if c.family == "single_outage"]
    for index, condition in enumerate(outages):
        result = stress.apply_camera_condition(mask, condition.name)
        expected = original.copy()
        expected[:, index] = False
        assert result.shape == (3, 6) and result.dtype == bool
        assert np.array_equal(result, expected), condition.name
        assert int(result.sum()) == int(original.sum()) - int(original[:, index].sum())
        assert np.array_equal(mask, original)  # 输入不被修改
    # 六路每路各被去掉一次，且每次只额外关一列
    for camera_index in range(6):
        condition = outages[camera_index]
        clean = np.ones((2, 6), dtype=bool)
        result = stress.apply_camera_condition(clean, condition)
        assert not result[:, camera_index].any()
        assert result.sum(axis=1).tolist() == [5, 5]
    # 可复用条件：clean 原样、only_front 只保留前视（且与已有掩码取交）、none 全关
    clean = np.ones((2, 6), dtype=bool)
    assert np.array_equal(stress.apply_camera_condition(mask, "clean"), original)
    front = np.ones((2, 6), dtype=bool)
    front[:, 2] = False
    only_front = stress.apply_camera_condition(front, "only_front")
    expected_front = np.zeros((2, 6), dtype=bool)
    expected_front[:, stress.FRONT_INDEX] = front[:, stress.FRONT_INDEX]
    assert np.array_equal(only_front, expected_front)
    assert np.array_equal(stress.apply_camera_condition(clean, "none"), np.zeros((2, 6), dtype=bool))
    # 条件对象/字典同样可用
    assert np.array_equal(stress.apply_camera_condition(clean, outages[0]), stress.apply_camera_condition(clean, outages[0].name))
    assert np.array_equal(stress.apply_camera_condition(clean, {"name": outages[3].name}),
                          stress.apply_camera_condition(clean, outages[3].name))
    # 错误路径
    for call in (
        lambda: stress.apply_camera_condition(clean, "bogus"),
        lambda: stress.apply_camera_condition(clean, "outage_CAM_NOPE"),
        lambda: stress.apply_camera_condition(np.ones((2, 5), dtype=bool), "clean"),
        lambda: stress.apply_camera_condition(clean, "chunk5_drop2"),
        lambda: stress.apply_camera_condition(np.ones((2, 2), dtype=bool), "only_front",
                                              camera_names=("CAM_BACK", "CAM_BACK_LEFT")),
        lambda: stress.apply_camera_condition(clean, "yaw_p1"),
        lambda: stress.apply_camera_condition(clean, "front_blur"),
    ):
        try:
            call()
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("非法相机条件/缺少场景时间应报错")
    assert stress.camera_keep_mask(("CAM_BACK",)).tolist() == [True, True, True, False, True, True]
    try:
        stress.camera_keep_mask(("CAM_NOPE",))
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("未知相机应报错")


def test_chunk5_drop2_chunks_tail_determinism_and_shuffle_invariance():
    scenes = ["sA"] * 12 + ["sB"] * 7 + ["sC"] * 3
    times = ([100.0 + 0.5 * i for i in range(12)] + [200.0 + 0.5 * i for i in range(7)]
             + [300.0 + 0.5 * i for i in range(3)])
    plan = stress.chunked_camera_dropout(scenes, times)
    assert len(plan) == 22 and all(isinstance(item, stress.ChunkDropAssignment) for item in plan)
    assert [item.index for item in plan] == list(range(22))
    # 场景 A 12 帧 → 5+5+2（尾段 2 帧留在 A，不跨场景）
    a = plan[0:12]
    assert [item.scene for item in a] == ["sA"] * 12
    assert [item.chunk for item in a] == [0] * 5 + [1] * 5 + [2] * 2
    assert [item.position for item in a] == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]
    assert [item.frames_in_chunk for item in a] == [5] * 10 + [2] * 2
    # 场景 B 7 帧 → 5+2；场景 C 3 帧 → 尾段 3（段号各自从 0 起）
    b = plan[12:19]
    assert [item.scene for item in b] == ["sB"] * 7
    assert [item.chunk for item in b] == [0] * 5 + [1] * 2
    assert [item.frames_in_chunk for item in b] == [5] * 5 + [2] * 2
    c = plan[19:22]
    assert [item.scene for item in c] == ["sC"] * 3 and [item.chunk for item in c] == [0] * 3
    assert all(item.frames_in_chunk == 3 for item in c)
    # 同段内随机顺序与掉线两路逐帧相同；顺序可由文档化派生独立复算
    for group in (a[0:5], a[5:10], a[10:12], b[0:5], b[5:7], c[0:3]):
        assert len({item.order for item in group}) == 1
        assert len({item.dropped for item in group}) == 1
        first = group[0]
        assert first.order == _chunk_reference_order(stress.STRESS_SEED, first.scene, first.chunk)
    for item in plan:
        assert len(item.order) == 6 and set(item.order) == set(stress.RING)
        assert item.dropped == item.order[:2] and len(set(item.dropped)) == 2
        assert item.keep_mask == tuple(name not in item.dropped for name in stress.RING)
        assert sum(item.keep_mask) == 4 and len(item.keep_mask) == 6
    # 随机性确实生效（多段给出不同的两路），且重复调用确定性相同
    assert len({item.dropped for item in plan}) >= 2
    assert plan == stress.chunked_camera_dropout(scenes, times)
    # 顺序由 (seed, 场景, 段号) 决定：任一改变都会改变随机流；同段重复调用一致
    def order(seed, scene, chunk):
        return stress.chunk_camera_order(seed, scene, chunk)
    assert order(stress.STRESS_SEED, "sA", 0) == order(stress.STRESS_SEED, "sA", 0)
    assert order(stress.STRESS_SEED + 1, "sA", 0) != order(stress.STRESS_SEED, "sA", 0)
    assert order(stress.STRESS_SEED, "sA", 0) != order(stress.STRESS_SEED, "sB", 0)
    assert order(stress.STRESS_SEED, "sA", 0) != order(stress.STRESS_SEED, "sA", 1)
    # 打乱全局帧输入顺序（场景内时间也乱序传入）不改变每帧的段归属/位置/掉线两路
    rng = np.random.default_rng(1234)
    permutation = rng.permutation(22)
    shuffled = stress.chunked_camera_dropout([scenes[i] for i in permutation],
                                             [times[i] for i in permutation])
    for position, original_index in enumerate(permutation):
        item, reference = shuffled[position], plan[int(original_index)]
        assert item.index == position and item.scene == reference.scene
        assert item.chunk == reference.chunk and item.position == reference.position
        assert item.frames_in_chunk == reference.frames_in_chunk
        assert item.order == reference.order and item.dropped == reference.dropped
    # 不同种子 → 至少一帧安排不同
    other_seed = stress.chunked_camera_dropout(scenes, times, seed=stress.STRESS_SEED + 1)
    assert any(x.dropped != y.dropped for x, y in zip(plan, other_seed))
    # 掩码作用：每帧只关掉本帧被选中的两路，其余列保持原值
    mask = np.ones((22, 6), dtype=bool)
    mask[:, 1] = False  # 已有列关闭应保留
    before = mask.copy()
    applied = stress.apply_camera_condition(mask, "chunk5_drop2", scene_tokens=scenes, timestamps=times)
    keep_matrix = stress.chunk_dropout_keep_matrix(plan)
    assert keep_matrix.shape == (22, 6) and keep_matrix.sum(axis=1).tolist() == [4] * 22
    expected = before & keep_matrix
    assert np.array_equal(applied, expected) and np.array_equal(mask, before)
    for index, item in enumerate(plan):
        for column, name in enumerate(stress.RING):
            if name in item.dropped:
                assert not applied[index, column]
            elif name == "CAM_FRONT_RIGHT":
                assert not applied[index, column]  # 原掩码已关
            else:
                assert applied[index, column]
    # seed 显式覆盖与缺省一致/可改变
    assert np.array_equal(stress.apply_camera_condition(mask, "chunk5_drop2", scene_tokens=scenes,
                                                       timestamps=times, seed=stress.STRESS_SEED), applied)
    changed = stress.apply_camera_condition(mask, "chunk5_drop2", scene_tokens=scenes, timestamps=times,
                                            seed=stress.STRESS_SEED + 1)
    assert not np.array_equal(changed, applied)
    # 错误路径
    for call in (
        lambda: stress.chunked_camera_dropout(scenes, times[:-1]),
        lambda: stress.chunked_camera_dropout(scenes, times, chunk_frames=0),
        lambda: stress.chunked_camera_dropout(scenes, times, drop_cameras=0),
        lambda: stress.chunked_camera_dropout(scenes, times, drop_cameras=7),
        lambda: stress.chunk_camera_order(stress.STRESS_SEED, "sA", -1),
        lambda: stress.apply_camera_condition(mask, "chunk5_drop2", scene_tokens=scenes),
        lambda: stress.apply_camera_condition(mask[0], "chunk5_drop2", scene_tokens=scenes[0],
                                              timestamps=times[0]),
    ):
        try:
            call()
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("非法分块参数应报错")


# ===========================================================================
# 十、外参偏航：0° 还原、中心保持、方向、边界报告
# ===========================================================================
def test_yaw_extrinsic_zero_restore_left_multiply_and_camera_center():
    rotation, translation, _, _, _, _, _ = _front_camera_geometry()
    # 0°：恒等，返回拷贝；R'=R、t'=t 精确逐位
    for zero in (0, 0.0, -0.0):
        restored_r, restored_t = stress.yaw_extrinsic(rotation, translation, zero)
        assert isinstance(restored_r, np.ndarray) and isinstance(restored_t, np.ndarray)
        assert np.array_equal(restored_r, rotation) and np.array_equal(restored_t, translation)
        assert restored_r is not rotation and restored_t is not translation
        assert restored_r.dtype == np.float64 and restored_t.dtype == np.float64
    for degrees in (-1.0, -0.5, 0.5, 1.0):
        yaw_r, yaw_t = stress.yaw_extrinsic(rotation, translation, degrees)
        matrix = stress.ego_vertical_yaw_matrix(degrees)
        # 左乘：R' = Rz(θ) @ R；差矩阵 R' R^T = Rz(θ)（绕自车 z 的纯偏航）
        assert np.allclose(yaw_r, matrix @ rotation, atol=1e-15)
        assert np.allclose(yaw_r @ rotation.T, matrix, atol=1e-15)
        assert np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-15) and abs(np.linalg.det(matrix) - 1.0) < 1e-15
        # 保持相机中心：平移列不变；相机光心在自车坐标仍为 t
        assert np.array_equal(yaw_t, translation)
        assert np.allclose(yaw_r @ np.zeros(3) + yaw_t, translation, atol=0.0)
        # 右手正交、行列式 +1
        assert np.allclose(yaw_r.T @ yaw_r, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(yaw_r) - 1.0) < 1e-12
        # 只改朝向：相机前向轴 R'[:,2] 由 R[:,2] 绕自车 z 转 θ；正角朝自车 +y（左）转
        forward_clean = rotation[:, 2]
        forward_yaw = yaw_r[:, 2]
        assert np.allclose(forward_yaw, matrix @ forward_clean, atol=1e-15)
        angle = math.degrees(math.acos(float(np.clip(np.dot(forward_clean, forward_yaw), -1.0, 1.0))))
        assert abs(angle - abs(degrees)) < 1e-9
        assert abs(float(forward_yaw[2]) - float(forward_clean[2])) < 1e-12  # 竖直分量不变（绕 z）
        assert np.sign(float(forward_yaw[1] - forward_clean[1])) == np.sign(degrees)
    # 非法输入报错：非正交、反射、非有限、错误形状
    for bad_rotation in (np.eye(3) * 2.0, np.diag([1.0, 1.0, -1.0]), np.zeros((3, 3)),
                         np.eye(2), np.full((3, 3), np.nan)):
        try:
            stress.yaw_extrinsic(bad_rotation, translation, 1.0)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("非法旋转应报错")
    for bad_translation in (np.zeros(2), np.array([np.inf, 0.0, 0.0])):
        try:
            stress.yaw_extrinsic(rotation, bad_translation, 1.0)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("非法平移应报错")
    for bad_degree in (float("nan"), float("inf")):
        try:
            stress.yaw_extrinsic(rotation, translation, bad_degree)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("非有限偏航角应报错")


def test_yaw_projection_direction_zero_restore_and_actual_uv_displacement():
    rotation, translation, intrinsic, fx, _, cx, _ = _front_camera_geometry()
    hw = (378, 672)
    points = np.stack([
        _ego_from_uv(cx, 189.0),            # 光轴中心
        _ego_from_uv(cx + 100.0, 189.0),     # 中心右侧
        _ego_from_uv(cx - 100.0, 250.0),     # 中心左下
        _ego_from_uv(cx + 50.0, 150.0),
    ])
    clean = stress.project_ego_points(points, rotation, translation, intrinsic, hw, 0.0)
    assert clean["valid"].tolist() == [True, True, True, True]
    assert np.allclose(clean["uv"][0], [cx, 189.0], atol=1e-9)
    # 正偏航：固定点向 +u 移动；负偏航向 −u 移动；零偏航逐位还原
    for degrees in (-1.0, -0.5, 0.5, 1.0):
        yaw = stress.project_ego_points(points, rotation, translation, intrinsic, hw, degrees)
        du = yaw["uv"][:, 0] - clean["uv"][:, 0]
        assert np.all(np.sign(du) == np.sign(degrees)), (degrees, du)
        assert np.all(np.abs(du) > 0.0)
        # 光轴中心点：Δu ≈ fx·tan(θ)
        assert abs(float(du[0]) - fx * math.tan(math.radians(degrees))) < 1e-6
        # 旋转确实参与投影：与 yaw_extrinsic 的新位姿手工一致
        yaw_r, yaw_t = stress.yaw_extrinsic(rotation, translation, degrees)
        camera = (points - yaw_t) @ yaw_r
        uvw = camera @ intrinsic.T
        manual_uv = uvw[:, :2] / uvw[:, 2:3]
        assert np.allclose(yaw["uv"], manual_uv, atol=1e-12)
        assert np.allclose(yaw["depth"], uvw[:, 2], atol=1e-12)
        # 竖直方向：偏航只绕 z，像平面 v 的变化只来自深度变化
        assert np.all(np.abs(yaw["uv"][:, 1] - clean["uv"][:, 1]) < 15.0)
    zero = stress.project_ego_points(points, rotation, translation, intrinsic, hw, 0.0)
    assert np.array_equal(zero["uv"], clean["uv"]) and np.array_equal(zero["valid"], clean["valid"])
    assert np.array_equal(zero["depth"], clean["depth"])
    # 报告：0° 还原、方向、实际位移与边界统计
    report = stress.yaw_projection_report(points, rotation[None], translation[None], intrinsic[None],
                                          hw, camera_names=("CAM_FRONT",))
    assert report["points"] == 4 and report["hw"] == [378, 672] and report["views"] == ["CAM_FRONT"]
    assert report["degrees"] == [-1.0, -0.5, 0.5, 1.0]
    assert report["zero_restore"]["exact"] is True
    assert report["zero_restore"]["valid_equal"] is True and report["zero_restore"]["max_abs_uv_diff"] == 0.0
    convention = report["coordinate_convention"]
    assert convention["pose"].startswith("相机到自车 (R_c2e, t_c2e)")
    assert convention["ego_axes"] == {"x": "forward", "y": "left", "z": "up (vertical)"}
    assert convention["vertical_axis"] == "z" and "R' = Rz(yaw) @ R_c2e" in convention["perturbation"]
    assert convention["image"] == "不变（只重投影，不改像素）"
    assert convention["points"] == "不变（自车坐标不改）" and convention["labels"] == "不变"
    assert "0<=u<W" in convention["valid_rule"] and "671.99" in convention["valid_rule"]
    assert report["protocol"]["role"] == "last" and report["protocol"]["tta"] == 1
    assert report["protocol"]["seed"] == 24549500
    assert set(report["conditions"]) == {"yaw_m1", "yaw_m0.5", "yaw_p0.5", "yaw_p1"}
    for name, condition in report["conditions"].items():
        expected_degree = float(name.replace("yaw_p", "").replace("yaw_m", "")) * (-1 if name.startswith("yaw_m") else 1)
        assert condition["name"] == name and condition["yaw_deg"] == expected_degree
        camera_stats = condition["per_camera"]["CAM_FRONT"]
        overall = condition["overall"]
        # 单相机时合计=该相机
        for key in ("clean_valid", "yaw_valid", "valid_both", "lost", "gained", "out_of_frame",
                    "nonpositive_depth"):
            assert overall[key] == camera_stats[key]
        assert camera_stats["clean_valid"] == 4
        displacement = overall["uv_displacement_px"]
        assert displacement["count"] == overall["valid_both"] > 0
        assert 0.0 < displacement["min_px"] <= displacement["mean_px"] <= displacement["max_px"]
        assert displacement["min_px"] <= displacement["median_px"] <= displacement["max_px"]
        assert displacement["min_px"] <= displacement["p95_px"] <= displacement["max_px"]
        # 独立复算：用 project_ego_points 逐点算 du、dv 及其均值
        yaw_uv = stress.project_ego_points(points, rotation, translation, intrinsic, hw, expected_degree)
        both = clean["valid"] & yaw_uv["valid"]
        du = yaw_uv["uv"][both, 0] - clean["uv"][both, 0]
        dv = yaw_uv["uv"][both, 1] - clean["uv"][both, 1]
        assert displacement["count"] == int(both.sum()) == overall["valid_both"]
        assert abs(displacement["mean_px"] - float(np.hypot(du, dv).mean())) < 1e-9
        assert abs(displacement["max_px"] - float(np.hypot(du, dv).max())) < 1e-9
        assert abs(overall["du_mean_px"] - float(du.mean())) < 1e-9
        assert abs(overall["dv_mean_px"] - float(dv.mean())) < 1e-9
        assert np.sign(overall["du_mean_px"]) == (1 if name.startswith("yaw_p") else -1)
        assert abs(overall["du_mean_px"]) > 1.0
        assert overall["lost"] == overall["out_of_frame"] + overall["nonpositive_depth"]
        assert overall["boundary_breakdown"]["nonfinite_u"] == 0 and overall["boundary_breakdown"]["nonfinite_v"] == 0
    # +1°：点右移（Δu≈+6.1），不再越界/负深度
    plus = report["conditions"]["yaw_p1"]["overall"]
    assert plus["gained"] == 0 and plus["lost"] == 0 and plus["out_of_frame"] == 0
    assert plus["uv_displacement_px"]["count"] == 4
    assert abs(plus["uv_displacement_px"]["count"] - plus["valid_both"]) == 0
    # 独立复算 +1° 下 du 期望（不同离轴位置略有差异，因此按逐点投影重算均值）
    yaw_uv = stress.project_ego_points(points, rotation, translation, intrinsic, hw, 1.0)
    assert abs(plus["du_mean_px"] - float((yaw_uv["uv"][:, 0] - clean["uv"][:, 0]).mean())) < 1e-9
    # JSON 可序列化且不含逐点浮点数组
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert "uv" not in report["conditions"]["yaw_p1"]["per_camera"]["CAM_FRONT"]
    # 空点集：统计为 0、位移字段为 null，不产生 NaN JSON
    empty_report = stress.yaw_projection_report(np.zeros((0, 3)), rotation[None], translation[None],
                                                intrinsic[None], hw, camera_names=("CAM_FRONT",))
    assert empty_report["zero_restore"]["exact"] is True and empty_report["points"] == 0
    empty_overall = empty_report["conditions"]["yaw_p1"]["overall"]
    assert empty_overall["clean_valid"] == 0 and empty_overall["uv_displacement_px"]["count"] == 0
    assert empty_overall["uv_displacement_px"]["mean_px"] is None and empty_overall["du_mean_px"] is None
    json.dumps(empty_report, ensure_ascii=False, allow_nan=False)


def test_yaw_boundary_report_half_open_671_99_672_and_out_of_frame_breakdown():
    rotation, translation, intrinsic, _, _, _, _ = _front_camera_geometry()
    hw = (378, 672)
    # 精确构造边界像素：u=671.99/v=377.99 合法；u=672.0/v=378.0 非法
    pixel_rows = [
        (336.0, 189.0), (671.99, 189.0), (0.0, 189.0), (672.0, 189.0),
        (335.0, 377.99), (335.0, 378.0), (671.99, 377.99), (10.0, 189.0),
    ]
    points = np.stack([_ego_from_uv(u, v) for u, v in pixel_rows])
    clean = stress.project_ego_points(points, rotation, translation, intrinsic, hw, 0.0)
    assert clean["valid"].tolist() == [True, True, True, False, True, False, True, True]
    for index in (0, 1, 2, 4, 6, 7):
        assert np.allclose(clean["uv"][index], pixel_rows[index], atol=1e-6)
    # 直接检查边界/深度口径
    assert stress.project_ego_points(np.array([[1.0, 0.0, 1.5]]), rotation, translation, intrinsic, hw)["valid"].tolist() == [False]
    behind = _ego_from_uv(336.0, 189.0)
    behind[0] = 0.5  # 相机后方
    assert stress.project_ego_points(behind[None], rotation, translation, intrinsic, hw)["valid"].tolist() == [False]
    # 报告边界：+偏航把 671.99 推出右边界（u_ge_w）；−偏航把 u=0/10 推出左边界，并让 u=672.0 进入画面
    report = stress.yaw_projection_report(points, rotation[None], translation[None], intrinsic[None],
                                          hw, camera_names=("CAM_FRONT",))
    assert report["zero_restore"]["exact"] is True
    plus = report["conditions"]["yaw_p1"]["overall"]
    assert plus["clean_valid"] == 6 and plus["out_of_frame"] >= 2
    assert plus["boundary_breakdown"]["u_ge_w"] >= 2  # (671.99,189) 与 (671.99,377.99)
    assert plus["nonpositive_depth"] == 0 and plus["lost"] == plus["out_of_frame"]
    assert plus["gained"] == 0
    plus_half = report["conditions"]["yaw_p0.5"]["overall"]
    assert plus_half["out_of_frame"] >= 2 and plus_half["boundary_breakdown"]["u_ge_w"] >= 2
    minus = report["conditions"]["yaw_m1"]["overall"]
    assert minus["out_of_frame"] >= 1 and minus["boundary_breakdown"]["u_lt_0"] >= 1
    assert minus["gained"] >= 1  # u=672.0 的点经负偏航左移进入画面（clean 非法 → yaw 合法）
    assert minus["valid_both"] + minus["lost"] == minus["clean_valid"]
    # 实际逐点：+1° 下 671.99 出界、671.99/377.99 也出界；−1° 下 u=672 进入、u=0 出界
    plus_uv = stress.project_ego_points(points, rotation, translation, intrinsic, hw, 1.0)
    assert not bool(plus_uv["valid"][1]) and float(plus_uv["uv"][1, 0]) > 672.0
    assert not bool(plus_uv["valid"][6]) and float(plus_uv["uv"][6, 0]) > 672.0
    minus_uv = stress.project_ego_points(points, rotation, translation, intrinsic, hw, -1.0)
    assert bool(minus_uv["valid"][3]) and float(minus_uv["uv"][3, 0]) < 672.0  # u=672 进入
    assert not bool(minus_uv["valid"][2]) and float(minus_uv["uv"][2, 0]) < 0.0  # u=0 出界
    assert not bool(minus_uv["valid"][7]) and float(minus_uv["uv"][7, 0]) < 0.0
    # 正偏航时实际 UV 位移为正且有限；统计只在双方有效票上
    for name in ("yaw_p0.5", "yaw_p1"):
        overall = report["conditions"][name]["overall"]
        displacement = overall["uv_displacement_px"]
        assert displacement["count"] == overall["valid_both"]
        assert displacement["mean_px"] > 0 and displacement["max_px"] >= displacement["mean_px"]
        assert overall["du_mean_px"] > 0
    # 多相机（六路同名重复 pose）：合计 = 6 × 单路计数；位移统计按票合并
    rotations = np.repeat(rotation[None], 6, axis=0)
    translations = np.repeat(translation[None], 6, axis=0)
    intrinsics = np.repeat(intrinsic[None], 6, axis=0)
    multi = stress.yaw_projection_report(points, rotations, translations, intrinsics, hw)
    assert multi["views"] == list(stress.RING)
    single = stress.yaw_projection_report(points, rotation[None], translation[None], intrinsic[None],
                                          hw, camera_names=("CAM_FRONT",))
    for name, condition in multi["conditions"].items():
        per_camera = condition["per_camera"]
        assert list(per_camera) == list(stress.RING)
        assert len({json.dumps(per_camera[cam], sort_keys=True) for cam in stress.RING}) == 1
        overall = condition["overall"]
        one = single["conditions"][name]["overall"]
        for key in ("clean_valid", "yaw_valid", "valid_both", "lost", "gained", "out_of_frame", "nonpositive_depth"):
            assert overall[key] == 6 * one[key], (name, key)
        assert overall["uv_displacement_px"]["count"] == 6 * one["uv_displacement_px"]["count"]
        assert abs(overall["uv_displacement_px"]["mean_px"] - one["uv_displacement_px"]["mean_px"]) < 1e-9
        assert abs(overall["du_mean_px"] - one["du_mean_px"]) < 1e-9
        for boundary_key, value in one["boundary_breakdown"].items():
            assert overall["boundary_breakdown"][boundary_key] == 6 * value
    json.dumps(multi, ensure_ascii=False, allow_nan=False)
    # 报告入口参数校验
    for call in (
        lambda: stress.yaw_projection_report(points, rotation, translation[None], intrinsic[None], hw, camera_names=("CAM_FRONT",)),
        lambda: stress.yaw_projection_report(points, rotations[:5], translations[:5], intrinsics[:5], hw),
        lambda: stress.yaw_projection_report(points, np.full((1, 3, 3), np.nan), translation[None], intrinsic[None], hw, camera_names=("CAM_FRONT",)),
        lambda: stress.yaw_projection_report(points, rotation[None], translation[None], intrinsic[None], (0, 672), camera_names=("CAM_FRONT",)),
        lambda: stress.yaw_projection_report(points, rotation[None], translation[None], intrinsic[None], hw, degrees=(float("nan"),), camera_names=("CAM_FRONT",)),
    ):
        try:
            call()
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("非法偏航报告输入应报错")


# ===========================================================================
# 十一、前视中心模糊（11×11 σ=2 反射边界）与过曝 clip(1.8x+0.10)
# ===========================================================================
def test_front_region_bounds_half_width_half_height_centered():
    assert stress.front_region_bounds(378, 672) == (94, 283, 168, 504)
    top, bottom, left, right = stress.front_region_bounds(378, 672)
    assert bottom - top == 189 and right - left == 336  # 高、宽各 50%
    assert top == (378 - 189) // 2 and left == (672 - 336) // 2
    assert stress.front_region_bounds(378, 672, 0.5, 0.5) == (94, 283, 168, 504)
    assert stress.front_region_bounds(384, 672) == (96, 288, 168, 504)  # 偶数高：恰好居中
    assert stress.front_region_bounds(64, 80) == (16, 48, 20, 60)
    assert stress.front_region_bounds(64, 80, 0.25, 0.5) == (24, 40, 20, 60)
    for bad in ((0, 672), (378, -1), (378, 672, 0.0, 0.5), (378, 672, 0.5, 1.2),
                (378, 672, float("nan"), 0.5)):
        try:
            stress.front_region_bounds(*bad)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"非法区域参数应报错：{bad}")


def test_gaussian_kernel_and_front_blur_against_dense_reference():
    _seed(0)
    kernel = stress.gaussian_kernel_1d(11, 2.0)
    assert tuple(kernel.shape) == (11,) and kernel.dtype == torch.float32
    assert abs(float(kernel.sum()) - 1.0) < 1e-6
    assert torch.allclose(kernel, kernel.flip(0), atol=1e-7)  # 对称
    assert int(kernel.argmax()) == 5  # 中心最大
    for bad in ((10, 2.0), (1, 2.0), (11, 0.0), (11, -1.0)):
        try:
            stress.gaussian_kernel_1d(*bad)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"非法高斯核参数应报错：{bad}")
    # 小图：整幅 reflect 补边 + 稠密二维核的独立参考逐元素对比
    _seed(1)
    images = torch.rand(2, 3, 64, 80)
    out = stress.front_central_gaussian_blur(images, kernel_size=11, sigma=2.0, half_h=0.5, half_w=0.5)
    reference = _dense_reflect_blur_reference(images, 11, 2.0)
    assert tuple(out.shape) == tuple(images.shape) and out.dtype == images.dtype
    assert torch.allclose(out, reference, atol=2e-5, rtol=0.0)
    assert bool(torch.isfinite(out).all())
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    top, bottom, left, right = stress.front_region_bounds(64, 80)
    inside_mask = torch.zeros(64, 80, dtype=torch.bool)
    inside_mask[top:bottom, left:right] = True
    assert torch.equal(out[..., ~inside_mask], images[..., ~inside_mask])  # 区域外逐位不变
    assert not torch.allclose(out[..., inside_mask], images[..., inside_mask], atol=1e-6)
    # 反射边界确实生效：整幅图在图像边缘外反射而非补零；与旧“只对中心区域反射”不同
    ramp = torch.linspace(0.0, 1.0, 64).reshape(1, 1, 64, 1).expand(1, 3, 64, 80).contiguous()
    ramp_out = stress.front_central_gaussian_blur(ramp)
    assert torch.allclose(ramp_out, _dense_reflect_blur_reference(ramp), atol=2e-5)
    # 常量图：整幅（含中心区域）保持不变
    constant = torch.full((1, 3, 64, 80), 0.37)
    constant_out = stress.front_central_gaussian_blur(constant)
    assert torch.allclose(constant_out, constant, atol=1e-6)
    # 378×672 全尺寸：形状/dtype/区域外逐位不变/区域内变化/范围仍在 [0,1]
    _seed(2)
    full = torch.rand(2, 3, 378, 672)
    full_out = stress.front_central_gaussian_blur(full)
    assert tuple(full_out.shape) == (2, 3, 378, 672) and full_out.dtype == torch.float32
    top, bottom, left, right = stress.front_region_bounds(378, 672)
    assert (top, bottom, left, right) == (94, 283, 168, 504)
    region_mask = torch.zeros(378, 672, dtype=torch.bool)
    region_mask[top:bottom, left:right] = True
    assert torch.equal(full_out[..., ~region_mask], full[..., ~region_mask])
    assert not torch.allclose(full_out[..., region_mask], full[..., region_mask], atol=1e-6)
    assert float(full_out.min()) >= 0.0 and float(full_out.max()) <= 1.0
    # 区域太小放不下 11×11 反射核 → 明确报错
    try:
        stress.front_central_gaussian_blur(torch.rand(1, 3, 8, 8))  # 中心区域 4×4，放不下 11×11 反射核
    except ValueError as error:
        assert "不足" in str(error) or "太小" in str(error)
    else:  # pragma: no cover
        raise AssertionError("区域太小应报错")


def test_front_overexposure_exact_formula_and_no_stacking():
    _seed(0)
    # 常量图测试精确公式 clip(1.8x+0.10,0,1) 及区域外逐位不变
    for value, expected in ((0.0, 0.10), (0.25, 0.55), (0.5, 1.0), (0.8, 1.0), (1.0, 1.0)):
        images = torch.full((1, 3, 64, 80), value)
        out = stress.front_central_overexposure(images)
        top, bottom, left, right = stress.front_region_bounds(64, 80)
        region = out[..., top:bottom, left:right]
        assert torch.allclose(region, torch.full_like(region, expected), atol=1e-6), value
        expected_output = images.clone()
        expected_output[..., top:bottom, left:right] = region
        assert torch.equal(out, expected_output)  # 区域外逐位不变
        assert out.dtype == images.dtype
    # 随机图：区域内严格等于公式，区域外逐位不变
    _seed(3)
    images = torch.rand(2, 3, 378, 672)
    out = stress.front_central_overexposure(images)
    top, bottom, left, right = stress.front_region_bounds(378, 672)
    expected_region = torch.clamp(images[..., top:bottom, left:right] * 1.8 + 0.10, 0.0, 1.0)
    assert torch.allclose(out[..., top:bottom, left:right], expected_region, atol=1e-7, rtol=0.0)
    region_mask = torch.zeros(378, 672, dtype=torch.bool)
    region_mask[top:bottom, left:right] = True
    assert torch.equal(out[..., ~region_mask], images[..., ~region_mask])
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    # 不叠加：过曝结果等于对原图按公式处理，而不是先模糊再过曝
    blur_then_expose = stress.front_central_overexposure(stress.front_central_gaussian_blur(images))
    exposure = stress.front_central_overexposure(images)
    blur = stress.front_central_gaussian_blur(images)
    assert not torch.allclose(exposure, blur_then_expose, atol=1e-4)
    assert not torch.allclose(exposure, blur, atol=1e-4)
    assert torch.equal(stress.apply_front_stress(images, "front_exposure"), exposure)
    assert torch.equal(stress.apply_front_stress(images, "front_blur"), blur)
    # 输入必须是归一化前 [0,1] 浮点 RGB：归一化后的负值/超 1 值、错误通道/维度/整数均拒绝
    bad_inputs = [
        torch.randn(1, 3, 64, 80),                                # 含负值/超 1（已归一化误用）
        torch.full((1, 3, 64, 80), 1.5),                         # 超 1
        torch.full((1, 3, 64, 80), -0.1),                        # 负值
        torch.full((1, 3, 64, 80), float("nan")),                # 非有限
        torch.rand(1, 4, 64, 80),                                # 4 通道
        torch.rand(1, 3, 64),                                    # 3 维
        torch.randint(0, 2, (1, 3, 64, 80), dtype=torch.int64),  # 整数
    ]
    for bad in bad_inputs:
        for fn in (stress.front_central_gaussian_blur, stress.front_central_overexposure):
            try:
                fn(bad)
            except ValueError:
                pass
            else:  # pragma: no cover
                raise AssertionError(f"非法输入应报错：{fn.__name__} {tuple(bad.shape)} {bad.dtype}")
    # 非法核参数
    for kwargs in ({"kernel_size": 10}, {"kernel_size": 1}, {"sigma": 0.0}, {"sigma": -2.0},
                   {"half_h": 0.0}, {"half_w": 2.0}):
        try:
            stress.front_central_gaussian_blur(torch.rand(1, 3, 64, 80), **kwargs)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"非法模糊参数应报错：{kwargs}")


def test_apply_front_stress_six_view_container_and_region_change_report():
    _seed(4)
    images = torch.rand(1, 6, 3, 378, 672)  # [B,V,3,H,W]：通道维在视图维之后
    front = images[:, stress.FRONT_INDEX].clone()
    blurred_front = stress.front_central_gaussian_blur(front)
    exposed_front = stress.front_central_overexposure(front)
    out_blur = stress.apply_front_stress(images, "front_blur")
    out_exposure = stress.apply_front_stress(images, "front_exposure")
    assert tuple(out_blur.shape) == tuple(images.shape) and tuple(out_exposure.shape) == tuple(images.shape)
    # 只改前视槽；其余五路逐位不变
    assert torch.equal(out_blur[:, 0], blurred_front) and torch.equal(out_exposure[:, 0], exposed_front)
    for view in range(1, 6):
        assert torch.equal(out_blur[:, view], images[:, view]), view
        assert torch.equal(out_exposure[:, view], images[:, view]), view
    # 4 维单视图输入等价；clean 原样返回
    assert torch.equal(stress.apply_front_stress(front, "front_blur"), blurred_front)
    assert torch.equal(stress.apply_front_stress(front, "front_exposure"), exposed_front)
    assert stress.apply_front_stress(images, "clean") is images
    # 指定 view_index=FRONT_INDEX 与默认一致；非前视槽/越界报错
    assert torch.equal(stress.apply_front_stress(images, "front_blur", view_index=stress.FRONT_INDEX), out_blur)
    for call in (
        lambda: stress.apply_front_stress(images, "front_blur", view_index=1),
        lambda: stress.apply_front_stress(images, "front_blur", view_index=6),
        lambda: stress.apply_front_stress(images[:, :5], "front_blur"),
        lambda: stress.apply_front_stress(images, "outage_CAM_FRONT"),
        lambda: stress.apply_front_stress(images, "bogus"),
        lambda: stress.apply_front_stress(front, "front_blur", view_index=1),
    ):
        try:
            call()
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("非法前视压力调用应报错")
    # 变化量记录：区域内、区域外、全场（六路容器下区域外含其他五路，必须为 0 变化）
    for degraded in (out_blur, out_exposure):
        report = stress.region_change_report(images, degraded)
        assert report["shape"] == [1, 6, 3, 378, 672]
        assert report["region"] == {"top": 94, "bottom": 283, "left": 168, "right": 504,
                                    "height": 189, "width": 336, "half_h": 0.5, "half_w": 0.5}
        assert report["outside"]["changed_values"] == 0 and report["outside"]["max_abs_change"] == 0.0
        assert report["inside"]["changed_values"] > 0 and report["inside"]["max_abs_change"] > 0.0
        assert report["full"]["changed_values"] == report["inside"]["changed_values"]
        assert report["full"]["values"] == report["inside"]["values"] + report["outside"]["values"]
        assert report["full"]["values"] == images.numel()
        assert abs(report["full"]["max_abs_change"] - report["inside"]["max_abs_change"]) < 1e-12
        assert 0.0 <= report["inside"]["mean_abs_change"] <= report["inside"]["max_abs_change"] <= 1.0
        json.dumps(report, ensure_ascii=False, allow_nan=False)
    # 4 维单视图报告：区域外（前视图四周）逐位零变化；过曝最大变化公式可验
    report_exposure = stress.region_change_report(front, exposed_front)
    assert report_exposure["outside"]["changed_values"] == 0
    expected_max = float((torch.clamp(front * 1.8 + 0.10, 0.0, 1.0) - front).abs().max())
    assert abs(report_exposure["inside"]["max_abs_change"] - expected_max) < 1e-6
    # 形状不一致报错
    try:
        stress.region_change_report(front, exposed_front[:, :, :, :100])
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("形状不一致应报错")


# ===========================================================================
# 十二、实际计时入口
# ===========================================================================
def test_timed_benchmark_really_calls_excludes_warmup_and_reports_samples():
    calls = {"count": 0, "timestamps": []}

    def run_once():
        calls["count"] += 1
        calls["timestamps"].append(time.perf_counter())
        # 前 3 次（warmup）故意慢 60 ms；之后 7 次（timed）快 0.5 ms
        time.sleep(0.06 if calls["count"] <= 3 else 0.0005)

    result = stress.timed_benchmark(run_once, warmup=3, timed=7, device="cpu")
    assert calls["count"] == 10  # 真实调用 warmup+timed 次
    assert result["mode"] == "actual_execution" and result["clock"] == "time.perf_counter"
    assert result["device"] == "cpu" and result["cuda_synchronized"] is False
    assert result["warmup_calls"] == 3 and result["timed_calls"] == 7 and result["actual_calls"] == 10
    samples = result["samples_ms"]
    assert len(samples) == 7 and all(float(value) > 0.0 for value in samples)
    array = np.asarray(samples, dtype=np.float64)
    # 汇总可由逐次样本独立复算
    assert abs(result["mean_ms"] - float(array.mean())) < 1e-12
    assert abs(result["min_ms"] - float(array.min())) < 1e-12
    assert abs(result["max_ms"] - float(array.max())) < 1e-12
    assert abs(result["p50_ms"] - float(np.percentile(array, 50.0))) < 1e-12
    assert abs(result["p95_ms"] - float(np.percentile(array, 95.0))) < 1e-12
    assert result["min_ms"] <= result["p50_ms"] <= result["p95_ms"] <= result["max_ms"]
    # warmup（每次 60 ms）不计入 timed 统计：7 个样本全是快调用
    assert result["mean_ms"] < 20.0 and result["max_ms"] < 40.0, result["mean_ms"]
    assert result["wall_seconds"] >= 0.15  # 含 3×60 ms warmup
    assert result["timed_wall_seconds"] >= result["timed_seconds_sum"] * 0.9
    assert abs(result["timed_seconds_sum"] - float(array.sum() / 1000.0)) < 1e-12
    assert result["per_second"] is not None and abs(result["per_second"] - 7.0 / result["timed_seconds_sum"]) < 1e-9
    assert result["per_second"] > 0
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    # warmup=0 允许；实际调用次数=timed
    calls2 = {"count": 0}

    def quick():
        calls2["count"] += 1

    zero_warmup = stress.timed_benchmark(quick, warmup=0, timed=3)
    assert calls2["count"] == 3 and zero_warmup["warmup_calls"] == 0 and len(zero_warmup["samples_ms"]) == 3
    # 非法参数
    for kwargs in ({"warmup": -1}, {"timed": 0}, {"timed": -3}, {"warmup": True}, {"timed": False}):
        try:
            stress.timed_benchmark(quick, **kwargs)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"非法计时参数应报错：{kwargs}")
    for bad in ("not-callable", None, 3):
        try:
            stress.timed_benchmark(bad)
        except TypeError:
            pass
        else:  # pragma: no cover
            raise AssertionError("非 callable 应报 TypeError")
    # 无 CUDA 时请求 CUDA 计时必须明确失败，不伪造 GPU 数字
    if not torch.cuda.is_available():
        try:
            stress.timed_benchmark(quick, warmup=0, timed=1, device="cuda")
        except RuntimeError:
            pass
        else:  # pragma: no cover
            raise AssertionError("无 CUDA 却请求 CUDA 计时应报错")


def test_benchmark_stress_runs_each_condition_for_real():
    calls: list[str] = []
    small_image = torch.rand(1, 3, 64, 80)

    def apply(condition: stress.StressCondition):
        calls.append(condition.name)
        if condition.family == "front_blur":
            return stress.front_central_gaussian_blur(small_image)
        if condition.family == "front_exposure":
            return stress.front_central_overexposure(small_image)
        if condition.family == "yaw":
            return stress.project_ego_points(np.array([[10.0, 0.0, 1.5]]), *_front_camera_geometry()[:3],
                                             (378, 672), condition.params["yaw_deg"])
        if condition.family == "single_outage":
            return stress.apply_camera_condition(np.ones((2, 6), dtype=bool), condition.name)
        return None

    selected = ["outage_CAM_FRONT", "chunk5_drop2", "yaw_p1", "front_blur", "front_exposure"]
    result = stress.benchmark_stress(apply, conditions=selected, warmup=1, timed=2, device="cpu")
    assert [entry["condition"] for entry in result["conditions"]] == selected
    assert [entry["family"] for entry in result["conditions"]] == [
        "single_outage", "chunk_dropout", "yaw", "front_blur", "front_exposure"]
    for entry in result["conditions"]:
        assert entry["actual_calls"] == 3 and entry["warmup_calls"] == 1 and entry["timed_calls"] == 2
        assert len(entry["samples_ms"]) == 2 and entry["mean_ms"] > 0.0 and entry["device"] == "cpu"
        assert entry["cuda_synchronized"] is False
    # 每个被选条件真实调用 warmup+timed 次；未选条件不被调用
    for name in selected:
        assert calls.count(name) == 3, name
    assert len(calls) == len(selected) * 3
    assert result["protocol"]["warmup"] == 1 and result["protocol"]["timed"] == 2
    assert result["protocol"]["role"] == "last" and result["protocol"]["tta"] == 1
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    # 缺省 conditions → 全部 13 个固定压力条件各跑 warmup+timed 次
    calls_all: list[str] = []

    def apply_all(condition: stress.StressCondition):
        calls_all.append(condition.name)
        if condition.family == "front_exposure":
            return stress.front_central_overexposure(small_image)
        return None

    full = stress.benchmark_stress(apply_all, warmup=0, timed=1)
    assert len(full["conditions"]) == 13
    assert [entry["condition"] for entry in full["conditions"]] == [c.name for c in stress.STRESS_CONDITIONS]
    assert len(calls_all) == 13 and calls_all == [c.name for c in stress.STRESS_CONDITIONS]
    assert all(entry["actual_calls"] == 1 and entry["timed_calls"] == 1 for entry in full["conditions"])
    # 非法调用
    for call in (lambda: stress.benchmark_stress("not-callable"),
                 lambda: stress.benchmark_stress(apply, conditions=[]),
                 lambda: stress.benchmark_stress(apply, conditions=["bogus"], warmup=0, timed=1)):
        try:
            call()
        except (TypeError, ValueError):
            pass
        else:  # pragma: no cover
            raise AssertionError("非法 benchmark_stress 调用应报错")


# ===========================================================================
# 直接运行入口（无 pytest 环境）
# ===========================================================================
def _run_all() -> int:
    tests = [(name, obj) for name, obj in list(globals().items())
             if name.startswith("test_") and callable(obj)]
    tests.sort(key=lambda item: item[0])
    failures: list[tuple[str, str]] = []
    started = time.perf_counter()
    for name, function in tests:
        test_started = time.perf_counter()
        try:
            function()
        except Exception:  # noqa: BLE001 - 测试运行器需捕获所有失败并汇报
            failures.append((name, traceback.format_exc()))
            print(f"[FAIL] {name} ({time.perf_counter() - test_started:.2f}s)", flush=True)
        else:
            print(f"[PASS] {name} ({time.perf_counter() - test_started:.2f}s)", flush=True)
    elapsed = time.perf_counter() - started
    print(f"SUMMARY: {len(tests) - len(failures)}/{len(tests)} passed, {len(failures)} failed, "
          f"{elapsed:.2f}s", flush=True)
    for name, trace in failures:
        print(f"\n===== FAILURE: {name} =====\n{trace}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
