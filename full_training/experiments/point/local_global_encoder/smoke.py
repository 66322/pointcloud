"""E 组纯 CPU 冒烟：合成 4096 点验证模块前向形状、零初始化残差等价、参数量与后端探测。

**不读真实数据、不加载上游 pointcept、不训练、不产生科研结论。** 它只证明：

1. 稀疏卷积后端探测（spconv 是否可用）与纯 torch 后端的 3×3×3 子流形语义；
2. `LocalConvolutionBlock` 前向形状与残差路径；
3. `RegionSummaryAttention` 的形状、每帧摘要数，以及"残差出口零初始化 ⇒ 与原块等价"；
4. `install_encoder` 在最小上游结构替身上能定位并替换 5/10 cm 全部 4 个注意块、包住 40 cm 第 3/6 块，
   返回的替换计数/参数量与实际模型一致；
5. 学习率分组意图：替代编码块参数名含 "block"（block 组 0.0002），区域摘要参数名不含 "block"（0.002 组）；
6. 本实验配置的协议段与 `_ptv3_base/paths.py` 常量逐项一致（改协议会被这里拦住）。

用法（仓库根目录）：

    python experiments/point/local_global_encoder/smoke.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))

import torch
from torch import nn

import model as encoder_model
import paths as pathmod

CONFIG = HERE / "configs" / "encoder_50ep.json"
PASSED = []


def ok(name, detail=""):
    PASSED.append(name)
    print(f"[ok] {name}" + (f" — {detail}" if detail else ""))


def synthetic_point(points=4096, channels=32, frames=2, cells=64, seed=0):
    """合成点：每帧体素唯一（模拟 GridSample/池化后的网格），带 feat/grid_coord/offset。"""
    generator = torch.Generator().manual_seed(seed)
    per_frame = points // frames
    grids = []
    for _ in range(frames):
        chosen = torch.randperm(cells ** 3, generator=generator)[:per_frame]
        grids.append(torch.stack((chosen // (cells * cells), (chosen // cells) % cells,
                                  chosen % cells), dim=1))
    grid = torch.cat(grids).long()
    feat = torch.randn(points, channels, generator=generator)
    offset = torch.arange(1, frames + 1, dtype=torch.long) * per_frame
    return {"feat": feat, "grid_coord": grid, "offset": offset}


# ---------------------------------------------------------------- 上游结构替身
class FakeSerializedAttention(nn.Module):
    """上游 `SerializedAttention` 的最小替身（只为验证安装逻辑，不是上游实现）。"""

    def __init__(self, channels, mlp_ratio=4):
        super().__init__()
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(nn.Linear(channels, channels * mlp_ratio), nn.GELU(),
                                 nn.Linear(channels * mlp_ratio, channels))

    def forward(self, point):
        feat = point["feat"]
        point["feat"] = feat + self.proj(self.norm1(feat) * 0.5)
        point["feat"] = point["feat"] + self.mlp(self.norm2(point["feat"]))
        return point


class FakeStage(nn.Module):
    def __init__(self, depth, channels, previous_channels):
        super().__init__()
        self.pre = nn.Identity() if channels == previous_channels else nn.Linear(previous_channels, channels)
        self.blocks = nn.ModuleList([FakeSerializedAttention(channels) for _ in range(depth)])

    def forward(self, point):
        point["feat"] = self.pre(point["feat"])
        for block in self.blocks:
            point = block(point)
        return point


class FakePTv3(nn.Module):
    """最小 PTv3 结构替身：backbone.enc 是 5 个 stage，每个 stage 有若干注意块。"""

    def __init__(self, mechanism):
        super().__init__()
        self.backbone = nn.Module()
        stages, previous = [], int(mechanism["channels"][0])
        for depth, channels in zip(mechanism["enc_depths"], mechanism["channels"]):
            stages.append(FakeStage(int(depth), int(channels), previous))
            previous = int(channels)
        self.backbone.enc = nn.Sequential(*stages)
        self.head = nn.Linear(previous, 16)

    def forward(self, point):
        for stage in self.backbone.enc:
            point = stage(point)
        return self.head(point["feat"])


class _AddOne(nn.Module):
    """区域摘要包装测试用的原块替身：只做 feat+1，便于核对零初始化等价。"""

    def forward(self, point):
        point["feat"] = point["feat"] + 1.0
        return point


def main():
    print(f"E 组合成冒烟（Python {sys.version.split()[0]}，torch {torch.__version__}，CPU）")
    torch.manual_seed(0)
    if "pointcept" in sys.modules:
        raise SystemExit("[自检失败] 冒烟不应导入上游 pointcept")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    mechanism = config["mechanism"]

    # 1) 后端探测（打印，不隐藏）
    probe = encoder_model.probe_backends()
    for name in ("spconv", "torch"):
        print(f"[探测] {name}: available={probe[name]['available']} — {probe[name]['detail']}")
    if not probe["torch"]["available"]:
        raise SystemExit("[自检失败] 纯 torch 后端应始终可用")
    ok("稀疏卷积后端探测", f"spconv={probe['spconv']['available']}；冒烟使用 torch 后端")

    # 2) 协议段与底座常量一致（改协议必须两边同时改）
    values = pathmod.verify_protocol(config)
    ok("协议常量与 configs/encoder_50ep.json 一致",
       f"epochs={values['epochs']} batch={values['batch_size']} seed={values['seed']} "
       f"lr={values['max_lr']}/{values['block_lr']} wd={values['weight_decay']} frames={values['validation_frames']}")

    # 3) 纯 torch 3×3×3 子流形语义：只有中心偏移有权重 ⇒ 输出=体素特征（体素唯一时等于输入）
    conv = encoder_model.TorchSubmanifold3x3(8)
    center = encoder_model.NEIGHBOURS.index((0, 0, 0))
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[center] = torch.eye(8)
        conv.bias.zero_()
    point = synthetic_point(channels=8)
    output = conv(point["feat"], point["grid_coord"], point["offset"])
    if output.shape != point["feat"].shape or not torch.allclose(output, point["feat"], atol=1e-6):
        raise SystemExit("[自检失败] 中心偏移=单位时子流形卷积输出应等于输入（体素唯一）")
    with torch.no_grad():
        conv.weight.normal_()
    if torch.allclose(conv(point["feat"], point["grid_coord"], point["offset"]), point["feat"]):
        raise SystemExit("[自检失败] 随机权重下子流形卷积不应退化为恒等")
    ok("纯 torch 3×3×3 子流形卷积语义", "中心偏移=单位 → 恒等；随机权重 → 非恒等；27 邻域聚合")

    # 4) LocalConvolutionBlock：形状、残差、复用原 MLP/norm
    block = encoder_model.LocalConvolutionBlock(32, "torch")
    block.eval()
    point32 = synthetic_point(channels=32, seed=1)
    features = point32["feat"]
    sample = {"feat": features.clone(), "grid_coord": point32["grid_coord"], "offset": point32["offset"]}
    result = block(sample)["feat"]
    if result.shape != features.shape:
        raise SystemExit(f"[自检失败] LocalConvolutionBlock 输出形状 {tuple(result.shape)} 与输入不一致")
    reused = encoder_model._discover(FakeSerializedAttention(32))
    rebuilt = encoder_model.LocalConvolutionBlock(32, "torch", **reused)
    if rebuilt.mlp is not reused["mlp"] or rebuilt.norm1 is not reused["norm1"]:
        raise SystemExit("[自检失败] 原块 MLP 未被复用")
    ok("LocalConvolutionBlock 前向与复用",
       f"输出 {tuple(result.shape)}；复用原块 norm1/norm2/mlp（参数不丢）")

    # 5) RegionSummaryAttention：形状、每帧摘要数、零初始化残差等价
    stats = encoder_model.EncoderStats()
    region = encoder_model.RegionSummaryAttention(32, kv_dim=mechanism["kv_dim"],
                                                  heads=mechanism["heads"],
                                                  coarse=mechanism["summary_grid"])
    region.eval()
    wrapper = encoder_model.RegionSummaryBlock(_AddOne())
    wrapper.bind_region(region)
    wrapped = wrapper({"feat": features.clone(), "grid_coord": point32["grid_coord"],
                       "offset": point32["offset"]})["feat"]
    if not torch.allclose(wrapped, features + 1.0, atol=1e-6):
        raise SystemExit("[自检失败] 零初始化残差出口时包装块应与原块完全等价")
    region.lab_stats = stats                                   # 零初始化测试后再开统计
    with torch.no_grad():
        region.out.weight.normal_()
    perturbed = wrapper({"feat": features.clone(), "grid_coord": point32["grid_coord"],
                         "offset": point32["offset"]})["feat"]
    if torch.allclose(perturbed, features + 1.0, atol=1e-5):
        raise SystemExit("[自检失败] 非零出口后区域摘要应真正改变输出")
    expected = []
    for start, end in encoder_model.frame_ranges(point32["offset"], len(features)):
        coarse = torch.div(point32["grid_coord"][start:end] - point32["grid_coord"][start:end].min(0).values,
                           mechanism["summary_grid"], rounding_mode="floor")
        expected.append(len(torch.unique(coarse, dim=0)))
    if stats.summaries != expected:
        raise SystemExit(f"[自检失败] 每帧摘要数不一致：{stats.summaries} vs {expected}")
    ok("RegionSummaryAttention 形状/摘要数/零初始化",
       f"每帧摘要 {stats.summaries}；kv={mechanism['kv_dim']} heads={mechanism['heads']} "
       f"grid={mechanism['summary_grid']}³；零初始化时与原块等价")

    # 6) install_encoder：替换计数、参数量、学习率分组意图
    fake = FakePTv3(mechanism)
    before = sum(parameter.numel() for parameter in fake.parameters())
    api = SimpleNamespace(SerializedAttention=FakeSerializedAttention)
    local_cfg = json.loads(json.dumps(config))
    local_cfg["mechanism"]["conv_backend"] = "torch"           # 本机无 spconv，冒烟用纯 torch 后端
    info = encoder_model.install_encoder(fake, api, local_cfg)
    after = sum(parameter.numel() for parameter in fake.parameters())
    if info["local"]["blocks"] != 4 or info["region"]["blocks"] != 2:
        raise SystemExit(f"[自检失败] 替换计数不符：{info['local']} / {info['region']}")
    if info["params"]["delta"] != after - before or info["params"]["model_total"] != after:
        raise SystemExit(f"[自检失败] 参数量记录与实际不一致：{info['params']} actual={before}->{after}")
    if info["reuse"]["mlp"] != 4 or info["reuse"]["norm1"] != 4:
        raise SystemExit(f"[自检失败] 原块 MLP/norm 复用计数不符：{info['reuse']}")
    sample = synthetic_point(channels=mechanism["channels"][0])
    logits = fake(sample)
    if logits.shape != (len(sample["feat"]), 16):
        raise SystemExit(f"[自检失败] 安装后前向输出形状异常：{tuple(logits.shape)}")
    region_names = [name for name, _ in fake.named_parameters() if name.startswith("lab_encoder_region")]
    local_names = [name for name, _ in fake.named_parameters() if name.startswith("backbone.enc.0.blocks.")]
    if not region_names or any("block" in name for name in region_names):
        raise SystemExit(f"[自检失败] 区域摘要参数名不应含 'block'（应归 0.002 组）：{region_names[:2]}")
    if not local_names or not all("block" in name for name in local_names):
        raise SystemExit(f"[自检失败] 替代编码块参数名应含 'block'（应归 0.0002 组）：{local_names[:2]}")
    stats = encoder_model.encoder_stats(fake)
    if (stats is None or stats["seconds"]["local_conv"] < 0
            or stats["summaries"]["frames"] != 2 * info["region"]["blocks"]):
        raise SystemExit(f"[自检失败] 机制统计读取异常：{stats}")
    ok("install_encoder 替换与参数量",
       f"局部块 {info['local']['blocks_per_stage']} → {info['local']['blocks']} 个；"
       f"区域块 stage{info['region']['stage']}{info['region']['ordinals']} → {info['region']['blocks']} 个；"
       f"被替换 P0 参数 {info['params']['removed_p0']} → 安装 {info['params']['installed']}"
       f"（{info['params']['delta']:+d}）；模型 {before} → {after}")
    print(f"[参数] 机制总差 {info['params']['delta']:+d}；"
          f"局部块 {info['params']['local_blocks']}，区域块 {info['params']['region_blocks']}")
    print(f"[参数] 每个 stage 替换块数 {info['local']['blocks_per_stage']}；"
          f"40 cm 块序号 {info['region']['ordinals']}（1 起始）")
    ok("学习率分组意图", "替代块参数名含 block → 0.0002；区域摘要参数名不含 block → 0.002")
    ok("机制统计可读", f"局部卷积 {stats['seconds']['local_conv']:.4f}s / "
                      f"区域注意力 {stats['seconds']['region']:.4f}s / 前向 {stats['seconds']['forward']:.4f}s")

    # 7) 配置里的机制参数与安装结果一致（防止配置与代码漂移）
    if info["local"]["stages"] != mechanism["local_stages"] or info["region"]["stage"] != mechanism["region_stage"]:
        raise SystemExit("[自检失败] 配置阶段与安装结果不一致")
    if info["region"]["kv_dim"] != mechanism["kv_dim"] or not info["region"]["zero_init_output"]:
        raise SystemExit("[自检失败] kv/零初始化与配置不一致")
    ok("配置与安装一致", f"local_stages={mechanism['local_stages']} region_stage={mechanism['region_stage']} "
                        f"blocks={mechanism['region_blocks']} kv={mechanism['kv_dim']} heads={mechanism['heads']}")

    print(f"冒烟通过：{len(PASSED)} 项（纯 CPU 合成点，不读真实数据、不训练、不产生科研结论）")


if __name__ == "__main__":
    main()
