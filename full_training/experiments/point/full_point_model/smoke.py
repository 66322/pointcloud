"""§3.6 完整纯点整网 —— 纯 CPU 结构自检（不需要数据/GPU/上游 pointcept）。

**不读真实数据、不加载 pointcept、不训练、不产生科研结论。** 它只核对装配与口径契约：

1. 协议 JSON 与底座协议常量逐项一致；`ablations` 与 `model.ABLATIONS` 一致；五个构建函数查表正确。
2. `ablation_plan`：每个消融的（整束增强 / E / U / 4 维格内信息）开关与 §3.6 一致。
3. 整束稀疏（复用 `beam_sparsify`）：prob=0 全保留、prob=1 按束移除约 20%、beam 与 uniform 移除点数相同；
   训练 transform 的原点号透传扩展在缺 GridSample/Collect 时明确报错。
4. 原点逆索引（`model.origin_fields`）：5 cm 格对齐给出正确的原点→代表点索引与 3 个字段；
   同格重复代表点、对不上格且未允许回退、超出最近点上限都点名报错。
5. 格内 1/n 权重（复用 `raw_point_head.cell_statistics`）：每个已标注 5 cm 格总权重恰为 1、跨帧不串格。
6. 五个构建函数在最小上游结构替身上各自能装出整网并前向：输出形状、回填头零初始化等价
   （`origin_logits == origin_base_logits`）、U 零初始化时与原模型逐位等价。
7. 各组件开关生效：E 开关改变输出、U 开关改变输出、回填头开关（`geom` 附加通道改变输出、
   `zero` 对原点坐标扰动**不敏感**）。
8. 消融间参数量差异符合预期：`full−minus_encoder` = E 的净参数差，`full−minus_decoder` = U 的新参数，
   `full` 与 `zero_geom`/`minus_beam` 参数量相同。

用法（仓库根目录）：

    python experiments/point/full_point_model/smoke.py
"""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
from torch import nn

import model as full
import paths as pathmod

CONFIG = HERE / "configs" / "full_point_50ep.json"
PASSED = []


def ok(name, detail=""):
    PASSED.append(name)
    print(f"[ok] {name}" + (f" — {detail}" if detail else ""))


# ------------------------------------------------------------------ 上游结构替身
class Point(dict):
    """模拟上游 Point：同时支持 point.feat 与 point["feat"]。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


def frame_index(offset, count):
    offset = torch.as_tensor(offset).reshape(-1).long()
    sizes = torch.diff(offset, prepend=offset.new_zeros(1))
    return torch.repeat_interleave(torch.arange(len(offset)), sizes, output_size=int(count))


class FakeSerializedAttention(nn.Module):
    """上游 `SerializedAttention` 的最小替身（只为验证 E 的替换逻辑）。"""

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


class FakeEmbed(nn.Module):
    """5 cm 输入层：线性嵌入 + 本帧 5 cm 格号（模拟 GridSample 的输出）。"""

    def __init__(self, in_channels, out_channels, grid):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)
        self.grid = float(grid)

    def forward(self, point):
        point["feat"] = self.linear(point["feat"])
        low = point["coord"].min(0).values
        point["grid_coord"] = torch.floor((point["coord"] - low) / self.grid).long()
        return point


class FakePool(nn.Module):
    """按（原帧, 体素格）最大池化，保存 pooling_parent / pooling_inverse（与上游同形）。"""

    def __init__(self, in_channels, out_channels, grid):
        super().__init__()
        self.grid = float(grid)
        self.linear = nn.Linear(in_channels, out_channels)

    def forward(self, point):
        coord = point["coord"]
        frames = frame_index(point["offset"], len(coord))
        low = coord.min(0).values
        cells = torch.floor((coord - low) / self.grid).long()
        key = torch.cat((frames[:, None], cells), dim=1)
        codes, inverse = torch.unique(key, dim=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        size = len(codes)
        counts = torch.bincount(inverse, minlength=size).to(coord.dtype)[:, None]
        feat = self.linear(point["feat"])
        pooled = feat.new_full((size, feat.shape[1]), -torch.inf)
        pooled.scatter_reduce_(0, inverse[:, None].expand_as(feat), feat, reduce="amax")
        coarse = coord.new_zeros(size, 3).index_add_(0, inverse, coord) / counts
        per_frame = torch.bincount(codes[:, 0], minlength=len(point["offset"]))
        result = Point(coord=coarse, feat=pooled, offset=torch.cumsum(per_frame, 0),
                       grid_coord=codes[:, 1:], strength=point["strength"].new_zeros(size),
                       pooling_parent=point, pooling_inverse=inverse)
        return result


class FakeEncStage(nn.Module):
    def __init__(self, depth, channels, pre):
        super().__init__()
        self.pre = pre
        self.blocks = nn.ModuleList([FakeSerializedAttention(channels) for _ in range(depth)])

    def forward(self, point):
        point = self.pre(point)
        for block in self.blocks:
            point = block(point)
        return point


class SerializedUnpooling(nn.Module):
    """上游反池化契约同形：proj + proj_skip + 按 inverse 广播相加，返回细层点。"""

    def __init__(self, coarse_channels, child_channels, out_channels):
        super().__init__()
        self.proj = nn.Linear(coarse_channels, out_channels)
        self.proj_skip = nn.Linear(child_channels, out_channels)
        self.traceable = False

    def forward(self, point):
        child = point.pop("pooling_parent")
        inverse = point.pop("pooling_inverse").long()
        child["feat"] = self.proj_skip(child["feat"]) + self.proj(point["feat"])[inverse]
        return child


class FakeLovasz(nn.Module):
    """替身 Lovász：只检查调用契约（logits, target），不实现作者算法。"""

    def __init__(self, value=1.25):
        super().__init__()
        self.value = float(value)
        self.calls = 0

    def forward(self, logits, target):
        self.calls += 1
        if logits.shape[0] != target.shape[0]:
            raise RuntimeError("替身 Lovász：logits 与 target 行数不一致")
        return logits.sum() * 0.0 + self.value


class FakePTv3(nn.Module):
    """最小 PTv3 结构替身：`backbone.enc` 5 个 stage、`backbone.dec` 4 级反池化、`seg_head` 64→16。"""

    def __init__(self, channels, depths, input_channels=4):
        super().__init__()
        self.backbone = nn.Module()
        stages = [FakeEncStage(int(depths[0]), int(channels[0]),
                              FakeEmbed(input_channels, int(channels[0]), 0.05))]
        for level in range(1, len(channels)):
            stages.append(FakeEncStage(
                int(depths[level]), int(channels[level]),
                FakePool(int(channels[level - 1]), int(channels[level]), 0.05 * 2 ** level)))
        self.backbone.enc = nn.Sequential(*stages)
        # 解码通道：80→40(512→256)、40→20(256→128)、20→10(128→64)、10→5(64→64，跳跃 32)
        self.backbone.dec = nn.ModuleList([
            SerializedUnpooling(int(channels[4]), int(channels[3]), int(channels[3])),
            SerializedUnpooling(int(channels[3]), int(channels[2]), int(channels[2])),
            SerializedUnpooling(int(channels[2]), int(channels[1]), int(channels[1])),
            SerializedUnpooling(int(channels[1]), int(channels[0]), full.REP_CHANNELS),
        ])
        self.seg_head = nn.Linear(full.REP_CHANNELS, full.CLASSES)
        self.criteria = [FakeLovasz()]

    def forward(self, data):
        point = Point(coord=data["coord"], feat=data["feat"], offset=data["offset"],
                      strength=data["strength"], segment=data["segment"])
        for stage in self.backbone.enc:
            point = stage(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        logits = self.seg_head(point["feat"])
        loss = sum((criterion(logits, data["segment"].reshape(-1))
                    for criterion in self.criteria), logits.sum() * 0.0)
        return {"seg_logits": logits, "loss": loss}


def fake_api():
    return SimpleNamespace(SerializedAttention=FakeSerializedAttention)


def synthetic_batch(config, reps=1024, frames=2, per_rep=3, seed=3):
    """合成批：代表点（5 cm 采样点）+ 回填头所需的原点字段（每代表点 per_rep 个原始点）。"""
    generator = torch.Generator().manual_seed(seed)
    extent = 1.6
    coord = torch.rand((reps, 3), generator=generator) * extent
    strength = torch.rand((reps, 1), generator=generator)
    segment = torch.randint(0, full.CLASSES, (reps,), generator=generator)
    sizes = [reps // frames] * frames
    sizes[0] += reps - sum(sizes)
    offset = torch.tensor(sizes).cumsum(0)
    jitter = (torch.rand((reps * per_rep, 3), generator=generator) - 0.5) * (full.GRID * 0.5)
    origin_coord = coord.repeat_interleave(per_rep, dim=0) + jitter
    origin_segment = segment.repeat_interleave(per_rep)
    origin_strength = strength.repeat_interleave(per_rep, dim=0) + 0.02 * torch.rand(
        (reps * per_rep, 1), generator=generator)
    origin_index = torch.arange(reps, dtype=torch.long).repeat_interleave(per_rep)
    return {
        "coord": coord, "feat": torch.cat((coord, strength), dim=1), "strength": strength,
        "segment": segment, "offset": offset,
        "origin_coord": origin_coord, "origin_strength": origin_strength,
        "origin_segment": origin_segment, "origin_index": origin_index,
    }


def build_fake(config, seed=11):
    torch.manual_seed(seed)
    model = FakePTv3(config["encoder"]["channels"], config["encoder"]["enc_depths"])
    for parameter in model.parameters():
        nn.init.normal_(parameter, std=0.05)
    return model


def total_parameters(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


def prefix_parameters(model, prefix):
    return int(sum(parameter.numel() for name, parameter in model.named_parameters()
                   if prefix in name))


# ------------------------------------------------------------------ 主流程
def main():
    print(f"§3.6 整网合成冒烟（Python {sys.version.split()[0]}，torch {torch.__version__}，CPU）")
    if "pointcept" in sys.modules:
        raise SystemExit("[自检失败] 冒烟不应导入上游 pointcept")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))

    # 1) 协议与五个构建函数
    values = pathmod.verify_protocol(config)
    ok("协议常量与 _ptv3_base/paths.py 一致",
       f"epochs={values['epochs']} batch={values['batch_size']} seed={values['seed']} "
       f"lr={values['max_lr']}/{values['block_lr']} wd={values['weight_decay']} "
       f"frames={values['validation_frames']} tta={values['tta']}")
    if config.get("treatment") != full.TREATMENT:
        raise SystemExit(f"[自检失败] 协议 treatment={config.get('treatment')} 应为 {full.TREATMENT}")
    if tuple(config.get("ablations") or ()) != full.ABLATIONS:
        raise SystemExit("[自检失败] 协议 ablations 与 model.ABLATIONS 不一致")
    if tuple(full.BUILDERS) != full.ABLATIONS:
        raise SystemExit(f"[自检失败] BUILDERS 键 {list(full.BUILDERS)} 与 ABLATIONS 不一致")
    ok("五个构建函数查表", f"{list(full.BUILDERS)}")

    plans = {name: full.ablation_plan(name, config) for name in full.ABLATIONS}
    expected = {
        "full": (True, True, True, "geom"), "minus_beam": (False, True, True, "geom"),
        "minus_encoder": (True, False, True, "geom"),
        "minus_decoder": (True, True, False, "geom"),
        "zero_geom": (True, True, True, "zero"),
    }
    for name, (beam, enc, dec, method) in expected.items():
        plan = plans[name]
        if (plan["beam"], plan["use_encoder"], plan["use_decoder"],
                plan["extra_method"]) != (beam, enc, dec, method):
            raise SystemExit(f"[自检失败] ablation_plan({name}) 开关不符：{plan}")
    try:
        full.ablation_plan("minus_all", config)
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] 未知消融未报错")
    ok("消融开关", "full/minus_beam/minus_encoder/minus_decoder/zero_geom 的"
                   "（整束增强, E, U, 4 维格内信息）与 §3.6 一致")

    # 2) 机制参数与同组包口径一致（配置漂移会被拦住）
    settings = full.head_settings(config)
    if settings["rep_channels"] + full.EXTRA != 68:
        raise SystemExit("[自检失败] 回填头输入不是 68 维")
    u = full.decoder_settings(config)
    e = full.encoder_settings(config)
    if (u["base_grid"], u["hidden"], u["levels"]) != (0.05, 32, (2, 3)):
        raise SystemExit(f"[自检失败] decoder 设置不符：{u}")
    if e["local_stages"] != [0, 1] or e["region_stage"] != 3 or e["region_blocks"] != [3, 6]:
        raise SystemExit(f"[自检失败] encoder 设置不符：{e}")
    if e["channels"] != [32, 64, 128, 256, 512] or e["enc_depths"] != [2, 2, 2, 6, 2]:
        raise SystemExit(f"[自检失败] E 的阶段/块数与 §3.2 不一致：{e['channels']}/{e['enc_depths']}")
    ok("机制参数", f"E: 局部阶段 {e['local_stages']} 区域 stage{e['region_stage']}"
                 f"{e['region_blocks']}；U: 替换层 {u['levels']} 隐藏 {u['hidden']}；"
                 f"回填头 68→{settings['hidden']}→{settings['classes']}")

    # 3) 整束稀疏（复用 beam_sparsify）：开关与移除量
    sparsity = full.sparsity_data_settings(config, "beam")
    if (sparsity["prob"], sparsity["ratio"], sparsity["eval_phase"]) != (0.5, 0.2, 1000):
        raise SystemExit(f"[自检失败] 稀疏设置不符：{sparsity}")
    rings = np.repeat(np.arange(32, dtype=np.int64), 100)
    keep_off, meta_off = full.augmentation.sample_frame(
        rings, method="beam", ratio=0.2, prob=0.0, seed=28024989, epoch=0, index=0)
    keep_on, meta_on = full.augmentation.sample_frame(
        rings, method="beam", ratio=0.2, prob=1.0, seed=28024989, epoch=0, index=0)
    keep_uniform, meta_uniform = full.augmentation.sample_frame(
        rings, method="uniform", ratio=0.2, prob=1.0, seed=28024989, epoch=0, index=0)
    if not keep_off.all() or meta_off["applied"]:
        raise SystemExit("[自检失败] prob=0 时不应稀疏")
    if meta_on["removed"] == 0 or abs(meta_on["removed_ratio"] - 0.2) > 0.05:
        raise SystemExit(f"[自检失败] prob=1 时整束移除比例异常：{meta_on}")
    if meta_on["beams_removed"] < 1 or int(keep_on.sum()) != int(keep_uniform.sum()):
        raise SystemExit(f"[自检失败] beam/uniform 移除点数应相同：{meta_on} / {meta_uniform}")
    transform = [{"type": "RandomRotate", "angle": [-3.14, 3.14], "p": 0.5},
                 {"type": "GridSample", "grid_size": 0.05, "mode": "train",
                  "keys": ("coord", "grid_coord", "segment")},
                 {"type": "Collect", "keys": ("name", "coord", "segment")}]
    hits = full.augmentation.enable_origin_index_passthrough(transform)
    if hits["grid_sample"] != 1 or hits["collect"] != 1:
        raise SystemExit(f"[自检失败] 原点号透传扩展异常：{hits}")
    try:
        full.augmentation.enable_origin_index_passthrough([{"type": "GridSample"}])
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] 缺 Collect 时透传扩展未报错")
    ok("整束稀疏开关", f"prob=0 全保留；prob=1 移除 {meta_on['removed']}/{meta_on['points']}"
                    f"（{meta_on['removed_ratio']:.3f}），{meta_on['beams_removed']} 条整束；"
                    f"uniform 同点数；透传扩展 hits={hits['grid_sample']}/{hits['collect']}")

    # 4) 原点逆索引：格对齐、字段、报错路径
    pre = {"coord": np.array([[0.011, 0.012, 0.013], [0.042, 0.043, 0.041],
                              [0.216, 0.012, 0.013], [0.238, 0.032, 0.024]],
                             dtype=np.float32),
           "segment": np.array([1, 2, 3, -1], dtype=np.int64),
           "strength": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)}
    sample = {"coord": np.array([[0.021, 0.022, 0.023], [0.226, 0.022, 0.023]],
                                dtype=np.float32)}
    fields, info = full.origin_fields(pre, sample, grid=full.GRID, nearest_limit=None)
    if fields["origin_index"].tolist() != [0, 0, 1, 1] or info["cell_strict"] != 4:
        raise SystemExit(f"[自检失败] 原点→代表点索引不符：{fields['origin_index']} / {info}")
    if (len(fields["origin_coord"]), len(fields["origin_strength"]),
            len(fields["origin_segment"])) != (4, 4, 4):
        raise SystemExit("[自检失败] 回填头原点字段长度不符")
    if fields["origin_coord"].dtype != np.float32 or fields["origin_index"].dtype != np.int64:
        raise SystemExit("[自检失败] 回填头原点字段 dtype 不符")
    duplicate = {"coord": np.array([[0.021, 0.022, 0.023], [0.031, 0.022, 0.023]],
                                   dtype=np.float32)}
    try:
        full.origin_fields(pre, duplicate, grid=full.GRID, nearest_limit=None)
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] 同格重复代表点未报错")
    # 代表点落在第 5 个 5 cm 格：第 4 格（0.216/0.238）的原点对不上格，但离该代表点 ≤0.05 m
    far = {"coord": np.array([[0.021, 0.022, 0.023], [0.266, 0.022, 0.023]], dtype=np.float32)}
    try:
        full.origin_fields(pre, far, grid=full.GRID, nearest_limit=None)
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] 格对不上且未允许回退时未报错")
    _, fallback_info = full.origin_fields(pre, far, grid=full.GRID,
                                          nearest_limit=0.2, max_unmatched=0.9)
    if fallback_info["cell_nearest"] != 2 or fallback_info["cell_strict"] != 2:
        raise SystemExit(f"[自检失败] 最近点回退计数不符：{fallback_info}")
    ok("原点逆索引", f"格对齐 {info['cell_strict']}/4 命中；重复格/对不上/超上限点名报错；"
                  f"回退计数 strict={fallback_info['cell_strict']} nearest={fallback_info['cell_nearest']}")

    # 5) 格内 1/n 权重（复用 raw_point_head）：每格总权重 1、跨帧不串格
    labels = torch.tensor([1, 1, 2, -1, 3], dtype=torch.long)
    coord = torch.tensor([[0.011, 0, 0], [0.021, 0, 0], [0.081, 0, 0],
                          [0.101, 0, 0], [0.011, 0, 0]])
    frames = torch.tensor([0, 0, 0, 0, 1], dtype=torch.long)
    cell = full.head.cell_ids(coord, frames, full.GRID)
    weight, stats = full.head.cell_statistics(labels, cell, full.CLASSES)
    per_cell = {}
    for row, key in enumerate(cell.tolist()):
        per_cell[key] = per_cell.get(key, 0.0) + float(weight[row])
    if any(abs(value - 1.0) > 1e-6 for key, value in per_cell.items()
           if key != cell[3].item()):
        raise SystemExit(f"[自检失败] 每格总权重应为 1：{per_cell}")
    if stats["cells"] != 4 or stats["labelled_points"] != 4:
        raise SystemExit(f"[自检失败] 格统计不符：{stats}")
    ok("格内 1/n 权重", f"4 个 5 cm 格（含跨帧同坐标）每格总权重=1，忽略点权重={float(weight[3]):.1f}")

    # 6) 五个构建函数：装配、前向形状、零初始化等价、参数量差异
    batch = synthetic_batch(config)
    reports, totals = {}, {}
    with torch.no_grad():
        for name in full.ABLATIONS:
            model = build_fake(config)
            report = full.build_for_ablation(model, fake_api(), config, name,
                                            conv_backend="torch")
            if report["ablation"] != name:
                raise SystemExit(f"[自检失败] {name} 的报告消融不符：{report['ablation']}")
            model.eval()
            result = model(batch)
            if tuple(result["seg_logits"].shape) != (len(batch["coord"]), full.CLASSES):
                raise SystemExit(f"[自检失败] {name} 代表点 logits 形状异常")
            if tuple(result["origin_logits"].shape) != (len(batch["origin_segment"]),
                                                       full.CLASSES):
                raise SystemExit(f"[自检失败] {name} 原点 logits 形状异常")
            if not torch.equal(result["origin_logits"], result["origin_base_logits"]):
                raise SystemExit(f"[自检失败] {name} 回填头末层零初始化时残差不为 0")
            expected_base = result["seg_logits"][batch["origin_index"]]
            if not torch.equal(result["origin_base_logits"], expected_base):
                raise SystemExit(f"[自检失败] {name} 回填的基础分数不是代表点分数按索引取值")
            reports[name], totals[name] = report, total_parameters(model)
        ok("五个构建函数前向与零初始化",
           "输出形状正确；回填头末层零初始化 ⇒ origin_logits == origin_base_logits；"
           "基础分数 = 代表点分数[原点→代表点索引]")

    decoder_new = reports["full"]["components"]["decoder"]["new_parameters"]
    encoder_delta = reports["full"]["components"]["encoder"]["params"]["delta"]
    head_params = reports["full"]["components"]["head"]["head_parameters"]
    if totals["full"] - totals["minus_encoder"] != encoder_delta:
        raise SystemExit(f"[自检失败] full−minus_encoder = {totals['full'] - totals['minus_encoder']}"
                         f" 应为 E 的净参数差 {encoder_delta}")
    if totals["full"] - totals["minus_decoder"] != decoder_new:
        raise SystemExit(f"[自检失败] full−minus_decoder = {totals['full'] - totals['minus_decoder']}"
                         f" 应为 U 新参数 {decoder_new}")
    if totals["full"] != totals["zero_geom"] or totals["full"] != totals["minus_beam"]:
        raise SystemExit("[自检失败] zero_geom / minus_beam 的参数量应与 full 相同")
    if prefix_parameters(build_fake(config), "lab_raw_point_head") != 0:
        raise SystemExit("[自检失败] 未安装的模型不应有回填头参数")
    if reports["minus_encoder"]["components"]["encoder"] is not None:
        raise SystemExit("[自检失败] minus_encoder 不应安装 E")
    if reports["minus_decoder"]["components"]["decoder"] is not None:
        raise SystemExit("[自检失败] minus_decoder 不应安装 U")
    if reports["zero_geom"]["extra_method"] != "zero" or reports["full"]["extra_method"] != "geom":
        raise SystemExit("[自检失败] 附加通道方法不符")
    ok("消融参数量差异",
       f"full {totals['full']}；−E {totals['full'] - totals['minus_encoder']}"
       f"（E 净差 {encoder_delta}）；−U {totals['full'] - totals['minus_decoder']}"
       f"（U 新参数 {decoder_new}）；zero_geom/minus_beam 与 full 相同；回填头 {head_params}")

    # 7) 组件开关生效：U 零初始化等价 + 随机化后改变输出；E 改变输出
    model = build_fake(config)
    model.eval()
    with torch.no_grad():
        before = model(batch)["seg_logits"].clone()
    api = full.decoder.model_api(model)
    full.decoder.install_parent_child_decoder(model, api, **full.decoder_settings(config))
    model.eval()
    with torch.no_grad():
        after = model(batch)["seg_logits"]
    if not torch.equal(before, after):
        raise SystemExit("[自检失败] U 末层零初始化时整模型输出应与原模型逐位相同")
    holders = [module for module in model.modules()
               if isinstance(module, full.decoder.ParentChildUnpool)]
    if len(holders) != 2:
        raise SystemExit(f"[自检失败] U 应替换 2 级解码，实际 {len(holders)}")
    for module in holders:
        with torch.no_grad():
            module.head.detail.weight.normal_(std=0.05)
            module.head.detail.bias.normal_(std=0.05)
    model.eval()
    with torch.no_grad():
        perturbed = model(batch)["seg_logits"]
    if torch.allclose(before, perturbed, atol=1e-6):
        raise SystemExit("[自检失败] 随机化 U 细节层后输出应改变")
    ok("U 零初始化等价与开关", f"替换 {len(holders)} 级（20→10、10→5）；零初始化逐位等价，"
                            "随机化细节层后输出改变")

    full_model = build_fake(config)
    full.build_for_ablation(full_model, fake_api(), config, "full", conv_backend="torch")
    full_model.eval()
    plain_model = build_fake(config)
    plain_model.eval()
    with torch.no_grad():
        full_out = full_model(batch)["seg_logits"]
        plain_out = plain_model(batch)["seg_logits"]
    if torch.allclose(full_out, plain_out, atol=1e-6):
        raise SystemExit("[自检失败] E 编码器替换后输出应与原编码器不同（局部卷积块不是恒等）")
    if prefix_parameters(full_model, "lab_encoder_region") == 0:
        raise SystemExit("[自检失败] E 的区域摘要参数缺失")
    ok("E 开关", f"整网输出与原编码器不同；区域摘要参数 "
               f"{prefix_parameters(full_model, 'lab_encoder_region')}")

    # 回填头开关：训练态损失；geom 对原点坐标敏感、zero 不敏感
    train_batch = synthetic_batch(config)
    trained = build_fake(config)
    full.build_for_ablation(trained, fake_api(), config, "full", conv_backend="torch")
    trained.train(True)
    with torch.no_grad():
        result = trained(train_batch)
    if not torch.isfinite(result["loss"]) or "loss_parts" not in result:
        raise SystemExit("[自检失败] 训练态损失缺失或非有限")
    parts = result["loss_parts"]
    for key in ("origin_ce_weighted", "origin_ce_raw", "lovasz_raw", "lovasz_weighted"):
        if key not in parts:
            raise SystemExit(f"[自检失败] 损失分量缺少 {key}")
    if abs(parts["origin_ce_weighted"] - parts["origin_ce_raw"]) < 1e-6:
        raise SystemExit("[自检失败] 格内加权 CE 应不同于未加权 CE（每格 3 个原点）")
    if int(result["backfill_stats"]["origin_points"]) != len(train_batch["origin_segment"]):
        raise SystemExit("[自检失败] 回填统计的原点数不符")
    if full.head.installed(trained).head.method != "geom":
        raise SystemExit("[自检失败] full 的附加通道应为 geom")
    # 零初始化时残差恒为 0，看不出附加通道的差别：随机化末层后再比（与 raw_point_head 同法）
    with torch.no_grad():
        holder = full.head.installed(trained).head
        holder.projection.weight.normal_(std=0.05)
        holder.projection.bias.normal_(std=0.05)

    def shifted(source, delta):
        moved = dict(source)
        moved["origin_coord"] = source["origin_coord"] + delta
        return moved

    trained.eval()
    with torch.no_grad():
        geom_before = trained(shifted(train_batch, 0.0))["origin_logits"]
        geom_after = trained(shifted(train_batch, full.GRID * 0.4))["origin_logits"]
    if torch.allclose(geom_before, geom_after, atol=1e-6):
        raise SystemExit("[自检失败] geom 组对原点格内偏移应敏感")
    zero_model = build_fake(config)
    full.build_for_ablation(zero_model, fake_api(), config, "zero_geom", conv_backend="torch")
    zero_model.load_state_dict(trained.state_dict())
    zero_model.eval()
    with torch.no_grad():
        zero_before = zero_model(shifted(train_batch, 0.0))["origin_logits"]
        zero_after = zero_model(shifted(train_batch, full.GRID * 0.4))["origin_logits"]
    if not torch.equal(zero_before, zero_after):
        raise SystemExit("[自检失败] zero_geom 的 4 维格内信息应置零，对原点坐标扰动不应敏感")
    ok("回填头开关与损失",
       f"训练态 loss={float(result['loss']):.4f}（加权 CE {parts['origin_ce_weighted']:.4f} / "
       f"原值 {parts['origin_ce_raw']:.4f}，Lovász {parts['lovasz_raw']:.4f}）；"
       "geom 敏感、zero_geom 对格内坐标不敏感")

    # 8) 姓名分组意图：新增层（U 细节头/回填头/区域摘要）不含 block，E 替代块含 block
    names = [name for name, _ in trained.named_parameters()]
    for prefix in full.NEW_LAYER_PREFIXES:
        hits = [name for name in names if prefix in name]
        if not hits:
            raise SystemExit(f"[自检失败] 新增层 {prefix} 没有参数")
        if any("block" in name for name in hits):
            raise SystemExit(f"[自检失败] {prefix} 的参数名含 block，会落进 0.0002 组")
    local_blocks = [name for name in names
                    if name.startswith("backbone.enc.") and ".blocks." in name]
    if not local_blocks or not all("block" in name for name in local_blocks):
        raise SystemExit("[自检失败] E 的替代编码块参数名应含 block（留在 0.0002 组）")
    ok("学习率分组意图", "E 替代块含 block → 0.0002；区域摘要/U 细节头/回填头不含 block → 0.002")

    print(f"冒烟通过：{len(PASSED)} 项（纯 CPU 合成点，不读真实数据、不训练、不产生科研结论）")


if __name__ == "__main__":
    main()
