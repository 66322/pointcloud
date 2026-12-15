"""E 组：浅层 3×3×3 子流形稀疏卷积 + 40 cm 同帧区域摘要交叉注意力（PTv3 编码器替换）。

研究方案见 docs/EXPERIMENT_PROPOSALS.md §3.2（E 组）。输入输出与原 PTv3 完全一致（单帧 XYZI、
5/10/20/40/80 cm 五阶段、通道 32/64/128/256/512、编码块数 2/2/2/6/2），只改编码器：

| 阶段 | 名义网格 | 改动 |
|---|---|---|
| stage0 | 5 cm  | 每个 `SerializedAttention` 的自注意力分支 → 3×3×3 子流形稀疏卷积 + 逐点通道混合（保留残差与 MLP）|
| stage1 | 10 cm | 同上 |
| stage2 | 20 cm | 原 PTv3 序列化块（局部与长程的过渡，不动）|
| stage3 | 40 cm | 第 3、6 个块在**原窗口注意力之后**增加同帧区域摘要交叉注意力（4×4×4 粗分组、kv 64 维、4 头、零初始化残差出口）|
| stage4 | 80 cm | 不变 |

本文件只含三类东西：

- `LocalConvolutionBlock`：浅层替代块。局部路径 = 3×3×3 子流形卷积 → 归一化 → GELU → 1×1 通道投影；
  两段残差与原 MLP 保留（原块里能取到的 `norm1/norm2/mlp/drop_path` 直接复用，取不到才新建）。
- `RegionSummaryAttention`：当前网格对齐 4×4×4 粗分组 → 平均池化摘要 + 质心；每点作 query，
  只对本帧摘要做 cross-attention；打分加相对质心偏移；残差出口零初始化。
- `install_encoder(model, api, cfg)`：替换指定阶段块，返回替换计数与实际参数量。

上游内部结构说明（不硬编码别人猜的属性路径）：`install_encoder` 用 `api.SerializedAttention`
（缺失时退化为类名匹配）在同级模块里**发现**注意块，按模块注册顺序定位第 3/6 个块，再用
`setattr` 在原地替换。对外只依赖 `model.backbone.enc`（见 `_ptv3_base` 与
`experiments/invalid_visual_feature_isolation/real_model.py` 中都出现过的写法）以及 Point 里的
`feat/grid_coord/offset`。具体属性名仍需服务器核对（README「未验证」第 1 条）。

稀疏卷积后端：优先 `spconv.pytorch.SubMConv3d`；不可用时用纯 torch 的体素哈希 + 27 邻域聚合实现
同一 3×3×3 子流形语义（`TorchSubmanifold3x3`，只为 CPU 自检与保底，速度/显存明显不如 CUDA 实现）。
训练入口强制要求 spconv，缺失时明确报错退出，不静默降级。
"""
import math
import time

import torch
from torch import nn
import torch.nn.functional as F

TREATMENT = "local_global_encoder"
KERNEL_VOLUME = 27          # 3×3×3 子流形卷积的核体积
NEIGHBOURS = tuple((dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1))


# --------------------------------------------------------------- 后端探测
def probe_backends():
    """探测稀疏卷积后端；返回可直接打印/记录的字典（不抛异常）。"""
    report = {}
    try:
        import spconv.pytorch as spconv
        assert hasattr(spconv, "SubMConv3d") and hasattr(spconv, "SparseConvTensor")
        report["spconv"] = {"available": True,
                            "detail": f"spconv {getattr(spconv, '__version__', '?')} SubMConv3d"}
    except Exception as error:                      # 缺依赖、ABI 不匹配、无 CUDA 都归到这里
        report["spconv"] = {"available": False,
                            "detail": f"{type(error).__name__}: {error}"}
    report["torch"] = {"available": True,
                       "detail": "纯 torch 体素哈希 + 27 邻域聚合（CPU 自检/保底，不用于训练）"}
    return report


def require_spconv():
    """训练入口调用：spconv 缺失时明确报错退出（不静默降级到纯 torch 实现）。"""
    probe = probe_backends()
    if not probe["spconv"]["available"]:
        raise SystemExit(
            "稀疏卷积后端 spconv 不可用，拒绝训练（不做静默降级）："
            f"{probe['spconv']['detail']}\n"
            "DITR 依赖里已有 spconv；请先确认服务器环境的 spconv 与 torch/CUDA 版本匹配。"
            "纯 torch 后端（TorchSubmanifold3x3）只用于 CPU 自检与语义保底，速度/显存不适合 50 轮训练。")
    return probe


# --------------------------------------------------------------- 3×3×3 子流形稀疏卷积
def frame_ranges(offset, total):
    """PTv3 的 offset 是帧内点数的累加和；生成 [(start, end), ...]（缺 offset 视为单帧）。"""
    if offset is None:
        yield 0, total
        return
    start = 0
    for value in offset.long().tolist():
        end = int(value)
        if end < start or end > total:
            raise ValueError(f"offset 与点数不一致：{end} 越界（{start}..{total}）")
        yield start, end
        start = end
    if start != total:
        raise ValueError(f"offset 与点数不一致：末帧结束 {start}，实际点数 {total}")


def _point_get(point, key):
    """上游 Point 是 dict 子类；这里统一按 dict 取，缺失时给出可定位的报错。"""
    try:
        return point[key]
    except (KeyError, TypeError):
        raise KeyError(f"Point 缺少 '{key}'：本模块需要上游 Point 的 feat/grid_coord/offset，"
                       "请在服务器核对上游属性名（README「未验证」第 1 条）") from None


def _pack(coord, span):
    """把非负整数 (N,3) 坐标压成 int64 键（span 为每轴上界，保证打包不串扰）。"""
    coord = coord.long()
    return (coord[:, 0] * span + coord[:, 1]) * span + coord[:, 2]


class TorchSubmanifold3x3(nn.Module):
    """纯 torch 的 3×3×3 子流形稀疏卷积：体素哈希表 + 27 个相对偏移聚合。

    语义与 spconv `SubMConv3d` 相同：只对**被占据体素**计算输出，27 个核位置共享逐偏移权重
    `weight[d]`（形状 (C_in, C_out)），中心偏移始终存在。同一体素内的多个点先按均值合并成体素特征
    （正常 5/10 cm 网格每个体素唯一，此时与逐点计算等价），输出再广播回各点。
    这里显式提供 `weight/bias`，形状与 spconv 的 (kernel_volume, C_in, C_out) 一致，便于结构对照；
    跨后端加载权重未验证，不承诺数值等价。
    """

    def __init__(self, channels, chunk=65536):
        super().__init__()
        self.channels, self.chunk = channels, chunk
        self.weight = nn.Parameter(torch.empty(KERNEL_VOLUME, channels, channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(channels)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, feat, grid_coord, offset):
        out = feat.new_zeros(feat.shape)
        for start, end in frame_ranges(offset, len(feat)):
            if end > start:
                out[start:end] = self._frame(feat[start:end], grid_coord[start:end])
        return out + self.bias

    def _frame(self, feat, grid):
        grid = grid.long()
        voxel, inverse = torch.unique(grid, dim=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        counts = torch.bincount(inverse, minlength=len(voxel)).clamp_min(1).to(feat.dtype)
        pooled = feat.new_zeros((len(voxel), self.channels)).index_add_(0, inverse, feat)
        pooled = pooled / counts[:, None]
        low = voxel.min(0).values - 1
        span = int((voxel.max(0).values - low).max().item()) + 2
        keys = _pack(voxel - low, span)
        order = torch.argsort(keys)
        sorted_keys = keys[order]
        result = pooled.new_zeros(pooled.shape)
        for begin in range(0, len(voxel), self.chunk):
            stop = min(begin + self.chunk, len(voxel))
            local = voxel[begin:stop] - low
            gathered = pooled.new_zeros((stop - begin, self.channels))
            for index, delta in enumerate(NEIGHBOURS):
                target = _pack(local + local.new_tensor(delta), span)
                position = torch.searchsorted(sorted_keys, target).clamp_max(len(sorted_keys) - 1)
                hit = sorted_keys[position] == target
                neighbour = pooled.index_select(0, order[position])
                valid = neighbour * hit.to(pooled.dtype)[:, None]     # 不存在的邻居按 0 计
                gathered = gathered + valid @ self.weight[index]
            result[begin:stop] = gathered
        return result.index_select(0, inverse)


class SpconvSubmanifold3x3(nn.Module):
    """spconv `SubMConv3d` 后端：按帧把 grid_coord 平移到非负后送 SparseConvTensor。

    3×3×3 核在三个轴上对称，因此 indices 列顺序与 spatial_shape 顺序的约定不影响语义。
    假设每帧网格体素唯一（GridSample/池化后的正常情况）；同一帧出现重复体素时由 spconv 自行处理，
    未验证（README「未验证」第 2 条）。
    """

    def __init__(self, channels, indice_key):
        super().__init__()
        import spconv.pytorch as spconv
        self.conv = spconv.SubMConv3d(channels, channels, 3, bias=True, indice_key=indice_key)

    def forward(self, feat, grid_coord, offset):
        import spconv.pytorch as spconv
        indices, frames = [], 0
        for frames, (start, end) in enumerate(frame_ranges(offset, len(feat)), start=1):
            grid = grid_coord[start:end].long()
            grid = grid - grid.min(0).values
            batch = torch.full((end - start, 1), frames - 1, dtype=torch.int32, device=feat.device)
            indices.append(torch.cat((batch, grid.to(torch.int32)), dim=1))
        indices = torch.cat(indices)
        spatial = (indices[:, 1:].max(0).values + 1).tolist()
        tensor = spconv.SparseConvTensor(feat, indices, spatial, max(frames, 1))
        return self.conv(tensor).features


def build_submanifold(channels, backend, indice_key=None):
    """按后端构造 3×3×3 子流形稀疏卷积；未知后端直接报错（不猜）。"""
    if backend == "spconv":
        return SpconvSubmanifold3x3(channels, indice_key or f"e_subm_{channels}")
    if backend == "torch":
        return TorchSubmanifold3x3(channels)
    raise SystemExit(f"未知稀疏卷积后端：{backend}（可选 spconv / torch）")


# --------------------------------------------------------------- 机制计时
class EncoderStats:
    """按 epoch 累计的机制统计：局部卷积/区域注意力耗时、每帧摘要数。

    CUDA 上用 Event 计时（异步，读取时同步一次），CPU 上用 perf_counter。
    """

    def __init__(self):
        self.samples = {"local_conv": [], "region": [], "forward": []}
        self.summaries = []

    def timer(self, name, device):
        return _Timer(self, name, device)

    def report(self):
        seconds = {}
        for name, values in self.samples.items():
            if values and isinstance(values[0], tuple):
                torch.cuda.synchronize()
                seconds[name] = sum(start.elapsed_time(end) for start, end in values) / 1000.0
            else:
                seconds[name] = float(sum(values))
        counts = [int(value) for value in self.summaries]
        return {
            "seconds": {name: round(value, 6) for name, value in seconds.items()},
            "calls": {name: len(values) for name, values in self.samples.items()},
            "summaries": {
                "frames": len(counts),
                "total": int(sum(counts)),
                "mean_per_frame": round(sum(counts) / len(counts), 3) if counts else None,
                "min_per_frame": min(counts) if counts else None,
                "max_per_frame": max(counts) if counts else None,
            },
            "ratio": {
                "local_conv_of_forward": _ratio(seconds["local_conv"], seconds["forward"]),
                "region_of_forward": _ratio(seconds["region"], seconds["forward"]),
            },
        }


def _ratio(part, total):
    return round(part / total, 6) if total else None


class _Timer:
    def __init__(self, stats, name, device):
        self.stats, self.name, self.device = stats, name, device

    def __enter__(self):
        if self.device.type == "cuda":
            self.start = torch.cuda.Event(enable_timing=True)
            self.start.record()
        else:
            self.start = time.perf_counter()
        return self

    def __exit__(self, *error):
        if self.device.type == "cuda":
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.stats.samples[self.name].append((self.start, end))
        else:
            self.stats.samples[self.name].append(time.perf_counter() - self.start)
        return False


def encoder_stats(model):
    """读取（并同步一次）模型上的机制统计；未安装时返回 None。"""
    stats = _stats_of(model)
    return None if stats is None else stats.report()


def reset_encoder_stats(model):
    stats = _stats_of(model)
    if stats is not None:
        stats.samples = {"local_conv": [], "region": [], "forward": []}
        stats.summaries = []


def forward_timer(model, device):
    """训练/评测循环用：给整段前向计时（与局部/区域计时同一份统计）。"""
    stats = _stats_of(model)
    return _NoTimer() if stats is None else stats.timer("forward", device)


def _stats_of(model):
    """模型上的统计容器（`_StatsHolder`）里真正的 EncoderStats。"""
    holder = getattr(model, "lab_encoder_stats", None)      # 统计容器注册为子模块
    return None if holder is None else getattr(holder, "stats", None)


# --------------------------------------------------------------- 浅层替代块
class LocalConvolutionBlock(nn.Module):
    """5 cm / 10 cm 阶段的替代块：自注意力分支 → 3×3×3 子流形卷积 + 逐点通道混合。

    前向（预归一化、两段残差，与原 PTv3 块的残差和 MLP 一致）::

        x = x + drop_path(channel_mix(GELU(norm_local(SubMConv3x3(norm1(x))))))
        x = x + drop_path(mlp(norm2(x)))

    - 局部路径严格按方案 §3.2：卷积 → 归一化（BatchNorm1d，稀疏卷积网常规做法）→ GELU → 1×1 通道投影。
    - `channel_mix` 即逐点通道混合（1×1 投影），与卷积的 3×3×3 空间混合分开。
    - 原块的 `norm1/norm2/mlp/drop_path` 若能在被替换模块里取到就直接复用（参数不丢，等价于
      "只换混合算子"）；取不到时按 `channels` 与 `mlp_ratio` 新建。真实 Block 的 CPE 随原块移除。
    """

    def __init__(self, channels, backend, mlp_ratio=4, norm1=None, norm2=None, mlp=None,
                 drop_path=None, indice_key=None):
        super().__init__()
        self.channels = channels
        self.norm1 = norm1 if norm1 is not None else nn.LayerNorm(channels)
        self.conv = build_submanifold(channels, backend, indice_key)
        self.norm_local = nn.BatchNorm1d(channels)
        self.channel_mix = nn.Linear(channels, channels)
        self.norm2 = norm2 if norm2 is not None else nn.LayerNorm(channels)
        self.mlp = mlp if mlp is not None else nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)), nn.GELU(),
            nn.Linear(int(channels * mlp_ratio), channels))
        self.drop_path = drop_path if drop_path is not None else nn.Identity()
        self.lab_stats = None

    def forward(self, point):
        feat = point["feat"]
        local = self.norm1(feat)
        device = local.device
        with self._timer(device, "local_conv"):
            local = self.conv(local, _point_get(point, "grid_coord"), _point_get(point, "offset"))
            local = self.channel_mix(F.gelu(self.norm_local(local)))
        feat = feat + self.drop_path(local)
        feat = feat + self.drop_path(self.mlp(self.norm2(feat)))
        point["feat"] = feat
        if "sparse_conv_feat" in point:
            point["sparse_conv_feat"] = point["sparse_conv_feat"].replace_feature(feat)
        return point

    def _timer(self, device, name):
        """未安装统计时用空上下文（不引入分支到主逻辑）。"""
        if self.lab_stats is None:
            return _NoTimer()
        return self.lab_stats.timer(name, device)


class _NoTimer:
    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False


# --------------------------------------------------------------- 40 cm 区域摘要注意力
class RegionSummaryAttention(nn.Module):
    """同帧区域摘要交叉注意力（40 cm 阶段第 3、6 个块用）。

    机制（方案 §3.2 第 2 条）：

    1. 当前网格对齐的 4×4×4 粗分组：`floor(grid_coord / 4)`，按原帧边界分开（Mix3D 不同帧不互看）；
    2. 每粗格平均池化出摘要特征，并保留质心（网格坐标均值）；
    3. 每个点特征作 query，key/value 降到 64 维、4 头，只对本帧摘要做 cross-attention；
    4. 打分加相对质心偏移（3 维 → 每头一个标量偏置），softmax 手写；
    5. 输出投影零初始化，训练第 0 步该残差恒为 0（与原窗口注意力块等价）。

    只用 torch（手写 softmax），每帧单独成块，内存为 O(N_f × S_f × heads)，不做全分辨率平方级注意力。
    """

    def __init__(self, channels, kv_dim=64, heads=4, coarse=4, zero_init_output=True):
        super().__init__()
        if kv_dim % heads:
            raise SystemExit(f"kv_dim {kv_dim} 不能被 heads {heads} 整除")
        self.channels, self.kv_dim, self.heads, self.coarse = channels, kv_dim, heads, coarse
        self.scale = (kv_dim // heads) ** -0.5
        self.q = nn.Linear(channels, kv_dim)
        self.k = nn.Linear(channels, kv_dim)
        self.v = nn.Linear(channels, kv_dim)
        self.offset_bias = nn.Linear(3, heads, bias=False)
        self.out = nn.Linear(kv_dim, channels)
        if zero_init_output:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        self.lab_stats = None

    def forward(self, point):
        feat = point["feat"]
        grid_coord = _point_get(point, "grid_coord")
        offset = _point_get(point, "offset")
        residual = feat.new_zeros(feat.shape)
        stats = self.lab_stats
        from source_frames import source_frames
        frames = source_frames(point)
        if frames is None:
            groups = (slice(a, b) for a, b in frame_ranges(offset, len(feat)) if b > a)
        else:
            groups = (frames == i for i in frames[frames >= 0].unique())
        for rows in groups:
            with (stats.timer("region", feat.device) if stats is not None else _NoTimer()):
                residual[rows] = self._frame(feat[rows], grid_coord[rows], stats).to(feat.dtype)
        return residual

    def _frame(self, feat, grid, stats):
        grid = grid.long()
        coarse = torch.div(grid, self.coarse, rounding_mode="floor")
        groups, inverse = torch.unique(coarse, dim=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        size = len(groups)
        if stats is not None:
            stats.summaries.append(size)
        counts = torch.bincount(inverse, minlength=size).clamp_min(1).to(feat.dtype)[:, None]
        centroids = grid.to(feat.dtype).new_zeros((size, 3)).index_add_(0, inverse, grid.to(feat.dtype))
        centroids = centroids / counts
        keys = self.k(feat)
        keys = keys.new_zeros((size, self.kv_dim)).index_add_(0, inverse, keys) / counts
        values = self.v(feat)
        values = values.new_zeros((size, self.kv_dim)).index_add_(0, inverse, values) / counts
        # 各候选摘要必须有不同的位置项。同一查询上给全部键加常量会被 softmax 抵消。
        # 用 -|x-c| 的可学习逐头权重。按轴累加，避免创建 N×S×3×H。
        query = self.q(feat).view(len(feat), self.heads, -1)
        keys = keys.view(size, self.heads, -1)
        values = values.view(size, self.heads, -1)
        scores = torch.einsum("nhd,shd->nhs", query.float(), keys.float()) * self.scale
        for axis in range(3):
            delta = (grid[:, axis, None].float() - centroids[None, :, axis].float()).abs()
            scores = scores + (delta / self.coarse)[:, None, :] * self.offset_bias.weight[None, :, axis, None]
        attention = scores.softmax(-1)
        context = torch.einsum("nhs,shd->nhd", attention, values.float())
        return self.out(context.reshape(len(feat), self.kv_dim).to(feat.dtype))


class RegionSummaryBlock(nn.Module):
    """原 PTv3 块照原样执行，之后叠加同帧区域摘要交叉注意力（残差零初始化）。

    区域摘要模块挂在 model 层（`model.lab_encoder_region`），**不**注册在本块下：
    这样其参数名不含 "block"，按方案 §2.2 归入 0.002 的"其余新层"组，而不是 block 组的 0.0002。
    """

    def __init__(self, original):
        super().__init__()
        self.original = original

    def bind_region(self, region):
        """把区域摘要模块的 forward 绑到本块（不注册为子模块，避免改名影响学习率分组）。"""
        self.__dict__["_region_forward"] = region.forward

    def forward(self, point):
        result = self.original(point)
        point = result if result is not None else point
        point["feat"] = point["feat"] + self._region_forward(point)
        if "sparse_conv_feat" in point:
            point["sparse_conv_feat"] = point["sparse_conv_feat"].replace_feature(point["feat"])
        return point


# --------------------------------------------------------------- 安装
def _discover(module):
    """从原块里取出可复用的 norm1/norm2/mlp/drop_path；取不到返回 None。"""
    def take(name):
        value = getattr(module, name, None)
        return value if isinstance(value, nn.Module) else None
    return {name: take(name) for name in ("norm1", "norm2", "mlp", "drop_path")}


def _is_attention(module, attention_cls):
    """注意块识别：优先用上游类对象，缺失时按类名（不猜更深的属性路径）。"""
    if attention_cls is not None and isinstance(module, attention_cls):
        return True
    return type(module).__name__ == "SerializedAttention"


def _attention_blocks(stage, attention_cls):
    """按注册顺序返回 stage 内的注意块 [(相对路径, 模块)]。"""
    return [(path, module) for path, module in stage.named_modules()
            if path and _is_attention(module, attention_cls)]


def _module_channels(module):
    for parameter in module.parameters():
        if parameter.dim() == 2:
            return int(parameter.shape[1])
    return None


def _replace_module(root, path, replacement):
    parent_path, _, name = path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, name, replacement)          # 含 Sequential/ModuleList 的数字名，原地替换


def _count(modules):
    """统计一个模块（含 ModuleDict）或模块列表的参数量。"""
    if isinstance(modules, nn.Module):
        modules = [modules]
    return int(sum(parameter.numel() for module in modules for parameter in module.parameters()))


def install_encoder(model, api, cfg):
    """按方案 §3.2 替换编码器：5/10 cm 注意块 → 局部卷积块；40 cm 第 3、6 块 → 加区域摘要。

    参数
        model : 上游 PTv3 模型（须有 `model.backbone.enc`，5 个 stage）
        api   : 上游模块（提供 `SerializedAttention`；缺失时按类名识别）
        cfg   : 本实验配置（含 `mechanism` 键，或直接是 mechanism 字典）

    返回
        info : 替换计数、参数量（与 P0 的差）、复用情况、后端；训练入口打印并写入 summary。
    """
    mechanism = cfg.get("mechanism", cfg) if isinstance(cfg, dict) else cfg
    if getattr(model, "lab_mechanism", None) is not None:
        raise SystemExit("install_encoder 已安装过，拒绝重复安装")
    backbone = getattr(model, "backbone", None)
    if backbone is None or not hasattr(backbone, "enc"):
        raise SystemExit("模型没有 model.backbone.enc：本安装函数只支持上游 PTv3 结构")
    stages = list(backbone.enc)
    channels = [int(value) for value in mechanism["channels"]]
    if len(stages) != len(channels):
        raise SystemExit(f"编码器阶段数 {len(stages)} 与配置通道数 {len(channels)} 不一致")

    backend = str(mechanism["conv_backend"])
    if backend == "spconv" and not probe_backends()["spconv"]["available"]:
        raise SystemExit("配置要求 spconv 后端但后端不可用，拒绝静默降级到纯 torch 实现"
                         "（训练入口会给出同样的报错；纯 torch 只用于 CPU 自检）")
    attention_cls = getattr(api, "SerializedAttention", None)
    # PointSequential 只给 PointModule 传入完整 Point。替换外层 Block 才不会重复 CPE、MLP 与残差。
    point_cls = getattr(api, "PointModule", None)
    local_cls = LocalConvolutionBlock
    region_cls = RegionSummaryBlock
    if point_cls is not None:
        class LocalPointBlock(LocalConvolutionBlock, point_cls):
            pass
        class RegionPointBlock(RegionSummaryBlock, point_cls):
            pass
        local_cls = LocalPointBlock
        region_cls = RegionPointBlock
    stats = EncoderStats()
    reuse = {name: 0 for name in ("norm1", "norm2", "mlp", "drop_path")}
    removed = installed = 0
    local_counts, region_counts = {}, {}

    # 1) 5 cm / 10 cm：把每个注意块换成局部卷积块
    for stage_index in [int(value) for value in mechanism["local_stages"]]:
        stage, stage_channels = stages[stage_index], channels[stage_index]
        found = _attention_blocks(stage, attention_cls)
        if len(found) != int(mechanism["enc_depths"][stage_index]):
            raise SystemExit(f"stage{stage_index} 注意块数 {len(found)} 与配置 "
                             f"enc_depths={mechanism['enc_depths'][stage_index]} 不一致")
        for path, module in found:
            width = _module_channels(module)
            if width is not None and width != stage_channels:
                raise SystemExit(f"stage{stage_index} 的注意块通道 {width} 与配置 {stage_channels} 不一致")
            if path.endswith(".attn") and type(stage.get_submodule(path[:-5])).__name__ == "Block":
                path = path[:-5]
                module = stage.get_submodule(path)
            removed += _count([module])
            parts = _discover(module)
            for name, value in parts.items():
                reuse[name] += int(value is not None)
            block = local_cls(
                stage_channels, backend, mlp_ratio=float(mechanism["mlp_ratio"]),
                indice_key=f"e_stage{stage_index}", **{name: parts[name] for name in
                                                       ("norm1", "norm2", "mlp", "drop_path")})
            block.lab_stats = stats
            _replace_module(stage, path, block)
            installed += _count([block])
        local_counts[str(stage_index)] = len(found)

    # 2) 40 cm：第 3、6 个块在原窗口注意力之后加大同帧区域摘要交叉注意力
    region_stage = int(mechanism["region_stage"])
    stage, stage_channels = stages[region_stage], channels[region_stage]
    blocks = _attention_blocks(stage, attention_cls)
    ordinals = [int(value) for value in mechanism["region_blocks"]]
    if len(blocks) != int(mechanism["enc_depths"][region_stage]):
        raise SystemExit(f"stage{region_stage} 注意块数 {len(blocks)} 与配置 enc_depths="
                         f"{mechanism['enc_depths'][region_stage]} 不一致")
    regions = nn.ModuleDict()
    for ordinal in ordinals:
        if not 1 <= ordinal <= len(blocks):
            raise SystemExit(f"region_blocks {ordinal} 超出 stage{region_stage} 的 "
                             f"{len(blocks)} 个块（方案按 1 起始计第 3、6 个）")
        path, module = blocks[ordinal - 1]
        region = RegionSummaryAttention(
            stage_channels, kv_dim=int(mechanism["kv_dim"]), heads=int(mechanism["heads"]),
            coarse=int(mechanism["summary_grid"]),
            zero_init_output=bool(mechanism["zero_init_output"]))
        region.lab_stats = stats
        regions[f"stage{region_stage}_region{ordinal}"] = region        # 名字不含 block → 0.002 组
        wrapper = region_cls(module)
        wrapper.bind_region(region)
        _replace_module(stage, path, wrapper)
        installed += _count([region])
    model.add_module("lab_encoder_region", regions)                    # 参数名不含 block
    model.add_module("lab_encoder_stats", _StatsHolder(stats))         # 计数容器（无参数）
    region_counts[str(region_stage)] = len(ordinals)

    info = {
        "treatment": TREATMENT,
        "conv_backend": backend,
        "stages_cm": [int(value) for value in mechanism["stages_cm"]],
        "local": {"stages": [int(value) for value in mechanism["local_stages"]],
                  "blocks_per_stage": local_counts, "blocks": sum(local_counts.values()),
                  "kernel": int(mechanism["local_kernel"]),
                  "path": "SubMConv3x3 -> norm -> GELU -> 1x1 channel projection"},
        "region": {"stage": region_stage, "ordinals": ordinals,
                   "blocks": sum(region_counts.values()), "kv_dim": int(mechanism["kv_dim"]),
                   "heads": int(mechanism["heads"]), "summary_grid": int(mechanism["summary_grid"]),
                   "zero_init_output": bool(mechanism["zero_init_output"]),
                   "placement": "原窗口注意力之后（同帧摘要，不跨帧）"},
        "reuse": reuse,
        "params": {
            "removed_p0": removed, "local_blocks": installed - _count(regions),
            "region_blocks": _count(regions), "installed": installed,
            "delta": installed - removed,
            "model_total": int(sum(parameter.numel() for parameter in model.parameters())),
        },
        "probe": probe_backends(),
    }
    model.lab_mechanism = info
    reset_encoder_stats(model)
    return info


class _StatsHolder(nn.Module):
    """把 EncoderStats 挂到模型上（nn.Module 属性只为随模型移动/序列化时不丢引用，无参数）。"""

    def __init__(self, stats):
        super().__init__()
        self.stats = stats

    def forward(self, *args, **kwargs):     # 不参与前向，仅作容器
        raise RuntimeError("lab_encoder_stats 只是统计容器，不参与前向")


def describe(info):
    """把安装信息压成一行摘要（训练日志与 summary 用）。"""
    params = info["params"]
    return (f"后端={info['conv_backend']} 局部块={info['local']['blocks']}"
            f"{info['local']['blocks_per_stage']} 区域块={info['region']['blocks']}"
            f"{info['region']['ordinals']} 参数 {params['removed_p0']}->{params['installed']}"
            f"（{params['delta']:+d}）模型总参数={params['model_total']}")
