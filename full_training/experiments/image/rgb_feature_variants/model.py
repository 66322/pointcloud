"""§4.1/§4.2 四组 RGB 特征变体：多层等容量 / 语义与细节 / 块内 RGB 细化 / 打乱块内坐标对照。

**本包只换模型**：冻结 DINOv2-L/14、稀疏标签、评测点、训练循环、损失、增强、调度、选模与记录
全部复用 ``experiments/image/_rgb_base``（不改底座任何文件）。四组与底座的差异只在模型的
「残差增量分支」上，分类头与 ``logits_from_features`` 接口原样复用（同一批评测点回采）。

四组定义（``docs/EXPERIMENT_PROPOSALS.md`` §4.1 组名表 + §4.2 第 1–3 步）：

| variant | 中间层 | 分频 | 块内 RGB（34 通道） |
|---|---|---|---|
| ``multilayer_equal_capacity`` | 第 12/18/24 层 | 不分频（原特征同时喂两个频带槽） | 零填充 |
| ``semantic_detail`` | 第 12/18 层 | 3×3 归一化低通 → 原值减低通得局部差异 | 零填充 |
| ``intra_patch_rgb`` | 第 12/18 层 | 同上 | 两次 3×3 stride 2（16→32）+ 块内横纵相对坐标 |
| ``intra_patch_shuffled`` | 第 12/18 层 | 同上 | 同上，但块内横纵坐标在**同块内**置换（对照） |

统一计算链（四组**同一组模块、同一分类头初值、同一冻结 DINOv2**）::

    F  = 冻结 DINOv2 末层空间 token            [B,1024,27,48]（作者原归一化输出，与底座同一份）
    Lℓ = 第 ℓ 个 Transformer 块的空间 token      forward hook、同一次前向、去特殊 token、层号 1-based
    R  = reduce(F) / Rℓ = reduce(Lℓ)           1×1 卷积 1024→64（末层语义与中间层共用）
    band = [Rℓ, Rℓ]（多层组） / [LPF(Rℓ), Rℓ−LPF(Rℓ)]（分频组）  3×3 归一化低通、复制填充
    Gℓ = merge(band)                           1×1 卷积 128→64（中间层变化图）
    s  = R@uv, cℓ = Gℓ@uv                      在投影位置双线性读 64 维（未用层槽 = 0）
    x34 = 该位置 34 维块内 RGB/坐标             不用的两组按同一尺寸填零
    h  = GELU(Linear([s, c12, c18, c24, x34])) **64 维隐藏层**：末层语义 + 该位置中间层变化（+34）
    g  = sigmoid(Linear(h))                    **逐通道门控**（1024 维）
    Δ  = delta(h)                              Linear 64→1024，**权重与偏置零初始化**
    inc = g ⊙ Δ                                [B,N,1024] 的 1024 维增量
    logits = sample_at(head(F), uv) + [head(Fp + inc) − head(Fp)]，Fp = sample_at(F, uv)

**与 §4.2 的对应**（第 2–3 步）：

- 「把该位置的中间层变化和末层 64 维语义一起输入 64 维隐藏层」= ``hidden``：输入是末层 64 维
  语义 ``s``、第 12/18/24 层的中间层变化 ``cℓ``（未用层槽填零）与该位置 34 维块内通道 ``x34``
  （启用时；不用块内 RGB 的两组按同一尺寸填零），线性 290→64 后 GELU；
- 「用末层语义与局部变化预测门控，输出 1024 维增量，末层零初始化，加回作者特征」= ``gate`` 输出
  1024 维逐通道门控缩放 ``delta`` 的 1024 维增量，``delta`` 零初始化，增量加回该点的末层特征
  ``Fp`` 后走**同一分类头**。

块内 RGB（只在 ``intra_patch_rgb`` / ``intra_patch_shuffled`` 生效）在**投影位置**上读 34 通道::

    detail = conv2(conv1(image))                [B,32,95,168]（378×672 → 约 1/4 尺度）
    detail_at = 双线性读 detail（坐标按卷积中心口径换算，见 :func:`sample_detail`）
    (rx,ry) = 该点相对所在 14×14 块中心的连续偏移（−0.5~0.5；块中心 = 14k+6.5）
    x34 = [detail_at, rx, ry]                   [B,N,34]，直接进 64 维隐藏层

**为什么用「同一头差分」**：底座是「27×48 粗 logits 再双线性回采」，GELU 在回采之内。点级增量
加在回采后的特征上再走同一个 head，若直接替换粗 logits 的算法，step 0 就不等于底座；差分
``head(Fp+inc) − head(Fp)`` 在 inc=0 时严格为 0，且不新增任何头权重。

**step 0 等价**：``delta``（1024 维增量的末层）权重与偏置零初始化 ⇒ Δ=0 ⇒ inc = g⊙0 = 0 ⇒
四组 logits 与底座原块语义逐元素相同（``smoke.py`` 用 ``torch.equal`` 断言）；四组与底座的差别
只能来自训练后的增量。

**四组同构**：每组的模块集合、张量形状与参数量完全一致（``smoke.py`` 逐项断言）：``reduce /
merge / hidden / gate / delta / rgb_conv1 / rgb_conv2``（+ 底座分类头）。不用块内 RGB 的两组
``side_input`` 返回 ``[B,N,34]`` 零张量（不跑 3×3 卷积支路），34 列在 ``hidden`` 里输入恒 0、梯度恒 0；
分频/块内 RGB 组不使用第 24 层槽，该槽的 64 维填入零、``hidden`` 对应 64 列梯度恒 0。这些都是
「同形同参数量、不同有效容量」的有意代价，用于保证四组可训练参数量与模块集合逐项一致。

**多层组的 band 用 ``[R, R]``**（原特征同时喂两个频带槽）而不是 ``[R, 0]``：后者会让 merge 的
一半权重恒无梯度、实际容量小于分频组，与「等容量」冲突。
"""
import json
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_rgb_base"
# 本包与底座同名（model/train/evaluate/smoke）：本包目录不进 sys.path，底座目录排在最前，
# 这样裸 ``import model`` 一定取到底座的 model.py；本包模块由 importlib 按文件名加载。
_keep = []
for _entry in sys.path:
    try:
        if Path(_entry or ".").resolve() == HERE:
            continue
    except OSError:
        pass
    _keep.append(_entry)
sys.path[:] = _keep
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import model as base_model                                   # noqa: E402  底座：FrozenDino/initialize_head/head/sample_at
import paths as pathmod                                      # noqa: E402  底座：协议常量与 verify_protocol

PATCH = pathmod.PATCH
INPUT_HW = pathmod.INPUT_HW
GRID = pathmod.GRID
FEATURE_CHANNELS = pathmod.DINO_CHANNELS
HIDDEN = pathmod.HIDDEN
CLASSES = pathmod.CLASSES
HEAD_SEED = base_model.HEAD_SEED                             # 与底座同一分类头初值种子（= pathmod.SEED）
BASE_TREATMENT = pathmod.TREATMENT                           # 底座组名（导入时取，wrapper 之后会临时改它）

REDUCED = 64                        # §4.2：中间层/末层语义降至 64 维，也是隐藏层宽度
DETAIL_CHANNELS = 32                # §4.2：3×3 卷积两次 stride 2 的通道 16→32
DETAIL_STRIDE = 4                   # 两次 stride 2 的总步幅（378×672 → 95×168）
COORD_CHANNELS = 2                  # 块内横纵相对坐标
SIDE_CHANNELS = DETAIL_CHANNELS + COORD_CHANNELS            # 34 维附加通道（§4.2 第 3 步）
LAYER_SLOTS = (12, 18, 24)          # §4.2 第 1 步的层号（1-based，ViT-L 共 24 个 block）
SLOT_SIZE = len(LAYER_SLOTS)
HIDDEN_INPUT = REDUCED * (SLOT_SIZE + 1) + SIDE_CHANNELS    # 64 语义 + 3×64 变化 + 34 = 290

VARIANTS = ("multilayer_equal_capacity", "semantic_detail",
            "intra_patch_rgb", "intra_patch_shuffled")
USE_RGB = frozenset({"intra_patch_rgb", "intra_patch_shuffled"})
TREATMENTS = {
    "multilayer_equal_capacity": "rgb_variant_multilayer_equal_capacity",
    "semantic_detail": "rgb_variant_semantic_detail",
    "intra_patch_rgb": "rgb_variant_intra_patch_rgb",
    "intra_patch_shuffled": "rgb_variant_intra_patch_shuffled",
}
GROUPS = {
    "multilayer_equal_capacity": "§4.1/§4.2 多层等容量（第 12/18/24 层，不分频，与分频组同降维/隐藏层/门控/残差）",
    "semantic_detail": "§4.1/§4.2 语义与细节（低频主体 + 局部差异，64 维隐藏层 + 逐通道门控，末层零初始化 1024 维增量）",
    "intra_patch_rgb": "§4.1/§4.2 块内 RGB 细化（语义与细节 + 34 维块内 RGB/坐标进隐藏层）",
    "intra_patch_shuffled": "§4.1/§4.2 块内 RGB 细化的打乱坐标对照（同块内置换，检验空间关系是否必要）",
}
CONFIG = HERE / "configs" / "rgb_feature_variants_50ep.json"


def treatment(variant):
    """组名（写进 status/summary/检查点身份）。四组互不相同，检查点不会互相串用。"""
    return TREATMENTS[variant]


def load_config(path=None):
    path = Path(path) if path is not None else CONFIG
    return json.loads(path.read_text(encoding="utf-8"))


def verify_config(config, source=None):
    """底座协议逐项核对（``paths.verify_protocol``）+ 本包四组常量核对。

    底座 ``pathmod.verify_protocol`` 会逐项核对 50 轮 / 全局 12 / seed / AdamW / 调度 / 增强 /
    帧数，并核对 ``config["variants"]["deferred"]`` —— 那是**底座**把自己的三个变体列为接口桩的
    名单，本包已把它们全部实现（另加打乱对照），配置里保留该键只为让底座协议核对原样通过。
    本包另用 ``config["variants"]["implemented"]`` 记录真正实现的四组。
    """
    name = Path(source).name if source is not None else CONFIG.name
    block = config.get("model") or {}
    if "layer_numbers" not in block:
        raise SystemExit(
            f"配置 {name} 需要 model.layer_numbers 等本包常量；"
            "如果传的是底座的 rgb_sparse_50ep.json，请改用 "
            f"{CONFIG}（本包协议与底座逐项相同，只是多了四组模型常量）")
    values = pathmod.verify_protocol(config)          # 50 轮 / 全局 12 / seed / AdamW / 调度 / 增强 / 帧数
    expected = {
        "layer_numbers": list(LAYER_SLOTS),
        "reduced_channels": REDUCED,
        "detail_channels": DETAIL_CHANNELS,
        "side_channels": SIDE_CHANNELS,
        "hidden_input_channels": HIDDEN_INPUT,
        "head_seed": HEAD_SEED,
        "hidden": values["hidden"],
        "classes": values["classes"],
        "channels": FEATURE_CHANNELS,
        "patch": PATCH,
        "grid": list(GRID),
    }
    mismatches = {key: (wanted, block.get(key)) for key, wanted in expected.items()
                  if block.get(key) != wanted}
    if tuple(config["variants"]["implemented"]) != VARIANTS:
        mismatches["variants.implemented"] = (list(VARIANTS),
                                              config["variants"]["implemented"])
    if mismatches:
        detail = "；".join(f"{key}: 配置={actual} 常量={wanted}"
                           for key, (wanted, actual) in mismatches.items())
        raise SystemExit(f"配置 {name} 与本包常量不一致：{detail}")
    return values


# ---------------------------------------------------------------- 频带 / 坐标 / 采样
def lowpass(feature):
    """3×3 归一化低通（均值滤波，边缘复制填充）：§4.2「3×3 归一化低通，边缘采用复制填充」。"""
    padded = F.pad(feature, (1, 1, 1, 1), mode="replicate")
    return F.avg_pool2d(padded, kernel_size=3, stride=1)


def zero_init(module):
    """末层零初始化：权重与偏置都置零 → 该分支初始输出**严格**为零张量。"""
    with torch.no_grad():
        if getattr(module, "weight", None) is not None:
            module.weight.zero_()
        if getattr(module, "bias", None) is not None:
            module.bias.zero_()
    return module


def sample_feature(feature, uv, input_hw=INPUT_HW):
    """在连续原像素坐标上双线性读 27×48 的特征图：[B,C,h,w] + [B,N,2] → [B,N,C]。

    归一化坐标复用底座 ``model.normalize_coords``（``align_corners=False``、像素中心口径）：
    粗特征图第 k 个 token 的中心在 ``14k+6.5``，这套映射正好把它换成栅格坐标 k，与底座粗 logits
    回采同一套坐标映射（块内细节图的下采样口径不同，用 :func:`sample_detail`）。
    """
    if feature.dim() != 4 or uv.dim() != 3:
        raise ValueError(f"期望 feature [B,C,h,w] 与 uv [B,N,2]，实际 {tuple(feature.shape)} / "
                         f"{tuple(uv.shape)}")
    if uv.shape[1] == 0:
        return feature.new_zeros((feature.shape[0], 0, feature.shape[1]))
    grid = base_model.normalize_coords(uv, input_hw).unsqueeze(1)          # [B,1,N,2]
    sampled = F.grid_sample(feature, grid, mode="bilinear", padding_mode="border",
                            align_corners=False)
    return sampled.squeeze(2).transpose(1, 2)


def detail_coords(uv, feature_hw, stride=DETAIL_STRIDE):
    """连续原像素坐标 → 块内细节特征图的 ``grid_sample`` 归一化坐标。

    两次 3×3/stride 2/pad 1 卷积的输出 j 的中心在输入 ``2·(2j) = 4j``（卷积中心口径，不是
    resize 口径的 ``4j+1.5``）；所以原像素 u 对应特征坐标 ``g = u/4``，而 ``grid_sample`` 在
    S 个样本的特征图上把 ``z`` 映到 ``g = (z+1)/2·S − 0.5``，于是 ``z = 2(g+0.5)/S − 1``。

    必须用**特征图自己的尺寸 S**（378/4 = 94.5，而两次卷积后是 95 行，不能拿输入高 378 直接
    换算 ``(u+2)/H·2−1``，否则纵向上差约 0.2%）。
    """
    height, width = int(feature_hw[0]), int(feature_hw[1])
    x = (uv[..., 0] / stride + 0.5) / width * 2.0 - 1.0
    y = (uv[..., 1] / stride + 0.5) / height * 2.0 - 1.0
    return torch.stack((x, y), dim=-1)


def sample_detail(feature, uv, stride=DETAIL_STRIDE):
    """在块内细节特征图上按卷积中心口径双线性读数：[B,C,h,w] + [B,N,2] → [B,N,C]。"""
    if feature.dim() != 4 or uv.dim() != 3:
        raise ValueError(f"期望 feature [B,C,h,w] 与 uv [B,N,2]，实际 {tuple(feature.shape)} / "
                         f"{tuple(uv.shape)}")
    if uv.shape[1] == 0:
        return feature.new_zeros((feature.shape[0], 0, feature.shape[1]))
    grid = detail_coords(uv, feature.shape[-2:], stride).unsqueeze(1)      # [B,1,N,2]
    sampled = F.grid_sample(feature, grid, mode="bilinear", padding_mode="border",
                            align_corners=False)
    return sampled.squeeze(2).transpose(1, 2)


def block_offsets(uv, input_hw=INPUT_HW, patch=PATCH):
    """连续坐标 → (块行, 块列, 块内横向偏移, 块内纵向偏移)，偏移归一到 −0.5~0.5。

    块号用 ``floor((u+0.5)/14)``：连续坐标的块边界落在 ``14k+13.5``（相邻两个像素中心的中点），
    与底座「像素号 = round(u)」（即 ``round(u)//14``）以及粗网格「第 k 列对应栅格列 14k+6.5」的
    边界完全一致。若用 ``floor(u/14)``，``u∈[13.5,14)`` 的点会被算进第 0 块，但它监督的是第 1 个
    像素、离第 0 块中心更远，偏移会超出 0.5。

    块中心取 ``14k + 6.5``；偏移除以块宽 14，因此同一块内的点在 −0.5~0.5 之间连续变化——这正是
    「同块点不再读到同一个向量」所依赖的量。
    """
    height, width = int(input_hw[0]), int(input_hw[1])
    rows_of_blocks = height // patch
    columns_of_blocks = width // patch
    u = uv[..., 0].clamp(0.0, float(width - 1))
    v = uv[..., 1].clamp(0.0, float(height - 1))
    columns = torch.clamp(torch.floor((u + 0.5) / patch), 0, columns_of_blocks - 1).long()
    rows = torch.clamp(torch.floor((v + 0.5) / patch), 0, rows_of_blocks - 1).long()
    centre_u = columns.to(u.dtype) * patch + (patch - 1) / 2.0
    centre_v = rows.to(v.dtype) * patch + (patch - 1) / 2.0
    return rows, columns, (u - centre_u) / patch, (v - centre_v) / patch


def shuffle_offsets(rows, columns, rx, ry, seed=pathmod.SEED, grid=GRID):
    """把块内横纵坐标在**同一块内**置换（不跨块），用于 ``intra_patch_shuffled`` 对照。

    做法（全部是整数、无 RNG、可微部分为 0）：

    1. 块号 ``block = 行·48 + 列 (+ 批内行号·1296)``：块号相同的点属于同一块；
    2. 块内按 ``(块号, 量化后的块内坐标)`` 的整数散列排序，得到一个块内顺序；
    3. 用 ``(块号, 块内点数, seed)`` 的整数混合派生一个 ``step ∈ [1, k−1]``（k≥2 时）的循环移位，
       把坐标对在块内整体挪 ``step`` 位。

    因此每个块内的坐标**多重集不变**、块归属不变，只有「哪个点读到哪对坐标」被打乱；块内只有
    1 个点时该块保持原坐标。置换只由输入本身（批内行号、块号、块内点数、块内坐标）决定，不消耗
    全局 / torch RNG，也不引入跨帧状态，因此同一批输入重复运行逐位一致。模型接口拿不到帧号，
    所以置换随「帧在批里的位置」变化（验证/评测 ``shuffle=False``，逐帧固定）；另外 ``uv`` 补零的
    填充点会进入第 (0,0) 块参与该块的置换（只在角落一块、且这些点不产生监督）。

    注：本函数只换坐标，不动该位置采到的 RGB 细节——对照要检验的是「块内坐标/空间关系」是否必要。
    """
    batch, count = int(rows.shape[0]), int(rows.shape[1])
    if count < 2:
        return rx, ry
    device = rows.device
    offsets = torch.arange(batch, device=device, dtype=torch.int64)[:, None]
    blocks = (rows.to(torch.int64) * int(grid[1]) + columns.to(torch.int64)
              + offsets * (int(grid[0]) * int(grid[1])))
    quantised_x = torch.round(rx * 1024.0).to(torch.int64) + 2048
    quantised_y = torch.round(ry * 1024.0).to(torch.int64) + 2048
    keys = torch.remainder((blocks * 73856093) ^ (quantised_x * 19349663)
                           ^ (quantised_y * 83492791) ^ int(seed), 2 ** 31)
    positions = torch.arange(count, device=device, dtype=torch.int64)[None, :].expand(batch, -1)
    order = torch.argsort(blocks * (2 ** 31) + keys, dim=1, stable=True)
    sorted_blocks = blocks.gather(1, order)
    starts = torch.ones_like(sorted_blocks, dtype=torch.bool)
    starts[:, 1:] = sorted_blocks[:, 1:] != sorted_blocks[:, :-1]
    # 块内第一个点的位置（同一块内所有点共享）→ 块内相对位置、块大小
    group_start = torch.cummax(torch.where(starts, positions, torch.zeros_like(positions)),
                               dim=1).values
    counts = torch.zeros_like(positions)
    counts.scatter_add_(1, group_start, torch.ones_like(positions))
    size = counts.gather(1, group_start)
    mixed = torch.remainder(sorted_blocks * 2654435761 + size * 2246822519 + int(seed),
                            2147483647)
    step = torch.where(size > 1, 1 + torch.remainder(mixed, (size - 1).clamp(min=1)),
                       torch.zeros_like(size))
    position = positions - group_start
    source = group_start + torch.remainder(position + step, size)
    source_point = order.gather(1, source)
    # 上面算出的置换是按（块内排序后的位置）排的，必须 scatter 回原始点序，
    # 否则返回的是「排序空间里的坐标」——逐点看可能反而等于恒等置换。
    shuffled_x = torch.empty_like(rx)
    shuffled_y = torch.empty_like(ry)
    shuffled_x.scatter_(1, order, rx.gather(1, source_point))
    shuffled_y.scatter_(1, order, ry.gather(1, source_point))
    return shuffled_x, shuffled_y


# ---------------------------------------------------------------- 中间层提取（forward hook）
class IntermediateLayerExtractor:
    """在冻结编码器的**同一次**前向里用 forward hook 抓 ``vit.blocks[i]`` 的空间 token。

    ``vit.blocks`` 的层号是 0-based，而 §4.2 说「第 12/18/24 个 Transformer 块」是 1-based：
    第 24 个块就是最后一个块（``blocks[23]``），所以这里统一做 ``number - 1`` 的换算并断言下标存在。

    - 抓到的 token 含特殊 token（cls/register），按 ``vit.num_prefix_tokens`` 去掉；
    - 断言 ``(batch, 1296, 1024)``：27×48=1296 个空间 token、通道与冻结编码器一致；
    - 归一化用 ``vit.norm``（与 timm ``get_intermediate_layers(norm=True)`` 同口径），先转 fp32
      再归一化，避免 bf16 autocast 下的数值差异；
    - 排序：``(batch, row, column, channel)`` 按 patch_embed 的行优先展开顺序 reshape 回 27×48。
    """

    def __init__(self, encoder, layers=LAYER_SLOTS):
        self.encoder = encoder
        self.layers = tuple(int(value) for value in layers)
        self.vit = getattr(encoder, "vit", None)
        if self.vit is None:
            raise ValueError("编码器没有 ``vit`` 子模块，无法挂 forward hook")
        self.blocks = getattr(self.vit, "blocks", None)
        if self.blocks is None:
            raise ValueError("编码器的 ``vit`` 没有 ``blocks``（timm ViT 结构不符）")
        self.indices = tuple(number - 1 for number in self.layers)
        if min(self.indices) < 0 or max(self.indices) >= len(self.blocks):
            raise ValueError(f"层号 {self.layers} → 下标 {self.indices} 超出 "
                             f"{len(self.blocks)} 个 block")
        self.model_grid = tuple(int(value) for value in getattr(encoder, "grid", GRID))
        self.channels = int(getattr(encoder, "channels", FEATURE_CHANNELS))
        self.calls = {number: 0 for number in self.layers}

    @contextmanager
    def capture(self):
        """挂 hook → 由调用方跑一次编码器前向 → 拿走被填充的 ``buffer`` → 自动摘 hook。"""
        buffer = {}
        handles = []
        for number, index in zip(self.layers, self.indices):
            handles.append(self.blocks[index].register_forward_hook(
                self._recorder(number, buffer)))
        self.calls = {number: 0 for number in self.layers}
        try:
            yield buffer
        finally:
            for handle in handles:
                handle.remove()

    def _recorder(self, number, buffer):
        def record(module, inputs, output):                      # noqa: ARG001 - hook 签名固定
            self.calls[number] += 1
            buffer[number] = output if torch.is_tensor(output) else None
        return record

    def read(self, buffer, batch):
        """buffer → ``{层号: [B,1024,27,48]}``（fp32）；每层都必须被捕获且 token 数正确。"""
        features = {}
        for number in self.layers:
            tokens = buffer.get(number)
            if tokens is None:
                raise RuntimeError(
                    f"第 {number} 层没有抓到前向输出：编码器前向没有经过 blocks[{number - 1}]，"
                    "或 timm 的取特征路径跳过了该块（请核对 timm 版本与 forward_features 行为）")
            features[number] = self._spatial(tokens, batch, number)
        return features

    def _spatial(self, tokens, batch, number):
        prefix = int(getattr(self.vit, "num_prefix_tokens", 1) or 1)
        if tokens.shape[0] != batch:
            raise ValueError(f"第 {number} 层 batch 不一致：{tokens.shape[0]} != {batch}")
        spatial = tokens[:, prefix:]
        expected = (batch, self.model_grid[0] * self.model_grid[1], self.channels)
        if tuple(spatial.shape) != expected:
            raise ValueError(f"第 {number} 层空间 token 形状 {tuple(spatial.shape)} != {expected}"
                             "（去特殊 token 后应为 27×48=1296 个 token、1024 通道）")
        spatial = spatial.float()
        norm = getattr(self.vit, "norm", None)
        if isinstance(norm, nn.Module):
            spatial = norm(spatial)
        rows, columns = self.model_grid
        return spatial.reshape(batch, rows, columns, self.channels).permute(0, 3, 1, 2).contiguous()


# ---------------------------------------------------------------- 四组共用的整网
class FeatureVariantSegmentor(nn.Module):
    """§4.1 四组共用的整网骨架：冻结编码器 + 同一分类头 + 64 维隐藏层/逐通道门控/零初始化增量。"""

    variant = None

    def __init__(self, encoder, variant, hidden=HIDDEN, classes=CLASSES, head_seed=HEAD_SEED):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"未知变体 {variant}；可选 {VARIANTS}")
        self.encoder = encoder
        self.variant = variant
        self.head_hidden = int(hidden)          # 底座分类头的隐藏宽度（128），与 64 维隐藏层无关
        self.classes = int(classes)
        self.head_seed = int(head_seed)
        self.patch = int(getattr(encoder, "patch", PATCH))
        self.input_hw = tuple(int(value) for value in getattr(encoder, "input_hw", INPUT_HW))
        self.model_grid = tuple(int(value) for value in getattr(encoder, "grid", GRID))
        self.channels = int(getattr(encoder, "channels", FEATURE_CHANNELS))
        self.layers = (LAYER_SLOTS if variant == "multilayer_equal_capacity"
                       else LAYER_SLOTS[:2])
        self.uses_rgb = variant in USE_RGB
        self.shuffle_coords = variant == "intra_patch_shuffled"
        self.seed = int(pathmod.SEED)

        # 分类头：与底座同一个类、同一个固定种子初值（§4.1「三组共用相同分类头初值」）
        self.head = base_model.initialize_head(
            base_model.OriginalPatchHead(self.channels, self.head_hidden, self.classes),
            self.head_seed)

        # 中间层/末层语义的降维与频带合并（四组同构）
        self.reduce = nn.Conv2d(self.channels, REDUCED, kernel_size=1)
        self.merge = nn.Conv2d(2 * REDUCED, REDUCED, kernel_size=1)

        # §4.2 第 2–3 步：64 维隐藏层（末层语义 + 该位置中间层变化 + 34 维块内通道）→ 逐通道门控
        # → 1024 维增量（末层零初始化）
        self.hidden = nn.Linear(HIDDEN_INPUT, REDUCED)              # 290→64（+ GELU）
        self.gate = nn.Linear(REDUCED, self.channels)               # 64→1024 逐通道门控（sigmoid）
        self.delta = zero_init(nn.Linear(REDUCED, self.channels))   # 64→1024 增量，零初始化

        # 块内 RGB 支路（四组同构；不用的两组零输入，不跑卷积）
        self.rgb_conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
        self.rgb_conv2 = nn.Conv2d(16, DETAIL_CHANNELS, kernel_size=3, stride=2, padding=1)

        self._image = None            # features(image) 缓存的输入图像（块内 RGB 支路要用）
        self._captured = None         # features(image) 缓存的中间层特征
        self.last_side = None         # 最近一次的 34 通道输入（诊断/smoke 用，不进计算图）
        self.last_gate = None         # 最近一次逐通道门控（detach，[B,N,1024]）
        self.last_delta_abs = 0.0     # 最近一次 1024 维增量绝对均值
        self.last_stats = {}          # 门控均值、增量绝对值均值（§4.2 第 4 步诊断口径）

    # ------------------------------------------------------------ 前向：冻结部分 / 可训练部分分开
    def features(self, image):
        """冻结编码器的同一次前向：末层特征 + 中间层特征；只缓存图像引用给块内 RGB 支路。

        调用方（底座 ``train.py`` / ``evaluate.py``）把这一句包在 ``no_grad + autocast(bf16)`` 里，
        因此这里的编码器前向都不建图；可训练的降维、隐藏层、门控、增量与块内 RGB 支路全部放到
        :meth:`logits_from_features`（fp32、有梯度）。
        """
        extractor = IntermediateLayerExtractor(self.encoder, self.layers)
        with extractor.capture() as buffer:
            last = self.encoder(image)
        self._image = image
        self._captured = extractor.read(buffer, int(image.shape[0]))
        return {"last": last, "layers": self._captured,
                "hook_calls": dict(extractor.calls)}

    def logits_from_features(self, features, uv):
        """``features(...)`` 的返回值 + 连续原像素坐标 [B,N,2] → logits [B,N,16]（fp32）。"""
        if not isinstance(features, dict) or "last" not in features:
            raise ValueError("本包的 features(...) 返回 dict；请按底座循环成对调用 "
                             "features(image) → logits_from_features(features, uv)")
        last = features["last"].float()
        logits = base_model.sample_at(self.head(last), uv, self.input_hw)
        self.last_gate = None
        self.last_delta_abs = 0.0
        if uv.shape[1]:
            at_points = base_model.sample_at(last, uv, self.input_hw)          # 该点末层特征 Fp
            increment = self._increment(last, features["layers"], uv)          # 1024 维增量
            # 先算差分再相加：(a+b)-b 会因浮点舍入留下 ULP 级残差，step 0 就不是逐元素相等了
            correction = self._head_points(at_points + increment) - self._head_points(at_points)
            logits = logits + correction
            self.last_delta_abs = float(increment.detach().abs().mean())
        self.last_stats = {
            "gate_mean": float(self.last_gate.mean()) if self.last_gate is not None else None,
            "delta_abs_mean": self.last_delta_abs,
            "side_abs_mean": (None if self.last_side is None
                              else float(self.last_side.abs().mean())),
        }
        return logits

    def logits_at(self, image, uv):
        return self.logits_from_features(self.features(image), uv)

    # ------------------------------------------------------------ 语义/细节 → 64 维隐藏层 → 门控 → 增量
    def _slot(self, layer_features):
        """一个层槽的中间层变化图：降维到 64 → 频带拆分 → 合并回 64。"""
        reduced = self.reduce(layer_features)
        if self.variant == "multilayer_equal_capacity":
            # 不分频：原特征同时喂两个频带槽（不是 [R,0]，避免 merge 一半权重恒无梯度）
            band = torch.cat((reduced, reduced), dim=1)
        else:
            low = lowpass(reduced)
            band = torch.cat((low, reduced - low), dim=1)                   # 低频主体 + 局部差异
        return self.merge(band)

    def _increment(self, last, layers, uv):
        """投影位置的 1024 维增量：64 维隐藏层 → 逐通道门控 ⊙ 零初始化 1024 维增量。

        隐藏层输入 = 该位置末层 64 维语义 + 第 12/18/24 层中间层变化（未用层槽填零）+ 34 维块内
        通道（不用块内 RGB 的两组填零）；输出 64 维（GELU）。``gate`` 输出 1024 维逐通道门控
        （sigmoid）缩放 ``delta`` 的 1024 维增量。
        """
        semantic = sample_feature(self.reduce(last), uv, self.input_hw)     # [B,N,64]
        changes = []
        for number in LAYER_SLOTS:
            if number in layers:
                changes.append(sample_feature(self._slot(layers[number].float()), uv,
                                              self.input_hw))
            else:                                        # 未使用的层槽：零填充（形状/参数量一致）
                changes.append(torch.zeros_like(semantic))
        side = self.side_input(uv)                       # [B,N,34]（不用块内 RGB 的两组全零）
        stacked = torch.cat((semantic, *changes, side), dim=-1)             # [B,N,290]
        hidden = F.gelu(self.hidden(stacked))                               # [B,N,64]
        gate = torch.sigmoid(self.gate(hidden))                             # [B,N,1024]
        raw = self.delta(hidden)                                            # [B,N,1024]，零初始化
        self.last_gate = gate.detach()
        return gate * raw

    # ------------------------------------------------------------ 块内 RGB（34 通道）
    def _detail(self):
        """归一化图像 → 两次 3×3 stride 2（16→32）→ [B,32,95,168]（约 1/4 尺度）。"""
        if self._image is None:
            raise RuntimeError("块内 RGB 支路需要本轮输入图像：请先调用 features(image) 再 "
                               "logits_from_features(...)（底座循环就是成对调用）")
        if tuple(self._image.shape[-2:]) != self.input_hw:
            raise ValueError(f"输入图像 {tuple(self._image.shape[-2:])} != {self.input_hw}")
        hidden = F.gelu(self.rgb_conv1(self._image))
        return F.gelu(self.rgb_conv2(hidden))

    def side_input(self, uv):
        """投影位置的 34 通道输入：``[detail 32, 块内横向偏移, 块内纵向偏移]``。

        不用块内 RGB 的两组直接返回零张量（§4.2 第 3 步「按同一尺寸将这 34 个附加通道填零」），
        保证四组隐藏层输入宽度、张量形状与参数量一致；``last_side`` 仍然记录（便于诊断确认）。
        """
        if uv.shape[1] == 0:
            side = uv.new_zeros((uv.shape[0], 0, SIDE_CHANNELS))
        elif not self.uses_rgb:
            side = uv.new_zeros((uv.shape[0], uv.shape[1], SIDE_CHANNELS))
        else:
            detail = sample_detail(self._detail(), uv)
            rows, columns, rx, ry = block_offsets(uv, self.input_hw, self.patch)
            if self.shuffle_coords:
                rx, ry = shuffle_offsets(rows, columns, rx, ry, self.seed, self.model_grid)
            side = torch.cat((detail, rx.unsqueeze(-1), ry.unsqueeze(-1)), dim=-1)
        self.last_side = side.detach()
        return side

    def _head_points(self, points):
        """用**同一组头权重**逐点算 logits：[B,N,1024] → [B,N,16]。"""
        batch, count, channels = points.shape
        if count == 0:
            return points.new_zeros((batch, 0, self.classes))
        gridded = points.transpose(1, 2).reshape(batch, channels, count, 1)
        logits = self.head(gridded)
        return logits.reshape(batch, self.classes, count).transpose(1, 2)

    # ------------------------------------------------------------ 记录 / 检查点 / 参数
    def trainable_state_dict(self):
        """只含可训练部分（不含冻结编码器）：检查点保持 MB 级。"""
        return {key: value for key, value in self.state_dict().items()
                if not key.startswith("encoder.")}

    def load_trainable_state(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or any(not key.startswith("encoder.") for key in missing):
            raise ValueError(f"可训练权重不匹配：missing={missing[:4]} unexpected={unexpected[:4]}")
        return self

    def parameters_by_part(self):
        """各支路参数量（README「参数量」表与 smoke 断言用）。"""
        parts = {"head": self.head, "reduce": self.reduce, "merge": self.merge,
                 "hidden": self.hidden, "gate": self.gate, "delta": self.delta,
                 "rgb_conv": nn.ModuleList([self.rgb_conv1, self.rgb_conv2])}
        return {name: int(sum(parameter.numel() for parameter in module.parameters()))
                for name, module in parts.items()}

    def describe(self):
        return {
            "treatment": treatment(self.variant),
            "variant": self.variant,
            "group": GROUPS[self.variant],
            "base_treatment": BASE_TREATMENT,
            "encoder": getattr(self.encoder, "name", None),
            "encoder_frozen": True,
            "encoder_channels": self.channels,
            "patch": self.patch,
            "grid": list(self.model_grid),
            "input_hw": list(self.input_hw),
            "head": f"{self.channels}->{self.head_hidden}->GELU->{self.classes}"
                    "（与底座同一类、同一初值、同一权重；四组共用）",
            "head_seed": self.head_seed,
            "intermediate_layers": list(self.layers),
            "intermediate_extraction": "forward hook 抓 vit.blocks[层号-1]，去特殊 token、"
                                       "适配 num_prefix_tokens、vit.norm(norm=True 同口径)、"
                                       "reshape 回 27×48；断言 1296×1024",
            "reduce": f"1×1 卷积 {self.channels}->{REDUCED}（末层语义与中间层共用）",
            "band_split": ("不分频：band=[R,R]（原特征同时喂两个频带槽）"
                           if self.variant == "multilayer_equal_capacity"
                           else "分频：band=[LPF(R), R-LPF(R)]，3×3 归一化低通、复制填充"),
            "hidden": f"64 维隐藏层：Linear {HIDDEN_INPUT}->{REDUCED} + GELU；输入 = "
                      f"该位置末层 {REDUCED} 维语义 + 第 12/18/24 层中间层变化"
                      f"（各 {REDUCED} 维，未用槽填零）+ 34 维块内通道（不用块内 RGB 时填零）",
            "gate": f"逐通道门控：Linear {REDUCED}->{self.channels} → sigmoid，缩放 1024 维增量",
            "delta": f"1024 维增量：Linear {REDUCED}->{self.channels}，权重与偏置零初始化；"
                     f"增量加回该点末层特征后走同一分类头",
            "side_channels": SIDE_CHANNELS,
            "uses_intra_patch_rgb": self.uses_rgb,
            "intra_patch_rgb": ("两次 3×3/stride 2/pad 1（16→32）+ GELU；投影位置双线性读；"
                                "读图坐标按卷积中心口径（输出 j 的中心 = 输入 4j）换算，"
                                "用特征图自身尺寸算归一化坐标；34 通道进 64 维隐藏层"),
            "shuffled_coordinates": self.shuffle_coords,
            "shuffle_rule": ("同块内按（块号, 块内坐标量化散列）排序 + 块内循环移位；块号只由"
                             "（批内行号, 块行, 块列）决定，不跨块、不消耗 RNG、同一批输入逐位一致"
                             if self.shuffle_coords else None),
            "trainable_parameters": int(sum(p.numel() for p in self.parameters()
                                            if p.requires_grad)),
            "total_parameters": int(sum(p.numel() for p in self.parameters())),
            "frozen_parameters": int(sum(p.numel() for p in self.parameters()
                                         if not p.requires_grad)),
            "parameter_parts": self.parameters_by_part(),
            "resample": "粗 logits 在连续原像素坐标上 grid_sample 双线性回采（align_corners=False）",
            "increment": "inc = gate ⊙ delta(hidden)；logits = sample_at(head(F),uv) + "
                         "head(Fp+inc) − head(Fp)（同一头差分，inc=0 时严格为 0）",
            "zero_initialised": ["delta.weight", "delta.bias"],
        }


class MultilayerEqualCapacity(FeatureVariantSegmentor):
    """§4.2 组二：第 12/18/24 层空间 token + 与分频组相同的降维/隐藏层/门控/残差（输入原特征、不分频）。"""

    variant = "multilayer_equal_capacity"

    def __init__(self, encoder, **kwargs):
        super().__init__(encoder, self.variant, **kwargs)


class SemanticDetail(FeatureVariantSegmentor):
    """§4.2 组三：低频主体 + 局部差异（3×3 归一化低通 → 原值减低通），64 维隐藏层 + 逐通道门控。"""

    variant = "semantic_detail"

    def __init__(self, encoder, **kwargs):
        super().__init__(encoder, self.variant, **kwargs)


class IntraPatchRGB(FeatureVariantSegmentor):
    """§4.2 组四：在语义与细节上加入块内 RGB 细节与块内横纵坐标（34 通道进隐藏层）。"""

    variant = "intra_patch_rgb"

    def __init__(self, encoder, **kwargs):
        super().__init__(encoder, self.variant, **kwargs)


class IntraPatchShuffled(IntraPatchRGB):
    """组四的对照：同结构、同参数量，只把块内横纵坐标在**同一块内**置换。

    ``variant`` 是类属性，``FeatureVariantSegmentor.__init__`` 会据此把 ``self.shuffle_coords``
    置真（不要再加同名 property —— 那会让 ``__init__`` 里的赋值直接报错）。
    """

    variant = "intra_patch_shuffled"

    def __init__(self, encoder, **kwargs):
        super().__init__(encoder, **kwargs)


VARIANT_MODULES = {
    "multilayer_equal_capacity": MultilayerEqualCapacity,
    "semantic_detail": SemanticDetail,
    "intra_patch_rgb": IntraPatchRGB,
    "intra_patch_shuffled": IntraPatchShuffled,
}


def build(variant, *, hidden=HIDDEN, classes=CLASSES, head_seed=HEAD_SEED, encoder=None):
    """建一组变体整网；``encoder`` 缺省时用底座 ``FrozenDino``（离线 HF 缓存 + 冻结审计）。"""
    if variant not in VARIANT_MODULES:
        raise ValueError(f"未知变体 {variant}；可选 {VARIANTS}")
    encoder = base_model.FrozenDino() if encoder is None else encoder
    return VARIANT_MODULES[variant](encoder, hidden=hidden, classes=classes, head_seed=head_seed)


def loop_shim(variant):
    """给**底座训练/评测循环**用的 ``modelmod`` 替身。

    底座 ``train.py`` / ``evaluate.py`` 建网时只调用 ``modelmod.RGBSparseSegmentor.build(
    hidden=..., classes=...)``，因此薄封装只需要把 ``base_train.modelmod``（或
    ``base_evaluate.modelmod``）换成这个对象，其余循环、损失、记录、选模、检查点全部原样复用。
    """
    if variant not in VARIANTS:
        raise ValueError(f"未知变体 {variant}；可选 {VARIANTS}")
    return SimpleNamespace(RGBSparseSegmentor=SimpleNamespace(build=partial(build, variant)))
