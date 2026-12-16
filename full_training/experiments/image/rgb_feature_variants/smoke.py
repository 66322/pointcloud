"""§4.1/§4.2 四组 RGB 特征变体自检（纯 CPU；不读真实数据、不建真实 DINOv2、不训练）。

不代替服务器上的真实训练/评测：这里只验证「结构、协议接线、零初始化等价、块内坐标/置换、
中间层 hook 口径」这些能在本机确定的事。

逐项断言（每条打印 ``[ok]``，失败直接非零退出）：

1. 协议：``configs/rgb_feature_variants_50ep.json`` 与底座 ``paths.py`` 常量（50 轮 / 单卡 12 /
   seed 24549500 / AdamW 0.001 / wd 0.01 / 5% 预热 + 余弦到 1e-5 / 同增强 / 帧数）逐项一致，
   并与本包四组常量（层号 12/18/24、64 维、32 维、34 通道、HEAD_SEED、1024/14/27×48）一致；
   改坏协议、或误传底座的 rgb_sparse_50ep.json 都必须被拒。
2. 四组同构：同一替身编码器建四组，可训练参数量、state_dict 键与形状完全一致；四组分类头与
   底座 ``RGBSparseSegmentor`` 的分类头初值逐参数相同（同一 ``initialize_head`` + ``HEAD_SEED``）；
   默认构造走底座 ``FrozenDino``（用替身替换验证接线，不加载 timm）。
3. 零初始化 = 原块语义：1024 维增量末层 ``delta`` 权重/偏置全零（隐藏层与逐通道门控是普通初值）；
   四组 step 0 的 logits 与底座原块语义**逐元素相同**（``torch.equal``）。
4. 64 维隐藏层与 34 维块内通道：隐藏层输入宽度 = 64 语义 + 3×64 变化 + 34 = 290（四组一致）；
   不用块内 RGB 的两组 ``side_input`` 为 ``[B,N,34]`` 全零；用的两组 32 维细节有限、末 2 维等于
   块内相对坐标。
5. 块内坐标：块号 = ``floor((u+0.5)/14)``（与像素号 round(u)//14 同口径）、块中心偏移为 0、
   偏移落在 −0.5~0.5。
6. 打乱置换：同块内坐标多重集不变、不跨块、确定性、块内多点一定被挪动、单点块保持不变。
7. 中间层 hook（替身 ViT）：每层 1296 token / 1024 通道、去特殊 token、层号与 hook 对应、
   27×48 顺序正确、每层只抓一次、hook 用完摘掉；token 数不对/该层没抓到必须报错；
   在 ``no_grad + autocast(bfloat16)`` 下可跑。
8. 反向与冻结：step 0 只有分类头与 ``delta`` 有梯度（隐藏层/门控/上游梯度严格为 0）；``delta``
   离开零后梯度到达 ``reduce/merge/hidden/gate``（块内 RGB 组还到 ``rgb_conv``）；不穿过冻结
   编码器；底座冻结审计通过。
9. 采样口径：块内 RGB 细节图的读图坐标按「两次 stride 2 卷积输出中心 = 4j」换算（用特征图
   自身尺寸算归一化坐标），在解析特征图上取值精确；换成底座的 resize 口径会读出偏差。
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_rgb_base"
PASSED = []


def load_module(path, name):
    """按文件路径加载本包 model.py（本包与底座同名，不能靠裸 ``import`` 区分）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


own = load_module(HERE / "model.py", "rgb_feature_variants_model")   # 同时把底座目录插到 sys.path
import model as base_model                                          # noqa: E402  底座：原块语义
import paths as pathmod                                             # noqa: E402  底座：协议常量
import setup as base_setup                                          # noqa: E402  底座：冻结审计

CHANNELS = pathmod.DINO_CHANNELS
GRID = tuple(pathmod.GRID)
HW = tuple(pathmod.INPUT_HW)
TRAINABLE = 363952               # 四组可训练参数（分类头 133,264 + 隐藏层/门控/增量 + 块内 RGB 卷积）
HEAD_PARAMETERS = 133264


def ok(name, detail=""):
    PASSED.append(name)
    print(f"[ok] {name}" + (f" — {detail}" if detail else ""))


def expect(condition, message):
    if not condition:
        raise SystemExit(f"[自检失败] {message}")


# ---------------------------------------------------------------- 替身编码器 / 替身 ViT
class StubBlock(torch.nn.Module):
    """替身 Transformer 块：一次广播加法，并在通道 3 写下层号（供 hook 断言）。"""

    def __init__(self, channels, index):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(channels))
        with torch.no_grad():
            self.bias[3] = (index + 1) / 32.0

    def forward(self, tokens):
        return tokens + self.bias


class StubVit(torch.nn.Module):
    """替身 ViT：``blocks`` / ``num_prefix_tokens`` / ``norm`` 与 timm ViT 同口径（不加载 timm）。

    块输出里含 cls token（值 −5），patch token 的通道 0/1/2 记 (序号, 行, 列)，通道 3 记层号；
    ``norm`` 用恒等，方便断言 token 顺序与「去特殊 token」。
    """

    def __init__(self, blocks=24, channels=CHANNELS):
        super().__init__()
        self.channels = int(channels)
        self.num_prefix_tokens = 1
        self.cls = torch.nn.Parameter(torch.full((1, 1, self.channels), -5.0))
        self.blocks = torch.nn.ModuleList([StubBlock(self.channels, index)
                                           for index in range(int(blocks))])
        self.norm = torch.nn.Identity()

    def forward(self, patch_tokens):
        batch = int(patch_tokens.shape[0])
        tokens = torch.cat([self.cls.expand(batch, -1, -1), patch_tokens], dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)


class StubEncoder(torch.nn.Module):
    """替身编码器：1×1 卷积把图池化到 27×48 的 1024 维 token（CPU 可跑），只用于结构检查。"""

    def __init__(self, channels=CHANNELS, grid=GRID, token_grid=None, blocks=24):
        super().__init__()
        self.name = "stub-dino"
        self.channels = int(channels)
        self.patch = int(pathmod.PATCH)
        self.grid = tuple(int(value) for value in grid)
        self.token_grid = tuple(int(value) for value in (token_grid or grid))
        self.input_hw = HW
        self.stem = torch.nn.Conv2d(3, self.channels, kernel_size=1)
        self.vit = StubVit(blocks, self.channels)

    def train(self, mode=True):                       # 与底座 FrozenDino 一致：永远 eval
        return super().train(False)

    def fingerprint(self):
        return "stub-encoder"

    def forward(self, image):
        rows, columns = self.token_grid
        patch = self.stem(F.adaptive_avg_pool2d(image, (rows, columns)))
        patch = patch.flatten(2).transpose(1, 2)                     # [B, rows*columns, C]
        count = rows * columns
        index = torch.arange(count, device=patch.device, dtype=patch.dtype)
        patch[..., 0] = index / count
        patch[..., 1] = torch.div(index, columns, rounding_mode="floor") / rows
        patch[..., 2] = torch.remainder(index, columns) / columns
        patch[..., 3] = 0.0
        tokens = self.vit(patch)[:, int(self.vit.num_prefix_tokens):]
        return (tokens.reshape(int(image.shape[0]), rows, columns, self.channels)
                .permute(0, 3, 1, 2).contiguous().float())


def freeze(model):
    base_setup.freeze_encoder(model.encoder)
    for parameter in model.parameters():
        if not parameter.requires_grad:
            parameter.grad = None
    return model


def prepare(model):
    """冻结编码器 + eval（底座 train.py 的等价动作）。"""
    freeze(model)
    model.eval()
    return model


def sample_uv(batch=2):
    """一批覆盖多块、并含同块多点的连续原像素坐标（值都在 378×672 内）。"""
    points = [[(6.5, 6.5), (13.9, 13.9), (20.5, 6.5), (100.3, 200.7), (400.0, 300.0), (660.0, 370.0)],
              [(10.0, 10.0), (6.5, 20.5), (30.0, 40.0), (200.0, 100.0), (500.0, 250.0), (13.7, 27.0)]]
    return torch.tensor(points[:batch], dtype=torch.float32)


# ---------------------------------------------------------------- 1 协议
def check_protocol():
    config = own.load_config()
    values = own.verify_config(config)
    reference = pathmod.protocol_values(json.loads(
        pathmod.PROTOCOL_CONFIG.read_text(encoding="utf-8")))
    expect(values == reference, f"本包配置摊平值与底座配置不一致：{values} != {reference}")
    expect(values["epochs"] == 50 and values["batch_size"] == 12
           and values["seed"] == 24549500 and values["max_lr"] == 0.001
           and values["weight_decay"] == 0.01 and values["warmup_ratio"] == 0.05
           and values["final_lr"] == 0.00001 and values["amp"] == "bfloat16",
           f"协议与 §4.1 不一致：{values}")
    expect(values["variants"] == pathmod.VARIANTS,
           f"底座接口桩名单核对值异常：{values['variants']}")
    ok("协议与底座逐项一致（50 轮/单卡 12/seed 24549500/AdamW 0.001/wd 0.01/"
       "5% 预热+余弦 1e-5/bf16 AMP/同增强）",
       f"steps/轮按底座实际值；train={values['train_frames']} val={values['validation_frames']}")

    expect(config["model"]["layer_numbers"] == list(own.LAYER_SLOTS)
           and config["model"]["reduced_channels"] == own.REDUCED
           and config["model"]["detail_channels"] == own.DETAIL_CHANNELS
           and config["model"]["side_channels"] == own.SIDE_CHANNELS
           and config["model"]["head_seed"] == own.HEAD_SEED
           and config["model"]["channels"] == own.FEATURE_CHANNELS
           and config["model"]["grid"] == list(own.GRID),
           "配置里的四组常量与环境常量不一致")
    ok("四组常量与配置一致",
       f"层号={list(own.LAYER_SLOTS)} 降维={own.REDUCED} 细节={own.DETAIL_CHANNELS} "
       f"附加={own.SIDE_CHANNELS} head_seed={own.HEAD_SEED}")

    broken = [
        ("protocol.epochs=10", lambda c: c["protocol"].__setitem__("epochs", 10)),
        ("model.layer_numbers=[12,18]", lambda c: c["model"].__setitem__("layer_numbers", [12, 18])),
        ("model.side_channels=32", lambda c: c["model"].__setitem__("side_channels", 32)),
        ("variants.implemented 少一组",
         lambda c: c["variants"].__setitem__("implemented", list(own.VARIANTS[:3]))),
        ("variants.deferred 改动", lambda c: c["variants"].__setitem__("deferred", [])),
    ]
    for label, mutate in broken:
        copy = json.loads(json.dumps(config))
        mutate(copy)
        try:
            own.verify_config(copy)
        except SystemExit:
            pass
        else:
            raise SystemExit(f"[自检失败] 改坏 {label} 后 verify_config 未报错")
    ok("改坏协议/常量被拒绝（含 variants.deferred 兼容键）")

    base_config = json.loads(pathmod.PROTOCOL_CONFIG.read_text(encoding="utf-8"))
    try:
        own.verify_config(base_config)
    except SystemExit as error:
        expect("rgb_sparse_50ep.json" in str(error), f"误传底座配置的提示不清楚：{error}")
    else:
        raise SystemExit("[自检失败] 误传底座的 rgb_sparse_50ep.json 未被拒绝")
    ok("误传底座配置被拒绝并提示改用本包配置")

    expect({own.treatment(variant) for variant in own.VARIANTS}
           == set(config["treatments"].values())
           and len(set(own.treatment(v) for v in own.VARIANTS)) == len(own.VARIANTS),
           "treatment 与配置不一致或有重复")
    ok("四组 treatment 互不相同（检查点身份不会串组）",
       "、".join(own.treatment(v) for v in own.VARIANTS))


# ---------------------------------------------------------------- 2 四组同构 + 共用分类头初值
def check_structure(models):
    reference = models[own.VARIANTS[0]]
    shape = {key: tuple(value.shape) for key, value in reference.state_dict().items()}
    for variant, model in models.items():
        current = {key: tuple(value.shape) for key, value in model.state_dict().items()}
        expect(current == shape, f"{variant} 的 state_dict 键/形状与 {own.VARIANTS[0]} 不同")
        expect(list(model.parameters_by_part()) == list(reference.parameters_by_part()),
               f"{variant} 的支路名单不一致")
    ok("四组同构：state_dict 键、形状与支路名单一致",
       f"{len(shape)} 个张量")

    parts = reference.parameters_by_part()
    trainable = reference.describe()["trainable_parameters"]
    expect(trainable == TRAINABLE, f"四组可训练参数量 {trainable} != 预期 {TRAINABLE}")
    expect(parts["head"] == HEAD_PARAMETERS, f"分类头参数量 {parts['head']} != {HEAD_PARAMETERS}")
    for variant, model in models.items():
        expect(model.describe()["trainable_parameters"] == TRAINABLE,
               f"{variant} 可训练参数量与其它组不同")
        expect(sum(1 for p in model.parameters() if p.requires_grad)
               == sum(1 for p in reference.parameters() if p.requires_grad),
               f"{variant} 可训练张量个数不同")
    ok("四组可训练参数量完全一致",
       f"总 {trainable}（head {parts['head']} / reduce {parts['reduce']} / "
       f"merge {parts['merge']} / hidden {parts['hidden']} / gate {parts['gate']} / "
       f"delta {parts['delta']} / rgb_conv {parts['rgb_conv']}）")

    for variant, model in models.items():
        expect(model.hidden.in_features == own.HIDDEN_INPUT
               and model.hidden.out_features == own.REDUCED,
               f"{variant} 的 64 维隐藏层形状不对：{model.hidden}")
        expect(model.gate.out_features == pathmod.DINO_CHANNELS
               and model.delta.out_features == pathmod.DINO_CHANNELS,
               f"{variant} 的逐通道门控/增量输出维度不是 1024")
    ok("64 维隐藏层与逐通道门控结构四组一致",
       f"hidden={own.HIDDEN_INPUT}->{own.REDUCED}+GELU，gate/delta={own.REDUCED}->"
       f"{pathmod.DINO_CHANNELS}")

    base = base_model.RGBSparseSegmentor(StubEncoder())
    base_head = base.head.state_dict()
    for variant, model in models.items():
        expect(isinstance(model.head, base_model.OriginalPatchHead),
               f"{variant} 的分类头不是底座 OriginalPatchHead")
        current = model.head.state_dict()
        expect(set(current) == set(base_head), f"{variant} 分类头参数名与底座不同")
        for key in current:
            expect(torch.equal(current[key], base_head[key]),
                   f"{variant} 分类头 {key} 与底座初值不同（必须共用 HEAD_SEED）")
    ok("四组分类头与底座原块语义组逐参数同初值",
       f"head_seed={own.HEAD_SEED}，head 参数 {HEAD_PARAMETERS}")

    original = base_model.FrozenDino
    base_model.FrozenDino = lambda: StubEncoder()      # 替身替换：验证 build 默认接底座 FrozenDino
    try:
        default_model = own.build("semantic_detail")
    finally:
        base_model.FrozenDino = original
    expect(isinstance(default_model.encoder, StubEncoder),
           "build(variant) 默认没有使用底座 FrozenDino")
    ok("build(variant) 默认接底座 FrozenDino（本机用替身替换验证接线，不加载 timm）")


# ---------------------------------------------------------------- 3 零初始化 = 原块语义
def check_zero_init(models, image, uv):
    for variant, model in models.items():
        expect(float(model.delta.weight.abs().sum()) == 0.0
               and float(model.delta.bias.abs().sum()) == 0.0,
               f"{variant} 的 1024 维增量末层 delta 不是零初始化")
        expect(float(model.hidden.weight.abs().sum()) > 0.0
               and float(model.gate.weight.abs().sum()) > 0.0,
               f"{variant} 的隐藏层/门控不该是零初始化（只有增量末层零初始化）")
    ok("四组 1024 维增量末层零初始化（delta 权重+偏置全 0；隐藏层与门控为普通初值）")

    encoder = StubEncoder()
    base = prepare(base_model.RGBSparseSegmentor(encoder))
    with torch.no_grad():
        base_logits = base.logits_from_features(base.features(image), uv)
    for variant in own.VARIANTS:
        model = prepare(own.build(variant, encoder=encoder))
        with torch.no_grad():
            features = model.features(image)
            logits = model.logits_from_features(features, uv)
        expect(tuple(logits.shape) == (uv.shape[0], uv.shape[1], pathmod.CLASSES),
               f"{variant} logits 形状 {tuple(logits.shape)} 不对")
        expect(torch.equal(logits, base_logits),
               f"{variant} 在 step 0 与底座原块语义不是逐元素相同"
               f"（最大差 {float((logits - base_logits).abs().max())}）")
        expect(model.last_delta_abs == 0.0 and model.last_stats["delta_abs_mean"] == 0.0,
               f"{variant} 的 1024 维增量不是零（诊断值 {model.last_delta_abs}）")
        if not model.uses_rgb:
            expect(float(model.last_side.abs().sum()) == 0.0,
                   f"{variant} 不该有非零块内输入")
    ok("step 0 四组 logits 与底座原块语义逐元素相同（torch.equal）",
       f"同一替身编码器、同一批连续坐标、共 {uv.shape[0]}×{uv.shape[1]} 个点")


# ---------------------------------------------------------------- 4 34 维块内通道
def check_side_channels(models, image, uv):
    for variant in ("multilayer_equal_capacity", "semantic_detail"):
        model = prepare(models[variant])
        with torch.no_grad():
            model.features(image)
            side = model.side_input(uv)
        expect(tuple(side.shape) == (uv.shape[0], uv.shape[1], own.SIDE_CHANNELS),
               f"{variant} side_input 形状 {tuple(side.shape)} 不是 [B,N,34]")
        expect(float(side.abs().sum()) == 0.0, f"{variant} 的 34 维块内通道不是全零")
        expect(model.hidden.in_features == own.REDUCED * (len(own.LAYER_SLOTS) + 1)
               + own.SIDE_CHANNELS,
               f"{variant} 的隐藏层输入没有给 34 维留位置（{model.hidden.in_features}）")
    ok("不用块内 RGB 的两组：34 维块内通道按同一尺寸全零填充，且仍占隐藏层的 34 个输入列")

    rows, columns, rx, ry = own.block_offsets(uv)
    for variant in ("intra_patch_rgb", "intra_patch_shuffled"):
        model = prepare(models[variant])
        with torch.no_grad():
            model.features(image)
            side = model.side_input(uv)
        expect(tuple(side.shape) == (uv.shape[0], uv.shape[1], own.SIDE_CHANNELS),
               f"{variant} side_input 形状不对：{tuple(side.shape)}")
        expect(bool(torch.isfinite(side).all()), f"{variant} 的 34 维块内通道含非有限值")
        expect(float(side[..., :own.DETAIL_CHANNELS].abs().sum()) > 0.0,
               f"{variant} 的 32 维 RGB 细节全零")
        coords = side[..., own.DETAIL_CHANNELS:]
        expect(coords.shape[-1] == own.COORD_CHANNELS, "块内坐标通道数不是 2")
        expect(bool(torch.all(coords.abs() <= 0.5 + 1e-6)),
               f"{variant} 的块内坐标超出 −0.5~0.5：{float(coords.abs().max())}")
        ordered = torch.stack((rx, ry), dim=-1)
        if variant == "intra_patch_rgb":
            expect(torch.allclose(coords, ordered, atol=1e-6),
                   "intra_patch_rgb 的块内坐标与 block_offsets 不一致")
    ok("用块内 RGB 的两组：32 维细节有限非零 + 末 2 维块内相对坐标（|偏移| ≤ 0.5）")

    # 打乱对照只换坐标：同块内多重集不变，且确实被挪动过
    rgb = prepare(models["intra_patch_rgb"])
    shuffled = prepare(models["intra_patch_shuffled"])
    expect(rgb.shuffle_coords is False and shuffled.shuffle_coords is True,
           "IntraPatchRGB / IntraPatchShuffled 的 shuffle_coords 标记不对")
    points = torch.tensor([[[2.0, 2.0], [6.5, 6.5], [11.0, 11.0], [16.0, 3.0], [25.0, 10.0]]])
    with torch.no_grad():
        rgb.features(points.new_zeros(1, 3, *HW))
        shuffled.features(points.new_zeros(1, 3, *HW))
        rgb_side = rgb.side_input(points)[..., own.DETAIL_CHANNELS:]
        shuffled_side = shuffled.side_input(points)[..., own.DETAIL_CHANNELS:]
    expect(not torch.equal(rgb_side, shuffled_side), "打乱对照的块内坐标与原坐标完全相同")
    _, _, prx, pry = own.block_offsets(points)
    original_keys = _pair_keys(torch.stack((prx[0], pry[0]), dim=-1)).sort()[0]
    expect(torch.equal(_pair_keys(rgb_side[0]).sort()[0], original_keys)
           and torch.equal(_pair_keys(shuffled_side[0]).sort()[0], original_keys),
           "打乱后（或未打乱时）坐标多重集与原坐标不一致")
    ok("打乱对照只置换块内坐标（同块内多重集不变，且与原坐标不同）",
       f"原 {rgb_side[0, 0].tolist()} → 打乱 {shuffled_side[0, 0].tolist()}")


def _pair_keys(coords):
    """把 (rx,ry) 量化成整数键（扁平张量），便于比较多重集。"""
    quantised = torch.round(coords * 1000.0).to(torch.int64)
    return (quantised[..., 0] + 1000) * 4000 + (quantised[..., 1] + 1000)


# ---------------------------------------------------------------- 5 块内坐标
def check_block_offsets():
    uv = torch.tensor([[[6.5, 6.5], [14.0, 14.0], [13.4, 13.4], [13.6, 13.6],
                        [20.5, 34.5], [671.0, 377.0]]])
    rows, columns, rx, ry = own.block_offsets(uv)
    expect(rows.tolist() == [[0, 1, 0, 1, 2, 26]] and columns.tolist() == [[0, 1, 0, 1, 1, 47]],
           f"块号不对：rows={rows.tolist()} cols={columns.tolist()}")
    expect(abs(float(rx[0, 0])) < 1e-6 and abs(float(ry[0, 0])) < 1e-6,
           "块中心 (14k+6.5) 的偏移应为 0")
    expect(bool(torch.all(rx.abs() <= 0.5 + 1e-6)) and bool(torch.all(ry.abs() <= 0.5 + 1e-6)),
           f"块内偏移超出 −0.5~0.5：{float(rx.abs().max())}")
    pixels = torch.round(uv).long()
    expect(torch.equal(rows, torch.div(pixels[..., 1], own.PATCH, rounding_mode="floor"))
           and torch.equal(columns, torch.div(pixels[..., 0], own.PATCH,
                                             rounding_mode="floor")),
           "块号与「像素号 round(u)//14」不同口径")
    ok("块内坐标口径：块号 floor((u+0.5)/14) = round(u)//14，块中心偏移 0，|偏移| ≤ 0.5",
       f"u=13.4→块 0 偏移 {float(rx[0, 2]):+.4f}；u=13.6→块 1 偏移 {float(rx[0, 3]):+.4f}")


# ---------------------------------------------------------------- 6 打乱置换
def check_shuffle():
    uv = torch.tensor([[[2.0, 2.0], [6.5, 6.5], [11.0, 11.0],      # 块 (0,0) 三个点
                        [16.0, 3.0], [25.0, 10.0],                  # 块 (0,1) 两个点
                        [100.0, 300.0]]])                           # 块 (21,7) 一个点
    rows, columns, rx, ry = own.block_offsets(uv)
    shuffled_x, shuffled_y = own.shuffle_offsets(rows, columns, rx, ry)
    expect(shuffled_x.shape == rx.shape, "置换后形状变了")
    block_keys = (rows * int(GRID[1]) + columns)
    keys_before = _pair_keys(torch.stack((rx[0], ry[0]), dim=-1))
    keys_after = _pair_keys(torch.stack((shuffled_x[0], shuffled_y[0]), dim=-1))
    for block in set(block_keys[0].tolist()):
        mask = block_keys[0] == block
        expect(torch.equal(keys_before[mask].sort()[0], keys_after[mask].sort()[0]),
               f"块 {block} 内的坐标多重集变了（不允许跨块）")
    single = block_keys[0] == int((rows[0, 5] * int(GRID[1]) + columns[0, 5]))
    expect(torch.equal(shuffled_x[0, 5], rx[0, 5]) and torch.equal(shuffled_y[0, 5], ry[0, 5]),
           "块内只有 1 个点时不该挪动")
    multi = ~single
    expect(not torch.equal(torch.stack((shuffled_x[0][multi], shuffled_y[0][multi]), dim=-1),
                           torch.stack((rx[0][multi], ry[0][multi]), dim=-1)),
           "块内多点时坐标没有被置换")
    again = own.shuffle_offsets(rows, columns, rx, ry)
    expect(torch.equal(again[0], shuffled_x) and torch.equal(again[1], shuffled_y),
           "同一输入两次置换结果不同（不可复现）")
    other = own.shuffle_offsets(rows, columns, rx, ry, seed=own.HEAD_SEED + 1)
    expect(not (torch.equal(other[0], shuffled_x) and torch.equal(other[1], shuffled_y)),
           "换 seed 后置换不变（seed 没生效）")
    expect(bool(torch.all(shuffled_x.abs() <= 0.5 + 1e-6)),
           "置换后偏移越界（说明取错了别的块的坐标）")
    ok("块内置换：多重集不变、不跨块、单点块不动、可复现、seed 生效",
       f"块 (0,0) 原 {torch.stack((rx[0, :3], ry[0, :3]), -1).tolist()} → "
       f"{torch.stack((shuffled_x[0, :3], shuffled_y[0, :3]), -1).tolist()}")


# ---------------------------------------------------------------- 7 中间层 hook（替身 ViT）
def check_hooks():
    encoder = StubEncoder()
    extractor = own.IntermediateLayerExtractor(encoder, own.LAYER_SLOTS)
    image = torch.randn(2, 3, *HW)
    with torch.no_grad():
        with extractor.capture() as buffer:
            last = encoder(image)
        features = extractor.read(buffer, 2)
    expect(extractor.calls == {12: 1, 18: 1, 24: 1},
           f"每层应只抓一次，实际 {extractor.calls}")
    index = torch.arange(GRID[0] * GRID[1], dtype=torch.float32)
    expected_index = index.reshape(*GRID) / index.numel()
    expected_rows = (torch.div(index, GRID[1], rounding_mode="floor")
                     .reshape(*GRID) / GRID[0])
    expected_columns = (torch.remainder(index, GRID[1]).reshape(*GRID) / GRID[1])
    for number in own.LAYER_SLOTS:
        layer = features[number]
        expect(tuple(layer.shape) == (2, CHANNELS, *GRID),
               f"第 {number} 层特征形状 {tuple(layer.shape)} 不是 [2,1024,27,48]")
        expect(torch.allclose(layer[:, 0], expected_index.expand(2, -1, -1), atol=1e-5),
               f"第 {number} 层的 27×48 顺序不对（patch token 应按行优先展开）")
        expect(torch.allclose(layer[:, 1], expected_rows.expand(2, -1, -1), atol=1e-5)
               and torch.allclose(layer[:, 2], expected_columns.expand(2, -1, -1), atol=1e-5),
               f"第 {number} 层的行列顺序不对")
        expect(bool((layer[:, 0] >= 0).all()), f"第 {number} 层没有去掉特殊 token（cls=−5）")
        marker = sum(range(1, number + 1)) / 32.0      # 替身块逐层累加 (i+1)/32
        expect(abs(float(layer[:, 3].mean()) - marker) < 1e-5,
               f"第 {number} 层抓到的不是对应 block（层号标记 {float(layer[:, 3].mean())}）")
    expect(tuple(last.shape) == (2, CHANNELS, *GRID), f"编码器末层形状 {tuple(last.shape)} 不对")
    ok("forward hook 抓第 12/18/24 层：1296 token、1024 通道、去特殊 token、27×48 行优先顺序、"
       "层号对应、每层只抓一次", f"hooks={extractor.calls}")

    with extractor.capture() as second:              # hook 用完摘掉：第二次抓仍只算一次
        with torch.no_grad():
            encoder(image)
    expect(extractor.calls == {12: 1, 18: 1, 24: 1},
           f"第一次 capture 的 hook 泄漏了：{extractor.calls}")
    ok("capture 退出后 hook 已摘除（第二次 capture 仍每层 1 次）")

    try:
        extractor.read({}, 2)
    except RuntimeError as error:
        expect("第 12 层" in str(error), f"缺层报错不清楚：{error}")
    else:
        raise SystemExit("[自检失败] 该层没抓到 token 时未报错")
    bad = StubEncoder(token_grid=(26, GRID[1]))
    bad_extractor = own.IntermediateLayerExtractor(bad, (12, 18))
    try:
        with torch.no_grad():
            with bad_extractor.capture() as buffer:
                bad(image)
            bad_extractor.read(buffer, 2)
    except ValueError as error:
        expect("1296" in str(error), f"token 数不对的报错不清楚：{error}")
    else:
        raise SystemExit("[自检失败] token 数不对（26×48）时未报错")
    ok("hook 断言生效：该层没抓到 → RuntimeError；token 数不是 1296 → ValueError")

    model = prepare(own.build("multilayer_equal_capacity", encoder=StubEncoder()))
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        features = model.features(image)
    logits = model.logits_from_features(features, sample_uv(2))
    expect(features["hook_calls"] == {12: 1, 18: 1, 24: 1},
           f"autocast 下 hook 次数异常：{features['hook_calls']}")
    expect(features["last"].dtype == torch.float32
           and all(layer.dtype == torch.float32 for layer in features["layers"].values()),
           "autocast 下特征没有回到 fp32")
    expect(bool(torch.isfinite(logits).all()), "autocast(bf16) 下 logits 含非有限值")
    ok("no_grad + autocast(bfloat16) 下 features/logits 正常（hook 仍每层 1 次，输出 fp32）")


# ---------------------------------------------------------------- 8 反向与冻结
def gradients(model, image, uv):
    """一次前向+反传，返回 ``(loss, {参数名: 梯度绝对和 或 None})``（固定类别，不消耗 RNG）。"""
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        features = model.features(image)
    logits = model.logits_from_features(features, uv)
    classes = (torch.arange(uv.shape[1]).view(1, -1) % pathmod.CLASSES).expand(uv.shape[0], -1)
    loss = F.cross_entropy(logits.reshape(-1, pathmod.CLASSES), classes.reshape(-1))
    expect(bool(torch.isfinite(loss)), "loss 非有限")
    loss.backward()
    return float(loss), {name: (None if parameter.grad is None
                                else float(parameter.grad.abs().sum()))
                         for name, parameter in model.named_parameters()}


def check_backward(image, uv):
    """零初始化分支的两个阶段：step 0 只有「增量末层」学得动，离开零后上游分支才有梯度。"""
    for variant in ("semantic_detail", "intra_patch_rgb"):
        model = own.build(variant, encoder=StubEncoder())
        freeze(model)
        model.train()
        loss, grad = gradients(model, image, uv)
        for name in ("head.classify.weight", "delta.weight", "delta.bias"):
            expect(grad[name] is not None and grad[name] > 0.0, f"{variant} 的 {name} 没有梯度")
        for name in ("reduce.weight", "merge.weight", "hidden.weight", "gate.weight"):
            expect(grad[name] == 0.0,
                   f"{variant} 的 {name} 在 step 0 应为 0 梯度（增量末层 delta 还是 0）")
        if variant == "intra_patch_rgb":
            expect(all(not grad[name] for name in grad if name.startswith("rgb_conv")),
                   f"{variant} 的块内 RGB 卷积在 step 0 应为 0 梯度（增量还是 0）")
        else:
            expect(all(not grad[name] for name in grad if name.startswith("rgb_conv")),
                   f"{variant} 不该跑块内 RGB 卷积（却拿到梯度）")
        expect(grad["encoder.stem.weight"] is None, f"{variant} 的梯度穿过了冻结编码器")
        ok(f"{variant} step 0：只有分类头与增量末层有梯度，上游分支梯度严格为 0，"
           "冻结编码器无梯度", f"loss={loss:.4f}")

        with torch.no_grad():                          # 模拟一次更新后分支已离开零
            model.delta.weight.normal_()
            model.delta.bias.normal_()
        _, grad = gradients(model, image, uv)
        for name in ("reduce.weight", "merge.weight", "hidden.weight", "gate.weight"):
            expect(grad[name] is not None and grad[name] > 0.0,
                   f"{variant} 的 {name} 在分支离开零后仍没有梯度")
        if variant == "intra_patch_rgb":
            expect(grad["rgb_conv1.weight"] > 0.0 and grad["rgb_conv2.weight"] > 0.0,
                   f"{variant} 的块内 RGB 卷积在离开零后仍没有梯度")
        ok(f"{variant} 分支离开零后：梯度到达 reduce/merge/hidden/gate"
           + (" 与 rgb_conv（34 通道进了隐藏层）" if variant == "intra_patch_rgb" else ""))

    model = prepare(own.build("multilayer_equal_capacity", encoder=StubEncoder()))
    audit = base_setup.audit_frozen(model)
    expect(audit["passed"] and not audit["trainable_leaks_from_encoder"]
           and audit["trainable_parameters"] == TRAINABLE,
           f"冻结审计未通过：{audit}")
    audit = base_setup.audit_frozen(model, base_setup.build_optimizer(
        model, {"max_lr": 0.001, "weight_decay": 0.01}), warmup_steps=10)
    expect(audit["passed"] and not audit["optimizer_contains_frozen"], "优化器审计未通过")
    ok("底座冻结审计通过（编码器不可训练、不进优化器、可训练参数与四组一致）",
       f"可训练={audit['trainable_parameters']}")


# ---------------------------------------------------------------- 9 细节图采样口径
def check_detail_sampling():
    feature = torch.zeros(1, 2, HW[0] // own.DETAIL_STRIDE, HW[1] // own.DETAIL_STRIDE)
    columns = torch.arange(feature.shape[3], dtype=torch.float32) * own.DETAIL_STRIDE
    rows = torch.arange(feature.shape[2], dtype=torch.float32) * own.DETAIL_STRIDE
    feature[0, 0] = columns
    feature[0, 1] = rows.view(-1, 1)
    uv = torch.tensor([[[0.0, 0.0], [4.0, 0.0], [400.0, 0.0], [402.0, 0.0],
                        [4.0 * 167, 0.0], [0.0, 4.0], [0.0, 200.0]]])
    sampled = own.sample_detail(feature, uv)
    expected = torch.tensor([[0.0, 4.0, 400.0, 402.0, 668.0, 0.0, 0.0]])
    expect(torch.allclose(sampled[0, :, 0], expected[0], atol=1e-4),
           f"块内细节横向读取不对：{sampled[0, :, 0].tolist()}")
    expected_y = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 200.0])
    expect(torch.allclose(sampled[0, :, 1], expected_y, atol=1e-4),
           f"块内细节纵向读取不对：{sampled[0, :, 1].tolist()}")
    plain = F.grid_sample(feature, base_model.normalize_coords(uv).unsqueeze(1),
                          mode="bilinear", padding_mode="border", align_corners=False)
    plain = plain.squeeze(2).transpose(1, 2)
    expect(abs(float(plain[0, 3, 0]) - 402.0) > 0.5,
           "换回底座 resize 口径时读数没有差别（说明卷积中心换算没生效）")
    ok("块内细节读图坐标按卷积中心口径换算（输出 j 中心 = 输入 4j）",
       f"u=402 → 402（底座 resize 口径读到 {float(plain[0, 3, 0]):.2f}）")


# ---------------------------------------------------------------- 10 底座评估点回采复用
def check_interface():
    model = prepare(own.build("intra_patch_rgb", encoder=StubEncoder()))
    try:
        model.logits_from_features(torch.zeros(1, CHANNELS, *GRID), sample_uv(1))
    except ValueError as error:
        expect("features" in str(error), f"接口错误提示不清楚：{error}")
    else:
        raise SystemExit("[自检失败] 传 tensor 而非 features dict 时未报错")
    fake = {"last": torch.zeros(1, CHANNELS, *GRID),
            "layers": {12: torch.zeros(1, CHANNELS, *GRID),
                       18: torch.zeros(1, CHANNELS, *GRID)}}
    try:
        model.logits_from_features(fake, sample_uv(1))
    except RuntimeError as error:
        expect("输入图像" in str(error), f"缺图像错误提示不清楚：{error}")
    else:
        raise SystemExit("[自检失败] 块内 RGB 组缺输入图像时未报错")
    expect(callable(base_model.sample_at) and callable(base_model.normalize_coords),
           "底座回采接口不可用")
    ok("接口与底座约定一致：features(image) → logits_from_features(dict, uv)；"
       "错用有明确报错")

    shim = own.loop_shim("intra_patch_rgb")
    model = shim.RGBSparseSegmentor.build(hidden=pathmod.HIDDEN, classes=pathmod.CLASSES,
                                          encoder=StubEncoder())
    described = model.describe()
    expect(isinstance(model, own.IntraPatchRGB)
           and described["treatment"] == own.treatment("intra_patch_rgb")
           and described["base_treatment"] == pathmod.TREATMENT
           and described["base_treatment"] != described["treatment"],
           "loop_shim 没有建出对应变体（底座循环接线失败）")
    try:
        own.build("unknown_variant")
    except ValueError:
        pass
    else:
        raise SystemExit("[自检失败] 未知变体未报错")
    ok("loop_shim 接到基线循环的建网点（modelmod.RGBSparseSegmentor.build）",
       f"描述字段 {len(described)} 个，treatment={described['treatment']}、"
       f"对照={described['base_treatment']}")


def main():
    print(f"RGB 特征变体自检（Python {sys.version.split()[0]}，torch {torch.__version__}，"
          f"CPU；不读真实数据、不建真实 DINOv2、不训练）")
    if "pointcept" in sys.modules:
        raise SystemExit("[自检失败] 本自检不应导入上游 pointcept")
    check_protocol()
    image = torch.randn(2, 3, *HW)
    uv = sample_uv(2)
    models = {variant: prepare(own.build(variant, encoder=StubEncoder()))
              for variant in own.VARIANTS}
    check_structure(models)
    check_zero_init(models, image, uv)
    check_side_channels(models, image, uv)
    check_block_offsets()
    check_shuffle()
    check_hooks()
    check_backward(image, uv)
    check_detail_sampling()
    check_interface()
    print(f"自检通过：{len(PASSED)} 项（结构与口径检查，不代替服务器真实训练/评测）")


if __name__ == "__main__":
    main()
