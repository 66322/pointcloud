"""§4.4「语义与深度几何」三组中的两组模型：等容量辅助分类头（``aux_head``）与训练期稀疏深度头
（``depth_head``）；第三组 ``main`` 就是底座原样，本包不重写、不重训。

协议原文（``docs/EXPERIMENT_PROPOSALS.md`` §4.4 第二行）::

    只用 RGB 主头、等容量辅助分类头、训练期稀疏深度头三组。有效深度处加 0.1 倍对数深度
    Smooth L1，推理去掉深度头。不能将真值深度送入 RGB 推理。

三组的唯一差异（数据、标签、增强、调度、选模、评测点全部相同）::

    main        冻结 DINOv2-L/14 → 1024→128 → GELU → 16 类          （experiments/image/_rgb_base）
    aux_head    同一个 1024→128→GELU 干 → 主头 128→16
                             + 辅助分支 128→16（零初始化）→ 辅助 16 类 CE，权重 1.0
    depth_head  同一个 1024→128→GELU 干 → 主头 128→16
                             + 辅助分支 128→16（零初始化）→ 第 0 通道监督为 log 深度
                               （0.1 × 有效深度点上的 Smooth L1，beta=1.0）

**为什么两组共用一个 128→16 分支、深度只监督第 0 通道**：§4.4 要求「等容量辅助分类头」用来
区分「额外容量」与「深度监督」。若辅助分类头是 128→16、深度头是 128→1，两者参数量不同，深度组
的差异就无法归因。因此两组用**同一个模块、同一形状、同一参数量（128×16+16=2064）**，只有监督目标
不同；深度组只有 1 个通道被监督，所以它的有效容量不大于辅助分类组（写进 ``describe()`` 与 README）。

**为什么分支读的是主头的共享干**：编码器冻结、特征 ``no_grad``，若分支另起一套 1024→128 干，它的
损失对主头没有梯度通路，三组主头会完全一样，实验会退化成「多一个无关分支」。共用同一个
``head.project`` / ``head.activate`` 后，辅助/深度损失才能真正塑形主头。

**零初始化与「不影响主头」**：分支权重与偏置全零 → 组网初始时主头逐元素等于底座（``smoke.py`` 用
``torch.equal`` 断言），且分支输出恒为 0（深度组 step 0 的 log 深度预测是 0）。两个变体因此与底座
共用同一分类头初值；分支在第一次更新后才有非零输出。

**推理保护（硬约束）**：辅助/深度分支只在训练期存在。
:meth:`DepthAuxSegmentor.drop_aux_branch` 把它整支移除，:meth:`DepthAuxSegmentor.assert_inference_ready`
在没移除时报错，推理入口 :meth:`DepthAuxSegmentor.inference_logits` 先做这个断言；
:func:`assert_no_depth_input` 对每一批数据再查一次「不许出现深度键」。模型前向与推理签名里
**没有**任何深度参数，真值深度物理上进不了推理图。
"""
import json
import os
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_rgb_base"
# 本包与底座有同名文件（model/train/evaluate/smoke）：本包目录不进 sys.path，底座目录排在最前，
# 裸 ``import model`` 一定取到底座的 model.py；本包模块由 importlib 按文件名加载（见 train.py）。
for _entry in (str(HERE), str(HERE) + os.sep):
    while _entry in sys.path:
        sys.path.remove(_entry)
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
HEAD_SEED = base_model.HEAD_SEED                             # 24549500：三组共用同一分类头初值
TREATMENT = "rgb_depth_aux"
REFERENCE_VARIANT = "main"
VARIANTS = ("aux_head", "depth_head")
DEPTH_WEIGHT = 0.1                                           # §4.4 固定 0.1 倍（改配置会被 verify_config 拒绝）
DEPTH_BETA = 1.0                                             # Smooth L1 的 beta（协议未规定，取默认 1.0）
AUX_WEIGHT = 1.0                                             # 辅助分类 CE 的权重（本包对照设计，见 README「未验证」）
TREATMENTS = {"aux_head": "rgb_depth_aux_aux_head",
              "depth_head": "rgb_depth_aux_depth_head"}
GROUPS = {
    "aux_head": "§4.4 等容量辅助分类头（与深度分支同结构同参数量，只做辅助 16 类 CE）",
    "depth_head": "§4.4 训练期稀疏深度头（0.1 × 有效深度点上的对数深度 Smooth L1，推理去掉）",
}
CONFIG = HERE / "configs" / "rgb_depth_aux_50ep.json"
DEPTH_KEYS = ("depth", "depths", "depth_map", "depth_target", "log_depth", "z", "range_m", "meters")


def treatment(variant):
    """组名（写进 status/summary/检查点身份）；两组互不相同，权重不会互相串用。"""
    return TREATMENTS[variant]


def load_config(path=None):
    path = Path(path) if path is not None else CONFIG
    return json.loads(path.read_text(encoding="utf-8"))


def verify_config(config):
    """底座协议核对（``paths.verify_protocol``，50 轮/单卡 12/seed 24549500/AdamW/调度/增强/帧数）
    + 本包两组与深度口径常量核对；任何一项不一致都直接拒绝运行（不悄悄改协议）。"""
    values = pathmod.verify_protocol(config)
    problems = []
    if config.get("treatment") != TREATMENT:
        problems.append(f"treatment: 配置={config.get('treatment')} 期望={TREATMENT}")
    if set(config.get("groups") or {}) != {REFERENCE_VARIANT, *VARIANTS}:
        problems.append(f"groups: 配置={sorted(config.get('groups') or {})} "
                        f"期望={sorted((REFERENCE_VARIANT, *VARIANTS))}")
    if tuple(config["variants"]["implemented_here"]) != VARIANTS:
        problems.append(f"variants.implemented_here: 配置={config['variants']['implemented_here']} "
                        f"期望={list(VARIANTS)}")
    model_block = config["model"]
    depth_block = config["depth_supervision"]
    aux_block = config["auxiliary_supervision"]
    expected = {
        "model.head_seed": (HEAD_SEED, model_block.get("head_seed")),
        "model.hidden": (values["hidden"], model_block.get("hidden")),
        "model.classes": (values["classes"], model_block.get("classes")),
        "model.channels": (FEATURE_CHANNELS, model_block.get("channels")),
        "depth_supervision.weight": (DEPTH_WEIGHT, depth_block.get("weight")),
        "depth_supervision.beta": (DEPTH_BETA, depth_block.get("beta")),
        "depth_supervision.branch_channels": (values["classes"], depth_block.get("branch_channels")),
        "depth_supervision.supervised_channels": (1, depth_block.get("supervised_channels")),
        "auxiliary_supervision.weight": (AUX_WEIGHT, aux_block.get("weight")),
    }
    problems += [f"{key}: 配置={actual} 期望={wanted}"
                 for key, (wanted, actual) in expected.items() if actual != wanted]
    if problems:
        raise SystemExit(f"配置 {CONFIG.name} 与本包常量不一致，拒绝运行：" + "；".join(problems))
    return values


def zero_init(module):
    """权重与偏置全零 → 该分支初始输出**严格**为零张量（主头因此与底座逐元素相同）。"""
    with torch.no_grad():
        module.weight.zero_()
        if module.bias is not None:
            module.bias.zero_()
    return module


# ---------------------------------------------------------------- 深度口径（0.1 × Smooth L1(log depth)）
def smooth_l1(residual, beta=DEPTH_BETA):
    """逐元素 Smooth L1：``|x| < beta`` 用 ``0.5 x²/beta``，否则 ``|x| - 0.5 beta``。"""
    magnitude = residual.abs()
    beta = float(beta)
    return torch.where(magnitude < beta, 0.5 * magnitude ** 2 / beta, magnitude - 0.5 * beta)


def depth_loss(log_depth, depth, mask, *, beta=DEPTH_BETA, weight=DEPTH_WEIGHT):
    """有效深度点上的 ``weight × Smooth L1(log 预测, log 真值)``。

    有效 = ``mask`` 且深度有限且 ``> 0``：补零位（``depth=0``）、非正深度、NaN/Inf 都不参与，
    也不会产生 NaN 目标。归约与主 CE 同口径：每图先在有效点上平均，再按有有效点的图平均；
    整批没有有效深度时返回 ``None``（该批不产生深度监督）。返回 ``(加权 loss 或 None, info)``。
    """
    log_depth = log_depth.float().reshape(mask.shape)
    depth = depth.float().reshape(mask.shape)
    valid = mask.to(torch.bool) & torch.isfinite(depth) & (depth > 0)
    counts = valid.sum(1)
    info = {"valid_points": int(valid.sum()), "valid_images": int((counts > 0).sum()),
            "raw": None, "weighted": None, "abs_log_err": None, "rel_err_pct": None}
    if not info["valid_images"]:
        return None, info
    safe_depth = torch.where(valid, depth, torch.ones_like(depth))   # 无效位换成 1 米，避免 NaN 传染
    target = torch.log(safe_depth)
    residual = log_depth - target
    per_point = smooth_l1(residual, beta) * valid                 # 无效位乘 0，不进分子
    counts_float = counts.clamp(min=1).to(per_point.dtype)
    per_image = per_point.sum(1) / counts_float
    selected = counts > 0
    raw = per_image[selected].mean()
    abs_log = (residual.abs().detach() * valid).sum(1) / counts_float
    predicted = torch.exp(log_depth.detach().clamp(-20.0, 10.0))
    relative = (((predicted - safe_depth).abs() / safe_depth.clamp(min=1e-6)) * valid
                ).sum(1) / counts_float
    total = raw * float(weight)
    info.update(raw=float(raw.detach()), weighted=float(total.detach()),
                abs_log_err=float(abs_log[selected].mean()),
                rel_err_pct=float(100.0 * relative[selected].mean()))
    return total, info


# ---------------------------------------------------------------- 推理保护
def depth_keys(payload):
    """数据字典里所有「深度键」（键名含 depth，或正好是 z/range_m/meters 一类）。"""
    found = []
    for key in payload:
        name = str(key).lower()
        if "depth" in name or name in DEPTH_KEYS:
            found.append(key)
    return sorted(found)


def assert_no_depth_input(payload, where="推理"):
    """硬约束：任何入口的数据里都不许出现深度。「真值深度」只能做训练期辅助，不能送进推理。"""
    leaked = depth_keys(payload)
    if leaked:
        raise RuntimeError(f"{where}入口不允许任何深度输入（深度只作训练期辅助）：{leaked}")
    return payload


# ---------------------------------------------------------------- 两组共用的整网
class DepthAuxSegmentor(nn.Module):
    """底座主头 + 一个零初始化的 128→16 训练期分支；两组只差监督目标，结构与参数量完全一致。"""

    variant = None

    def __init__(self, encoder, variant, hidden=HIDDEN, classes=CLASSES, head_seed=HEAD_SEED):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"未知变体 {variant}；本包只实现 {VARIANTS}（main 用底座 RGBSparseSegmentor）")
        self.encoder = encoder
        self.variant = variant
        self.classes = int(classes)
        self.hidden = int(hidden)
        self.head_seed = int(head_seed)
        self.input_hw = tuple(int(value) for value in getattr(encoder, "input_hw", INPUT_HW))
        self.grid = tuple(int(value) for value in getattr(encoder, "grid", GRID))
        self.channels = int(getattr(encoder, "channels", FEATURE_CHANNELS))
        # 主分类头：与底座同一个类、同一个固定种子初值 → 三组 step 0 逐参数相同
        self.head = base_model.initialize_head(
            base_model.OriginalPatchHead(self.channels, self.hidden, self.classes), self.head_seed)
        # 训练期辅助分支：与主头最后一层 1×1 卷积同构（128→16），零初始化
        self.branch = zero_init(nn.Conv2d(self.hidden, self.classes, kernel_size=1))

    @classmethod
    def build(cls, variant, *, hidden=HIDDEN, classes=CLASSES, encoder=None):
        """建一组整网；``encoder`` 缺省时用底座 ``FrozenDino``（离线 HF 缓存 + 冻结审计）。"""
        if variant not in VARIANTS:
            raise ValueError(f"未知变体 {variant}；本包只实现 {VARIANTS}（main 用底座 model.py）")
        encoder = base_model.FrozenDino() if encoder is None else encoder
        return VARIANT_MODULES[variant](encoder, hidden=hidden, classes=classes)

    # ------------------------------------------------------------ 冻结特征 / 共享干 / 主头
    def features(self, image):
        """编码器特征 [B,1024,27,48]；训练时调用方用 ``no_grad + autocast`` 包住它。"""
        return self.encoder(image)

    def trunk(self, features):
        """主头 1024→128→GELU 的共享干（辅助分支读的也是这一个模块，不是副本）。"""
        return self.head.activate(self.head.project(features.float()))

    def main_logits(self, features):
        """主分类头粗 logits [B,16,27,48]：推理唯一的输出路径。"""
        return self.head.classify(self.trunk(features))

    def logits_from_features(self, features, uv):
        """冻结特征 → fp32 主头 → 在连续原像素坐标处回采 [B,N,16]。签名里没有任何深度参数。"""
        return base_model.sample_at(self.main_logits(features), uv, self.input_hw)

    def inference_logits(self, image, uv):
        """推理入口：先断言训练期分支已移除，再只用主头（无深度、无辅助分支）。"""
        self.assert_inference_ready()
        return self.logits_from_features(self.features(image), uv)

    # ------------------------------------------------------------ 训练期辅助分支（推理前移除）
    def _require_branch(self, what):
        if self.branch is None:
            raise RuntimeError(f"{what} 属于训练期辅助分支，推理前已被 drop_aux_branch() 移除")
        return self.branch

    def branch_map(self, features):
        """辅助分支粗输出 [B,16,27,48]（aux_head：16 类辅助 logits；depth_head：第 0 通道为对数深度）。"""
        return self._require_branch("branch_map")(self.trunk(features))

    def branch_at(self, features, uv):
        """辅助分支在连续原像素坐标处回采 [B,N,16]（aux_head 的辅助分类 logits）。"""
        return base_model.sample_at(self.branch_map(features), uv, self.input_hw)

    def depth_map(self, features):
        """深度组的对数深度粗图 [B,1,27,48]（第 0 通道；其余 15 通道无监督，只为等容量保留）。"""
        if self.variant != "depth_head":
            raise RuntimeError(f"depth_map 只属于 depth_head，当前是 {self.variant}")
        return self.branch_map(features)[:, 0:1]

    def depth_at(self, features, uv):
        """depth_head 的对数深度预测 [B,N]（在保留像素的连续坐标上回采第 0 通道）。"""
        return base_model.sample_at(self.depth_map(features), uv, self.input_hw).squeeze(-1)

    # ------------------------------------------------------------ 推理保护
    def drop_aux_branch(self):
        """推理去掉训练期辅助分支（aux_head 的辅助分类头 / depth_head 的深度头）。"""
        self.branch = None
        return self

    def assert_inference_ready(self):
        """推理前必须已移除训练期分支；否则直接报错（深度头不许进入推理图）。"""
        if self.branch is not None:
            raise RuntimeError("推理前必须 drop_aux_branch()：训练期辅助/深度分支不允许进入推理")
        return self

    # ------------------------------------------------------------ 记录 / 检查点 / 参数
    def trainable_state_dict(self):
        """只含可训练部分（不含冻结编码器）：检查点保持 MB 级，评测重新离线加载 DINO。"""
        return {key: value for key, value in self.state_dict().items()
                if not key.startswith("encoder.")}

    def load_trainable_state(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or any(not key.startswith("encoder.") for key in missing):
            raise ValueError(f"可训练权重不匹配（三组权重不能互相串用）：missing={missing[:4]} "
                             f"unexpected={unexpected[:4]}")
        return self

    def parameters_by_part(self):
        """各支路参数量（README「参数量」表与 smoke 断言用；推理时分支已移除记 0）。"""
        parts = {"head": self.head, "branch": self.branch}
        return {name: (0 if module is None
                       else int(sum(parameter.numel() for parameter in module.parameters())))
                for name, module in parts.items()}

    def describe(self):
        parts = self.parameters_by_part()
        return {
            "treatment": treatment(self.variant), "variant": self.variant,
            "group": GROUPS[self.variant], "base_treatment": pathmod.TREATMENT,
            "encoder": getattr(self.encoder, "name", None), "encoder_frozen": True,
            "encoder_channels": self.channels, "patch": getattr(self.encoder, "patch", PATCH),
            "grid": list(self.grid), "input_hw": list(self.input_hw),
            "head": f"{self.channels}->{self.hidden}->GELU->{self.classes}"
                    "（与底座同一个类、同一初值、同一权重，三组共用）",
            "head_seed": self.head_seed,
            "shared_trunk": "辅助/深度分支读主头 1024→128→GELU 的输出（同一个模块，不是副本）",
            "branch": f"1×1 卷积 {self.hidden}->{self.classes}，权重与偏置零初始化；" + (
                "aux_head 用它做辅助 16 类分类" if self.variant == "aux_head"
                else "depth_head 只监督第 0 通道为对数深度（其余 15 通道无监督，只为等容量保留）"),
            "branch_parameters": parts["branch"],
            "head_parameters": parts["head"],
            "branch_dropped": self.branch is None,
            "inference_depth_input": False,
            "inference_path": "推理只用主头：27×48×16 粗 logits 在连续原像素坐标上回采；"
                              "训练期分支在推理前由 drop_aux_branch() 整支移除",
            "depth_supervision": (f"{DEPTH_WEIGHT} × Smooth L1(log 深度)，beta={DEPTH_BETA}，"
                                  "只在有效深度点（训练期）" if self.variant == "depth_head" else None),
            "aux_supervision": (f"{AUX_WEIGHT} × 辅助 16 类 CE（训练期，同一批标签）"
                                if self.variant == "aux_head" else None),
            "trainable_parameters": int(sum(p.numel() for p in self.parameters()
                                            if p.requires_grad)),
            "total_parameters": int(sum(p.numel() for p in self.parameters())),
            "frozen_parameters": int(sum(p.numel() for p in self.parameters()
                                         if not p.requires_grad)),
            "parameter_parts": parts,
            "resample": "粗 logits 在连续原像素坐标上 grid_sample 双线性回采（align_corners=False）",
            "zero_initialised": ["branch.weight", "branch.bias"],
        }


class AuxHeadSegmentor(DepthAuxSegmentor):
    """§4.4 等容量辅助分类头：与深度分支同结构同参数量，只做辅助 16 类 CE（容量对照）。"""

    variant = "aux_head"

    def __init__(self, encoder, **kwargs):
        super().__init__(encoder, self.variant, **kwargs)


class DepthHeadSegmentor(DepthAuxSegmentor):
    """§4.4 训练期稀疏深度头：同一分支只监督第 0 通道为对数深度，推理去掉。"""

    variant = "depth_head"

    def __init__(self, encoder, **kwargs):
        super().__init__(encoder, self.variant, **kwargs)


VARIANT_MODULES = {"aux_head": AuxHeadSegmentor, "depth_head": DepthHeadSegmentor}


def build(variant, *, hidden=HIDDEN, classes=CLASSES, encoder=None):
    """建一组整网（``encoder`` 缺省时用底座 ``FrozenDino``）。"""
    return DepthAuxSegmentor.build(variant, hidden=hidden, classes=classes, encoder=encoder)
