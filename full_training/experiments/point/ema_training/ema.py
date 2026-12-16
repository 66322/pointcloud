"""PTv3 + EMA 0.999 的 EMA 影子权重（docs/EXPERIMENT_PROPOSALS.md §3.6 第二个训练问题）。

本模块只做 EMA 机制本身，**不含任何网络改动**（不改结构、不改数据、不改损失、不改优化）：

1. 初始化：**从初始参数复制影子权重**（§3.6 原文"从初始参数复制影子权重"）；
2. 更新：仅在**真实成功更新**（AMP `scaler` 未跳步）之后，对**可训练参数**按
   `shadow = 0.999 × shadow + 0.001 × 当前参数` 逐元素更新；跳步时调用方不得调用 `update`，
   影子保持不动；
3. 存取/评测：影子权重可整份存进检查点并恢复；评测时临时换入影子参数、结束后逐位还原原参数。

**buffer 不参与**：BN 的 `running_mean`/`running_var`/`num_batches_tracked` 等统计量不进入影子，
用 EMA 参数评测时沿用当前模型的 buffer（§3.6："BN 统计沿用当前模型"）。

实验常量（treatment、两套权重的文件名、主结果声明）集中在本文件，train/evaluate/smoke 共用一份，
避免三处各写一遍。
"""
import contextlib

import torch

TREATMENT = "ptv3_ema_999"
EMA_DECAY = 0.999
# 影子初始化方式：§3.6 原文是"从初始参数复制影子权重"；另一种常见做法是
# "第一次成功更新后用当前参数原地初始化"（timm 的 typical 实现），本实验不采用。
INIT_SOURCE = "copy_of_initial_parameters"
PRIMARY_ROLE = "main"                 # 预先指定的主结果：EMA 影子参数
PRIMARY_RESULT = "ema"                # 主结果对应的数值版本（配置 ema.primary_result）
ROLES = ("main", "raw")
WEIGHT_FILES = {"main": "model_best.pth", "raw": "model_best_raw.pth"}
ROLE_DESCRIPTIONS = {
    "main": "EMA 影子参数（预先指定的主结果，0.999）",
    "raw": "原参数（同一次训练的对照曲线，不参与主结果选择）",
}
UPDATE_RULE = "shadow = 0.999 × shadow + 0.001 × 当前可训练参数（仅 AMP 成功更新后）"


class ParameterEMA:
    """一份影子参数的指数滑动平均；参数复制、按成功更新更新、状态可存取。"""

    def __init__(self, model, decay=EMA_DECAY):
        decay = float(decay)
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA 衰减必须在 (0, 1) 之间，实际 {decay}")
        self.decay = decay
        self.updates = 0
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()
        if not self.shadow:
            raise ValueError("模型没有可训练参数，无法维护 EMA 影子权重")

    # ------------------------------------------------------------------ 训练期
    def check_model(self, model):
        """可训练参数集合必须与影子完全一致（训练期不允许悄悄冻结/新增参数）。"""
        names = {name for name, param in model.named_parameters() if param.requires_grad}
        missing = sorted(set(self.shadow) - names)
        extra = sorted(names - set(self.shadow))
        if missing or extra:
            raise RuntimeError(f"EMA 影子与模型的可训练参数集合不一致："
                               f"仅影子有 {missing[:4]}；仅模型有 {extra[:4]}")
        for name, param in model.named_parameters():
            if name in self.shadow and tuple(self.shadow[name].shape) != tuple(param.shape):
                raise RuntimeError(f"EMA 影子与参数形状不一致：{name} "
                                   f"{tuple(self.shadow[name].shape)} vs {tuple(param.shape)}")

    def update(self, model):
        """一次**真实成功更新**后调用；AMP 跳步时调用方必须跳过本方法。"""
        self.check_model(model)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name not in self.shadow:
                    continue
                self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)
        self.updates += 1

    def difference_stats(self, model):
        """影子与当前原参数的差异（逐元素绝对差的最大值/均值），每轮记录一次。"""
        self.check_model(model)
        total, count, maximum = 0.0, 0, 0.0
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name not in self.shadow:
                    continue
                difference = (param.detach() - self.shadow[name]).abs()
                if difference.numel():
                    maximum = max(maximum, float(difference.max()))
                total += float(difference.sum())
                count += int(difference.numel())
        return {
            "updates": int(self.updates),
            "decay": self.decay,
            "parameters": len(self.shadow),
            "elements": count,
            "max_abs_diff": maximum,
            "mean_abs_diff": (total / count) if count else 0.0,
        }

    # ------------------------------------------------------------------ 评测期
    def copy_to(self, model):
        """把影子参数整份写进模型（buffer 不动）。"""
        self.check_model(model)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    param.copy_(self.shadow[name])

    @contextlib.contextmanager
    def shadow_parameters(self, model):
        """临时换入影子参数（buffer 保持当前模型值），退出时逐位还原原参数。"""
        self.check_model(model)
        saved = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name not in self.shadow:
                    continue
                saved[name] = param.detach().clone()
                param.copy_(self.shadow[name])
        try:
            yield self
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in saved:
                        param.copy_(saved[name])

    # ------------------------------------------------------------------ 存取
    def state_dict(self):
        return {"decay": self.decay, "updates": int(self.updates),
                "init": INIT_SOURCE,
                "shadow": {name: value.detach().clone() for name, value in self.shadow.items()}}

    def load_state_dict(self, state, model=None):
        """恢复影子；给 model 时按模型参数的设备/精度放置并严格核对名字与形状。"""
        shadow = state["shadow"]
        if model is not None:
            expected = [name for name, param in model.named_parameters() if param.requires_grad]
            if sorted(shadow) != sorted(expected):
                raise ValueError(f"EMA 状态与模型的可训练参数集合不一致："
                                 f"状态 {sorted(shadow)[:4]}… 模型 {sorted(expected)[:4]}…")
            for name, param in model.named_parameters():
                if name not in shadow:
                    continue
                value = shadow[name]
                if tuple(value.shape) != tuple(param.shape):
                    raise ValueError(f"EMA 状态形状不一致：{name} "
                                     f"{tuple(value.shape)} vs {tuple(param.shape)}")
                self.shadow[name] = value.to(device=param.device, dtype=param.dtype)
        else:
            self.shadow = dict(shadow)
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
        if state.get("init") not in (None, INIT_SOURCE):
            raise ValueError(f"EMA 状态的初始化来源不是 {INIT_SOURCE}：{state.get('init')}")
        return self
