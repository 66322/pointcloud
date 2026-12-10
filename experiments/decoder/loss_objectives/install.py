"""B24 长尾/小目标损失 的安装与接线（本目录自有）。

同一个骨干、同一份数据、同一种子，**唯一变量是损失函数**：

    ce                  标准交叉熵（对照）
    focal               Focal loss（gamma=2）
    small_object_boost  小目标类别权重 2 倍（bicycle/motorcycle/pedestrian/traffic_cone）
    boundary_weighted   边界点权重 ×2（用 semantic_boundary 判定）
    class_reweighted    逆频率类权重
    hard_ce             只取最难 1/4 点
    within_class_uniform / within_class_hard
                        每个类内保留等量点（随机 / 最难），类间频率保持

安装方式：保留骨干的前向，只替换损失计算 —— 这样两臂的 logits 完全同分布，
差异只能来自优化目标本身。
"""
from types import MethodType

import torch

try:  # 包方式
    from .objectives import LongTailSmallObjectLoss, semantic_boundary
except ImportError:  # 脚本方式'
    from objectives import LongTailSmallObjectLoss, semantic_boundary


ARMS = LongTailSmallObjectLoss.MODES


def install(model, api, arm, *, point_validity=None):
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    loss_fn = LongTailSmallObjectLoss(arm)
    base_forward = model.forward

    def forward(self, data):
        output = base_forward(data)
        logits = output["seg_logits"]
        targets = data["segment"].reshape(-1)
        boundary = semantic_boundary(data) if arm == "boundary_weighted" else None
        output["loss"] = loss_fn(logits, targets, boundary)
        return output

    model.forward = MethodType(forward, model)
    model.lab_loss = loss_fn
    return model
