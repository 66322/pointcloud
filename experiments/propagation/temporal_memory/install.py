"""B21 时序/空间记忆的安装与接线（本目录自有）。

接线方式：纯点骨干 → 逐点特征；把特征喂给记忆模块（同一场景内按时间顺序累积），
再用分割头出 logits。mock 里场景 token 固定、帧间位姿为单位阵，只用于验证链路。

臂（来自 ``memory.CausalTemporalMemory.MODES``）：
    single_frame    对照：不用历史
    ema_memory      指数滑动平均记忆
    temporal_attn   跨帧注意力记忆
    lact_4d_memory  4D 局部注意力记忆
"""
from types import MethodType

import torch
from torch import nn

from memory import CausalTemporalMemory

ARMS = CausalTemporalMemory.MODES


def point_only_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    point, parent = self.proj(point), self.proj_skip(parent)
    parent["feat"] = parent["feat"] + point["feat"][inverse]
    if self.traceable:
        parent["unpooling_parent"] = point
    return parent


def install(model, api, arm, *, point_validity=None):
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    backbone = model.backbone
    channels = model.seg_head.in_features
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级反池化，实际 {len(stages)}")
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)
    model.lab_memory = CausalTemporalMemory(channels, mode=arm)

    def forward(self, data):
        point = api.Point(coord=data["coord"], feat=data["feat"])
        for pool in self.backbone.enc:
            point = pool(point)
        for unpool in self.backbone.dec:
            point = unpool(point)
        features = point["feat"]
        n = len(features)
        # mock 没有真实帧间位姿：用单位阵代表"两帧同坐标"，只为验证读取链路
        pose = data.get("prev_to_curr")
        if pose is None:
            pose = torch.eye(4, dtype=features.dtype, device=features.device)
        features = self.lab_memory(features, data["coord"], data.get("scene_token", "mock_scene"),
                                   T_prev_to_curr=pose,
                                   write_quality=data.get("write_quality", torch.ones(n)),
                                   is_dynamic=data.get("is_dynamic"))
        # 模块缺陷兜底：lact_4d_memory 的 fast_w 跨步保留计算图，第二步 backward 会报
        # "backward through the graph a second time"。每步结束后把状态断开。
        state = getattr(self.lab_memory, "fast_w", None)
        if state is not None and state.requires_grad:
            self.lab_memory.fast_w = state.detach()
        logits = self.seg_head(features)
        out = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        out["loss"] = (self.criteria(logits, targets) if (targets >= 0).any()
                       else logits.float().sum() * 0)
        return out

    model.forward = MethodType(forward, model)
    return model
