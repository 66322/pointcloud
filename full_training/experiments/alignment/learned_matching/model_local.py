"""方法 A：**局部像素目标**（§5.2）。

    失准投影 uv_obs 位置取点特征 ──┐
    3×7 候选（间隔 14 px）位置的视觉特征 ──▶ 相关打分 ──softmax 权重──▶ 加权候选像素
                                            └──▶ ±7 px 细偏移（tanh 限幅）──▶ uv_pred
    同一份点描述子 ──▶ 拒绝头（图外点目标，0.1 倍 BCE）

* 「直接投影 = 零偏移对照」：候选网格中心对称（偏移和为 0），打分末层与细偏移末层零初始化，
  因此**初始化时**候选权重均匀、加权偏移为 0、``uv_pred == uv_obs``（smoke 核对，浮点容差内），
  evaluate 也把「不修正」单列成 ``input`` 基线行。末层零初始化是相对 §5.2「新层随机初始化」的
  已记录实现选择（起点 = 不修正，训练一步后即离开零点）；其余新层随机初始化。
* 监督：``Smooth L1(uv_pred − uv_ref)``，只在 ``ref_valid & obs_valid`` 的点上
  （名义参考在图内、且失准投影也在图内的点才有图可匹配）。
* 拒绝目标：**失准投影落到图外**的点（网络只看得到投影，看不到名义标定）。
* 帧级共同姿态：``q_pred`` 由「预测像素 + 观测深度」反投得到，交给 ``solve.robust_fit``
  与 B 完全相同的 Kabsch 求解器。
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

import data as datamod
import paths as pathmod
import solve
from features import FeatureExtractor, sample_at

NAME = "local"
TREATMENT = pathmod.TREATMENT["local"]


class LocalMatchingModel(nn.Module):
    """3×7 候选 + softmax 权重 + ±7 px 细偏移 + 拒绝头。"""

    def __init__(self, extractor=None, hidden=None, descriptor_width=64):
        super().__init__()
        hidden = int(hidden or pathmod.HIDDEN)
        self.hidden = hidden
        self.extractor = FeatureExtractor() if extractor is None else extractor
        self.descriptor = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                        nn.Linear(hidden, hidden), nn.GELU())
        self.reject = nn.Linear(hidden, 1)
        self.fine = nn.Sequential(nn.Linear(hidden + int(pathmod.CANDIDATE_ROWS)
                                            * int(pathmod.CANDIDATE_COLUMNS), descriptor_width),
                                  nn.GELU(), nn.Linear(descriptor_width, 2))
        self.register_buffer("offsets", torch.from_numpy(datamod.candidate_offsets()))
        # 三个输出末层零初始化：起点 = 直接投影（打分 0 → 权重均匀 → 加权偏移 0；细偏移 0；
        # 拒绝 logit 0）。其余新层随机初始化，训练一步后离开零点。
        for layer in (self.descriptor[-2], self.reject, self.fine[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    # ------------------------------------------------------------ 权重（冻结编码器不进权重文件）
    def trainable_names(self):
        """可训练参数名（冻结 DINOv2-L 的 300M 参数不在其中）。"""
        return tuple(name for name, parameter in self.named_parameters()
                     if parameter.requires_grad)

    def trainable_state_dict(self):
        """只含可训练参数的 state_dict；best/resume 都只存它（必须 clone，CPU 上 detach 共享存储）。"""
        names = set(self.trainable_names())
        return {name: value.detach().cpu().clone() for name, value in
                self.state_dict().items() if name in names}

    def load_trainable_state(self, state):
        """装回可训练参数；名字集合必须完全一致（不一致直接报错，不静默跳过）。"""
        names = set(self.trainable_names())
        missing, extra = names - set(state), set(state) - names
        if missing or extra:
            raise ValueError(f"权重与模型的可训练参数名不一致：缺 {sorted(missing)[:3]} "
                             f"多 {sorted(extra)[:3]}")
        self.load_state_dict({name: state[name] for name in names}, strict=False)

    def forward(self, inputs):
        """``inputs`` 只含失准投影/点云/RGB（不含任何名义量）。"""
        image_map = self.extractor.image_features(inputs["image"])
        geometry_map = self.extractor.geometry_features(inputs["raster"])
        image_feat, geometry_feat = self.extractor.point_features(
            image_map, geometry_map, inputs["uv_obs"])
        descriptor = self.descriptor(torch.cat((image_feat, geometry_feat), dim=-1))

        candidates = inputs["uv_obs"].unsqueeze(2) + self.offsets       # [B,N,K,2]
        batch, count, number, _ = candidates.shape
        candidate_feat = sample_at(image_map, candidates.reshape(batch, count * number, 2), None)
        candidate_feat = candidate_feat.reshape(batch, count, number, -1)
        logits = (candidate_feat * descriptor.unsqueeze(2)).sum(-1) / math.sqrt(self.hidden)
        weights = torch.softmax(logits, dim=-1)
        # 候选偏移的加权期望（相对当前投影取值，避免大像素坐标直接相加的数值损失；
        # 权重均匀时偏移和恰为 0 → 初始化等于不修正）
        offset = (weights.unsqueeze(-1) * self.offsets).sum(2)          # [B,N,2]
        fine = pathmod.FINE_RANGE_PX * torch.tanh(
            self.fine(torch.cat((descriptor, weights), dim=-1)))
        uv_pred = inputs["uv_obs"] + offset + fine
        reject_logit = self.reject(descriptor).squeeze(-1)
        q_pred = solve.unproject(uv_pred, inputs["q_obs"][..., 2], inputs["intrinsics"])
        return {"uv_pred": uv_pred, "q_pred": q_pred, "reject_logit": reject_logit,
                "weights": weights, "offset": offset, "fine": fine,
                "obs_valid": inputs["obs_valid"]}


def build(extractor=None, hidden=None):
    return LocalMatchingModel(extractor=extractor, hidden=hidden)


def loss(outputs, targets, count):
    """损失 = 像素 Smooth L1（参考点）+ 0.1 × 图外拒绝 BCE（全部点）。"""
    real = datamod.point_mask(count, targets["ref_valid"].shape[-1])
    supervised = real & targets["ref_valid"] & outputs["obs_valid"]
    difference = outputs["uv_pred"] - targets["uv_ref"]
    if bool(supervised.any()):
        pixel = F.smooth_l1_loss(difference[supervised],
                                 torch.zeros_like(difference[supervised]),
                                 beta=pathmod.SMOOTH_L1_BETA_PX, reduction="mean")
    else:
        pixel = outputs["uv_pred"].new_zeros(())
    if bool(real.any()):
        reject = F.binary_cross_entropy_with_logits(outputs["reject_logit"][real],
                                                    targets["reject_target"][real])
    else:
        reject = outputs["reject_logit"].new_zeros(())
    total = pixel + pathmod.REJECT_BCE_WEIGHT * reject
    return {"total": total, "pixel": float(pixel.detach()), "reject": float(reject.detach()),
            "points": int(real.sum()), "supervised": int(supervised.sum()),
            "reject_positive_rate": float((targets["reject_target"][real] > 0.5).float().mean())
            if bool(real.any()) else None}


def describe(model):
    return {"method": NAME, "treatment": TREATMENT,
            "candidate_rows": int(pathmod.CANDIDATE_ROWS),
            "candidate_columns": int(pathmod.CANDIDATE_COLUMNS),
            "candidate_stride_px": int(pathmod.CANDIDATE_STRIDE_PX),
            "fine_range_px": float(pathmod.FINE_RANGE_PX),
            "reject_bce_weight": float(pathmod.REJECT_BCE_WEIGHT),
            "search_window_px": list(datamod.search_window()),
            "loss": "Smooth L1(uv_pred, uv_ref) on ref_valid & obs_valid + "
                    "reject_bce_weight × BCE(reject_logit, ~obs_valid)",
            "trainable_parameters": int(sum(p.numel() for p in model.parameters()
                                            if p.requires_grad)),
            "features": model.extractor.describe()}
