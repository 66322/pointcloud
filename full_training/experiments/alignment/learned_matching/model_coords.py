"""方法 B：**相机坐标目标**（§5.2）。

    失准投影位置的点特征（视觉 + 稀疏深度/强度/掩码）──▶ MLP ──▶ 相机系三维坐标残差 Δq（米）
    q_pred = q_obs + Δq ──▶ 用**同一内参**重投影得 uv_pred
    帧级姿态：``solve.robust_fit`` 对**全部有效坐标**做刚体最小二乘 SVD（与 A 同一个求解器）。

* 监督：米制 ``Smooth L1(Δq − (q_nom − q_obs))``，只在正深度的真实点上（「全部有效坐标」）。
  于是 B 的监督也覆盖**名义参考在图外**的点（A 没有目标像素），这是两种问题形式本身的差异，
  README 与 summary 都写明。
* 没有拒绝头：§5.2 只把「图外点拒绝目标」分配给方法 A；B 的拒绝率记 ``null`` 并写明原因。
* 末层零初始化 → 初始化时 ``Δq = 0``，即「不修正」对照。
* 与 A 优先比较**最终像素误差**，再单列旋转/平移误差。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

import data as datamod
import paths as pathmod
import solve
from features import FeatureExtractor

NAME = "coords"
TREATMENT = pathmod.TREATMENT["coords"]


class CoordinateResidualModel(nn.Module):
    """相机系三维坐标残差头。"""

    def __init__(self, extractor=None, hidden=None):
        super().__init__()
        hidden = int(hidden or pathmod.HIDDEN)
        self.hidden = hidden
        self.extractor = FeatureExtractor() if extractor is None else extractor
        self.trunk = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                   nn.Linear(hidden, hidden), nn.GELU())
        self.residual = nn.Linear(hidden, 3)
        nn.init.zeros_(self.residual.weight)              # 起点 = 不修正
        nn.init.zeros_(self.residual.bias)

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
        hidden = self.trunk(torch.cat((image_feat, geometry_feat), dim=-1))
        delta = self.residual(hidden)                              # [B,N,3] 米
        q_pred = inputs["q_obs"] + delta
        uv_pred, _ = solve.project_points(q_pred, inputs["intrinsics"])
        return {"uv_pred": uv_pred, "q_pred": q_pred, "delta": delta,
                "reject_logit": None, "obs_valid": inputs["obs_valid"]}


def build(extractor=None, hidden=None):
    return CoordinateResidualModel(extractor=extractor, hidden=hidden)


def loss(outputs, targets, count):
    """损失 = 米制 Smooth L1（全部正深度点）。"""
    real = datamod.point_mask(count, targets["q_nom"].shape[-2])
    valid = real & (targets["q_nom"][..., 2] > 0)
    difference = outputs["q_pred"] - targets["q_nom"]
    if bool(valid.any()):
        coord = F.smooth_l1_loss(difference[valid], torch.zeros_like(difference[valid]),
                                 beta=pathmod.COORD_SMOOTH_L1_BETA_M, reduction="mean")
    else:
        coord = outputs["q_pred"].new_zeros(())
    unsupervised = int(real.sum()) - int(valid.sum())
    return {"total": coord, "coord": float(coord.detach()), "pixel": None, "reject": None,
            "points": int(real.sum()), "supervised": int(valid.sum()),
            "unsupervised_points": int(unsupervised), "reject_positive_rate": None}


def describe(model):
    return {"method": NAME, "treatment": TREATMENT,
            "loss": "Smooth L1(q_pred, q_nom) 米制，全部正深度点；末端 solve.robust_fit（Kabsch）",
            "reject_head": False,
            "trainable_parameters": int(sum(p.numel() for p in model.parameters()
                                            if p.requires_grad)),
            "features": model.extractor.describe()}
