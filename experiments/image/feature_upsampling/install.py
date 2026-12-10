"""B8 图像特征上采样 的安装与接线（本目录自有）。

研究问题
--------
DITR 把 DINOv2 特征按投影赋到点上，但特征图分辨率远低于原图（patch=14）。B8 问的是：
**在赋值之前把特征图"超分"回更高分辨率，能不能减少投影误差？** 用哪种上采样？

七臂（唯一变量是上采样方式）：

    nearest / bilinear           无参数基线（对照：bilinear）
    anyup_linear                 RGB 引导的局部线性残差（亲和度门控）
    uplift_fast                  逐步 2× 局部精修（线性复杂度）
    jafar_rope                   2D 正弦旋转调制后的键
    rgb_guided_refine            纯 RGB 引导残差
    hard_region_hires            只在高频（硬）区域加细节

接线：mock 的图像编码器输出就是像素图本身；这里先把特征图按 ``scale`` 下采样成"低分辨率特征"，
再用所选方式上采样回原分辨率，然后照常做投影赋值与骨干前向。这样"上采样"真的在计算路径上。
"""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

try:  # 包方式
    from .image import ImageFeatureUpsampler
except ImportError:  # 脚本方式
    from image import ImageFeatureUpsampler


ARMS = ImageFeatureUpsampler.MODES


def install(model, api, arm, *, point_validity, scale=4):
    if arm not in ARMS:
        raise ValueError(f"未知臂：{arm}（可选 {ARMS}）")
    channels = model.backbone.img_enc.output_channels
    model.lab_upsampler = ImageFeatureUpsampler(channels, mode=arm, scale=scale)

    def forward(self, data):
        pixels = data["image_pixels"]              # mock：(1, V, C, H, W)
        views = pixels.shape[1]
        full = pixels[0]                           # (V, C, H, W)
        low = F.avg_pool2d(full, scale)            # 低分辨率特征：(V, C, H/scale, W/scale)
        rgb = F.interpolate(full[:, :3], size=(low.shape[-2] * scale, low.shape[-1] * scale),
                            mode="bilinear", align_corners=False)   # 假 RGB 引导（mock 无真实 RGB）
        maps = self.lab_upsampler(low, rgb)        # (V, C, H, W)
        batch = dict(data, image_pixels=maps.unsqueeze(0))

        inputs = dict(batch)
        inputs["image_feat"] = api.assign_image_feat(inputs, maps, data.get("patch", 1),
                                                     self.backbone.missing_feature_embedding)
        inputs["lab_image_valid"] = point_validity(batch, maps, data.get("patch", 1)).any(-1)
        features = api.run_point_backbone(self.backbone, api.Point, inputs).feat
        logits = self.seg_head(features)

        result = {"seg_logits": logits}
        targets = data["segment"].reshape(-1)
        result["loss"] = (self.criteria(logits, targets) if (targets >= 0).any()
                          else logits.float().sum() * 0)
        return result

    model.forward = MethodType(forward, model)
    return model
