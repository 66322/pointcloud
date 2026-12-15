"""冻结学生前向：h/z、前视合格投影掩码、DINOv2 块向量、同帧 1 m 邻域 h 均值。

本实验的边界（docs/EXPERIMENT_PROPOSALS.md §6.3）：

- 点学生**全程冻结、推理模式**，归一化统计也冻结；只训练新增的分类头。
- 取点模型 64 维解码特征 ``h`` 与原 16 类分数 ``z``；修正后不再池化、传播、归一化或回写点特征。
- 视觉侧只取冻结 DINOv2-L/14 的末层归一化 patch token（去掉特殊 token），27x48=1296 块。

冻结学生由两部分拼成，都是项目已有真实实现：

- 点算子与解码：DITR 壳 ``pointcept.models.point_transformer_v3.point_transformer_v3m1_image``
  （f66d1da）。前向按 ``experiments/point/local_structure_residual/real_model.py`` 的纯点
  ``lidar_only`` / ``point_only_unpool`` 口径（去掉图像注入，只留点特征跳连）。
- 权重：T0 为官方 Pointcept v1.5.1 训练出的纯点最佳权重。两壳网络规格一致（线性头 64→16，
  见 docs/PTV3_OFFICIAL_PARITY_AUDIT.md），但**加载时逐键严格校验**；键名、形状或非点分支多出
  参数一律报错退出，不回退到别的权重、不改用 mock。

T3 学生使用对齐视觉关系实验产出的原生纯点检查点。加载时同时核对组别和模型参数。
"""
import hashlib
from types import MethodType

import numpy as np
import torch
from torch import nn

API_MODULE = "pointcept.models.point_transformer_v3.point_transformer_v3m1_image"


def api_module():
    import importlib
    return importlib.import_module(API_MODULE)


def sha256_of(path, chunk_bytes=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_state(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return {name.removeprefix("module."): tensor
                        for name, tensor in value.items()}
        if all(isinstance(name, str) for name in checkpoint):
            return {name.removeprefix("module."): tensor for name, tensor in checkpoint.items()}
    raise ValueError("检查点里找不到 state_dict（不是可识别的权重文件）")


def is_image_parameter(name):
    return (name.startswith("backbone.img_enc.")
            or name.startswith("backbone.missing_feature")
            or ".proj_image_feat." in name
            or name.startswith("backbone.image_proj"))


def is_point_parameter(name):
    return name.startswith(("backbone.", "seg_head.")) and not is_image_parameter(name)


def load_point_state(model, weight, sha256=None, *, expected_treatment=None):
    """把纯点学生权重加载到 DITR 点算子壳；逐键校验，不符即报错。"""
    if sha256:
        digest = sha256_of(weight)
        if digest != sha256:
            raise ValueError(f"学生权重 SHA-256 不符：{weight} -> {digest}（期望 {sha256}）")
    try:
        checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(weight, map_location="cpu", weights_only=False)
    if expected_treatment is not None:
        treatment = (checkpoint.get("lab") or {}).get("treatment") if isinstance(checkpoint, dict) else None
        if treatment != expected_treatment:
            raise ValueError(f"学生权重组别不匹配：预期 {expected_treatment}，实际 {treatment!r}（{weight}）")
    state = _extract_state(checkpoint)
    target = model.state_dict()
    expected = {name: tuple(tensor.shape) for name, tensor in target.items()
                if is_point_parameter(name)}
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(target))
    mismatched = sorted(name for name in expected
                        if name in state and tuple(state[name].shape) != expected[name])
    if missing or unexpected or mismatched:
        raise ValueError(
            "学生权重与 DITR 点算子的键不一致，不能继续（不静默回退）："
            f"缺少 {missing[:6]}{'…' if len(missing) > 6 else ''}；"
            f"多出 {unexpected[:6]}{'…' if len(unexpected) > 6 else ''}；"
            f"形状不符 {mismatched[:6]}{'…' if len(mismatched) > 6 else ''}")
    merged = {name: (state[name] if name in expected else tensor)
              for name, tensor in target.items()}
    model.load_state_dict(merged, strict=True)
    return {"weight": str(weight), "point_parameters": len(expected),
            "sha256": sha256 or None, "epoch": (checkpoint.get("epoch")
                                                if isinstance(checkpoint, dict) else None)}


def point_only_unpool(self, point):
    """点云侧反池化：不做图像注入（冻结学生只有点分支）。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    coarse = self.proj(point)
    parent = self.proj_skip(parent)
    parent.feat = parent.feat + coarse.feat[inverse]
    return parent


def install_point_path(model, api):
    """把冻结学生的前向换成纯点路径，并返回 (h, z)；图像编码器保留给 V 头取块向量。"""
    backbone = model.backbone
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级解码注入，实际 {len(stages)}")
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)

    def frozen_forward(self, data):
        # 与 P1 的纯点前向同一调用方式：Point 直接吃 batch 字典（只取点字段）
        point = api.Point(data)
        point.serialization(order=backbone.order, shuffle_orders=backbone.shuffle_orders)
        point.sparsify()
        point = backbone.enc(backbone.embedding(point))
        if backbone.cls_mode:
            raise ValueError("冻结学生是分类模式（cls_mode=True），取不到逐点解码特征")
        point = backbone.dec(point)
        h = point.feat
        z = self.seg_head(h)
        return {"h": h, "z": z}

    model.forward = MethodType(frozen_forward, model)
    return model


def stay_eval(self, mode=True):
    """冻结模块不接受 ``train()`` 切换：推理模式贯穿训练与评测。"""
    return self


def freeze(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    for module in (model, model.backbone, model.backbone.img_enc, model.seg_head):
        module.train = MethodType(stay_eval, module)
    assert all(not parameter.requires_grad for parameter in model.parameters()), "学生仍有可训练参数"
    assert not model.training, "学生不在 eval() 模式"
    assert all(not module.training for module in model.modules()), "学生内部模块不在 eval() 模式"
    return model


def image_encoder_probe(model):
    """记录图像编码器首个参数的少量数值，供服务器核对是否加载了预训练权重。"""
    first = next(iter(model.backbone.img_enc.parameters()), None)
    if first is None:
        return None
    return {"shape": list(first.shape), "mean": float(first.float().mean()),
            "first_values": [round(float(value), 6) for value in first.flatten()[:8]],
            "note": "用于核对 DINOv2-L/14 是否真的加载了预训练权重（随机初始化时数值不同）"}


def build_student(cfg, api, weight, *, sha256=None, expected_treatment=None, feature_dims=64, classes=16):
    """构造 DITR 壳 → 严格加载纯点学生 → 纯点前向 → 冻结。"""
    from pointcept.models import build_model

    model = build_model(cfg.model)
    image_parameters = sum(parameter.numel()
                           for name, parameter in model.named_parameters()
                           if is_image_parameter(name))
    if image_parameters == 0:
        raise ValueError("模型没有可用的冻结图像编码器权重（img_enc 为空），V 头无法取块向量")
    installed = load_point_state(model, weight, sha256=sha256, expected_treatment=expected_treatment)
    install_point_path(model, api)
    freeze(model)
    installed["image_encoder_parameters"] = image_parameters
    installed["image_encoder_probe"] = image_encoder_probe(model)
    installed["feature_dims"] = feature_dims
    installed["classes"] = classes
    return model, installed


def front_tokens(model, api, data, *, token_hw=(27, 48), token_dims=1024, view=0):
    """冻结 DINOv2-L/14 的前视 patch token：[B, token_dims, H/14, W/14]（已去掉特殊 token）。"""
    maps, _, patch = api.get_image_feat(model.backbone.img_enc, data)
    if not torch.is_tensor(maps):
        raise ValueError(f"get_image_feat 返回的块向量不是张量：{type(maps)}")
    if maps.ndim != 5:
        raise ValueError(f"块向量维度应为 [B,V,C,h,w]，实际 {tuple(maps.shape)}")
    if maps.shape[1] <= view:
        raise ValueError(f"块向量只有 {maps.shape[1]} 路视角，取不到前视第 {view} 路")
    front = maps[:, view]
    if tuple(front.shape[1:]) != (token_dims, *token_hw):
        raise ValueError(f"前视块向量形状应为 [{token_dims},{token_hw[0]},{token_hw[1]}]，"
                         f"实际 {tuple(front.shape[1:])}（图像输入尺寸或编码器与协议不符）")
    return front, int(patch)


def token_at(front, uv, offsets, *, patch=14, token_hw=(27, 48)):
    """按目标分辨率像素坐标取块向量：``[B,1024,h,w]`` × ``[N,2]`` → ``[N,1024]``。"""
    height, width = token_hw
    uv = uv.reshape(-1, 2)
    output = front.new_zeros((len(uv), front.shape[1]))
    for index, (start, end) in enumerate(frame_slices(torch.as_tensor(offsets))):
        if end <= start:
            continue
        block = uv[start:end]
        columns = torch.clamp((block[:, 0] / patch).floor().long(), 0, width - 1)
        rows = torch.clamp((block[:, 1] / patch).floor().long(), 0, height - 1)
        output[start:end] = front[index][:, rows, columns].transpose(0, 1)
    return output


def image_batch(image, views=1):
    """把批内图像还原成 ``get_image_feat`` 需要的 ``[B,V,3,H,W]``。

    上游 ``collate_fn`` 沿第 0 维 ``cat`` 各样本的图像（每样本 ``[V,3,H,W]``），因此训练批里是
    ``[B*V,3,H,W]``：batch 6 时旧实现把 4 维当 ``[1,V,3,H,W]``，会在 ``rearrange("b cam c h w")``
    处报错（batch>1 的 V 头训练路径 bug，本次一并修掉）。本组固定前视，``V=1``。
    """
    if not torch.is_tensor(image):
        raise ValueError("图像没有被上游 Collect 转成张量，无法确认归一化口径")
    if not image.dtype.is_floating_point:
        raise ValueError(f"图像是整数张量 {image.dtype}，说明没有经过上游 ImageNormalize")
    views = int(views)
    if views < 1:
        raise ValueError(f"视角数必须 >= 1：{views}")
    if image.ndim == 3:
        return image.unsqueeze(0)
    if image.ndim == 4:
        if image.shape[0] % views:
            raise ValueError(f"图像批第 0 维 {image.shape[0]} 不是视角数 {views} 的整数倍")
        return image.reshape(-1, views, *image.shape[1:])
    if image.ndim == 5:
        if image.shape[1] != views:
            raise ValueError(f"图像批的视角维 {image.shape[1]} 与协议 {views} 不一致")
        return image
    raise ValueError(f"图像维度非法：{tuple(image.shape)}")


def frame_slices(offsets):
    """Pointcept 的 cumulative offset → 每帧 [start, end)。"""
    offsets = offsets.reshape(-1).long()
    starts = torch.cat((offsets.new_zeros(1), offsets[:-1]))
    return [(int(start), int(end)) for start, end in zip(starts.tolist(), offsets.tolist())]


def neighbor_mean(h, coord, offsets, *, radius=1.0, k=8):
    """同帧 1 m 内至多 k 个最近**其他**点的 h 均值；空邻域取 h 本身。

    逐帧用 scipy cKDTree 求精确近邻（确定性、不引入新依赖）；批内不跨帧。
    """
    from scipy.spatial import cKDTree

    if len(h) != len(coord):
        raise ValueError(f"h/coord 点数不一致：{len(h)} vs {len(coord)}")
    output = h.clone()
    for start, end in frame_slices(torch.as_tensor(offsets)):
        if end <= start:
            continue
        points = coord[start:end].detach().float().cpu().numpy().astype(np.float64)
        features = h[start:end]
        tree = cKDTree(points)
        distances, indices = tree.query(points, k=k + 1, distance_upper_bound=radius)
        if distances.ndim == 1:                      # 单点帧
            distances, indices = distances[:, None], indices[:, None]
        indices = np.where(np.isfinite(distances), indices, -1).astype(np.int64)
        rows = np.arange(len(points))[:, None]
        valid = (indices >= 0) & (indices < len(points)) & (indices != rows)
        order = np.argsort(np.where(valid, distances, np.inf), axis=1, kind="stable")
        indices = np.take_along_axis(indices, order, axis=1)
        valid = np.take_along_axis(valid, order, axis=1)
        selected = torch.from_numpy(np.where(valid, indices, 0)).to(features.device)
        weights = torch.from_numpy(valid.astype(np.float32)).to(features.device)
        counts = weights.sum(1, keepdim=True)
        gathered = features[selected] * weights.unsqueeze(-1)
        mean = gathered.sum(1) / counts.clamp_min(1.0)
        output[start:end] = torch.where(counts > 0, mean, features)
    return output
