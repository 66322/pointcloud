"""冻结学生前向：h/z、六路 DINOv2 块向量（第 12/18/24 层）、floor/双线性采样、1 m 邻域 h 均值。

边界（六路 FSC 包链；原单路 §6.3 口径的扩展）：

- 点学生**全程冻结、推理模式、fp32**，归一化统计也冻结；只训练新增的分类头。
  前向显式关闭 autocast；AMP 只作用于 ``CorrectionHead``。
- 取点模型 64 维解码特征 ``h`` 与原 16 类分数 ``z``；修正后不再池化、传播、归一化或回写特征。
- 视觉侧只取冻结 DINOv2-L/14 的空间 patch token（去特殊 token、vit.norm 归一化、fp32）：
  默认第 24 层即末层；可同时取第 12/18 层，按 ``layers`` 顺序沿通道拼接后再由训练集 PCA 降到 64。
- ``front_tokens`` 返回 ``[B,V,C,h,w]``（``C = token_dims × len(layers)``）；0-Cam 由调用方
  （evaluate/train）在合法掩码全空时不调用本函数——图像编码器与 DINO cache 都不会被触碰。
- ``token_at`` 支持 ``floor``（旧口径：``floor(uv/patch)``）与 ``bilinear``（像素中心对齐
  ``align_corners=False``、border padding；token 中心在 ``14k+6.5``）；多视角逐视角采样，绝不串视角。
"""
import hashlib
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

API_MODULE = "pointcept.models.point_transformer_v3.point_transformer_v3m1_image"
SUPPORTED_LAYERS = (12, 18, 24)
SAMPLINGS = ("floor", "bilinear")
DEFAULT_TOKEN_HW = (27, 48)
DEFAULT_TOKEN_DIMS = 1024
DEFAULT_PATCH = 14
TOKEN_CHUNK = 4096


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
        device_type = next(self.parameters()).device.type
        with torch.autocast(device_type=device_type, enabled=False):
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
        return {"h": h.float(), "z": z.float()}

    model.forward = MethodType(frozen_forward, model)
    return model


def stay_eval(self, mode=True):
    """冻结模块不接受 ``train()`` 切换：推理模式贯穿训练与评测。"""
    return self


def ensure_fp32(model):
    """冻结学生在任何情况下都以 fp32 权重/前向运行（AMP 不得作用到它）。"""
    model.float()
    for name, parameter in model.named_parameters():
        if parameter.is_floating_point() and parameter.dtype != torch.float32:
            raise ValueError(f"冻结点学生参数 {name} 不是 fp32：{parameter.dtype}")
    return model


def freeze(model):
    ensure_fp32(model)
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


class _SkippedImageEncoder(nn.Module):
    """0-Cam 物理跳过时的占位：不加载 DINOv2 预训练权重，纯点前向永远不会调用它。"""

    output_channels = DEFAULT_TOKEN_DIMS
    patch_size = DEFAULT_PATCH

    def forward(self, images):  # pragma: no cover - 物理跳过时不可达
        raise RuntimeError("0-Cam 物理跳过：图像编码器不应被调用")


def build_student(cfg, api, weight, *, sha256=None, expected_treatment=None, feature_dims=64,
                  classes=16, with_image_encoder=True):
    """构造 DITR 壳 → 严格加载纯点学生 → 纯点前向 → 冻结（fp32）。

    ``with_image_encoder=False`` 仅用于只评 0-Cam 的入口：用无参数占位替换 DINOv2 构造，
    不读取 HF/DINO cache；纯点路径不使用图像编码器，O/P 输出与完整模型逐位一致。
    """
    from pointcept.models import build_model

    original_dino = None
    try:
        if not with_image_encoder:
            original_dino = getattr(api, "DINOv2", None)
            if original_dino is not None:
                api.DINOv2 = _SkippedImageEncoder
        model = build_model(cfg.model)
    finally:
        if original_dino is not None:
            api.DINOv2 = original_dino
    image_parameters = sum(parameter.numel()
                           for name, parameter in model.named_parameters()
                           if is_image_parameter(name))
    if with_image_encoder and image_parameters == 0:
        raise ValueError("模型没有可用的冻结图像编码器权重（img_enc 为空），V 头无法取块向量")
    installed = load_point_state(model, weight, sha256=sha256, expected_treatment=expected_treatment)
    install_point_path(model, api)
    freeze(model)
    installed["image_encoder_parameters"] = image_parameters
    installed["image_encoder_probe"] = image_encoder_probe(model)
    installed["image_encoder"] = "DINOv2-L/14 fp32 frozen" if with_image_encoder else \
        "skipped (0-Cam physical skip; placeholder, no DINO cache)"
    installed["feature_dims"] = feature_dims
    installed["classes"] = classes
    return model, installed


def _validate_layers(layers):
    layers = tuple(int(value) for value in layers)
    if not layers:
        raise ValueError("layers 不能为空（支持第 12/18/24 层）")
    if len(set(layers)) != len(layers):
        raise ValueError(f"layers 有重复：{layers}")
    unknown = [value for value in layers if value not in SUPPORTED_LAYERS]
    if unknown:
        raise ValueError(f"只支持 DINOv2 第 {SUPPORTED_LAYERS} 层，实际 {layers}")
    return layers


def _encoder_vit(model):
    encoder = model.backbone.img_enc
    vit = getattr(encoder, "vit", None)
    if vit is None:
        raise ValueError("图像编码器没有 .vit 子模块（0-Cam 占位模型不应调用 DINO 特征提取）")
    return encoder, vit


def front_tokens(model, api, data, *, token_hw=DEFAULT_TOKEN_HW, token_dims=DEFAULT_TOKEN_DIMS,
                 layers=(24,), stats=None):
    """冻结 DINOv2 空间 token：``[B,V,C,h,w]``（fp32；多层的通道按 layers 顺序拼接）。

    ``data["image"]`` 必须是已经 ``frozen.image_batch`` 还原好的 ``[B,V,3,H,W]``；显式关闭
    autocast 并把输入/输出固定为 fp32。``stats`` 若给出则累加 ``image_encoder_calls`` /
    ``encoded_images``（评测输出用）；0-Cam 调用方应在掩码全空时直接跳过本函数。
    """
    layers = _validate_layers(layers)
    token_hw = tuple(int(value) for value in token_hw)
    token_dims = int(token_dims)
    image = data.get("image") if isinstance(data, dict) else None
    if not torch.is_tensor(image):
        raise ValueError("front_tokens 需要 data['image'] 张量")
    if image.ndim != 5 or image.shape[2] != 3:
        raise ValueError(f"front_tokens 期望 image [B,V,3,H,W]，实际 {tuple(image.shape)}；"
                         "先调用 frozen.image_batch")
    if not image.dtype.is_floating_point:
        raise ValueError(f"图像是整数张量 {image.dtype}，说明没有经过上游 ImageNormalize")
    encoder, vit = _encoder_vit(model)
    batch, views = int(image.shape[0]), int(image.shape[1])
    device = next(encoder.parameters()).device if any(True for _ in encoder.parameters()) else image.device
    image = image.to(device=device, dtype=torch.float32)
    if stats is not None:
        stats["image_encoder_calls"] = int(stats.get("image_encoder_calls", 0)) + 1
        stats["encoded_images"] = int(stats.get("encoded_images", 0)) + batch * views

    if layers == (24,):
        with torch.autocast(device_type=device.type, enabled=False), torch.no_grad():
            maps, _, patch = api.get_image_feat(encoder, {"image": image})
        if not torch.is_tensor(maps):
            raise ValueError(f"get_image_feat 返回的块向量不是张量：{type(maps)}")
        if maps.ndim != 5:
            raise ValueError(f"块向量维度应为 [B,V,C,h,w]，实际 {tuple(maps.shape)}")
        if tuple(maps.shape[:2]) != (batch, views) or \
                tuple(maps.shape[2:]) != (token_dims, token_hw[0], token_hw[1]):
            raise ValueError(f"末层块向量形状应为 [B={batch},V={views},C={token_dims},"
                             f"h={token_hw[0]},w={token_hw[1]}]，实际 {tuple(maps.shape)}"
                             "（图像输入尺寸或编码器与协议不符）")
        return maps.float(), int(patch)

    captured = {}
    handles = []
    blocks = getattr(vit, "blocks", None)
    if blocks is None:
        raise ValueError("编码器 vit 没有 blocks，无法提取中间层特征")
    for number in layers:
        if number == 24:
            continue
        index = number - 1
        if index < 0 or index >= len(blocks):
            raise ValueError(f"第 {number} 层超出 block 数 {len(blocks)}")
        handles.append(blocks[index].register_forward_hook(
            lambda module, inputs, output, number=number: captured.__setitem__(number, output)))
    try:
        with torch.autocast(device_type=device.type, enabled=False), torch.no_grad():
            maps, _, patch = api.get_image_feat(encoder, {"image": image})
    finally:
        for handle in handles:
            handle.remove()
    if not torch.is_tensor(maps) or maps.ndim != 5 or tuple(maps.shape[:2]) != (batch, views) \
            or tuple(maps.shape[2:]) != (token_dims, token_hw[0], token_hw[1]):
        raise ValueError(f"末层块向量形状不符：期望 [{batch},{views},{token_dims},{token_hw[0]},"
                         f"{token_hw[1]}]，实际 {tuple(maps.shape) if torch.is_tensor(maps) else type(maps)}")
    prefix = int(getattr(vit, "num_prefix_tokens", 1) or 1)
    norm = getattr(vit, "norm", None)
    features = {}
    for number in layers:
        if number == 24:
            features[number] = maps.float()
            continue
        tokens = captured.get(number)
        if tokens is None or not torch.is_tensor(tokens):
            raise RuntimeError(f"第 {number} 层没有抓到前向输出：编码器前向没有经过 blocks[{number - 1}]")
        if tokens.shape[0] != batch * views:
            raise ValueError(f"第 {number} 层 batch 不一致：{tokens.shape[0]} != {batch * views}")
        spatial = tokens[:, prefix:].float()
        expected_tokens = token_hw[0] * token_hw[1]
        if spatial.ndim != 3 or spatial.shape[1] != expected_tokens or spatial.shape[2] != token_dims:
            raise ValueError(f"第 {number} 层空间 token 形状 {tuple(spatial.shape)} 不符："
                             f"期望 [B*V,{expected_tokens},{token_dims}]")
        if isinstance(norm, nn.Module):
            with torch.no_grad():
                spatial = norm(spatial)
        spatial = spatial.reshape(batch * views, token_hw[0], token_hw[1], token_dims)
        features[number] = spatial.permute(0, 3, 1, 2).reshape(batch, views, token_dims,
                                                              token_hw[0], token_hw[1]).contiguous()
    combined = torch.cat([features[number] for number in layers], dim=2).float()
    return combined, int(patch)


def _sample_view_chunk(feature, block_uv, *, patch, token_hw, sampling):
    """单帧单视角：``feature [C,h,w]`` + ``block_uv [n,2]`` → ``[n,C]``（fp32）。"""
    channels, height, width = int(feature.shape[0]), int(feature.shape[1]), int(feature.shape[2])
    if len(block_uv) == 0:
        return feature.new_zeros((0, channels))
    block_uv = block_uv.float()
    if sampling == "floor":
        columns = torch.floor(block_uv[:, 0] / float(patch)).long().clamp(0, width - 1)
        rows = torch.floor(block_uv[:, 1] / float(patch)).long().clamp(0, height - 1)
        return feature[:, rows, columns].transpose(0, 1).contiguous()
    if sampling == "bilinear":
        input_h = float(token_hw[0] * patch)
        input_w = float(token_hw[1] * patch)
        norm_x = (block_uv[:, 0] + 0.5) / input_w * 2.0 - 1.0
        norm_y = (block_uv[:, 1] + 0.5) / input_h * 2.0 - 1.0
        grid = torch.stack((norm_x, norm_y), dim=-1).reshape(1, -1, 1, 2)
        sampled = F.grid_sample(feature.float().unsqueeze(0), grid, mode="bilinear",
                                padding_mode="border", align_corners=False)
        return sampled.squeeze(0).squeeze(-1).transpose(0, 1).contiguous()
    raise ValueError(f"未知 token 采样方式：{sampling}（可选 {SAMPLINGS}）")


def iter_token_chunks(front, uv, offsets, *, view, patch=DEFAULT_PATCH,
                      token_hw=DEFAULT_TOKEN_HW, sampling="floor", chunk=TOKEN_CHUNK):
    """逐帧/逐块产出 ``(start, end, tokens [end-start, C])`` 用于单视角内存受限累加。"""
    if sampling not in SAMPLINGS:
        raise ValueError(f"未知 token 采样方式：{sampling}（可选 {SAMPLINGS}）")
    if front.ndim != 5:
        raise ValueError(f"front 应为 [B,V,C,h,w]，实际 {tuple(front.shape)}")
    if uv.ndim == 2:
        uv = uv[:, None, :]
    if uv.ndim != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv 应为 [N,V,2]，实际 {tuple(uv.shape)}")
    if uv.shape[1] != front.shape[1]:
        raise ValueError(f"uv 视角数 {uv.shape[1]} 与块向量视角数 {front.shape[1]} 不一致")
    count = uv.shape[0]
    if front.shape[0] != len(offsets):
        raise ValueError(f"front 批大小 {front.shape[0]} 与 offset 数 {len(offsets)} 不一致")
    if int(torch.as_tensor(offsets).reshape(-1)[-1]) != count:
        raise ValueError(f"offset 末项应等于点数 {count}")
    view = int(view)
    if view < 0 or view >= front.shape[1]:
        raise ValueError(f"视角 {view} 超出块向量视角数 {front.shape[1]}")
    step = max(1, int(chunk))
    for frame, (start, end) in enumerate(frame_slices(torch.as_tensor(offsets))):
        feature = front[frame, view].float()
        for left in range(start, end, step):
            right = min(left + step, end)
            tokens = _sample_view_chunk(feature, uv[left:right, view], patch=patch,
                                        token_hw=token_hw, sampling=sampling)
            yield left, right, tokens


def token_at(front, uv, offsets, *, patch=DEFAULT_PATCH, token_hw=DEFAULT_TOKEN_HW,
             sampling="floor", view=None, chunk=TOKEN_CHUNK):
    """按目标分辨率像素坐标取块向量。

    - ``front [B,V,C,h,w]``，``uv [N,V,2]``，``offsets`` 为 Pointcept 累积帧边界。
    - ``view=None``：返回 ``[N,V,C]``（多视角全量；调用方自行按合法视角掩码聚合，切勿直接
      跨视角求平均）；``view=k``：返回第 k 视角 ``[N,C]``，供 ``heads.aux_v`` 逐视角累加。
    - ``sampling``：``floor``（旧口径）或 ``bilinear``（像素中心连续插值）。
    """
    if sampling not in SAMPLINGS:
        raise ValueError(f"未知 token 采样方式：{sampling}（可选 {SAMPLINGS}）")
    if front.ndim == 4:
        front = front.unsqueeze(0)
    if uv.ndim == 2:
        uv = uv[:, None, :]
    if front.ndim != 5 or uv.ndim != 3 or uv.shape[-1] != 2:
        raise ValueError(f"期望 front [B,V,C,h,w] / uv [N,V,2]，实际 {tuple(front.shape)} / {tuple(uv.shape)}")
    if uv.shape[1] != front.shape[1]:
        raise ValueError(f"uv 视角数 {uv.shape[1]} 与块向量视角数 {front.shape[1]} 不一致")
    offsets = torch.as_tensor(offsets).reshape(-1)
    count = uv.shape[0]
    if int(offsets[-1]) != count:
        raise ValueError(f"offset 末项 {int(offsets[-1])} 不等于点数 {count}")
    single = view is not None
    if single:
        view = int(view)
        if view < 0 or view >= front.shape[1]:
            raise ValueError(f"视角 {view} 超出块向量视角数 {front.shape[1]}")
        views_to_take = [view]
    else:
        views_to_take = list(range(front.shape[1]))
    channels = int(front.shape[2])
    output = front.new_zeros((count, len(views_to_take), channels), dtype=torch.float32)
    for position, view_index in enumerate(views_to_take):
        for start, end, tokens in iter_token_chunks(
                front, uv, offsets, view=view_index, patch=patch, token_hw=token_hw,
                sampling=sampling, chunk=chunk):
            output[start:end, position] = tokens
    if single:
        return output[:, 0]
    return output


def image_batch(image, views=1):
    """把批内图像还原成 ``get_image_feat`` 需要的 ``[B,V,3,H,W]``。

    上游训练 collate 后图像可能是 ``[B*V,3,H,W]``，也可能是 ``[B,V,3,H,W]``；评测片段里是
    ``[1,V,3,H,W]``。``views`` 必须等于协议活动相机数（六路为 6，旧单路为 1）。
    """
    if not torch.is_tensor(image):
        raise ValueError("图像没有被上游 Collect 转成张量，无法确认归一化口径")
    if not image.dtype.is_floating_point:
        raise ValueError(f"图像是整数张量 {image.dtype}，说明没有经过上游 ImageNormalize")
    views = int(views)
    if views < 1:
        raise ValueError(f"视角数必须 >= 1：{views}")
    if image.ndim == 3:
        return image.unsqueeze(0).unsqueeze(0)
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
    """同帧 1 m 内至多 k 个最近**其他**点的 h 均值；空邻域取 h 本身。"""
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
