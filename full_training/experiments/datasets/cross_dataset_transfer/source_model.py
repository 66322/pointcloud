"""源模型严格加载与纯点前向：nuScenes 训练/选模后的 PTv3 纯点权重装进 DITR 点算子壳。

做法沿用 ``experiments/fusion/frozen_student_correction/frozen.py``（同一套 DITR f66d1da 壳）：

- 图像编码器只建结构、不加载任何预训练权重、**完全不参与前向**；纯点权重逐键严格校验，
  缺键、多键或形状不符一律报错退出，不回退到别的权重，也不改用随机初始化继续跑。
- 冻结：``eval()`` + 全程 ``no_grad``，归一化统计随权重固定；目标库不调阈值、PCA、BN、权重。
- 前向口径：每批 1 帧、单帧、原始点一次（``test_cfg.aug_transform=[[]]``，不含 TTA）。
  测试期分片只是显存手段：片段概率按 ``index`` 累加、按总质量归一化，再按 ``inverse``
  还原原始点，与原项目评测入口一致。

测试期变换（CenterShift / GridSample / Collect 的具体参数）**直接取源配置**
``paths["config"]``，不在这里重写预处理；只把 Image* 变换与 image* 键剔除（纯点）。
"""
import hashlib
import importlib
from types import MethodType

import numpy as np
import torch
from torch import nn

API_MODULE = "pointcept.models.point_transformer_v3.point_transformer_v3m1_image"
# Collect.feat_keys 里允许出现的强度键名；源配置用哪个就用哪个，不猜。
FEATURE_KEYS = ("strength", "color", "intensity")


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


def load_point_state(model, weight, sha256=None):
    """把纯点源权重加载到 DITR 点算子壳；逐键校验，不符即报错（不静默回退）。"""
    if sha256:
        digest = sha256_of(weight)
        if digest != sha256:
            raise ValueError(
                f"源权重 SHA-256 不符：{weight} -> {digest}（期望 {sha256}）。"
                "如果确认这是同一权重的新副本，改 transfer.json 的 source.weight_sha256；"
                "不要跳过校验直接评测")
    try:
        checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    except Exception:
        checkpoint = torch.load(weight, map_location="cpu", weights_only=False)
    state = _extract_state(checkpoint)
    target = model.state_dict()
    expected = {name: tuple(tensor.shape) for name, tensor in target.items()
                if is_point_parameter(name)}
    if not expected:
        raise ValueError("壳里没有点名参数，配置可能不是 DITR 图像壳（检查 paths.config）")
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(target))
    mismatched = sorted(name for name in expected
                        if name in state and tuple(state[name].shape) != expected[name])
    if missing or unexpected or mismatched:
        raise ValueError(
            "源权重与 DITR 点算子的键不一致，不能继续（不静默回退）："
            f"缺少 {len(missing)} 个 {missing[:6]}{'…' if len(missing) > 6 else ''}；"
            f"多出 {len(unexpected)} 个 {unexpected[:6]}{'…' if len(unexpected) > 6 else ''}；"
            f"形状不符 {len(mismatched)} 个 {mismatched[:6]}{'…' if len(mismatched) > 6 else ''}")
    merged = {name: (state[name] if name in expected else tensor)
              for name, tensor in target.items()}
    model.load_state_dict(merged, strict=True)
    return {"weight": str(weight), "point_parameters": len(expected),
            "point_tensors": int(sum(int(t.numel()) for name, t in state.items()
                                     if name in expected)),
            "sha256": sha256 or None,
            "epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None}


def point_only_unpool(self, point):
    """点云侧反池化：不做图像注入（本次只用点分支）。"""
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    coarse = self.proj(point)
    parent = self.proj_skip(parent)
    parent.feat = parent.feat + coarse.feat[inverse]
    return parent


def install_point_path(model, api):
    """把前向换成纯点路径；图像编码器留在结构里但不被调用。"""
    backbone = model.backbone
    stages = [layer for layer in backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(stages) != 4:
        raise ValueError(f"期望 4 级解码注入，实际 {len(stages)}（配置不是 DITR 图像壳？）")
    for layer in stages:
        layer.proj_image_feat = nn.Identity()
        layer.forward = MethodType(point_only_unpool, layer)

    def point_forward(self, data):
        point = api.Point(data)
        point.serialization(order=backbone.order, shuffle_orders=backbone.shuffle_orders)
        point.sparsify()
        point = backbone.enc(backbone.embedding(point))
        if backbone.cls_mode:
            raise ValueError("源模型是分类模式，取不到逐点分数")
        point = backbone.dec(point)
        return {"seg_logits": self.seg_head(point.feat)}

    model.forward = MethodType(point_forward, model)
    return model


def freeze(model):
    """冻结：参数不可训练、全程 eval()，训练态切换无效。"""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()

    def stay_eval(self, mode=True):
        return self

    for module in (model, model.backbone, model.backbone.img_enc, model.seg_head):
        module.train = MethodType(stay_eval, module)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("源模型仍有可训练参数")
    if any(module.training for module in model.modules()):
        raise ValueError("源模型内部模块不在 eval() 模式")
    return model


def point_only(split):
    """关闭图像输入：剔除 Image* 变换与 Collect/GridSample 里的 image* 键。

    与 ``experiments/point/local_structure_residual/pipeline.py::configure_point_only``
    同一机制（本方案独立目录，按规范允许合理重复）。
    """
    split["with_images"] = False
    split["transform"] = [step for step in split["transform"]
                          if not step["type"].startswith("Image")]
    test = split["test_cfg"]
    test["post_transform"] = [step for step in test["post_transform"]
                              if not step["type"].startswith("Image")]
    transforms = [*split["transform"], test["voxelize"], *test["post_transform"]]
    for step in transforms:
        if step["type"] in {"GridSample", "Voxelize", "Collect"}:
            keys = step.get("keys")
            if keys:
                step["keys"] = tuple(key for key in keys if not key.startswith("image"))
    return split


def check_feature_channel(low, high):
    """核对送入网络的第 4 通道：两库强度都必须换算到源域 [0,1]，不得二次除 255。"""
    if low < -1e-5 or high > 1.0 + 1e-5:
        raise ValueError(f"强度通道实测 [{low:.6g}, {high:.6g}] 超出 [0,1]："
                         "目标库强度没有按 transfer.json 的规则换算到源域量纲")
    if high < 0.02:
        raise ValueError(f"强度通道实测最大只有 {high:.6g}：疑似在已归一化的强度上又除了一次 255"
                         "（§9 明确禁止），先核实读取规则再评测")
    return {"min": float(low), "max": float(high)}


def feature_key(split):
    """从源配置的测试期 Collect 里取出强度通道键名与需要的数据键。"""
    collects = [step for step in split["test_cfg"]["post_transform"]
                if step["type"] == "Collect"]
    if len(collects) != 1:
        raise ValueError(f"测试期 post_transform 应恰好有一个 Collect，实际 {len(collects)}")
    collect = collects[0]
    feats = tuple(collect.get("feat_keys") or ())
    keys = tuple(collect.get("keys") or ())
    if "coord" not in feats:
        raise ValueError(f"Collect.feat_keys 不含 coord：{feats}")
    intensity = [key for key in feats if key in FEATURE_KEYS]
    if len(intensity) != 1:
        raise ValueError(f"Collect.feat_keys 需要恰好一个强度键 {FEATURE_KEYS}，实际 {feats}")
    if len(feats) != 2:
        raise ValueError(f"源模型是四通道纯点输入（XYZ+强度），Collect.feat_keys 应为两项，实际 {feats}")
    return intensity[0], keys, feats


def build(paths, transfer, output, device):
    """建 DITR 壳 → 严格加载纯点源权重 → 纯点前向 → 冻结。源配置核不上就报错。"""
    import timm
    from pointcept.engines.defaults import default_config_parser, default_setup
    from pointcept.models import build_model

    from pointcloud_lab.model_init import checkpoint_only_dino_init
    from pointcloud_lab.metrics import CLASS_NAMES

    seed = int(transfer["seed"])
    cfg = default_config_parser(paths["config"], {
        "save_path": str(output), "weight": None, "resume": False, "seed": seed,
        "wandb_project": None, "evaluate": True,
        "epoch": 1, "eval_epoch": 1, "batch_size": 1, "num_worker": 0,
    })
    point_only(cfg.data.test)
    cfg.data.test.test_cfg.aug_transform = [[]]
    feat_key, collect_keys, feat_keys = feature_key(cfg.data.test)
    cfg.hooks = []          # 评测不装训练期的 CheckpointLoader / PreciseEvaluator
    cfg = default_setup(cfg)

    classes = transfer["source"]["classes"]
    try:
        configured_classes = int(cfg.data.num_classes)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("源配置缺少 data.num_classes，无法确认源类空间") from error
    if configured_classes != classes:
        raise ValueError(f"源配置是 {configured_classes} 类，transfer.json 登记 {classes} 类")
    try:
        names = tuple(cfg.data.names)
    except (AttributeError, KeyError):
        names = None
    if names is not None and names != tuple(CLASS_NAMES):
        raise ValueError(f"源配置类名与 pointcloud_lab.metrics.CLASS_NAMES 不一致：{names}")
    try:
        in_channels = int(cfg.model.backbone["in_channels"])
    except (KeyError, TypeError) as error:
        raise ValueError("源配置缺少 model.backbone.in_channels") from error
    if in_channels != 4:
        raise ValueError(f"源模型输入通道应为 4（XYZ+强度），实际 {in_channels}")

    with checkpoint_only_dino_init(timm):
        model = build_model(cfg.model)
    api = importlib.import_module(API_MODULE)
    weight_key = transfer["source"]["weight_path_key"]
    if weight_key not in paths:
        raise ValueError(f"paths 里没有源权重键 {weight_key}（transfer.json#source.weight_path_key）")
    installed = load_point_state(model, paths[weight_key],
                                 sha256=transfer["source"].get("weight_sha256"))
    install_point_path(model, api)
    freeze(model)
    image_parameters = sum(parameter.numel() for name, parameter in model.named_parameters()
                           if is_image_parameter(name))
    if image_parameters == 0:
        raise ValueError("壳里没有图像编码器参数，paths.config 可能不是 DITR 图像壳配置")
    model.to(device)
    record = {
        **installed,
        "shell": API_MODULE,
        "config": str(paths["config"]),
        "classes": classes,
        "class_names": list(names) if names is not None else None,
        "in_channels": in_channels,
        "feature_key": feat_key,
        "collect_keys": list(collect_keys),
        "collect_feat_keys": list(feat_keys),
        "test_aug_count": len(cfg.data.test.test_cfg.aug_transform),
        "image_encoder_parameters": int(image_parameters),
        "image_encoder_used": False,
        "note": "图像编码器只建结构、不加载、不参与前向；纯点权重逐键严格校验后才评测",
    }
    return model, api, cfg, feat_key, record


def dataset(cfg, handles, read, feat_key, root):
    """把目标库的原始帧喂进源配置的测试期变换（GridSample/Collect 参数原样来自源配置）。"""
    from pointcept.datasets.defaults import DefaultDataset

    names = list(handles)

    class TransferDataset(DefaultDataset):
        def get_data_list(self):
            return names

        def get_data_name(self, index):
            return str(names[index % len(names)])

        def get_data(self, index):
            frame = read(names[index % len(names)])
            return {"name": frame["name"],
                    "coord": frame["coord"].copy(),
                    "segment": frame["native"].copy(),
                    feat_key: frame["strength"].copy()}

    return TransferDataset(split="val", data_root=str(root), test_mode=True,
                           transform=cfg.data.test["transform"],
                           test_cfg=cfg.data.test["test_cfg"], ignore_index=-1)


def predict(model, frame, device, classes=16, probe=None):
    """单帧一次前向：片段 softmax 按 index 累加 → 质量归一化 → inverse 还原原始点 argmax。

    ``probe`` 传入空字典时，顺带核对进入网络的强度通道实测范围：本方案两库强度都已按源域口径
    归一到 [0,1]，如果这一列最大只有千分之几，说明在已归一化的强度上又除了一次 255。
    """
    from pointcept.datasets.utils import collate_fn

    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"测试帧缺少 fragment_list：{frame.get('name')}")
    labels = frame.get("origin_segment", frame.get("segment"))
    if labels is None:
        raise ValueError(f"测试帧没有真值，无法核对点数：{frame.get('name')}")
    points = int(len(labels))
    probabilities = torch.zeros((points, classes), dtype=torch.float32, device=device)
    with torch.no_grad():
        for fragment in fragments:
            batch = collate_fn([fragment])
            if probe is not None and probe.get("max") is None and "feat" in batch:
                column = batch["feat"][:, 3].float()
                probe.update(check_feature_channel(float(column.min()), float(column.max())),
                             points=int(len(column)),
                             source="送入源模型的第 4 通道（强度）")
            data = {key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor)
                          else value) for key, value in batch.items()}
            logits = model(data)["seg_logits"]
            if logits.ndim != 2 or logits.shape[-1] != classes:
                raise ValueError(f"源模型输出形状 {tuple(logits.shape)} 与 {classes} 类不符")
            if logits.shape[0] != len(data["index"]):
                raise ValueError("片段输出点数与 index 长度不一致")
            probabilities.index_add_(0, data["index"].long(), logits.float().softmax(-1))
        mass = probabilities.sum(-1, keepdim=True)
        if not bool(mass.gt(0).all()):
            raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
        probabilities = probabilities / mass
    inverse = frame.get("inverse")
    if inverse is not None:
        inverse = torch.as_tensor(np.asarray(inverse).reshape(-1), dtype=torch.long,
                                  device=device)
        if (inverse < 0).any() or (inverse >= len(probabilities)).any():
            raise ValueError(f"原始点 inverse 映射非法：{frame.get('name')}")
        probabilities = probabilities[inverse]
    if len(probabilities) != points:
        raise ValueError(f"还原后点数 {len(probabilities)} 与真值 {points} 不一致"
                         f"（测试期是否丢了 inverse？）：{frame.get('name')}")
    return probabilities.argmax(-1).cpu().numpy().astype(np.int64)
