"""U 组：用父子关系恢复同格细节 —— 只替换 20→10、10→5 两级解码（PTv3 纯点底座）。

依据 `docs/EXPERIMENT_PROPOSALS.md` §3.3：**不改编码器参数、不改向下的最大池化与原通道数**，
只在 20→10 cm、10→5 cm 两次上采样恢复时，用真实父子索引构造子点输入，经共享小网络与逐通道
sigmoid 门控给出细节残差，加到原上采样结果上：

    输出 = 原上采样结果 + gate(父语义, 子特征) * detail(子点输入)

子点输入（同一父格、同一原帧内分组）四项：

1. `自身 − 组内均值特征`；
2. `(坐标 − 组内质心) / 该层细网格大小`；
3. `相对量程差`：子点量程（‖xyz‖）减组内量程均值，单位 m；
4. `log(支持数)`：组内子点数（≥1）的自然对数。

父格标签不参与前向：`ChildDetailHead.forward` 只接收特征、坐标、offset 与索引。

**真实父子索引来源**：直接读上游 `SerializedUnpooling` 自己用的 `pooling_parent`（细层/子点，
保留池化前的 `feat`、`coord`、`offset`）与 `pooling_inverse`（子点 → 父格）。取不到时抛
`RuntimeError` 并指明缺哪个字段，**不猜字段名、不造索引**。本文件不重新实现上游上采样：
`ParentChildUnpool` 先调用上游原 `forward`（`proj` + `proj_skip` + `feat[inverse]` 广播），
再加残差，因此“零初始化 = 与原模型逐位相同”由构造保证。

Mix3D 时按 unmix3d_offset 与池化逆映射还原原帧。已混合的子格不再追加细节残差。

记录（每轮写 `decoder_stats.jsonl`）：每层父格数、子点数、单子点父格数与比例、
残差范数均值、门控均值。
"""
from types import SimpleNamespace

import torch
from torch import nn

TREATMENT = "parent_child_decoder"
HIDDEN = 32
DEFAULT_BASE_GRID = 0.05          # 输入网格 5 cm（§2.2），每池化一级 ×2
# PTv3 解码顺序为 80→40、40→20、20→10、10→5；§3.3 只改后两级
DEFAULT_UNPOOL_INDICES = (2, 3)
CHILD_INPUT_EXTRA = 5             # 坐标 3 维 + 量程差 1 + log 支持数 1


# ------------------------------------------------------------------ 工具
def frame_index(offset, count):
    """累计边界 `offset` → 每点所属帧号（Mix3D 拼接后按原帧分组用）。"""
    offset = torch.as_tensor(offset).reshape(-1).long()
    if offset.numel() == 0:
        raise RuntimeError("offset 为空，无法按原帧分组")
    sizes = torch.diff(offset, prepend=offset.new_zeros(1))
    if int(sizes.sum()) != int(count):
        raise RuntimeError(f"offset 末尾 {int(offset[-1])} 与点数 {int(count)} 不一致，"
                           "无法把子点按原帧分组（Mix3D 后 offset 必须覆盖整批点）")
    frames = torch.arange(len(offset), device=offset.device)
    return torch.repeat_interleave(frames, sizes, output_size=int(count))


def _field(point, key, where):
    """取上游 Point 字段；缺失时报错并说明缺什么（不猜等价字段）。"""
    try:
        value = point[key]
    except (KeyError, TypeError):
        raise RuntimeError(
            f"{where}：上游 Point 缺少 `{key}` 字段，无法构造真实父子关系。"
            "本实验要求上游 `SerializedPooling` 保存 `pooling_parent`（细层池化前点）与 "
            "`pooling_inverse`（子点→父格），并由上游 `SerializedUnpooling` 原样持有；"
            "请先核对上游实现（若上游用 `traceable` 之类的开关控制是否保留父子索引，需要在"
            "构建模型时打开，本实现不擅自改上游 flag）；不要用猜测的字段名代替") from None
    return value


def _group_mean(values, group_index, counts):
    total = values.new_zeros((len(counts),) + tuple(values.shape[1:]))
    total = total.index_add_(0, group_index, values)
    return total / counts.to(values.dtype).reshape((-1,) + (1,) * (values.dim() - 1))


def child_groups(child_offset, inverse, child_count, frames=None):
    """把子点按（原帧, 父格）分组；返回 (组号, 每组子点数, 每子点的支持数, 父格数)。

    组号连续（`torch.unique` 排序后的逆索引），父格数取 `inverse.max()+1`（上游池化给出）。
    """
    inverse = inverse.reshape(-1).long()
    if inverse.numel() != int(child_count):
        raise RuntimeError(f"pooling_inverse 长度 {inverse.numel()} 与子点数 {int(child_count)} 不一致")
    if inverse.numel() == 0:
        raise RuntimeError("本层没有子点，无法构造父子关系")
    if int(inverse.min()) < 0:
        raise RuntimeError("pooling_inverse 出现负索引")
    num_parent = int(inverse.max()) + 1
    if frames is None:
        frames = frame_index(child_offset, inverse.numel())
    else:
        # 无法拆回单帧的格单独成组，已有的单子点规则会屏蔽残差。
        frames = torch.where(frames < 0, -1 - torch.arange(len(frames), device=frames.device), frames)
    key = frames * num_parent + inverse
    _, group_index, counts = torch.unique(key, return_inverse=True, return_counts=True)
    support = counts[group_index]
    return group_index, counts, support, num_parent


def geometry_inputs(child_feat, child_coord, child_offset, inverse, grid_size, frames=None):
    """§3.3 的四项子点输入；返回 (输入 N×C+5, 每子点支持数 N, 每组子点数 G)。"""
    grid_size = float(grid_size)
    if grid_size <= 0:
        raise ValueError(f"网格大小必须为正：{grid_size}")
    if child_coord is None:
        raise RuntimeError("缺少子点坐标 coord，无法计算质心与量程差")
    dtype = child_feat.dtype
    coord = child_coord.to(dtype=torch.float32)
    if coord.shape[0] != child_feat.shape[0]:
        raise RuntimeError(f"子点 coord 行数 {coord.shape[0]} 与 feat 行数 {child_feat.shape[0]} 不一致")
    group_index, counts, support, _ = child_groups(child_offset, inverse, len(child_feat), frames)
    feat_mean = _group_mean(child_feat, group_index, counts)
    centroid = _group_mean(coord, group_index, counts)
    ranges = coord.norm(dim=-1, keepdim=True)
    range_mean = _group_mean(ranges, group_index, counts)
    position = (coord - centroid[group_index]) / grid_size
    features = torch.cat((
        child_feat - feat_mean[group_index],
        position.to(dtype),
        (ranges - range_mean[group_index]).to(dtype),
        torch.log(support.to(dtype)).unsqueeze(-1),
    ), dim=-1)
    return features, support, counts


def head_parameter_count(child_channels, out_channels, hidden=HIDDEN):
    """`ChildDetailHead` 的参数量（与构造一致，供记录与 smoke 交叉核对）。"""
    trunk = (child_channels + CHILD_INPUT_EXTRA + 1) * hidden
    detail = (hidden + 1) * out_channels
    gate = (hidden + out_channels + 1) * out_channels
    return trunk + detail + gate


# ------------------------------------------------------------------ 小网络
class ChildDetailHead(nn.Module):
    """共享小网络（隐藏宽度 32，GELU）→ 细节残差 + 逐通道 sigmoid 门控。

    末层（细节投影）零初始化，训练开始时残差恒为 0；只有一个子点的父格里残差显式置零。
    """

    def __init__(self, child_channels, out_channels, grid_size, hidden=HIDDEN):
        super().__init__()
        self.child_channels = int(child_channels)
        self.out_channels = int(out_channels)
        self.grid_size = float(grid_size)
        self.trunk = nn.Sequential(
            nn.Linear(self.child_channels + CHILD_INPUT_EXTRA, hidden), nn.GELU())
        self.detail = nn.Linear(hidden, self.out_channels)
        self.gate = nn.Linear(hidden + self.out_channels, self.out_channels)
        nn.init.zeros_(self.detail.weight)
        nn.init.zeros_(self.detail.bias)
        nn.init.zeros_(self.gate.bias)
        self.reset_stats()

    def reset_stats(self):
        self.stats = {"forwards": 0, "parents": 0.0, "children": 0.0,
                      "single_child_parents": 0.0, "residual_norm_sum": 0.0,
                      "gate_sum": 0.0, "gate_elements": 0.0}

    def forward(self, child_feat, child_coord, child_offset, inverse, parent_feat,
                return_gate=False, frames=None):
        """child_* 为细层（池化前）数据；parent_feat 为原上采样结果在该子点上的值。

        `return_gate=True` 只在 smoke 里用于检查门控取值范围，训练/评测路径不返回。
        """
        if child_feat.shape[-1] != self.child_channels:
            raise RuntimeError(f"子特征通道 {child_feat.shape[-1]} 与构造值 {self.child_channels} 不一致")
        features, support, counts = geometry_inputs(
            child_feat, child_coord, child_offset, inverse, self.grid_size, frames)
        # 小网络强制 float32：几何输入是 cm 级小量，bf16/fp16 的尾数不足以保住量程差与质心偏移
        with torch.autocast(child_feat.device.type, enabled=False):
            hidden = self.trunk(features.float())
            detail = self.detail(hidden)
            gate = torch.sigmoid(self.gate(torch.cat((hidden, parent_feat.float()), dim=-1)))
        residual = gate * detail
        single = (support <= 1).unsqueeze(-1)
        residual = residual.masked_fill(single, 0)
        self._record(residual, gate, support, counts)
        return (residual, gate) if return_gate else residual

    def _record(self, residual, gate, support, counts):
        with torch.no_grad():
            stats = self.stats
            stats["forwards"] += 1
            stats["children"] += float(support.numel())
            stats["parents"] += float(len(counts))
            stats["single_child_parents"] += float((counts <= 1).sum())
            stats["residual_norm_sum"] += float(residual.detach().float().norm(dim=-1).sum())
            stats["gate_sum"] += float(gate.detach().float().sum())
            stats["gate_elements"] += float(gate.numel())

    def summary(self):
        stats = self.stats
        forwards = max(stats["forwards"], 1.0)
        children = stats["children"]
        parents = stats["parents"]
        return {
            "forwards": int(stats["forwards"]),
            "parents_mean": parents / forwards,
            "children_mean": children / forwards,
            "single_child_parent_ratio": (stats["single_child_parents"] / parents
                                          if parents else None),
            "residual_norm_mean": (stats["residual_norm_sum"] / children if children else None),
            "gate_mean": (stats["gate_sum"] / stats["gate_elements"]
                          if stats["gate_elements"] else None),
        }


# ------------------------------------------------------------------ 解码替换
class ParentChildUnpool(nn.Module):
    """包住上游原反池化：先跑原上采样，再加门控细节残差（§3.3 的后两级）。"""

    def __init__(self, grid_size, child_channels, out_channels, hidden=HIDDEN, name=""):
        super().__init__()
        self.grid_size = float(grid_size)
        self.child_channels = int(child_channels)
        self.out_channels = int(out_channels)
        self.name = str(name)
        self.head = ChildDetailHead(child_channels, out_channels, grid_size, hidden)
        self.base_forward = None       # 由 install 绑定上游原 forward
        self.traceable = False

    def forward(self, point):
        where = f"父-子解码层 {self.name or '?'}"
        child = _field(point, "pooling_parent", where)          # 细层（子点，池化前特征）
        inverse = _field(point, "pooling_inverse", where)       # 子点 → 父格
        child_feat = _field(child, "feat", f"{where} 的子点")
        child_coord = child.get("coord") if hasattr(child, "get") else None
        child_offset = child.get("offset") if hasattr(child, "get") else None
        if child_offset is None:
            raise RuntimeError(f"{where}：子点缺少 `offset`，无法按原帧分组（Mix3D 下必须按原帧）")
        if self.base_forward is None:
            raise RuntimeError(f"{where}：未绑定上游原 forward，安装不完整")
        from source_frames import source_frames
        frames = source_frames(child)
        result = self.base_forward(point)                       # 原上采样（proj + proj_skip + 广播）
        base = result["feat"]
        inverse = inverse.reshape(-1).long()
        # 原上采样结果的每一行就是一个子点（预置的父语义 + 跳连），直接作为门控的“父语义”输入
        if base.shape[0] != inverse.numel():
            raise RuntimeError(f"{where}：原上采样结果 {base.shape[0]} 行与子点数 "
                               f"{inverse.numel()} 不一致，父子索引不可用")
        residual = self.head(child_feat, child_coord, child_offset, inverse, base, frames=frames)
        result["feat"] = base + residual.to(base.dtype)
        if "sparse_conv_feat" in result:
            result["sparse_conv_feat"] = result["sparse_conv_feat"].replace_feature(result["feat"])
        return result


def decoder_modules(model):
    """按解码顺序返回已安装的 `ParentChildUnpool`。"""
    return [module for module in model.modules() if isinstance(module, ParentChildUnpool)]


def collect_decoder_stats(model, reset=True):
    """汇总所有替换层的记录（父格/子点分布、单子点比例、残差范数、门控均值）。"""
    levels = []
    for module in decoder_modules(model):
        entry = {"name": module.name, "grid_size": module.grid_size,
                 "child_channels": module.child_channels,
                 "out_channels": module.out_channels,
                 "parameters": sum(p.numel() for p in module.parameters()),
                 **module.head.summary()}
        levels.append(entry)
        if reset:
            module.head.reset_stats()
    return {"levels": levels}


def _linear_dims(module, where):
    """取 `proj` / `proj_skip` 的首个 nn.Linear 输入输出维度（不猜上游其它属性名）。"""
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            return int(layer.in_features), int(layer.out_features)
    raise SystemExit(f"{where}：在上游反池化的该属性里找不到 nn.Linear，无法确定通道数；"
                     "请先核对上游 pool 层实现")


def _resolve_unpool_class(model, api):
    """上游 `SerializedUnpooling` 类：优先用传入 api，否则按模型自身的注册类名解析。"""
    unpool = getattr(api, "SerializedUnpooling", None) if api is not None else None
    if unpool is not None:
        return unpool
    for module in model.modules():
        if type(module).__name__ == "SerializedUnpooling":
            return type(module)
    raise SystemExit("模型里找不到 SerializedUnpooling，无法安装父-子解码（不是 PTv3 骨干？）")


def install_parent_child_decoder(model, api, base_grid=DEFAULT_BASE_GRID,
                                 levels=DEFAULT_UNPOOL_INDICES, hidden=HIDDEN):
    """把 §3.3 的后两级解码换成父-子细节残差解码；返回替换计数与逐层信息。

    `base_grid` 是输入网格（5 cm），每池化一级 ×2；`levels` 是解码顺序里的层下标
    （4 级解码 80→40、40→20、20→10、10→5 的 2、3）。
    """
    unpool_class = _resolve_unpool_class(model, api)
    stages = [module for module in model.modules() if isinstance(module, unpool_class)]
    if len(stages) != 4:
        raise SystemExit(f"期望 4 级上游反池化（PTv3 base 解码），实际 {len(stages)} 级")
    replaced = []
    for index in levels:
        index = int(index)
        if not 0 <= index < len(stages):
            raise SystemExit(f"解码层下标 {index} 超出范围（共 {len(stages)} 级）")
        stage = stages[index]
        if getattr(stage, "lab_child_unpool", None) is not None:
            raise SystemExit(f"解码层 {index} 已经安装过父-子解码，拒绝重复安装")
        if getattr(stage, "proj_image_feat", None) is not None:
            raise SystemExit("该反池化带图像注入分支（proj_image_feat）；本组只做纯点底座，"
                             "换到 image 变体需另行实现图像分支的等价保留")
        if not hasattr(stage, "proj") or not hasattr(stage, "proj_skip"):
            raise SystemExit(f"解码层 {index} 缺少上游 `proj`/`proj_skip`，无法确定通道与上采样契约")
        coarse_channels, out_channels = _linear_dims(stage.proj, f"解码层 {index} 的 proj")
        child_channels, skip_out = _linear_dims(stage.proj_skip, f"解码层 {index} 的 proj_skip")
        if skip_out != out_channels:
            raise SystemExit(f"解码层 {index}：proj 输出 {out_channels} 与 proj_skip 输出 {skip_out} 不一致")
        grid_size = float(base_grid) * 2 ** (len(stages) - 1 - index)
        holder = ParentChildUnpool(grid_size, child_channels, out_channels, hidden=hidden,
                                   name=f"unpool_{index}_child_grid_{grid_size:g}m")
        holder.base_forward = stage.forward
        holder.traceable = bool(getattr(stage, "traceable", False))
        stage.add_module("lab_child_unpool", holder)
        stage.forward = holder.forward
        replaced.append({"index": index, "name": holder.name,
                         "child_grid": grid_size, "parent_grid": grid_size * 2,
                         "coarse_channels": coarse_channels, "child_channels": child_channels,
                         "out_channels": out_channels, "hidden": int(hidden),
                         "head_parameters": sum(p.numel() for p in holder.head.parameters())})
    return {"count": len(replaced), "unpools": len(stages), "base_grid": float(base_grid),
            "hidden": int(hidden), "replaced": replaced,
            "new_parameters": sum(entry["head_parameters"] for entry in replaced)}


def model_api(model):
    """用模型自身的意图类解析上游 API（不 hardcode 上游 import 路径）。"""
    return SimpleNamespace(SerializedUnpooling=_resolve_unpool_class(model, None))


def settings_from_protocol(protocol_json):
    """协议 JSON 的 `u_method` → install 参数（train/evaluate 必须用同一份，否则权重对不上）。"""
    block = protocol_json.get("u_method") or {}
    return {"base_grid": float(block.get("base_grid", DEFAULT_BASE_GRID)),
            "hidden": int(block.get("hidden", HIDDEN)),
            "levels": tuple(int(index) for index in
                            block.get("unpool_indices", DEFAULT_UNPOOL_INDICES))}
