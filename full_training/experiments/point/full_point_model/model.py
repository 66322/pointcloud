"""§3.6 完整纯点整网（`full`）：整束稀疏增强 → E 编码器 → U 解码 → 回填头 → 格内均衡损失。

依据 `docs/EXPERIMENT_PROPOSALS.md` §3.6（另见 §3.2 E、§3.3 U、§3.4 第一/三行）。**本包是四个同组
实现的组合，机制不重写**：按文件加载同组包并调用它们的安装函数（不修改那些文件）：

| 组成 | 复用来源 | 本包调用 |
|---|---|---|
| 整束稀疏增强（0.5 概率 / 20%）| `experiments/point/beam_sparsify/augmentation.py` | `attach_sparsity` / `SparseCollator` / `merge_batch`（在 `train.py` 里接线）|
| E 编码器（5/10 cm 子流形卷积 + 40 cm 区域摘要）| `experiments/point/local_global_encoder/model.py` | `install_encoder` |
| U 解码（20→10、10→5 两级细节残差 + 门控）| `experiments/point/parent_child_decoder/model.py` | `install_parent_child_decoder` |
| 回填头 + 格内 1/n 加权 CE | `experiments/point/raw_point_head/model.py` | `install_raw_point_head`（`geom` / `zero`）|
| 训练/评测/记录底座 | `experiments/point/_ptv3_base/`（`paths/pipeline/setup/checkpoint/record/evaluate`）| `sys.path` + import |

安装顺序 **E → U → 回填头**：E 原地替换注意块、U 原地接管反池化的 `forward`，回填头最后包住
`model.forward`，因此它的 `base_forward` 就是“E+U”之后的整网前向；损失由回填头自己组合
（格内均衡原点 CE + 代表点 Lovász，各 1），本包不再另拼损失。

**五个构建函数**（`--ablation` 的选择，见 `train.py`）：

- `build_full`        ：E + U + 回填头（`geom`）+ 训练期整束稀疏 —— §3.6 主组
- `build_minus_beam`  ：网络与 `full` 完全相同，只有数据侧关闭整束稀疏（消融在 `train.py` 的
                        `ablation_plan` 里，模型函数保留以便统一入口与显式记录“网络无差异”）
- `build_minus_encoder`：原编码器 + U + 回填头（去掉 E）
- `build_minus_decoder`：E + 原解码 + 回填头（去掉 U）
- `build_zero_geom`   ：E + U + 回填头（`zero`，4 维格内信息显式置零）

三个真正改变网络结构的组合（`full` / `minus_encoder` / `minus_decoder` / `zero_geom`）各由一个独立函数
给出确定的（encoder, decoder, extra_channel）三元组，不用 if/elif 拼模型；`build_for_ablation` 只是
一张字典查表。

**原点逆索引（回填头的 4 个输入字段）适配**：`origin_fields` 用“5 cm 采样之前本帧未丢点”的坐标、
标签、强度与“采样后的代表点”坐标做 5 cm 格对齐，重建「原点 → 代表点」索引。训练时由
`OriginDataset`（`train.py`）在 `GridSample` 之前抓点；评测时由 `evaluate.py` 用
「片段 index（代表点→帧点）+ 帧 inverse（原点→帧点）」复合，两级逆映射都保留。
缺字段、对不上格、索引越界一律点名报错（不猜字段、不静默补零）。
"""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
SIBLING_FILES = {
    "encoder": HERE.parent / "local_global_encoder" / "model.py",
    "decoder": HERE.parent / "parent_child_decoder" / "model.py",
    "head": HERE.parent / "raw_point_head" / "model.py",
    "augmentation": HERE.parent / "beam_sparsify" / "augmentation.py",
}
for path in (BASE, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

TREATMENT = "full_point_model"
ABLATIONS = ("full", "minus_beam", "minus_encoder", "minus_decoder", "zero_geom")
GRID = 0.05                 # 5 cm 训练/评测网格（§2.2）
CLASSES = 16
REP_CHANNELS = 64           # 代表点解码特征宽度（PTV3 base seg_head 输入 64）
HEAD_HIDDEN = 32
EXTRA = 4                   # 格内偏移 3 + 强度差 1
ORIGIN_KEYS = ("origin_segment", "origin_index", "origin_coord", "origin_strength")
ORIGIN_STATUS_KEY = "_full_origin"      # 帧级统计（collate 前摘下，不进上游批）
NEW_LAYER_PREFIXES = ("lab_encoder_region", "lab_child_unpool", "lab_raw_point_head")


def _load(name, path):
    """按文件加载同组模块（四个包都有 `model.py`，不能用同名 import 互相覆盖）。"""
    qualified = f"full_point_sibling_{name}"
    module = sys.modules.get(qualified)
    if module is not None:
        return module
    if not path.is_file():
        raise SystemExit(f"找不到同组实现：{path}（本包按路径复用，不复制机制）")
    spec = importlib.util.spec_from_file_location(qualified, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    return module


encoder = _load("encoder", SIBLING_FILES["encoder"])
decoder = _load("decoder", SIBLING_FILES["decoder"])
head = _load("head", SIBLING_FILES["head"])
augmentation = _load("augmentation", SIBLING_FILES["augmentation"])


# ------------------------------------------------------------------ 协议 → 各包安装参数
def _block(protocol, name):
    block = protocol.get(name)
    if not isinstance(block, dict):
        raise SystemExit(f"协议 JSON 缺少 {name} 段（本包按 §3.6 组合四项机制，缺一不可）")
    return block


def encoder_settings(protocol, conv_backend=None):
    """§3.2 E 的 `mechanism` 字典（`install_encoder` 直接吃这一段）。"""
    mechanism = dict(_block(protocol, "encoder"))
    mechanism.pop("mechanism", None)
    mechanism.pop("backend_note", None)
    if conv_backend is not None:            # smoke 用纯 torch 后端；训练/评测走协议里的 spconv
        mechanism["conv_backend"] = str(conv_backend)
    required = ("channels", "enc_depths", "stages_cm", "local_stages", "local_kernel",
                "region_stage", "region_blocks", "kv_dim", "heads", "summary_grid",
                "zero_init_output", "conv_backend", "mlp_ratio")
    missing = [key for key in required if key not in mechanism]
    if missing:
        raise SystemExit(f"encoder 段缺少字段：{missing}")
    return mechanism


def decoder_settings(protocol):
    """§3.3 U 的安装参数（与 `parent_child_decoder.install_parent_child_decoder` 同名）。"""
    block = _block(protocol, "decoder")
    return {
        "base_grid": float(block.get("base_grid", decoder.DEFAULT_BASE_GRID)),
        "hidden": int(block.get("hidden", decoder.HIDDEN)),
        "levels": tuple(int(index) for index in
                        block.get("unpool_indices", decoder.DEFAULT_UNPOOL_INDICES)),
    }


def head_settings(protocol):
    """§3.6 第 3 条的 68→32→16 口径；与常量逐项核对，防止配置与代码漂移。"""
    block = _block(protocol, "head")
    settings = {
        "grid": float(block.get("grid", GRID)),
        "hidden": int(block.get("hidden", HEAD_HIDDEN)),
        "rep_channels": int(block.get("rep_channels", REP_CHANNELS)),
        "classes": int(block.get("classes", CLASSES)),
        "extra_channels": list(block.get("extra_channels") or head.EXTRA_CHANNELS),
    }
    checks = {"rep_channels": REP_CHANNELS, "classes": CLASSES, "hidden": HEAD_HIDDEN,
              "grid": GRID}
    mismatches = {key: (settings[key], wanted) for key, wanted in checks.items()
                  if settings[key] != wanted}
    if mismatches:
        raise SystemExit(f"head 段与 §3.6 常量不一致：{mismatches}")
    if tuple(settings["extra_channels"]) != tuple(head.EXTRA_CHANNELS):
        raise SystemExit(f"head.extra_channels 应为 {head.EXTRA_CHANNELS}，"
                         f"实际 {settings['extra_channels']}")
    if settings["rep_channels"] + EXTRA != 68:
        raise SystemExit("回填头输入应为 64 维代表点特征 + 4 维格内信息 = 68")
    return settings


def sparsity_settings(protocol):
    """§3.6 第 1 条的整束稀疏设置（常量由 `beam_sparsify.augmentation` 核对）。"""
    settings = augmentation.settings_from_protocol(protocol)
    if settings["eval_phase"] != augmentation.EVAL_PHASE:
        raise SystemExit("sparsity.eval_phase 与 beam_sparsify 常量不一致")
    return settings


def sparsity_data_settings(protocol, method="beam"):
    """喂给 `attach_sparsity` 的完整设置（method 由训练/评测入口显式给出）。"""
    if method not in augmentation.METHODS:
        raise SystemExit(f"稀疏方法只支持 {augmentation.METHODS}，实际 {method}")
    settings = sparsity_settings(protocol)
    settings["method"] = method
    return settings


def ablation_plan(ablation, protocol):
    """`--ablation` → 数据侧开关（网络侧由 BUILDERS 决定）。"""
    if ablation not in ABLATIONS:
        raise SystemExit(f"--ablation 只支持 {ABLATIONS}，实际 {ablation}")
    registered = tuple(protocol.get("ablations") or ())
    if registered != ABLATIONS:
        raise SystemExit(f"协议 ablations={registered} 与本包 {ABLATIONS} 不一致")
    return {
        "ablation": ablation,
        "beam": ablation != "minus_beam",
        "use_encoder": ablation not in ("minus_encoder",),
        "use_decoder": ablation not in ("minus_decoder",),
        "extra_method": "zero" if ablation == "zero_geom" else "geom",
        "description": (protocol.get("ablation_definition") or {}).get(ablation),
    }


# ------------------------------------------------------------------ 原点逆索引（回填头输入）
def cell_keys(coord, low, grid=GRID):
    """坐标 → 5 cm 格号（`floor((coord - low) / grid)`，`low` 由调用方给定以保证两组同一约定）。"""
    coord = np.asarray(coord, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(coord).all():
        raise SystemExit("5 cm 格号需要有限坐标（本帧坐标出现 NaN/Inf）")
    return np.floor((coord - np.asarray(low, dtype=np.float64).reshape(1, 3)) / float(grid)).astype(np.int64)


def _pack(cell, span):
    cell = cell - cell.min(0)
    return (cell[:, 0] * span + cell[:, 1]) * span + cell[:, 2]


def origin_fields(pre, sample, grid=GRID, nearest_limit=None, max_unmatched=0.2):
    """把「5 cm 采样之前的本帧未丢点」与「采样后的代表点」对齐，构造回填头 4 字段。

    参数
        pre    : GridSample 之前的 sample（含 coord/segment，可选 strength），点数为原始点数 N
        sample : GridSample 之后、送进模型的 sample（含 coord，点数为代表点数 M）
        grid   : 5 cm
        nearest_limit : 格对齐失败时允许的最近代表点距离上限（默认 2×grid）；None 表示不允许回退
    返回
        (fields, info)：fields 是 4 个 numpy 数组（`origin_segment/origin_index/origin_coord/
        origin_strength`），info 记录格对齐命中/最近回退/未匹配计数，逐轮写进记录。

    对齐规则（README「未验证」第 4 条）：两组都用 `floor((coord - low)/grid)` 的同一个 `low`
    （本帧未丢点坐标的最小值）算格号；代表点格 → 代表点行的查表给出原点→代表点索引。
    格号对不上（上游 `GridSample` 的取整/最小坐标与这里不一致时会发生）时：未匹配比例超过
    `max_unmatched` 直接报错（不静默补零）；否则用最近代表点回退并在 info 里计数。
    """
    coord = np.asarray(pre.get("coord"), dtype=np.float32).reshape(-1, 3)
    if coord.shape[0] == 0:
        raise SystemExit("本帧未丢点为空，无法建立原点逆索引")
    if "segment" not in pre:
        raise SystemExit("本帧未丢点缺少 segment 标签：回填头的原点 CE 需要原点标签"
                         "（训练变换链在 GridSample 之前必须已有 segment）")
    label = np.asarray(pre["segment"]).reshape(-1)
    if label.size != coord.shape[0]:
        raise SystemExit(f"原点标签 {label.size} 个与原点坐标 {coord.shape[0]} 行不一致")
    strength = pre.get("strength")
    if strength is None:
        strength = np.zeros(coord.shape[0], dtype=np.float32)
    strength = np.asarray(strength, dtype=np.float32).reshape(-1)
    if strength.size != coord.shape[0]:
        raise SystemExit(f"原点强度 {strength.size} 个与原点坐标 {coord.shape[0]} 行不一致")
    rep = np.asarray(sample.get("coord"), dtype=np.float32).reshape(-1, 3)
    if rep.shape[0] == 0:
        raise SystemExit("代表点为空，无法建立原点逆索引")

    low = coord.min(0)
    pre_cell = cell_keys(coord, low, grid)
    rep_cell = cell_keys(rep, low, grid)
    low_cell = np.minimum(pre_cell.min(0), rep_cell.min(0))
    span = int(max((pre_cell - low_cell).max(), (rep_cell - low_cell).max())) + 2
    pre_key = _pack(pre_cell - low_cell, span)
    rep_key = _pack(rep_cell - low_cell, span)

    order = np.argsort(rep_key, kind="stable")
    sorted_key = rep_key[order]
    position = np.searchsorted(sorted_key, pre_key).clip(0, len(sorted_key) - 1)
    hit = sorted_key[position] == pre_key
    index = np.full(coord.shape[0], -1, dtype=np.int64)
    index[hit] = order[position[hit]]
    duplicates = int(len(rep_key) - len(np.unique(rep_key)))
    if duplicates:
        raise SystemExit(f"有 {duplicates} 个代表点落在同一个 5 cm 格，原点→代表点索引不唯一；"
                         "拒绝任意取一个（上游同一格出现多个代表点属于预期外输入）")

    strict = int(hit.sum())
    nearest = 0
    unmatched = np.flatnonzero(~hit)
    if unmatched.size:
        if nearest_limit is None:
            raise SystemExit(f"{unmatched.size}/{coord.shape[0]} 个原点按 5 cm 格对不上代表点，"
                             "且未允许最近点回退：上游 GridSample 的格取整与 "
                             "floor((coord-min)/0.05) 可能不一致（README「未验证」第 4 条）")
        if unmatched.size > max_unmatched * coord.shape[0]:
            raise SystemExit(f"{unmatched.size}/{coord.shape[0]} 个原点对不上 5 cm 格，"
                             f"超过上限 {max_unmatched:.0%}：拒绝大面积最近点回退，"
                             "请核对上游 GridSample 的取整口径")
        limit = float(nearest_limit)
        for start in range(0, unmatched.size, 4096):
            rows = unmatched[start:start + 4096]
            distance = np.linalg.norm(coord[rows, None, :] - rep[None, :, :], axis=-1)
            best = distance.argmin(1)
            closest = distance.min(1)
            ok = closest <= limit
            index[rows[ok]] = best[ok]
            nearest += int(ok.sum())
            if not ok.all():
                bad = rows[~ok]
                raise SystemExit(f"{bad.size} 个原点在 {limit:.3f} m 内找不到代表点"
                                 f"（例如原点 {coord[bad[0]]}）：拒绝静默补零")
    if (index < 0).any():
        raise SystemExit("原点→代表点索引仍有未赋值项（内部错误，拒绝继续）")
    if int(index.max()) >= rep.shape[0]:
        raise SystemExit(f"原点→代表点索引最大 {int(index.max())} 超出代表点数 {rep.shape[0]}")

    fields = {
        "origin_segment": label.astype(np.int64),
        "origin_index": index,
        "origin_coord": coord,
        "origin_strength": strength,
    }
    info = {
        "origin_points": int(coord.shape[0]),
        "rep_points": int(rep.shape[0]),
        "origin_rep_ratio": float(coord.shape[0]) / max(rep.shape[0], 1),
        "cell_strict": strict,
        "cell_nearest": nearest,
        "cell_unmatched": int(unmatched.size),
    }
    return fields, info


def origin_fields_from_frame(frame, index, frame_inverse, labels, coords, strengths,
                             allow_partial=False):
    """评测侧适配：按「片段 index（代表点→帧点）+ 帧 inverse（原点→帧点）」复合两级逆映射。

    `coords`/`strengths` 为该测试变换坐标系下的**帧点**级数组（代表点按 `index`、原点按
    `frame_inverse` 取回），因此附加通道始终在该变换自己的坐标系里计算（§3.6 第 3 条）。

    返回 `(fields, covered)`。一个测试变换组只覆盖部分帧点时，映射到未覆盖帧点的原始点拿不到
    该组的代表点特征：`allow_partial=False`（训练/严格场景）直接报错；`allow_partial=True`
    （十组 TTA 评测）把它们标记为未覆盖，由调用方按“覆盖到该点的组数”归一化概率（作者规则）。
    """
    index = np.asarray(index, dtype=np.int64).reshape(-1)
    inverse = np.asarray(frame_inverse, dtype=np.int64).reshape(-1)
    coords = np.asarray(coords, dtype=np.float32).reshape(-1, 3)
    strengths = np.asarray(strengths, dtype=np.float32).reshape(-1)
    n_rep = index.size
    n_frame = coords.shape[0]
    n_origin = inverse.size
    if int(index.min()) < 0 or int(index.max()) >= n_frame:
        raise SystemExit(f"{frame}：片段 index 越界（帧点 {n_frame}）")
    if int(inverse.min()) < 0 or int(inverse.max()) >= n_frame:
        raise SystemExit(f"{frame}：inverse 越界（帧点 {n_frame}）")
    rep_of_frame = np.full(n_frame, -1, dtype=np.int64)
    rep_of_frame[index] = np.arange(n_rep, dtype=np.int64)   # 同一帧点多个代表点时取最后一个
    origin_index = rep_of_frame[inverse]
    covered = origin_index >= 0
    missing = int((~covered).sum())
    if missing and not allow_partial:
        raise SystemExit(f"{frame}：{missing}/{n_origin} 个原始点的帧点没有对应代表点"
                         "（5 cm 分片未覆盖），无法回填；拒绝静默补零")
    fields = {
        "origin_segment": np.asarray(labels).reshape(-1).astype(np.int64),
        "origin_index": np.where(covered, origin_index, 0).astype(np.int64),
        "origin_coord": coords[inverse],
        "origin_strength": strengths[inverse],
    }
    return fields, covered


# ------------------------------------------------------------------ 组合与五个构建函数
def _count_prefix(model, prefix):
    """按参数名包含前缀统计（U 的细节头挂在反池化层下，名字不是前缀开头）。"""
    return int(sum(parameter.numel() for name, parameter in model.named_parameters()
                   if prefix in name))


def require_spconv():
    """训练/评测在装 E 之前调用：spconv 缺失时明确报错退出（与 E 组同一约定）。"""
    return encoder.require_spconv()


def _assemble(model, api, protocol, *, use_encoder, use_decoder, extra_method, ablation,
              conv_backend=None):
    """按（encoder, decoder, extra_channel）三元组装配整网；返回安装报告。"""
    if extra_method not in head.METHODS:
        raise SystemExit(f"回填头附加通道只支持 {head.METHODS}，实际 {extra_method}")
    baseline = int(sum(parameter.numel() for parameter in model.parameters()))
    report = {"treatment": TREATMENT, "ablation": ablation,
              "components": {"encoder": None, "decoder": None, "head": None},
              "extra_method": extra_method, "beam": ablation != "minus_beam"}

    if use_encoder:
        report["components"]["encoder"] = encoder.install_encoder(
            model, api, encoder_settings(protocol, conv_backend=conv_backend))
    if use_decoder:
        report["components"]["decoder"] = decoder.install_parent_child_decoder(
            model, decoder.model_api(model), **decoder_settings(protocol))
    lovasz, lovasz_name = head.lovasz_criterion(model)
    settings = head_settings(protocol)
    report["components"]["head"] = head.install_raw_point_head(
        model, method=extra_method, grid=settings["grid"], hidden=settings["hidden"],
        lovasz=lambda logits, target: lovasz(logits, target))
    holder = head.installed(model)
    if holder is None:
        raise SystemExit("回填头安装失败：模型上没有 lab_raw_backfill")
    total = int(sum(parameter.numel() for parameter in model.parameters()))
    report.update({
        "head_settings": settings, "lovasz_from": lovasz_name,
        "params": {
            "baseline": baseline, "total": total, "delta": total - baseline,
            "new": {prefix: _count_prefix(model, prefix) for prefix in NEW_LAYER_PREFIXES},
            "head_formula": head.head_parameters(holder.rep_channels, holder.classes,
                                                 settings["hidden"]),
        },
    })
    report["components"]["head"]["installed_rep_channels"] = holder.rep_channels
    report["components"]["head"]["installed_classes"] = holder.classes
    report["components"]["head"]["installed_extra"] = head.EXTRA
    return report


def build_full(model, api, protocol, conv_backend=None):
    """主组：E + U + 回填头（geom）。"""
    return _assemble(model, api, protocol, use_encoder=True, use_decoder=True,
                     extra_method="geom", ablation="full", conv_backend=conv_backend)


def build_minus_beam(model, api, protocol, conv_backend=None):
    """消融「关整束增强」：网络与 `full` 完全相同，差别只在数据侧（见 `ablation_plan`）。"""
    return _assemble(model, api, protocol, use_encoder=True, use_decoder=True,
                     extra_method="geom", ablation="minus_beam", conv_backend=conv_backend)


def build_minus_encoder(model, api, protocol, conv_backend=None):
    """消融「E→原编码器」：原编码器 + U + 回填头（geom）。"""
    return _assemble(model, api, protocol, use_encoder=False, use_decoder=True,
                     extra_method="geom", ablation="minus_encoder", conv_backend=conv_backend)


def build_minus_decoder(model, api, protocol, conv_backend=None):
    """消融「U→原解码」：E + 原解码 + 回填头（geom）。"""
    return _assemble(model, api, protocol, use_encoder=True, use_decoder=False,
                     extra_method="geom", ablation="minus_decoder", conv_backend=conv_backend)


def build_zero_geom(model, api, protocol, conv_backend=None):
    """消融「保留原点监督、4 维格内信息置零」：E + U + 回填头（zero）。"""
    return _assemble(model, api, protocol, use_encoder=True, use_decoder=True,
                     extra_method="zero", ablation="zero_geom", conv_backend=conv_backend)


BUILDERS = {
    "full": build_full,
    "minus_beam": build_minus_beam,
    "minus_encoder": build_minus_encoder,
    "minus_decoder": build_minus_decoder,
    "zero_geom": build_zero_geom,
}


def build_for_ablation(model, api, protocol, ablation, conv_backend=None):
    """`--ablation` → 五个独立构建函数之一（查表，不拼 if/elif）。"""
    builder = BUILDERS.get(str(ablation))
    if builder is None:
        raise SystemExit(f"--ablation 只支持 {ABLATIONS}，实际 {ablation}")
    return builder(model, api, protocol, conv_backend=conv_backend)


def describe(report):
    """把安装报告压成一行摘要（训练日志与 summary 用）。"""
    parts = [f"消融={report['ablation']}", f"附加通道={report['extra_method']}"]
    encoder_info = report["components"]["encoder"]
    decoder_info = report["components"]["decoder"]
    head_info = report["components"]["head"]
    parts.append("E=关闭" if encoder_info is None
                 else f"E: 局部块={encoder_info['local']['blocks']} 区域块={encoder_info['region']['blocks']}")
    parts.append("U=关闭" if decoder_info is None
                 else f"U: 替换层={[entry['name'] for entry in decoder_info['replaced']]}")
    parts.append(f"回填头: {head_info['rep_channels']}→{head_info['classes']}"
                 f" 参数量={head_info['head_parameters']}")
    params = report["params"]
    parts.append(f"参数 {params['baseline']}→{params['total']}（{params['delta']:+d}）")
    return "；".join(parts)


def module_prefixes_in_optimizer(model):
    """新增层的参数名前缀 → 期望学习率组（train.py 用它核对 0.002/0.0002 分组）。"""
    return {prefix: "max_lr" for prefix in NEW_LAYER_PREFIXES}


def checkpoint_ablation(state):
    """从检查点读出训练时的 `--ablation`（评测必须用同一份，否则权重对不上）。"""
    lab = state.get("lab") or {}
    if lab.get("treatment") != TREATMENT:
        raise SystemExit(f"权重不是本组的检查点（lab.treatment={lab.get('treatment')}，"
                         f"应为 {TREATMENT}）")
    ablation = (lab.get("protocol") or {}).get("ablation")
    if ablation not in ABLATIONS:
        raise SystemExit(f"权重的 lab.protocol.ablation={ablation} 不可识别（应为 {ABLATIONS}）；"
                         "训练时写入的消融决定网络结构，不能猜")
    return ablation


def upstream_api():
    """上游 PTv3 模块（E 的 `install_encoder` 用它取 `SerializedAttention` 类）。

    取不到时返回 `SerializedAttention=None`，E 的安装函数会退化为按类名识别（不猜更深的属性），
    来源写进日志与 summary，不在真实张量上假装核对过。
    """
    try:
        from pointcept.models.point_transformer_v3 import point_transformer_v3m1_base as api
    except Exception as error:              # 上游路径不同/无 pointcept 时只影响类识别方式
        return (SimpleNamespace(SerializedAttention=None),
                f"按类名识别（上游模块导入失败：{type(error).__name__}: {error}）")
    return api, "pointcept.models.point_transformer_v3.point_transformer_v3m1_base"


def verify_installed(report, protocol):
    """安装后的通道/类别必须与 §3.6 的 64 维代表点特征、16 类一致（否则权重口径错了）。"""
    settings = head_settings(protocol)
    info = report["components"]["head"]
    if info["installed_rep_channels"] != settings["rep_channels"]:
        raise SystemExit(f"上游 seg_head 是 {info['installed_rep_channels']} 维代表点特征，"
                         f"§3.6 要求 {settings['rep_channels']}；先核对官方 base 配置")
    if info["installed_classes"] != settings["classes"]:
        raise SystemExit(f"上游 seg_head 是 {info['installed_classes']} 类，"
                         f"§3.6 要求 {settings['classes']} 类")
    if info["head_parameters"] != head.head_parameters(info["installed_rep_channels"],
                                                       info["installed_classes"],
                                                       settings["hidden"]):
        raise SystemExit(f"回填头参数量 {info['head_parameters']} 与 68→32→16 公式不一致")
    return settings
