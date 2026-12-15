"""``--audit-assignment``：用**同一份已有权重**在固定 150 帧上只比"赋值"（池化归约），不训练。

为什么单独做（docs/EXPERIMENT_PROPOSALS.md §6.1 第二步）
------------------------------------------------------
历史 F0（6 轮）同时改了图像赋值与投影行，6 轮 +0.506 不能归给任何一处。在拆成两处之前
要先回答：**修正赋值会不会改变有效点拿到的有效特征？** 如果不会，把差异归给赋值就没有
先验依据，单独拆赋值也不值得再排训练；如果会，四组 2×2 才有意义。

做法（同权重重放，不分歧不出结论）
----------------------------------
1. 载入给定权重（默认 ``paths.weight`` 的作者兼容权重，也可指向 D0 或本实验四组的最佳权重），
   构建上游 DITR 模型，冻结视觉编码器，``eval()`` + ``inference_mode``，**不训练、不改权重**。
2. 固定取 ``cfg.data.test`` 数据集顺序的前 150 帧（不随机、不按结果挑选）。
3. 每个片段跑**两次前向**，唯一差别是池化归约：
   - A 次：原赋值（上游 ``SerializedPooling.forward``，无效点占位向量参与 max）；
   - B 次：修正赋值（只在有效点上取 max，空集合置零）。
   两次的池化索引只依赖坐标，形状一致，按调用顺序对齐。
4. 逐级记录：有效行比例、原始与修正掩码分歧数（污染簇 / 空洞簇）、池化后差异、
   **有效点注入残差在原/修正赋值下不同的个数**、无效点残差范数、注入口径一致性。
   图像编码器只跑一次：B 次前向复用 A 次已算好的 ``img_enc`` 输出（同一份数据、同一权重，
   语义等价），所以两次前向的唯一差别就是池化归约。

结论规则（config ``audit.conclusion_rule``）：全级"有效特征不同数"为 0 时明确写"赋值修正不
改变有效点的有效特征，在此权重上把差异归给赋值无依据"，不输出其它结论；否则报告受影响
有效点数与占比。结论只对本次所用权重成立，不外推到其它权重。
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ditr_base"
for _entry in (str(BASE), str(HERE)):
    if _entry in sys.path:
        sys.path.remove(_entry)
    sys.path.insert(0, _entry)      # 本目录必须在最前：_ditr_base 也有 evaluate.py 等同名模块

import torch
from torch import nn

DEFAULT_CONFIG = HERE / "configs/f0_50ep.json"
TOLERANCE = {"rtol": 1e-4, "atol": 1e-6}
PROJECT_CHUNK = 8192
INT_FIELDS = ("fine_rows", "fine_valid", "clusters", "observed", "contaminated", "empty",
              "pooled_diff_rows", "rows", "valid_rows", "valid_feature_diff", "invalid_rows",
              "invalid_feature_diff", "injection_inconsistent")


# ---------------------------------------------------------------- 权重
def load_weight_state(path):
    """读权重：兼容 'state_dict' / 'model' / 直接是 state_dict 三种文件，去掉 DDP 前缀。"""
    state = torch.load(path, map_location="cpu", weights_only=False)
    payload = state
    if isinstance(state, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            value = state.get(key)
            if isinstance(value, dict) and value and isinstance(
                    next(iter(value.values())), torch.Tensor):
                payload = value
                break
    if not isinstance(payload, dict):
        raise SystemExit(f"无法从权重文件读出 state_dict：{path}")
    weights = {str(key).removeprefix("module."): value for key, value in payload.items()}
    meta = {"epoch": state.get("epoch") if isinstance(state, dict) else None,
            "lab": state.get("lab") if isinstance(state, dict) else None,
            "validation": state.get("validation") if isinstance(state, dict) else None}
    return weights, meta


# ---------------------------------------------------------------- 张量比较
def _project_chunked(module, values, chunk=PROJECT_CHUNK):
    """分块前向投影层。eval 模式下 BatchNorm 用 running stats、逐行独立，分块与整块等价。"""
    if not len(values):
        return values
    pieces = [module(values[index:index + chunk]) for index in range(0, len(values), chunk)]
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces)


def _rows_differ(left, right, tolerance=TOLERANCE):
    """逐行比较：任一元素超出容差即算该行不同。返回 bool 张量 (N,)。"""
    if left.shape != right.shape:
        raise ValueError(f"比较的两侧形状不一致：{tuple(left.shape)} vs {tuple(right.shape)}")
    close = torch.isclose(left.float(), right.float(), rtol=tolerance["rtol"],
                          atol=tolerance["atol"])
    return ~close.all(dim=1)


# ---------------------------------------------------------------- 探针
class AssignmentProbe:
    """把 4 级池化换成可切换赋值、并在解码投影前抓取注入输入张量的探针。

    只替换 ``SerializedPooling.forward``；``SerializedUnpooling`` 保持上游实现不动，
    通过 ``proj_skip`` 的前向钩子拿到该级注入所用的 parent ``image_feat`` 与有效掩码。
    """

    def __init__(self, model, image_module):
        self.model = model
        self.pools = [layer for layer in model.backbone.modules()
                      if isinstance(layer, image_module.SerializedPooling)]
        self.unpools = [layer for layer in model.backbone.modules()
                        if isinstance(layer, image_module.SerializedUnpooling)]
        if len(self.pools) != 4 or len(self.unpools) != 4:
            raise SystemExit(f"期望 4 级池化/反池化，实际 {len(self.pools)}/{len(self.unpools)}")
        self.assignment = "original"
        self.original_forward = {}
        self.handles = []
        for index, layer in enumerate(self.pools):
            self.original_forward[index] = layer.forward
            layer.forward = self._make_pool_forward(index)
        for index, layer in enumerate(self.unpools):
            module = getattr(layer, "proj_skip", None)
            if not isinstance(module, nn.Module):
                raise SystemExit("反池化层的 proj_skip 不是 nn.Module，无法挂前向钩子取注入输入；"
                                 "本审计不猜层级对应关系，请按上游实际结构核对后改这里")
            self.handles.append(module.register_forward_hook(self._make_capture(index)))
        self.reset()
        self.pool_output_ids = {}
        self.raw_tensor_id = None

    # ---- 记录容器
    def reset(self):
        self.pooling = []
        self.injection = []
        self.pool_output_ids = {}
        self.raw_tensor_id = None

    def set_assignment(self, name):
        if name not in {"original", "masked"}:
            raise ValueError(f"未知赋值方式：{name}")
        self.assignment = name

    # ---- 池化
    def _make_pool_forward(self, index):
        def forward(point):
            import model as experiment_model

            layer = self.pools[index]
            if "image_feat" not in point:
                return self.original_forward[index](point)
            valid = point["lab_image_valid"]
            saved = point.image_feat
            if self.raw_tensor_id is None:
                self.raw_tensor_id = id(saved)
            if self.assignment == "original":
                result = self.original_forward[index](point)
            else:
                point.pop("image_feat")
                try:
                    result = self.original_forward[index](point)
                finally:
                    point.image_feat = saved
                if "pooling_parent" in result:
                    result["pooling_parent"]["image_feat"] = saved
            if "pooling_inverse" not in result:
                raise RuntimeError("上游池化结果缺少 pooling_inverse，无法对层级比较")
            inverse = result["pooling_inverse"].long()
            observed = experiment_model.cluster_observed(inverse, valid, len(result.feat))
            if self.assignment == "masked":
                pooled = experiment_model.masked_visual_max(saved, inverse, valid, observed)
                result.image_feat = pooled
            elif "image_feat" in result:
                pooled = result.image_feat
            else:
                raise RuntimeError("上游池化结果没有合并 image_feat，无法比较原赋值")
            result["lab_image_valid"] = observed
            self.pooling.append({"level": index, "fine_rows": int(valid.numel()),
                                 "fine_valid": int(valid.sum()),
                                 "clusters": int(observed.numel()),
                                 "observed": int(observed.sum()), "inverse": inverse,
                                 "valid": valid, "observed_mask": observed, "pooled": pooled})
            self.pool_output_ids[id(pooled)] = index
            return result
        return forward

    # ---- 注入输入（钩子只看输入，不干预上游计算）
    def _make_capture(self, index):
        def hook(_module, inputs, _output=None):
            if not inputs:
                return
            parent = inputs[0]
            if not isinstance(parent, dict) or "image_feat" not in parent:
                return
            feature = parent["image_feat"]
            if id(feature) == self.raw_tensor_id:
                source = "raw"
            else:
                source = self.pool_output_ids.get(id(feature))
            self.injection.append({"level": index, "feature": feature,
                                   "valid": parent.get("lab_image_valid"), "source": source})
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        for index, layer in enumerate(self.pools):
            layer.forward = self.original_forward[index]


# ---------------------------------------------------------------- 图像编码器缓存
class EncoderCache:
    """同一片段两次前向共用一次图像编码：A 次算、B 次复用（"只比赋值可共用已算图像特征"）。

    只缓存 ``img_enc`` 的返回（特征图、辅助信息、patch）；两次前向的输入数据是同一份，
    因此语义上与重算一致，但省掉一次 DINOv2-L 前向。
    """

    def __init__(self, encoder):
        self.encoder = encoder
        self.original_forward = encoder.forward
        self.value = None
        self.computed = 0
        self.reused = 0

        def forward(*args, **kwargs):
            if self.value is not None:
                self.reused += 1
                return self.value
            self.value = self.original_forward(*args, **kwargs)
            self.computed += 1
            return self.value

        encoder.forward = forward

    def reset(self):
        self.value = None

    def close(self):
        self.encoder.forward = self.original_forward


# ---------------------------------------------------------------- 逐片段比较
def compare_fragment(pooling_a, pooling_b, injection_a, injection_b, unpools,
                     tolerance=TOLERANCE):
    """比较同一片段两次前向（原赋值 / 修正赋值）的池化与注入差异，只返回标量与计数。

    整段在 ``inference_mode`` 里算：探针抓到的是前向的推理张量，只读不反传；嵌套调用无害。
    """
    with torch.inference_mode():
        return _compare_fragment(pooling_a, pooling_b, injection_a, injection_b, unpools,
                                 tolerance)


def _compare_fragment(pooling_a, pooling_b, injection_a, injection_b, unpools, tolerance):
    pooling, injection = [], []
    for a, b in zip(pooling_a, pooling_b):
        level = a["level"]
        if a["clusters"] != b["clusters"] or a["observed"] != b["observed"]:
            raise RuntimeError(f"第 {level} 级池化结构在两次前向里不一致（索引应只依赖坐标）")
        invalid_counts = torch.zeros(a["clusters"], dtype=torch.int64, device=a["valid"].device)
        invalid_counts.index_add_(0, a["inverse"], (~a["valid"]).to(torch.int64))
        contaminated = a["observed_mask"] & (invalid_counts > 0)
        empty = ~a["observed_mask"]
        differ = _rows_differ(a["pooled"], b["pooled"], tolerance)
        delta = (a["pooled"].float() - b["pooled"].float()).abs()
        pooling.append({
            "level": level, "fine_rows": a["fine_rows"], "fine_valid": a["fine_valid"],
            "valid_ratio": a["fine_valid"] / max(a["fine_rows"], 1),
            "clusters": a["clusters"], "observed": a["observed"],
            "contaminated": int(contaminated.sum()), "empty": int(empty.sum()),
            "pooled_diff_rows": int(differ.sum()),
            "pooled_mean_abs": float(delta.mean()) if delta.numel() else 0.0,
            "pooled_max_abs": float(delta.max()) if delta.numel() else 0.0})
    for a, b in zip(injection_a, injection_b):
        level = a["level"]
        valid = a["valid"]
        if valid is None:
            raise RuntimeError(f"第 {level} 级注入缺少有效掩码（install_forward 未生效？）")
        if b["valid"] is not None and not torch.equal(valid, b["valid"]):
            raise RuntimeError(f"第 {level} 级有效掩码在两次前向里不一致")
        layer = unpools[level]
        original = _project_chunked(layer.proj_image_feat, a["feature"])
        masked = _project_chunked(layer.proj_image_feat, b["feature"]).masked_fill(
            ~valid[:, None], 0)
        # 口径一致性：全行投影与只投影有效行，在 eval 模式下必须逐元素相同（BN 用 running stats）
        rows_only = _project_chunked(layer.proj_image_feat, a["feature"][valid])
        invalid = ~valid
        valid_diff = (_rows_differ(original[valid], masked[valid], tolerance)
                      if bool(valid.any()) else torch.zeros(0, dtype=torch.bool))
        inconsistent = (_rows_differ(original[valid], rows_only, tolerance)
                        if bool(valid.any()) else torch.zeros(0, dtype=torch.bool))
        injection.append({
            "level": level, "source": a["source"], "rows": int(valid.numel()),
            "valid_rows": int(valid.sum()), "valid_ratio": float(valid.float().mean()),
            "valid_feature_diff": int(valid_diff.sum()),
            "invalid_rows": int(invalid.sum()),
            "invalid_feature_diff": int(_rows_differ(original[invalid], masked[invalid],
                                                     tolerance).sum()) if bool(invalid.any()) else 0,
            "injection_inconsistent": int(inconsistent.sum()),
            "invalid_norm_original": float(original[invalid].float().norm(dim=1).mean())
            if bool(invalid.any()) else None,
            "invalid_norm_masked": float(masked[invalid].float().norm(dim=1).mean())
            if bool(invalid.any()) else None})
    return pooling, injection


# ---------------------------------------------------------------- 汇总
def aggregate(accumulator, rows):
    """把逐片段的行并入累加器：每字段单独计数（None 不计入，避免把空值当 0 分）。"""
    for row in rows:
        slot = accumulator.setdefault(row["level"], {"values": {}})
        for key, value in row.items():
            if key == "level" or value is None:
                continue
            if key == "source":
                slot.setdefault("source", value)
                continue
            entry = slot["values"].setdefault(key, [0.0, 0])
            entry[0] += float(int(value) if isinstance(value, bool) else value)
            entry[1] += 1
    return accumulator


def summarize(accumulator):
    """按帧内片段数取均值；计数类字段取整。"""
    table = {}
    for level, slot in sorted(accumulator.items()):
        entries = {"source": slot.get("source")}
        for key, (total, count) in slot["values"].items():
            mean = total / max(count, 1)
            entries[key] = int(round(mean)) if key in INT_FIELDS else mean
        table[str(level)] = entries
    return table


def _write_table(path, pooling, injection):
    """逐级表：每行一个层级，池化侧与注入侧字段并排，便于 README 的表格直接引用。"""
    pooling_fields = ["fine_rows", "fine_valid", "valid_ratio", "clusters", "observed",
                      "contaminated", "empty", "pooled_diff_rows", "pooled_mean_abs",
                      "pooled_max_abs"]
    injection_fields = ["rows", "valid_rows", "valid_ratio", "valid_feature_diff",
                        "invalid_rows", "invalid_feature_diff", "injection_inconsistent",
                        "invalid_norm_original", "invalid_norm_masked"]
    header = (["level", "source"]
              + [f"pooling_{field}" for field in pooling_fields]
              + [f"injection_{field}" for field in injection_fields])
    pooling_by_level = {int(key): value for key, value in pooling.items()}
    injection_by_level = {int(key): value for key, value in injection.items()}
    lines = [",".join(header)]
    for level in sorted(pooling_by_level):
        entry = {"level": level, "source": injection_by_level.get(level, {}).get("source")}
        for field in pooling_fields:
            entry[f"pooling_{field}"] = pooling_by_level[level].get(field, "")
        for field in injection_fields:
            entry[f"injection_{field}"] = injection_by_level.get(level, {}).get(field, "")
        lines.append(",".join(str(entry[name]) for name in header))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def assignment_verdict(total_valid, total_valid_diff, total_inconsistent=0):
    """结论规则：不分歧不出结论（§6.1 第二步）。结论只对本次权重成立。"""
    if total_valid_diff == 0:
        return {
            "assignment_changes_valid_features": False,
            "statement": "在这份权重上，修正赋值（掩码最大池化）没有改变任何有效点的有效特征："
                         "池化差异没有落到有效点拿到的注入残差上。把历史 F0 的差异归给赋值"
                         "缺少依据，单独拆赋值不必再排训练；四组的差异应优先归给注入侧。",
            "scope": "只对本次权重与前 150 帧成立"}
    verdict = {
        "assignment_changes_valid_features": True,
        "statement": f"在这份权重上，修正赋值改变了 {total_valid_diff} / {total_valid} 个"
                     f"有效点（{100.0 * total_valid_diff / max(total_valid, 1):.4f}%）的"
                     "有效特征。赋值与注入不是同一个变量，四组 2×2 必须分开训练才能归因。",
        "scope": "只对本次权重与前 150 帧成立"}
    if total_inconsistent:
        verdict["warning"] = (f"有 {total_inconsistent} 行的『全行投影』与『只投影有效行』在 eval "
                              "模式下不一致 —— 投影层里可能存在跨行运算（或 BatchNorm 不在 eval "
                              "状态），赋值与注入的分离在这些层上不严格，需核对后再解释")
    return verdict


# ---------------------------------------------------------------- 入口
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audit-assignment", action="store_true",
                        help="本入口只做赋值诊断（同权重重放，不训练）")
    parser.add_argument("--paths", help="paths.json（ditr_root/config/data_root/hf_cache/info，weight 可选）")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="协议 JSON")
    parser.add_argument("--weight", help="待诊断权重；默认 paths.weight")
    parser.add_argument("--frames", type=int, default=None, help="固定帧数（默认取 config.audit.frames）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--out", help="输出目录（写 summary.json / levels.csv / status.json）")
    args = parser.parse_args()
    if not args.audit_assignment:
        raise SystemExit("本入口只提供 --audit-assignment（赋值诊断）；四组训练见 train.py")
    for name in ("paths", "out"):
        if getattr(args, name) is None:
            raise SystemExit(f"赋值诊断需要 --{name}")
    config_path = Path(args.config).resolve()
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    import paths as paths_module

    paths = paths_module.load(args.paths)
    if args.weight:
        weight = Path(args.weight).expanduser().resolve()
    elif paths.get("weight"):
        weight = Path(paths["weight"]).expanduser().resolve()
    else:
        raise SystemExit("paths 没有 weight 键，请用 --weight 指向待诊断权重")
    if not weight.is_file():
        raise SystemExit(f"找不到待诊断权重：{weight}")
    frames = int(args.frames or protocol["audit"]["frames"])
    if frames <= 0:
        raise SystemExit("--frames 必须为正")
    output = paths_module.absolute(args.out)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    status_path.write_text(json.dumps({"status": "running", "gpu": args.gpu},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    try:
        summary = _main(protocol, paths, weight, frames, output, args, paths_module)
    except BaseException as error:
        status_path.write_text(json.dumps(
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise
    status_path.write_text(json.dumps({"status": "completed", "frames": summary["frames"]},
                                      ensure_ascii=False) + "\n", encoding="utf-8")


def _main(protocol, paths, weight, frames, output, args, paths_module):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import setup

    import model as experiment_model

    torch.cuda.set_device(0)
    device = torch.device("cuda")
    provenance = paths_module.enter_upstream(paths)

    from pointcept.datasets import build_dataset
    from pointcept.datasets.utils import collate_fn
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed
    import pointcept.models.point_transformer_v3.point_transformer_v3m1_image as image_module
    import pipeline

    # base 的 setup.build_config 读协议体顶层键（seed/epochs/max_lr/...），传 body 不传整份 JSON
    cfg, config_audit = setup.build_config(paths, protocol["protocol"], output, evaluate=True)
    cfg = default_setup(cfg)
    set_seed(protocol["protocol"]["seed"])
    cfg.dump(str(output / "audit_config.py"))

    weights, meta = load_weight_state(weight)
    model = build_model(cfg.model)
    model.load_state_dict(weights, strict=True)
    model = model.cuda(0)
    frozen = pipeline.freeze_vision(model)
    model.eval()

    experiment_model.install_forward(model)          # 只写 lab_image_valid，不换池化
    probe = AssignmentProbe(model, image_module)
    encoder_cache = EncoderCache(model.backbone.img_enc)
    dataset = pipeline.condition_dataset(build_dataset(cfg.data.test), "clean")
    if frames > len(dataset):
        raise SystemExit(f"--frames={frames} 超过验证集 {len(dataset)} 帧")

    pooling_accumulator, injection_accumulator = {}, {}
    fragment_count = 0
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for index in range(frames):
            frame = dataset[index]
            fragments = frame["fragment_list"]
            if not fragments:
                raise RuntimeError(f"帧缺少 fragment_list：{frame.get('name')}")
            for fragment in fragments:
                fragment_count += 1
                data = {key: (value.to(device) if hasattr(value, "to") else value)
                        for key, value in collate_fn([fragment]).items()}
                encoder_cache.reset()          # 本片段图像特征只算一次，两次前向共用
                probe.reset()
                probe.set_assignment("original")
                model(dict(data))
                original = SimpleNamespace(pooling=list(probe.pooling),
                                           injection=list(probe.injection))
                probe.reset()
                probe.set_assignment("masked")
                model(dict(data))
                masked = SimpleNamespace(pooling=list(probe.pooling),
                                         injection=list(probe.injection))
                if len(original.pooling) != len(masked.pooling) or \
                        len(original.injection) != len(masked.injection):
                    raise RuntimeError("两次前向的池化/反池化调用次数不一致，无法对齐比较")
                pooling_rows, injection_rows = compare_fragment(
                    original.pooling, masked.pooling, original.injection, masked.injection,
                    probe.unpools)
                aggregate(pooling_accumulator, pooling_rows)
                aggregate(injection_accumulator, injection_rows)
                del original, masked, pooling_rows, injection_rows, data
    seconds = time.perf_counter() - started
    probe.close()
    encoder_cache.close()

    pooling_table = summarize(pooling_accumulator)
    injection_table = summarize(injection_accumulator)
    total_valid = sum(int(entry.get("valid_rows", 0)) for entry in injection_table.values())
    total_valid_diff = sum(int(entry.get("valid_feature_diff", 0))
                           for entry in injection_table.values())
    total_inconsistent = sum(int(entry.get("injection_inconsistent", 0))
                             for entry in injection_table.values())
    total_contaminated = sum(int(entry.get("contaminated", 0)) for entry in pooling_table.values())
    total_empty = sum(int(entry.get("empty", 0)) for entry in pooling_table.values())
    total_clusters = sum(int(entry.get("clusters", 0)) for entry in pooling_table.values())
    if total_clusters == 0 or total_valid == 0:
        raise SystemExit("本次审计没有有效视觉点/簇，无法比较赋值；请核对数据与 image_mask")

    verdict = assignment_verdict(total_valid, total_valid_diff, total_inconsistent)

    summary = {
        "mode": "audit_assignment",
        "weight": str(weight),
        "weight_meta": {"epoch": meta["epoch"], "lab": meta["lab"],
                        "best_validation_miou": (meta["validation"] or {}).get("miou_pct")
                        if isinstance(meta["validation"], dict) else None},
        "frames": frames,
        "frame_selection": protocol["audit"]["frame_selection"],
        "passes": 2 * fragment_count,
        "tolerance": TOLERANCE,
        "pooling_table": pooling_table,
        "injection_table": injection_table,
        "level_mapping_note": "injection.source = 该级注入所复用的池化级（按张量对象匹配，"
                              "不猜）；raw = 最细层原始赋值；null = 未匹配（需核对上游结构）",
        "totals": {"clusters": total_clusters, "contaminated_clusters": total_contaminated,
                   "empty_clusters": total_empty, "valid_points": total_valid,
                   "valid_feature_diff": total_valid_diff,
                   "injection_inconsistent": total_inconsistent},
        "verdict": verdict,
        "initialization": {"dino": protocol["protocol"]["dino"], "frozen": frozen,
                           "loaded_weight": str(weight),
                           "note": "同权重重放：不训练、不改权重、不做优化器更新"},
        "protocol": protocol, "config_audit": config_audit, "provenance": provenance,
        "image_encoder": {"fragments_encoded": encoder_cache.computed,
                          "fragments_reused": encoder_cache.reused,
                          "note": "同一片段的两遍前向共用一次 DINOv2-L 前向；两遍唯一差别是池化归约"},
        "timing": {"seconds": seconds, "fragments": fragment_count,
                   "forward_passes": 2 * fragment_count,
                   "mean_ms_per_forward": 1000.0 * seconds / max(2 * fragment_count, 1)},
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
        "unverified": [
            "逐点图像赋值链是否与上游完全一致（本审计只看池化与注入输入的图像特征）",
            "两次前向的池化索引逐索引一致（已按簇数/观测数校验，未逐索引比对）",
            "150 帧 × 两次前向在 1024 通道下的显存峰值未在服务器实测"],
    }
    _write_table(output / "levels.csv", pooling_table, injection_table)
    _write_json(output / "summary.json", summary)
    print(f"[audit-assignment] frames={frames} 有效点={total_valid} "
          f"有效特征不同={total_valid_diff} 污染簇={total_contaminated} 空洞簇={total_empty}")
    print(verdict["statement"])
    return summary


if __name__ == "__main__":
    main()
