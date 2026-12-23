"""F 组评测：同一权重、同一次点前向，分别输出「修正后 F」「点头 z」「关闭视觉 m=0」。

口径（与 ``_ditr_base/evaluate.py`` 一致，只增加 F/Z 双输出与硬校验）：

- 读 ``model/model_best.pth``；全 6,019 帧、批量 1、默认单次恒等（``--tta 1``），
  ``--tta 10`` 为五尺度 × 原/翻；
- 逐 ``fragment_list`` 前向 -> ``index`` 累加概率 -> 质量归一化 -> ``origin_segment``/``inverse``
  回填**原始点**；
- F 与 z 各自回填后，按**原点自身掩码**选择：``m=1`` 取修正后概率，``m=0`` 取点头概率
  （十组 TTA 每一组都做同样选择，原始锥外点永远取点头）；
- 「关闭视觉（m=0）」由构造严格等于 z：同一权重同一次前向的 ``point_logits``，不做第二次前向；
  评测会断言三条输出的混淆矩阵逐元素一致；
- 硬校验：锥外（本点无有效图像）的 F 与 z 预测改动数必须为 0，否则直接失败；
- 记录错转对 / 对转错 / 错转另一错、锥内外改动点数、每层有效行占比、门控分布直方图。

用法（服务器，工作目录为仓库根）：

    python experiments/fusion/point_independent_correction/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/fusion/point_independent_correction/configs/f_group_50ep.json \\
        --weight runs/ditr_f_point_independent_correction_r01/model/model_best.pth \\
        --condition clean --tta 10 --gpu 0 \\
        --out runs/ditr_f_point_independent_correction_r01/eval
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ditr_base"
for _path in (str(BASE), str(HERE)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
PROJECT_ROOT = HERE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import numpy as np
import torch

import record

DEFAULT_CONFIG = HERE / "configs/f_group_50ep.json"
LEVEL_NAMES = ("40cm", "20cm", "10cm", "5cm")
GATE_BINS = 10
OUTPUT_NAMES = ("fused", "point_head", "closed_vision")


# ---------------------------------------------------------------- 逐票回退（V3）
TICKET_STAT_KEYS = ("tickets_total", "rep_writable_tickets", "accepted_tickets",
                    "fallback_illegal_tickets", "native_fallback_tickets",
                    "native_would_write_tickets", "native_blocked_tickets")


def _origin_mapping(frame, num_frame):
    """返回 (原点标签原值, 原点 -> 帧点的 inverse int64)；无 origin_segment 时原点即帧点。"""
    if "origin_segment" in frame:
        labels = np.asarray(frame["origin_segment"]).reshape(-1)
        inverse = np.asarray(frame["inverse"])
        if (inverse.shape != (len(labels),) or not np.issubdtype(inverse.dtype, np.integer)
                or (inverse < 0).any() or (inverse >= num_frame).any()):
            raise ValueError(f"原始点 inverse 映射非法：{frame.get('name')}")
        return labels, inverse.astype(np.int64)
    return np.asarray(frame["segment"]).reshape(-1), np.arange(num_frame, dtype=np.int64)


def ticket_eligible(origin_views, rep_views, rep_writable, original_mask=None):
    """一票（一个 TTA 变换）内某原点是否可写（纯函数，逐票回退的判定核心）。

    - 有逐视角信息（``origin_views``/``rep_views`` 均为 (N,6) 布尔）：该票可写当且仅当
      **原点自身合法视角 ∩ 代表点该票合法视角** 非空。只共享空集时禁止借代表点写入——
      即使代表点自身可写，该票也改用同一票的点头概率。
    - 缺逐视角信息（旧替身/旧输出）退化为 ``rep_writable``；若给 ``original_mask`` 再相与。
    返回 (N,) 布尔。
    """
    if origin_views is not None and rep_views is not None:
        if origin_views.dim() != 2 or origin_views.shape != rep_views.shape:
            raise ValueError(f"origin_views{tuple(origin_views.shape)} 与 rep_views"
                             f"{tuple(rep_views.shape)} 形状必须一致的 (N,V)")
        return (origin_views.bool() & rep_views.bool()).any(-1)
    eligible = rep_writable.bool()
    if original_mask is not None:
        eligible = eligible & original_mask.bool()
    return eligible


# ---------------------------------------------------------------- 逐帧双输出
def frame_outputs(model, frame, device, *, with_loss=False, skip_vision=False,
                  collect_stats=False, camera_names=None):
    """单帧：逐片段前向，同时得到 F（修正后）与 z（点头）的概率、掩码与原始点回填。

    V3 逐票回退（协议 02 §3）：每个原点经帧级 ``inverse`` 关联到代表帧点。
    上游 GridSample 的测试片段允许重复覆盖代表点，因此每一次片段中的预测都是一票：

    - 代表点该票可写（``correction_mask``）且 ``原点自身合法视角 ∩ 代表点该票合法视角``
      非空时，该票接受代表点的融合概率 ``P_F``；
    - 否则**非法票改用同一票、同一代表行上的点头概率 ``P_z``**（m=0 时 F=z 由构造成立），
      再按原协议对票累加、除以票数归一；不再用多票 any 一次性放行所有票。
    - 因此原点与代表点从无共同合格视角时，所有票都回退为纯点头，不会借代表点写入。

    旧替身没有 ``correction_views``/``original_views`` 时退化为旧 any-mask 判定，旧自检输出
    逐位不变。返回 dict（新增 ``ticket_stats`` 逐票计数）：

    - ``fused`` / ``point`` / ``closed``：**原始点**级概率（``closed`` 与 ``point`` 是同一张量）；
    - ``mask``：原点级「至少一票可写」掩码（另与 ``original_mask`` 相与）；
    - ``fused_transformed`` / ``point_transformed`` / ``mask_transformed``：变换点级（原口径）；
    - ``labels``：原始点标签；``ce_fused_sum`` / ``ce_point_sum`` / ``ce_points``：验证 loss 用；
    - ``layer_rows`` / ``layer_valid`` / ``gate_hist`` / ``gate_count``：机制统计（可关）。

    ``camera_names`` 是输入相机列的原始顺序（通常取 ``reader.camera_names``）。模型输出的
    ``correction_views`` 沿用该顺序；给出后这里按 ``CAMERA_ORDER`` 重排，再与同样已校准
    列序的 ``original_views`` 求交集。缺省保持调用方给的列序（旧替身/合成输入）。
    """
    from pointcept.datasets.utils import collate_fn

    classes = record.CLASSES
    segment = record.check_labels(np.asarray(frame["segment"]).reshape(-1))
    num_frame = len(segment)
    origin_labels_raw, inverse_np = _origin_mapping(frame, num_frame)
    num_origin = len(origin_labels_raw)
    inverse = torch.from_numpy(inverse_np).to(device)
    origin_views = frame.get("original_views")
    if origin_views is not None:
        origin_views = torch.as_tensor(np.asarray(origin_views), device=device, dtype=torch.bool)
        if tuple(origin_views.shape) != (num_origin, 6):
            raise ValueError(f"original_views 形状应为 {(num_origin, 6)}，实际 "
                             f"{tuple(origin_views.shape)}：{frame.get('name')}")
    original_mask = frame.get("original_mask")
    if original_mask is not None:
        original_mask = torch.as_tensor(np.asarray(original_mask), device=device,
                                        dtype=torch.bool).reshape(-1)
        if original_mask.numel() != num_origin:
            raise ValueError(f"original_mask 长度 {original_mask.numel()} 与原点数 "
                             f"{num_origin} 不一致：{frame.get('name')}")
    if camera_names is None:
        camera_names = frame.get("camera_names")
    view_order = None
    if camera_names is not None:
        from experiments.v3 import masks as v3_masks

        view_order = list(v3_masks.camera_permutation(tuple(camera_names)))

    # 帧点级：旧输出（十组 TTA 全部片段的概率和 / 质量）
    prob_fused = torch.zeros((num_frame, classes), device=device)
    prob_point = torch.zeros_like(prob_fused)
    mask_count = torch.zeros(num_frame, dtype=torch.int32, device=device)
    covered = torch.zeros(num_frame, dtype=torch.int32, device=device)
    # 原点级：逐票选择后的概率和与概率质量（按原协议除以质量归一）
    selected_fused = torch.zeros((num_origin, classes), device=device)
    selected_point = torch.zeros_like(selected_fused)
    selected_fused_mass = torch.zeros(num_origin, dtype=selected_fused.dtype, device=device)
    selected_point_mass = torch.zeros(num_origin, dtype=selected_point.dtype, device=device)
    origin_any_accepted = torch.zeros(num_origin, dtype=torch.bool, device=device)
    ticket_stats = {key: 0 for key in TICKET_STAT_KEYS}
    fragment_rows = torch.full((num_frame,), -1, dtype=torch.long, device=device)
    if origin_views is not None:
        origin_any = origin_views.any(-1)
    elif original_mask is not None:
        origin_any = original_mask
    else:
        origin_any = torch.ones(num_origin, dtype=torch.bool, device=device)

    layer_rows = torch.zeros(len(LEVEL_NAMES), dtype=torch.float64)
    layer_valid = torch.zeros(len(LEVEL_NAMES), dtype=torch.float64)
    gate_hist = torch.zeros(GATE_BINS, dtype=torch.float64)
    gate_count = 0
    ce_fused_sum = ce_point_sum = 0.0
    ce_points = 0
    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"测试帧缺少 fragment_list：{frame.get('name')}")

    def accumulate_tickets(index, fused_probability, point_probability, correction, reported, result):
        """对本片段覆盖的原点接受融合票或回退同一代表行的点头。"""
        fragment_rows.fill_(-1)
        fragment_rows[index] = torch.arange(index.numel(), device=device)
        rows = fragment_rows[inverse]
        origins = torch.nonzero(rows >= 0, as_tuple=True)[0]
        rep_index = rows[origins]
        if "v3_origin_global" in result:
            recovered, keep = record.origin_recovery_tickets(result, rows)
            present = torch.zeros(num_origin, dtype=torch.bool, device=device)
            present[recovered] = True
            remaining = ~present[origins]
            origins, rep_index = origins[remaining], rep_index[remaining]
            fused_ticket = torch.cat((fused_probability[rep_index], result["v3_origin_logits"][keep].softmax(-1)))
            point_ticket = torch.cat((point_probability[rep_index], result["v3_origin_point_logits"][keep].softmax(-1)))
            origins = torch.cat((origins, recovered))
            rep_index = torch.cat((rep_index, result["v3_origin_rep"][keep]))
        else:
            fused_ticket = fused_probability[rep_index]
            point_ticket = point_probability[rep_index]
        rep_writable = correction[rep_index]
        rep_views = reported[rep_index] if reported is not None else None
        eligible = ticket_eligible(
            origin_views[origins] if origin_views is not None else None,
            rep_views, rep_writable,
            original_mask[origins] if original_mask is not None else None)
        chosen_ticket = torch.where(eligible.unsqueeze(-1), fused_ticket, point_ticket)
        selected_fused.index_add_(0, origins, chosen_ticket)
        selected_point.index_add_(0, origins, point_ticket)
        # 原协议按概率质量和归一（每票 softmax 质量和≈1；被回退的票用同一票点头票的质量）。
        selected_fused_mass.index_add_(0, origins, chosen_ticket.sum(-1))
        selected_point_mass.index_add_(0, origins, point_ticket.sum(-1))
        origin_any_accepted[origins] |= eligible
        # 旧 any-mask 口径：代表点该票可写且原点自身有图 → 会写；其中不满足逐票共同视角的票被拦下。
        native_accept = rep_writable & origin_any[origins]
        ticket_stats["tickets_total"] += origins.numel()
        ticket_stats["rep_writable_tickets"] += int(rep_writable.sum())
        ticket_stats["accepted_tickets"] += int(eligible.sum())
        ticket_stats["fallback_illegal_tickets"] += int((rep_writable & ~eligible).sum())
        ticket_stats["native_fallback_tickets"] += int((~rep_writable).sum())
        ticket_stats["native_would_write_tickets"] += int(native_accept.sum())
        ticket_stats["native_blocked_tickets"] += int((native_accept & ~eligible).sum())

    for fragment in fragments:
        collated = collate_fn([fragment])
        data = {key: (value.to(device, non_blocking=True) if hasattr(value, "to") else value)
                for key, value in collated.items()}
        output = model.forward_point_only(data) if skip_vision else model(data)
        logits_fused = output["seg_logits"].float()
        logits_point = output["point_logits"].float()
        index = data["index"].long().reshape(-1)
        if logits_fused.shape[0] != index.numel() or logits_point.shape[0] != index.numel():
            raise ValueError(f"片段 logits 行数与 index 数量不一致：{frame.get('name')}")
        if int(index.min()) < 0 or int(index.max()) >= num_frame:
            raise ValueError(f"片段 index 超出帧点范围：{frame.get('name')}")
        if index.unique().numel() != index.numel():
            raise ValueError(f"单个片段内 index 重复：{frame.get('name')}")
        fused_probability = logits_fused.softmax(-1)
        point_probability = logits_point.softmax(-1)
        prob_fused.index_add_(0, index, fused_probability)
        prob_point.index_add_(0, index, point_probability)
        correction = output["correction_mask"].to(device).bool().reshape(-1)
        if correction.numel() != index.numel():
            raise ValueError(f"correction_mask 行数与 index 数量不一致：{frame.get('name')}")
        mask_count.index_add_(0, index, correction.int())
        covered.index_add_(0, index, torch.ones_like(index, dtype=covered.dtype))
        reported = None
        if "correction_views" in output:
            reported = output["correction_views"].to(device).bool()
            if reported.dim() != 2 or reported.shape[1] != 6 or reported.shape[0] != index.numel():
                raise ValueError(f"correction_views 形状异常：{tuple(reported.shape)}")
            if not torch.equal(reported.any(-1), correction):
                raise ValueError("correction_views.any(-1) 与 correction_mask 不一致")
            if view_order is not None and view_order != list(range(reported.shape[1])):
                reported = reported[:, view_order]
        accumulate_tickets(index, fused_probability, point_probability, correction, reported, output)
        if "correction_gate" in output and collect_stats:
            gate = output["correction_gate"].detach().float().reshape(-1).cpu()
            gate_hist += torch.histc(gate, bins=GATE_BINS, min=0.0, max=1.0).double()
            gate_count += int(gate.numel())
            for position, name in enumerate(LEVEL_NAMES):
                layer_rows[position] += float(output[f"lab_layer_rows_{name}"])
                layer_valid[position] += float(output[f"lab_layer_valid_{name}"])
        if with_loss:
            fragment_labels = torch.as_tensor(segment, device=device, dtype=torch.long)[index]
            keep = (fragment_labels >= 0) & (fragment_labels < classes)
            if bool(keep.any()):
                ce_fused_sum += float(torch.nn.functional.cross_entropy(
                    logits_fused[keep], fragment_labels[keep], reduction="sum"))
                ce_point_sum += float(torch.nn.functional.cross_entropy(
                    logits_point[keep], fragment_labels[keep], reduction="sum"))
                ce_points += int(keep.sum())
    if not bool((covered > 0).all()):
        raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
    masses = prob_fused.sum(-1, keepdim=True)
    if not bool(masses.gt(0).all()):
        raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
    prob_fused = prob_fused / masses
    prob_point = prob_point / prob_point.sum(-1, keepdim=True)
    if not bool((selected_fused_mass > 0).all()) or not bool((selected_point_mass > 0).all()):
        raise ValueError(f"存在未被任何票覆盖的原点：{frame.get('name')}")
    fused_origin = selected_fused / selected_fused_mass.unsqueeze(-1)
    point_origin = selected_point / selected_point_mass.unsqueeze(-1)
    mask_origin = origin_any_accepted
    if original_mask is not None:
        mask_origin = mask_origin & original_mask
    mask = mask_count > 0

    if "origin_segment" in frame:
        labels = origin_labels_raw
    else:
        labels = segment
    labels = record.check_labels(np.asarray(labels).reshape(-1))
    if len(labels) != len(fused_origin):
        raise ValueError(f"原始点标签与概率数量不一致：{frame.get('name')}")
    return {
        "fused": fused_origin,
        "point": point_origin,
        "closed": point_origin,
        "mask": mask_origin,
        "fused_transformed": prob_fused,
        "point_transformed": prob_point,
        "mask_transformed": mask,
        "labels": labels,
        "ticket_stats": ticket_stats,
        "ce_fused_sum": ce_fused_sum, "ce_point_sum": ce_point_sum, "ce_points": ce_points,
        "layer_rows": layer_rows, "layer_valid": layer_valid,
        "gate_hist": gate_hist, "gate_count": gate_count,
    }


# ---------------------------------------------------------------- 选择与纠错计数（纯函数，smoke 可测）
def select_by_mask(fused, point, mask):
    """原点级选择：``m=1`` 取修正后概率，``m=0`` 取点头概率（逐位）。"""
    if fused.shape != point.shape or fused.shape[0] != len(mask):
        raise ValueError("选择需要的 (F, z, m) 形状不一致")
    return torch.where(mask.to(fused.device).unsqueeze(-1), fused, point)


def transition_counts(predicted, labels, reference, classes=record.CLASSES):
    """同一批原始点上的纠错计数：错转对 / 对转错 / 错转另一错 / 改动点数。"""
    predicted = np.asarray(predicted).reshape(-1)
    reference = np.asarray(reference).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if not (len(predicted) == len(reference) == len(labels)):
        raise ValueError("纠错计数的预测/参照/标签长度不一致")
    keep = (labels >= 0) & (labels < classes)
    point_ok = reference == labels
    fused_ok = predicted == labels
    changed = predicted != reference
    return {
        "labelled_points": int(keep.sum()),
        "changed_points": int((changed & keep).sum()),
        "wrong_to_right": int((keep & ~point_ok & fused_ok).sum()),
        "right_to_wrong": int((keep & point_ok & ~fused_ok).sum()),
        "wrong_to_other_wrong": int((keep & ~point_ok & ~fused_ok & changed).sum()),
        "wrong_stays_wrong": int((keep & ~point_ok & ~fused_ok & ~changed).sum()),
        "net_correction": int((keep & ~point_ok & fused_ok).sum())
                          - int((keep & point_ok & ~fused_ok).sum()),
    }


def change_counts(predicted, reference, mask):
    """F 相对 z 的改动点数：锥内 / 锥外（锥外必须为 0 的硬校验）。"""
    predicted = np.asarray(predicted).reshape(-1)
    reference = np.asarray(reference).reshape(-1)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if not (len(predicted) == len(reference) == len(mask)):
        raise ValueError("改动计数长度不一致")
    changed = predicted != reference
    return {"changed_inside": int((changed & mask).sum()),
            "changed_outside": int((changed & ~mask).sum()),
            "inside_points": int(mask.sum()), "outside_points": int((~mask).sum())}


# ---------------------------------------------------------------- 评测工具（与 D0 同口径）
def absolute(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


tta_pipelines = record.tta_pipelines


def strata_masks(coords, frustum, labels, *, cell_size=1.0):
    coords = np.asarray(coords, dtype=np.float64)
    labels = np.asarray(labels)
    distance = np.linalg.norm(coords[:, :3], axis=1)
    cells = np.floor(coords / cell_size).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    boundary = np.zeros(len(coords), dtype=bool)
    observed = (labels >= 0) & (labels < record.CLASSES)
    if observed.any() and len(counts):
        low = np.full(len(counts), np.iinfo(np.int64).max, dtype=np.int64)
        high = np.full(len(counts), -1, dtype=np.int64)
        np.minimum.at(low, inverse[observed], labels[observed])
        np.maximum.at(high, inverse[observed], labels[observed])
        boundary = (high > low)[inverse]
    frustum = np.asarray(frustum, dtype=bool)
    return {
        "all": np.ones(len(coords), dtype=bool),
        "dist_0_20": distance < 20.0,
        "dist_20_40": (distance >= 20.0) & (distance < 40.0),
        "dist_40_plus": distance >= 40.0,
        "boundary": boundary,
        "interior": ~boundary,
        "frustum_in": frustum,
        "frustum_out": ~frustum,
    }


def accumulate_strata(matrices, masks, predicted, labels):
    labels = record.check_labels(labels)
    keep_all = (labels >= 0) & (labels < record.CLASSES)
    for name, mask in masks.items():
        matrix = matrices.setdefault(name, np.zeros((record.CLASSES, record.CLASSES),
                                                   dtype=np.int64))
        keep = mask & keep_all
        if not keep.any():
            continue
        matrix += record.matrix_from(predicted[keep], labels[keep])
    return matrices


def stratum_miou_diff(fused, point):
    out = {}
    for name in sorted(set(fused) & set(point)):
        out[name] = fused[name]["miou_pct"] - point[name]["miou_pct"]
    return out


# ---------------------------------------------------------------- 入口
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", help="paths.json（与 D0 同一份）")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="F 组协议 JSON")
    parser.add_argument("--condition", choices=("clean", "only_front", "none"), help="输入条件")
    parser.add_argument("--tta", type=int, choices=(1, 10), default=1,
                        help="测试增强组数：1=单次恒等；10=五尺度×原/翻")
    parser.add_argument("--weight", help="待评权重，默认 <train-out>/model/model_best.pth")
    parser.add_argument("--train-out", help="训练输出目录；与 --weight 二选一")
    parser.add_argument("--out", help="评测根目录；结果写 <out>/<condition>/summary.json")
    parser.add_argument("--weight-role", choices=("best", "last"), default=None,
                        help="V3 必填：显式声明权重角色 best|last；旧协议缺省保持 model_best.pth")
    parser.add_argument("--head", choices=("fused", "point_head", "closed_vision", "all"),
                        default=None,
                        help="V3 输出头；一次前向同时给出 fused/point_head/closed_vision，"
                             "三个头目录都会按同一权重隔离写出。旧协议忽略")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--skip-vision", action="store_true",
                        help="仅 none：直接跑纯点路径输出 z（跳过视觉编码），数值应与全前向的 z 一致")
    parser.add_argument("--allow-subset", action="store_true", help="允许少于 6019 帧（调试用）")
    parser.add_argument("--self-check", action="store_true",
                        help="无数据/GPU：import、纯函数与合成层级 Point 自检（调用 smoke.py）")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.self_check:
        import smoke

        passed = smoke.run()
        print("自检通过：")
        for name in passed:
            print(f"  - {name}")
        return
    for name in ("paths", "out", "condition"):
        if getattr(args, name) is None:
            raise SystemExit(f"评测需要 --{name}（--self-check 除外）")
    if args.skip_vision and args.condition != "none":
        raise SystemExit("--skip-vision 只对 none 条件有意义（有图时必须跑视觉分支）")
    if not args.weight and not args.train_out:
        raise SystemExit("评测需要 --weight（model_best.pth）或 --train-out（训练输出目录）")
    output_root = absolute(args.out)
    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    v3_enabled = bool((protocol.get("v3") or {}).get("enabled"))
    if v3_enabled:
        if args.weight_role is None:
            raise SystemExit("V3 评测必须显式传 --weight-role best|last")
        if not args.weight or args.train_out:
            raise SystemExit("V3 评测必须显式传 --weight 真实路径，不用 --train-out 隐式选权重")
        if output_root.name != "eval":
            raise SystemExit("V3 评测 --out 必须是 <run_dir>/eval")
    import paths as paths_module

    paths = paths_module.load(args.paths)
    weight = (absolute(args.weight) if args.weight
              else absolute(Path(args.train_out) / "model/model_best.pth"))
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}（评测只读 model_best.pth）")
    preloaded_state = None
    if v3_enabled:
        from experiments.v3 import checkpoint as v3_checkpoint

        # 权重只读盘/哈希一次：后续 _main 直接用这份已校验 payload 与元数据。
        preloaded_state, weight_meta = v3_checkpoint.load_weight_for_eval_with_report(
            weight, args.weight_role, protocol, tta=args.tta)
        heads = ("fused", "point_head", "closed_vision")
        head_dirs = {
            head: v3_checkpoint.evaluation_output_dir(
                output_root.parent, run_id=protocol["v3"]["run_id"], role=args.weight_role,
                tta=args.tta, condition=args.condition, head=head,
                epoch=weight_meta["epoch"], protocol_hash=weight_meta["protocol_hash"],
                weight_hash=weight_meta["weight_hash"])
            for head in heads
        }
        condition_out = head_dirs["fused"]
    else:
        head_dirs = None
        weight_meta = None
        condition_out = output_root / args.condition
        condition_out.mkdir(parents=True, exist_ok=True)
    status_path = condition_out / "status.json"
    status_path.write_text(json.dumps({"status": "running", "gpu": args.gpu,
                                       "condition": args.condition,
                                       "skip_vision": bool(args.skip_vision),
                                       "role": args.weight_role or "best", "tta": args.tta,
                                       "head": "fused"},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    try:
        summary = _main(args, protocol, paths, weight, condition_out, paths_module,
                        state=preloaded_state, weight_meta=weight_meta)
    except BaseException as error:
        status_path.write_text(json.dumps(
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise
    if v3_enabled:
        for head, directory in head_dirs.items():
            if head == "fused":
                head_summary = summary
            else:
                head_summary = dict(summary)
                head_summary.update({
                    "head": head,
                    "overall": summary["outputs"][head]["overall"],
                    "per_class": summary["outputs"][head]["per_class"],
                    "strata": summary["outputs"][head]["strata"],
                    "scene_confusion": summary["scene_confusion_point_head"],
                    "regions": summary.get("regions_point_head"),
                })
                record.write_json(directory / "summary.json", head_summary)
            (directory / "status.json").write_text(json.dumps({
                "status": "completed", "condition": args.condition, "role": args.weight_role,
                "tta": args.tta, "head": head,
                "test_aug_count": summary["test_aug_count"],
                "outside_changes_zero": summary["comparison"]["hard_checks"]["outside_changes_zero"],
            }, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        status_path.write_text(json.dumps({"status": "completed", "condition": args.condition,
                                           "test_aug_count": summary["test_aug_count"],
                                           "outside_changes_zero": summary["comparison"]
                                           ["hard_checks"]["outside_changes_zero"]},
                                          ensure_ascii=False) + "\n", encoding="utf-8")


def _main(args, protocol, paths, weight, output, paths_module, *, state=None, weight_meta=None):
    v3_enabled = bool((protocol.get("v3") or {}).get("enabled"))
    if v3_enabled:
        selected_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
        if selected_gpu is not None and selected_gpu != str(args.gpu):
            raise SystemExit(f"评测器不得二次覆盖已选卡：环境={selected_gpu} 参数={args.gpu}")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import checkpoint
    import pipeline
    import setup

    from model import freeze_vision, install

    if v3_enabled:
        from experiments.v3 import checkpoint as v3_checkpoint

        if state is None or weight_meta is None:
            state, weight_meta = v3_checkpoint.load_weight_for_eval_with_report(
                weight, args.weight_role, protocol, tta=args.tta)
    else:
        state = checkpoint.load_best_state(weight)
    saved_run = (state.get("lab") or {}).get("run_id")
    if saved_run != protocol["id"]:
        raise SystemExit(f"权重记录的 run_id={saved_run} 与协议 {protocol['id']} 不一致")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    provenance = paths_module.enter_upstream(paths)

    import importlib

    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed

    image_api = importlib.import_module(
        "pointcept.models.point_transformer_v3.point_transformer_v3m1_image")

    cfg, audit = setup.build_config(paths, protocol, output, evaluate=True)
    cfg = default_setup(cfg)
    set_seed(protocol["protocol"]["seed"])
    cfg.dump(str(output / "eval_config.py"))

    model = build_model(cfg.model)
    frozen = freeze_vision(model)
    correction = install(model, image_api,
                         loss_weight=protocol["fusion"]["point_loss_weight"],
                         conditions=tuple((protocol.get("v3") or {}).get("conditions") or ()),
                         protocol=protocol)
    correction_parameters = sum(parameter.numel() for parameter in correction.parameters())
    non_correction_parameters = sum(parameter.numel() for parameter in model.parameters()
                                    if parameter.requires_grad)
    stripped = {key.removeprefix("module."): value for key, value in state["state_dict"].items()}
    model.load_state_dict(stripped, strict=True)
    model.to(device).eval()
    model = model.module if hasattr(model, "module") else model
    print(f"[F] 修正头可训练参数={correction_parameters:,} "
          f"整网可训练参数={non_correction_parameters:,}")

    pipelines = tta_pipelines(protocol, args.tta)
    cfg.data.test.test_cfg.aug_transform = pipelines
    from experiments.v3.data_wiring import configure_evaluation_dataset
    dataset = configure_evaluation_dataset(build_dataset(cfg.data.test), protocol, args.condition,
                                           pipeline=pipeline, tta=args.tta)
    frames = len(dataset)
    if frames != record.VALIDATION_FRAMES and not args.allow_subset:
        raise SystemExit(f"评测帧数 {frames} 与协议登记值 {record.VALIDATION_FRAMES} 不一致"
                         "（确需子集请加 --allow-subset）")

    scene_mapping = record.frame_scene_map(paths, [dataset.get_data_name(i) for i in range(frames)])
    scene_tokens, scene_rows = record.scene_layout(
        scene_mapping, [dataset.get_data_name(i) for i in range(frames)])
    scene_matrix = np.zeros((len(scene_tokens), record.CLASSES * record.CLASSES), dtype=np.int64)
    scene_matrix_point = np.zeros_like(scene_matrix)

    matrix_fused = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
    matrix_point = np.zeros_like(matrix_fused)
    region_names = ("front", "other", "outside")
    regions_fused = ({name: np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
                      for name in region_names} if v3_enabled else None)
    regions_point = ({name: np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
                      for name in region_names} if v3_enabled else None)
    strata_fused, strata_point = {}, {}
    fused_seconds = []
    changes = {"changed_inside": 0, "changed_outside": 0,
               "inside_points": 0, "outside_points": 0}
    outside_changes_all_tta = 0
    transitions = None
    closed_equals_point = True
    fallback_totals = {key: 0 for key in TICKET_STAT_KEYS}
    layer_rows = np.zeros(len(LEVEL_NAMES), dtype=np.int64)
    layer_valid = np.zeros(len(LEVEL_NAMES), dtype=np.int64)
    gate_hist = np.zeros(GATE_BINS, dtype=np.float64)
    gate_count = 0
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for index in range(frames):
            started = time.perf_counter()
            frame = dataset[index]
            reader = dataset.get_data
            coords, frustum, labels = reader.original
            frame["original_mask"] = frustum
            # V3：原点自身逐视角合法掩码（由 NamedCameraReader 在原始坐标/原始六路上算好）；
            # 旧 reader 没有该属性时 frame_outputs 退化为旧 any-mask 判定。
            origin_views = getattr(reader, "origin_legal_views", None)
            if origin_views is not None:
                frame["original_views"] = origin_views
            outputs = frame_outputs(model, frame, device, skip_vision=args.skip_vision,
                                    collect_stats=not args.skip_vision,
                                    camera_names=getattr(reader, "camera_names", None))
            for key, value in outputs.get("ticket_stats", {}).items():
                fallback_totals[key] = fallback_totals.get(key, 0) + int(value)
            closed_equals_point &= bool(torch.equal(outputs["closed"], outputs["point"]))
            predicted_fused = outputs["fused"].argmax(-1).cpu().numpy()
            predicted_point = outputs["point"].argmax(-1).cpu().numpy()
            if regions_fused is not None:
                raw6 = np.asarray(dataset.get_data.raw6, dtype=bool)
                observed = (labels >= 0) & (labels < record.CLASSES)
                any_view = raw6.any(-1)
                for name, keep in (("front", raw6[:, 0] & observed),
                                   ("other", any_view & ~raw6[:, 0] & observed),
                                   ("outside", ~any_view & observed)):
                    if keep.any():
                        regions_fused[name] += record.matrix_from(predicted_fused[keep], labels[keep])
                        regions_point[name] += record.matrix_from(predicted_point[keep], labels[keep])
            local = change_counts(predicted_fused, predicted_point, outputs["mask"].cpu().numpy())
            outside_changes_all_tta += local["changed_outside"]
            for key in changes:
                changes[key] += local[key]
            if not args.skip_vision:
                layer_rows += outputs["layer_rows"].astype(np.int64)
                layer_valid += outputs["layer_valid"].astype(np.int64)
                gate_hist += outputs["gate_hist"]
                gate_count += outputs["gate_count"]
            masks = strata_masks(coords, frustum, labels)
            matrix_fused += record.matrix_from(predicted_fused, labels)
            matrix_point += record.matrix_from(predicted_point, labels)
            scene_matrix[scene_rows[index]] += record.matrix_from(predicted_fused, labels).reshape(-1)
            scene_matrix_point[scene_rows[index]] += record.matrix_from(predicted_point, labels).reshape(-1)
            accumulate_strata(strata_fused, masks, predicted_fused, labels)
            accumulate_strata(strata_point, masks, predicted_point, labels)
            transitions = transitions or {"labelled_points": 0}
            local = transition_counts(predicted_fused, labels, predicted_point)
            for key, value in local.items():
                transitions[key] = transitions.get(key, 0) + value
            fused_seconds.append(time.perf_counter() - started)

    if outside_changes_all_tta != 0 or changes["changed_outside"] != 0:
        raise RuntimeError(f"锥外改动点数 = {outside_changes_all_tta}"
                           f"（恒等组 {changes['changed_outside']}），违反 m=0 硬约束（{output}）")
    if not closed_equals_point:
        raise RuntimeError("「关闭视觉 m=0」与点头 z 不是同一输出（同一次前向假设被破坏）")

    seconds = np.asarray(fused_seconds, dtype=np.float64)
    metrics_fused = record.scores(matrix_fused)
    metrics_point = record.scores(matrix_point)
    strata_fused_scores = {name: record.scores(value) for name, value in sorted(strata_fused.items())}
    strata_point_scores = {name: record.scores(value) for name, value in sorted(strata_point.items())}
    layers = {}
    for position, name in enumerate(LEVEL_NAMES):
        rows = int(layer_rows[position])
        layers[name] = {
            "rows": rows, "valid_rows": int(layer_valid[position]),
            "valid_row_ratio": (float(layer_valid[position]) / rows) if rows else None,
        }
    gate = {
        "bins": GATE_BINS, "range": [0.0, 1.0], "count": int(gate_count),
        "histogram": [float(value) for value in gate_hist],
        "histogram_normalized": ([float(value) / gate_count for value in gate_hist]
                                 if gate_count else None),
        "mean": (float((gate_hist * ((np.arange(GATE_BINS) + 0.5) / GATE_BINS)).sum()) / gate_count
                 if gate_count else None),
        "note": "统计对象为本点有图（m=1）的点；各层有效行占比见 layers",
    }
    summary = {
        "condition": args.condition, "weight": str(weight), "frames": frames,
        "test_aug_count": len(pipelines), "tta": args.tta, "tta_pipelines": pipelines,
        "skipped_vision": bool(args.skip_vision),
        "best_epoch": state.get("epoch"),
        "epoch": state.get("epoch"),
        "role": (args.weight_role or "best"),
        "weight_role": (args.weight_role or "best"),
        "v3_weight": weight_meta,
        "head": "fused",
        "best_validation_miou": (state.get("validation") or {}).get("miou_pct"),
        "run_id": saved_run, "protocol_id": protocol["id"],
        "point_level": protocol["fusion"]["eval"]["point_level"],
        "condition_semantics": {
            "clean": "六路相机原始掩码",
            "only_front": "只保留 CAM_FRONT，其余相机 image_mask 关闭；模型结构与图像前向不变",
            "none": "六路 image_mask 全关；F 的修正掩码 m 全为 0，三条输出同为点头 z",
        }[args.condition],
        "outputs": {
            "fused": {"overall": metrics_fused, "per_class": metrics_fused["per_class"],
                      "strata": strata_fused_scores},
            "point_head": {"overall": metrics_point, "per_class": metrics_point["per_class"],
                           "strata": strata_point_scores},
            "closed_vision": {
                "overall": metrics_point, "per_class": metrics_point["per_class"],
                "strata": strata_point_scores,
                "note": "m=0 输出与 point_head 由构造严格同值（同一张量）；不另做第二次前向",
            },
        },
        "comparison": {
            "fused_minus_point_miou_pct": metrics_fused["miou_pct"] - metrics_point["miou_pct"],
            "fused_minus_point_strata_miou_pct": stratum_miou_diff(strata_fused_scores,
                                                                   strata_point_scores),
            "transitions": transitions,
            "changes": {**changes, "changed_outside_all_tta": int(outside_changes_all_tta)},
            "hard_checks": {
                "outside_changes_zero": (outside_changes_all_tta == 0
                                         and changes["changed_outside"] == 0),
                "outside_changes_all_tta": int(outside_changes_all_tta),
                "closed_equals_point": bool(closed_equals_point),
                "note": "锥外 = 本点自身无有效图像（m=0）；该处 F 与 z 逐位相同，改动必为 0。"
                        "changes 里的改动数按恒等组统计；all_tta 是十组各自独立统计的合计",
            },
            "table_map": {
                "F_minus_D0": "本文件 outputs.fused 与 D0 同条件评测（_ditr_base）相减；两组各自完整训练",
                "fused_vs_point_head": "本文件 outputs.fused 与 outputs.point_head（同权重同一次前向）",
                "point_vs_independent_point_reference": "本文件 outputs.point_head；严格归因需另训同种子同协议的纯点模型，本文件只能作系统参考",
            },
        },
        "layers": layers,
        "gate": gate,
        "fallback": {
            **fallback_totals,
            "accepted_coverage": (fallback_totals["accepted_tickets"]
                                  / fallback_totals["tickets_total"])
            if fallback_totals["tickets_total"] else None,
            "native_write_coverage": (fallback_totals["native_would_write_tickets"]
                                      / fallback_totals["tickets_total"])
            if fallback_totals["tickets_total"] else None,
            "native_minus_ticket_write_tickets": (fallback_totals["native_would_write_tickets"]
                                                   - fallback_totals["accepted_tickets"]),
            "per_ticket_fallback_changed_result": bool(
                fallback_totals["native_blocked_tickets"] > 0
                or fallback_totals["fallback_illegal_tickets"] > 0),
            "note": "V3 逐票回退：票=TTA 变换组（一组片段恰好首次覆盖全部帧点）。每原点经帧级 inverse "
                    "关联代表帧点；仅当原点自身合法视角 ∩ 代表点该票合法视角非空才接受该票融合概率，"
                    "否则该票改用同一票点头概率后再按票累加/归一。tickets_total=原点×票；"
                    "fallback_illegal_tickets=代表点可写但无共同合法视角的票（被拦下）；"
                    "native_fallback_tickets=代表点该票本身不可写（F=z，天然回退）；"
                    "native_would_write_tickets/native_blocked_tickets=旧 any-mask 口径会写/其中被逐票拦下的票；"
                    "write coverage 见 accepted_coverage 与 native_write_coverage。",
        },
        "frustum": {
            "definition": "m = 本点自身有效掩码（image_mask & 坐标有限 & 落在特征图内）；V3 评测另按"
                          "每票原点合法视角 ∩ 代表点该票合法视角回退，mask 为至少一票可写",
            "inside_points": changes["inside_points"], "outside_points": changes["outside_points"],
            "note": "与 D0 分层的 frustum_in/out 口径不同：D0 用 image_mask.any(-1)，F 用更严格的 m",
        },
        "strata_definition": {
            "dist": "原始点传感器坐标欧氏距离 [0,20) / [20,40) / [40,∞) m",
            "boundary": "1 m 体素内标签极差 > 0（同格异类）",
            "frustum": "按当前条件的逐点投影掩码（clean=六路原始视锥；none 全在视锥外）",
        },
        "scenes": len(scene_tokens),
        "scene_confusion": {token: scene_matrix[row].tolist()
                            for row, token in enumerate(scene_tokens)},
        "scene_confusion_point_head": {token: scene_matrix_point[row].tolist()
                                       for row, token in enumerate(scene_tokens)},
        "timing": {"frames": frames, "total_seconds": float(seconds.sum()),
                   "mean_ms": float(1000 * seconds.mean()),
                   "median_ms": float(1000 * np.median(seconds)),
                   "p95_ms": float(1000 * np.percentile(seconds, 95))},
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()),
        "initialization": {
            "initial_weight": ("empty（训练时）；本次评测加载 V3 "
                               f"{args.weight_role or 'best'} 权重" if v3_enabled
                               else "empty（训练时）；本次评测加载 model_best.pth"),
            "dino": protocol["protocol"]["dino"],
            "dino_config_switch": audit["dinov2_frozen_config"],
            "frozen": frozen,
        },
        "fusion": protocol["fusion"],
        "parameters": {"correction_head": int(correction_parameters),
                       "trainable_total": int(non_correction_parameters)},
        "protocol": protocol, "config_audit": audit, "provenance": provenance,
        "unimplemented": {
            "skip_vision_full_forward_equivalence": "none 下 --skip-vision 与不跳过的 z 是否逐位一致"
                                                   "只在 smoke 的合成数据上验证；服务器需实测",
            "transitions_tta_sum": "transitions 与输出指标都基于十组 TTA 的概率和；"
                                   "--tta 1 时是单次恒等前向",
        },
    }
    if regions_fused is not None:
        summary["regions"] = {name: value.tolist() for name, value in regions_fused.items()}
        summary["regions_point_head"] = {name: value.tolist()
                                         for name, value in regions_point.items()}
    record.write_json(output / "summary.json", summary)
    print(f"[{args.condition}/tta{len(pipelines)}] frames={frames} "
          f"F mIoU={metrics_fused['miou_pct']:.2f} z mIoU={metrics_point['miou_pct']:.2f} "
          f"改动内/外={changes['changed_inside']}/{changes['changed_outside']} "
          f"净改对/错转对/对转错={transitions['net_correction']}/"
          f"{transitions['wrong_to_right']}/{transitions['right_to_wrong']} "
          f"中位耗时={summary['timing']['median_ms']:.1f} ms/帧")
    return summary


if __name__ == "__main__":
    main()
