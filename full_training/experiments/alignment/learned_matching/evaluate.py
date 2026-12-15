"""评测：7 条件 + 未训练泛化（俯仰/组合）+ 全部指标 + 分距离/六路分相机（§5.2「计分防偏」）。

**固定分母**：全部指标在**原始参考点集合**上算——名义（未扰动）标定下图内且正深度的抽样点。
抽样点中名义参考在图外的部分不进误差分母，只计入「图外率」；修正把点推出画面**不从分母删除**，
按 §5.2 记 64 px。因此不会出现「接受点变少 → 误差看起来降低」的口径。

三条对照在主表里并排：

| 变体 | 含义 |
|---|---|
| ``input`` | 直接用失准投影（=「直接投影 = 零偏移对照」） |
| ``pointwise`` | 网络逐点输出（A：预测像素；B：预测三维坐标再投影） |
| ``fitted`` | 逐点输出 → 共享 Kabsch 求解器拟合**共同姿态** → 作用到全帧点再投影 |

指标：投影成功率、误差中位数/P90/截断均值、2/5/10 像素命中率、拒绝率、图外率、超出搜索窗口比例、
接受样本的未截断统计、帧级旋转/平移误差、正常条件误修率；另按距离档（[0,20)/[20,40)/[40,∞)）
与六路相机分表。

**不宣称总体改进的方式**：所有变体共用同一批参考点；接受样本误差与全点截断误差同时给出；
不做「只在两方法都接受的点上比较」。

用法：

    python experiments/alignment/learned_matching/evaluate.py --method local \\
        --paths configs/paths.local.json --checkpoint runs/matching_local_r01/model/model_best.pth \\
        --out runs/matching_local_r01/eval --conditions all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parents[3]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[3]))

import data as datamod                                       # noqa: E402
import paths as pathmod                                      # noqa: E402
import solve                                                 # noqa: E402
from pointcloud_lab.common import (git_state, read_json, replace_record,  # noqa: E402
                                   timestamp, write_json)

METHOD_MODULES = {"local": "model_local", "coords": "model_coords"}
VARIANTS = ("input", "pointwise", "fitted")
UNTRUNCATED_HIGH = 256.0


# ---------------------------------------------------------------- 直方图 / 累计器
class Histogram:
    """固定分箱直方图（口径同 ``geometry_calibration/evaluate.py``：只保留可复算的分位数）。"""

    def __init__(self, high, width, low=0.0):
        if width <= 0 or high <= low:
            raise ValueError("直方图要求 width > 0 且 high > low")
        self.low, self.high, self.width = float(low), float(high), float(width)
        self.bins = np.zeros(max(1, int(round((high - low) / width))), dtype=np.int64)
        self.count, self.total = 0, 0.0

    def add(self, values):
        values = np.asarray(values, np.float64).ravel()
        if not values.size:
            return
        bounded = np.clip(np.where(np.isfinite(values), values, self.high), self.low, self.high)
        index = np.clip(((bounded - self.low) / self.width).astype(np.int64), 0,
                        len(self.bins) - 1)
        self.bins += np.bincount(index, minlength=len(self.bins))
        self.count += int(values.size)
        self.total += float(bounded.sum())

    def merge(self, other):
        self.bins += other.bins
        self.count += other.count
        self.total += other.total

    def mean(self):
        return None if not self.count else self.total / self.count

    def quantile(self, level):
        if not self.count:
            return None
        cumulative = np.cumsum(self.bins)
        target = float(level) * self.count
        index = int(min(np.searchsorted(cumulative, target, side="left"), len(self.bins) - 1))
        before = cumulative[index - 1] if index else 0
        fraction = (target - before) / max(int(self.bins[index]), 1)
        return self.low + (index + float(np.clip(fraction, 0.0, 1.0))) * self.width


def rate(numerator, denominator):
    """空分母返回 ``null``（不把「无样本」当 0 分）。"""
    if denominator in (None, 0) or numerator is None:
        return None
    return float(numerator) / float(denominator)


class Board:
    """一个变体在一组点上的累计：全点截断误差 + 接受样本未截断误差 + 命中/拒绝/图外。

    ``rejected=None`` 表示**这个方法没有拒绝机制**（方法 B 没有拒绝头）：拒绝率记 ``null``，
    不把「没有拒绝头」误写成「拒绝率 0%」。
    """

    def __init__(self, clip=None):
        self.clip = float(pathmod.CLIP_PX if clip is None else clip)
        self.truncated = Histogram(self.clip, 0.02)
        self.accepted = Histogram(UNTRUNCATED_HIGH, 0.1)
        self.hits = {int(value): 0 for value in pathmod.HIT_PIXELS}
        self.reference = self.success = self.accepted_points = 0
        self.rejected = self.out_of_frame = self.beyond = 0

    def add(self, error, usable, inside, beyond, rejected):
        """``error``：未截断像素误差；``usable``：有输出；``inside``：输出在图内。"""
        error = np.asarray(error, np.float64)
        usable = np.asarray(usable, bool)
        inside = np.asarray(inside, bool)
        count = int(len(error))
        self.reference += count
        if rejected is None:
            self.rejected = None
        elif self.rejected is not None:
            self.rejected += int(np.asarray(rejected, bool).sum())
        self.out_of_frame += int((~inside).sum())
        self.beyond += int(np.asarray(beyond, bool).sum())
        # 被拒绝 = 没有输出：即使调用方把 usable 误标成 True，也按「无输出记 64 px」处理
        ok = usable & inside & (rejected is None or ~np.asarray(rejected, bool))
        self.success += int(ok.sum())
        value = np.where(ok, np.clip(np.nan_to_num(error, nan=self.clip, posinf=self.clip),
                                    0.0, self.clip), self.clip)
        self.truncated.add(value)
        for threshold in self.hits:
            self.hits[threshold] += int((ok & (error <= threshold)).sum())
        accepted = np.nan_to_num(error[ok], nan=UNTRUNCATED_HIGH, posinf=UNTRUNCATED_HIGH)
        self.accepted.add(accepted)
        self.accepted_points += int(len(accepted))

    def merge(self, other):
        self.truncated.merge(other.truncated)
        self.accepted.merge(other.accepted)
        for threshold in self.hits:
            self.hits[threshold] += other.hits[threshold]
        if other.rejected is None or self.rejected is None:
            self.rejected = None
        else:
            self.rejected += other.rejected
        for name in ("reference", "success", "accepted_points", "out_of_frame", "beyond"):
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def summary(self):
        return {
            "reference_points": int(self.reference),
            "projection_success_rate_pct": (rate(self.success, self.reference) * 100.0
                                            if self.reference else None),
            "truncated_error": {"mean": self.truncated.mean(),
                                "median": self.truncated.quantile(0.5),
                                "p90": self.truncated.quantile(0.9),
                                "resolution": self.truncated.width,
                                "clip_px": self.clip},
            "hit_rate_pct": {str(threshold): (rate(self.hits[threshold], self.reference) * 100.0
                                              if self.reference else None)
                             for threshold in self.hits},
            "rejection_rate_pct": (None if self.rejected is None or not self.reference
                                   else float(self.rejected) / self.reference * 100.0),
            "out_of_frame_rate_pct": (rate(self.out_of_frame, self.reference) * 100.0
                                      if self.reference else None),
            "beyond_search_window_pct": (rate(self.beyond, self.reference) * 100.0
                                         if self.reference else None),
            "accepted_error": {"count": int(self.accepted_points),
                               "mean": self.accepted.mean(),
                               "median": self.accepted.quantile(0.5),
                               "p90": self.accepted.quantile(0.9),
                               "truncated": False},
        }


class FrameScores:
    """一次评测的全部累计：三个变体 × (整体 / 距离档 / 相机)。"""

    def __init__(self, detail=False):
        self.detail = bool(detail)
        self.overall = {variant: Board() for variant in VARIANTS}
        self.bands = ({name: {variant: Board() for variant in VARIANTS}
                       for name in pathmod.BAND_NAMES} if self.detail else {})
        self.cameras = ({name: {variant: Board() for variant in VARIANTS}
                         for name in pathmod.RING} if self.detail else {})
        self.frames = 0
        self.pose = {"frames": 0, "fit_ok": 0, "deviation": 0,
                     "rotation": Histogram(90.0, 0.01), "translation": Histogram(5.0, 0.0005),
                     "inlier_fraction": Histogram(1.0, 0.001)}

    def add(self, result):
        self.frames += 1
        beyond = result["beyond"]
        for variant in VARIANTS:
            block = result[variant]
            rejected = block["rejected"]
            board = self.overall[variant]
            board.add(block["error"], block["usable"], block["inside"], beyond, rejected)
            if self.detail:
                for position, name in enumerate(pathmod.BAND_NAMES):
                    mask = result["band"] == position
                    self.bands[name][variant].add(
                        block["error"][mask], block["usable"][mask], block["inside"][mask],
                        beyond[mask], None if rejected is None else rejected[mask])
                for name in pathmod.RING:
                    # 每帧只有一台相机（按帧号轮换），相机是**帧级**标识而不是逐点掩码
                    if result["camera"] != name:
                        continue
                    self.cameras[name][variant].add(
                        block["error"], block["usable"], block["inside"], beyond, rejected)
        pose = result["pose"]
        self.pose["frames"] += 1
        if pose["ok"]:
            self.pose["fit_ok"] += 1
            self.pose["deviation"] += int(pose["deviation"])
            self.pose["rotation"].add([pose["rotation_error_deg"]])
            self.pose["translation"].add([pose["translation_error_m"]])
            self.pose["inlier_fraction"].add([pose["inlier_fraction"]])

    def merge(self, other):
        for variant in VARIANTS:
            self.overall[variant].merge(other.overall[variant])
            for name in self.bands:
                self.bands[name][variant].merge(other.bands[name][variant])
            for name in self.cameras:
                self.cameras[name][variant].merge(other.cameras[name][variant])
        self.frames += other.frames
        self.pose["frames"] += other.pose["frames"]
        self.pose["fit_ok"] += other.pose["fit_ok"]
        self.pose["deviation"] += other.pose["deviation"]
        for key in ("rotation", "translation", "inlier_fraction"):
            self.pose[key].merge(other.pose[key])

    def summary(self):
        payload = {"frames": int(self.frames),
                   "selection_metric": "fitted 变体的截断平均像素误差（越小人越好）",
                   "variants": {variant: self.overall[variant].summary()
                                for variant in VARIANTS},
                   "pose": {"frames": int(self.pose["frames"]),
                            "fit_ok_rate_pct": (rate(self.pose["fit_ok"],
                                                     self.pose["frames"]) * 100.0
                                                if self.pose["frames"] else None),
                            "rotation_error_deg": {"mean": self.pose["rotation"].mean(),
                                                   "median": self.pose["rotation"].quantile(0.5),
                                                   "p90": self.pose["rotation"].quantile(0.9)},
                            "translation_error_m": {"mean": self.pose["translation"].mean(),
                                                    "median": self.pose["translation"].quantile(0.5),
                                                    "p90": self.pose["translation"].quantile(0.9)},
                            "inlier_fraction": {"mean": self.pose["inlier_fraction"].mean()},
                            "overcorrection_rate_pct": (
                                rate(self.pose["deviation"], self.pose["fit_ok"]) * 100.0
                                if self.pose["fit_ok"] else None),
                            "overcorrection_rule": {
                                "rotation_deg_gt": pathmod.CLEAN_FALSE_CORRECTION_DEG,
                                "translation_m_gt": pathmod.CLEAN_FALSE_CORRECTION_M,
                                "note": "正常（clean）条件下这就是「误修率」；其它条件只是帧级偏差"
                                        "超过阈值的比例，不是误修"}}}
        if self.detail:
            payload["by_distance"] = {
                name: {variant: self.bands[name][variant].summary() for variant in VARIANTS}
                for name in pathmod.BAND_NAMES}
            payload["by_camera"] = {
                name: {variant: self.cameras[name][variant].summary() for variant in VARIANTS}
                for name in pathmod.RING}
        return payload


# ---------------------------------------------------------------- 单帧评分
def inside_image(uv, input_hw=None):
    height, width = tuple(input_hw or pathmod.INPUT_HW)
    uv = np.asarray(uv, np.float64)
    return (np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
            & (uv[:, 1] >= 0) & (uv[:, 1] < height))


def frame_result(inputs, targets, outputs, meta):
    """一帧的参考点集合上算出三个变体的误差/可用性/图内，以及帧级姿态误差。"""
    reference = np.asarray(targets["ref_valid"], bool)
    error_empty = np.zeros(0, np.float64)
    result = {"reference": int(reference.sum()), "band": np.zeros(0, np.int64),
              "camera": meta["camera"], "beyond": np.zeros(0, bool),
              "input": {"error": error_empty, "usable": np.zeros(0, bool),
                        "inside": np.zeros(0, bool), "rejected": np.zeros(0, bool)},
              "pointwise": {"error": error_empty, "usable": np.zeros(0, bool),
                            "inside": np.zeros(0, bool), "rejected": np.zeros(0, bool)},
              "fitted": {"error": error_empty, "usable": np.zeros(0, bool),
                         "inside": np.zeros(0, bool), "rejected": np.zeros(0, bool)},
              "pose": {"ok": False, "rotation_error_deg": None, "translation_error_m": None,
                       "inlier_fraction": 0.0, "deviation": False}}
    if not result["reference"]:
        return result
    uv_ref = np.asarray(targets["uv_ref"], np.float64)[reference]
    uv_obs = np.asarray(inputs["uv_obs"], np.float64)[reference]
    q_obs = np.asarray(inputs["q_obs"], np.float64)[reference]
    obs_valid = np.asarray(inputs["obs_valid"], bool)[reference]
    band = np.asarray(inputs["band"], np.int64)[reference]
    intrinsics = np.asarray(inputs["intrinsics"], np.float64)
    horizontal, vertical = meta.get("search_window", datamod.search_window())
    beyond = (np.abs(uv_ref[:, 0] - uv_obs[:, 0]) > horizontal) \
        | (np.abs(uv_ref[:, 1] - uv_obs[:, 1]) > vertical)

    result.update(band=band, beyond=beyond)
    result["input"] = {"error": np.linalg.norm(uv_obs - uv_ref, axis=1), "usable": obs_valid,
                       "inside": obs_valid, "rejected": np.zeros(len(uv_ref), bool)}

    uv_pred = np.asarray(outputs["uv_pred"], np.float64)[reference]
    q_pred = np.asarray(outputs["q_pred"], np.float64)[reference]
    reject_logit = outputs.get("reject_logit")
    if reject_logit is None:
        rejected = None                                 # 方法 B 没有拒绝头：拒绝率记 null
        usable = np.ones(len(uv_ref), bool)
    else:
        rejected = (1.0 / (1.0 + np.exp(-np.asarray(reject_logit, np.float64)[reference]))
                    >= pathmod.REJECT_THRESHOLD)
        usable = ~rejected
    inside = inside_image(uv_pred)
    result["pointwise"] = {"error": np.linalg.norm(uv_pred - uv_ref, axis=1),
                           "usable": usable, "inside": inside, "rejected": rejected}

    fit = solve.robust_fit(q_obs, q_pred, weights=None if rejected is None
                           else (~rejected).astype(np.float64))
    corrected, corrected_inside = solve.corrected_pixels(q_obs, fit["R"], fit["t"], intrinsics)
    result["fitted"] = {"error": np.linalg.norm(corrected - uv_ref, axis=1),
                        "usable": np.full(len(uv_ref), bool(fit["ok"])),
                        "inside": corrected_inside, "rejected": rejected}
    if fit["ok"]:
        rotation = solve.rotation_error_deg(fit["R"], meta["r_true"])
        translation = solve.translation_error_m(fit["t"], meta["t_true"])
        result["pose"] = {"ok": True, "rotation_error_deg": rotation,
                          "translation_error_m": translation,
                          "inlier_fraction": fit["inlier_fraction"],
                          "deviation": bool(rotation > pathmod.CLEAN_FALSE_CORRECTION_DEG
                                            or translation > pathmod.CLEAN_FALSE_CORRECTION_M)}
    return result


# ---------------------------------------------------------------- 前向
def method_module(method):
    name = METHOD_MODULES[method]
    return __import__(name)


def build_model(method, hidden=None, extractor=None):
    module = method_module(method)
    return module.build(hidden=hidden, extractor=extractor)


def load_checkpoint(model, path):
    """装权重：只装可训练参数（冻结 DINOv2-L 由 HF 缓存重建，不在权重文件里）。"""
    state = torch.load(path, map_location="cpu", weights_only=False)
    payload = state.get("state_dict", state)
    if hasattr(model, "load_trainable_state"):
        model.load_trainable_state(payload)
    else:
        model.load_state_dict(payload, strict=True)
    return state


@torch.no_grad()
def evaluate_conditions(model, dataset, method, device="cpu", *, batch_size=None,
                        workers=0, detail=False, progress=None):
    """在一个评测数据集（每帧已由帧号唯一指定相机与条件）上算全部指标。"""
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=int(batch_size or pathmod.BATCH_SIZE), shuffle=False,
        num_workers=int(workers), collate_fn=datamod.collate,
        pin_memory=(str(device) != "cpu"))
    scores = FrameScores(detail=detail)
    model.eval()
    started = time.perf_counter()
    for step, batch in enumerate(loader):
        inputs = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                  for key, value in batch["inputs"].items()}
        outputs = model(inputs)
        outputs = {key: value.detach().float().cpu().numpy()
                   for key, value in outputs.items() if isinstance(value, torch.Tensor)}
        for row, meta in enumerate(batch["meta"]):
            count = int(batch["count"][row])
            frame_inputs = {key: batch["inputs"][key][row, :count].numpy()
                            for key in ("uv_obs", "q_obs", "band", "obs_valid")}
            frame_inputs["intrinsics"] = batch["inputs"]["intrinsics"][row].numpy()
            frame_targets = {"ref_valid": batch["targets"]["ref_valid"][row, :count].numpy(),
                             "uv_ref": batch["targets"]["uv_ref"][row, :count].numpy()}
            frame_outputs = {"uv_pred": outputs["uv_pred"][row, :count],
                             "q_pred": outputs["q_pred"][row, :count],
                             "reject_logit": (None if outputs.get("reject_logit") is None
                                              else outputs["reject_logit"][row, :count])}
            scores.add(frame_result(frame_inputs, frame_targets, frame_outputs, meta))
        if progress is not None and (step % 200 == 0 or step + 1 == len(loader)):
            progress(step + 1, len(loader), scores)
    summary = scores.summary()
    summary["frames"] = int(len(dataset))
    summary["seconds"] = time.perf_counter() - started
    summary["method"] = method
    return summary


def evaluate_by_condition(model, dataset, method, device, **kwargs):
    """按条件分表：每帧条件由帧号唯一指定，因此遍历一遍后按 meta["condition"] 分组。"""
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=int(kwargs.get("batch_size") or pathmod.BATCH_SIZE), shuffle=False,
        num_workers=int(kwargs.get("workers", 0)), collate_fn=datamod.collate,
        pin_memory=(str(device) != "cpu"))
    detail = bool(kwargs.get("detail", False))
    boards = {name: FrameScores(detail=detail)
              for name in sorted({meta["condition"] for meta in dataset.metas()})}
    model.eval()
    started = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            inputs = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                      for key, value in batch["inputs"].items()}
            outputs = model(inputs)
            outputs = {key: value.detach().float().cpu().numpy()
                       for key, value in outputs.items() if isinstance(value, torch.Tensor)}
            for row, meta in enumerate(batch["meta"]):
                count = int(batch["count"][row])
                frame_inputs = {key: batch["inputs"][key][row, :count].numpy()
                                for key in ("uv_obs", "q_obs", "band", "obs_valid")}
                frame_inputs["intrinsics"] = batch["inputs"]["intrinsics"][row].numpy()
                frame_targets = {"ref_valid": batch["targets"]["ref_valid"][row, :count].numpy(),
                                 "uv_ref": batch["targets"]["uv_ref"][row, :count].numpy()}
                frame_outputs = {"uv_pred": outputs["uv_pred"][row, :count],
                                 "q_pred": outputs["q_pred"][row, :count],
                                 "reject_logit": (None if outputs.get("reject_logit") is None
                                                  else outputs["reject_logit"][row, :count])}
                boards[meta["condition"]].add(
                    frame_result(frame_inputs, frame_targets, frame_outputs, meta))
    combined = FrameScores(detail=detail)
    result = {}
    for board in boards.values():
        combined.merge(board)
    for name, board in boards.items():
        result[name] = board.summary()
        result[name]["frames"] = int(board.frames)
    payload = {"conditions": result, "seconds": time.perf_counter() - started,
               "method": method}
    payload["overall"] = combined.summary()
    payload["frames"] = int(sum(board.frames for board in boards.values()))
    payload["condition_frames"] = {name: int(board.frames) for name, board in boards.items()}
    payload["method_notes"] = {
        "rejection": "方法 B 没有拒绝头 → 拒绝率 null（不是 0%）；input 变体不做拒绝，"
                     "其 0% 是定义而非拒绝能力",
        "denominator": "每个条件只在该条件的帧上累计；overall 是全部条件合并后的同一批参考点",
    }
    return payload


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True, help="paths.json（data_root/train_info/val_info/hf_cache）")
    parser.add_argument("--config", default=str(pathmod.PROTOCOL_CONFIG), help="协议 JSON")
    parser.add_argument("--method", required=True, choices=sorted(METHOD_MODULES))
    parser.add_argument("--checkpoint", required=True, help="model_best.pth（只含可训练参数）")
    parser.add_argument("--out", required=True, help="输出目录（新运行拒绝覆盖已有目录）")
    parser.add_argument("--conditions", default="all", choices=("validation", "generalization", "all"),
                        help="验证 7 条件 / 未训练泛化条件 / 两者都要")
    parser.add_argument("--device", default=None, help="默认取协议里的 device")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, help="只跑前 N 帧（调试；必须配 --allow-subset）")
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--resume", action="store_true", help="复用已有输出目录")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol)
    limit = pathmod.check_subset(args.limit, args.allow_subset)
    paths_values = pathmod.load(args.paths)
    output = pathmod.prepare_output(args.out, args.resume)
    device = torch.device(args.device or values["device"])
    infos = datamod.load_frame_infos(paths_values, "val", limit)
    if limit is None and len(infos) != pathmod.VALIDATION_FRAMES:
        raise SystemExit(f"验证帧数 {len(infos)} 与协议登记的 {pathmod.VALIDATION_FRAMES} 不一致")
    method = args.method
    model = build_model(method).to(device)
    load_checkpoint(model, args.checkpoint)
    started = time.perf_counter()
    results = {}
    selections = {"validation": (pathmod.VALIDATION_CONDITIONS, "验证 7 条件（每轮同一批验证帧）"),
                  "generalization": (pathmod.GENERALIZATION_CONDITIONS,
                                     "未训练的俯仰/组合偏差（只能据实报告失配）")}
    wanted = list(selections) if args.conditions == "all" else [args.conditions]
    for split in wanted:
        conditions, note = selections[split]
        dataset = datamod.PairDataset(infos, paths_values, training=False,
                                      conditions=conditions)
        print(f"[evaluate] {method} / {split}：{len(dataset)} 帧，"
              f"{len(conditions)} 种条件")
        results[split] = evaluate_by_condition(
            model, dataset, method, device, batch_size=args.batch_size,
            workers=pathmod.WORKERS if args.workers is None else args.workers, detail=True)
        results[split]["note"] = note
        results[split]["conditions_used"] = list(conditions)
        for name, summary in results[split]["conditions"].items():
            fitted = summary["variants"]["fitted"]["truncated_error"]["mean"]
            print(f"  {name}: fitted 截断均值={fitted} 命中@5={summary['variants']['fitted']['hit_rate_pct'].get('5')}")
    summary = {
        "status": "completed", "run_id": protocol["id"], "method": method,
        "checkpoint": str(pathmod.absolute(args.checkpoint)),
        "paths": paths_values["paths_file"], "paths_keys": sorted(paths_values),
        "val_info_source": paths_values.get("val_info_source"),
        "device": str(device), "frames": len(infos), "limit": limit,
        "subset": limit is not None,
        "config": protocol, "protocol_values": {key: (list(value) if isinstance(value, tuple)
                                                     else value)
                                                for key, value in values.items()},
        "evaluation": results,
        "method_description": method_module(method).describe(model),
        "pixel_space": {"network_hw": list(pathmod.INPUT_HW),
                        "native_hw_note": "全部像素指标与阈值属于 378×672 网络输入像素"},
        "scoring_notes": {
            "denominator": "原始参考点集合（名义标定下图内且正深度的抽样点），修正前后同一批点",
            "clip_px": pathmod.CLIP_PX,
            "rejected_or_out_of_frame": "记 64 px，命中记失败",
            "accepted_only": "另报接受样本的未截断统计（accepted_error）",
            "no_paired_subset_claim": "不在两方法都接受的点上宣称总体改进；input/pointwise/fitted 共用同一批点",
            "hit_units": "网络输入像素",
            "rejection": "方法 B 无拒绝头 → 拒绝率 null（不是 0%）；input 变体不拒绝，0% 是定义",
            "fitted_selection": "选模用 fitted 变体全点截断平均误差（拒绝/无输出/图外记 64）", },
        "provenance": {"git": git_state(pathmod.REPO_ROOT), "timestamp": timestamp()},
        "seconds": time.perf_counter() - started,
        "unverified": ["真实 nuScenes 帧上的数值（本机只做纯 CPU 自检）",
                       "DINOv2 特征（本机没有 timm/HF 缓存）"],
    }
    write_json(output / "summary.json", summary)
    write_json(output / "config_used.json", protocol)
    write_json(output / "status.json", {"status": "completed", "method": method,
                                        "frames": len(infos)})
    print(f"[evaluate] 完成：{output / 'summary.json'}（{summary['seconds']:.1f}s）")
    return summary


if __name__ == "__main__":
    main()
