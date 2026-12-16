"""从已归档的 L2、M1 和 F0 回执重算 2026-12-12 的条件对照表。

在仓库根目录运行 python experiments/analysis/paired_condition_effects.py。
只读取旧回执，用未舍入的原值算差，输出 records/analyses 下的派生 CSV。
"""

import csv
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANALYSES = ROOT / "records/analyses"
# 9c08646 的 pointcloud_lab/metrics.py 使用真值作行、预测作列。
CLASSES = (
    "barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
    "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
    "other_flat", "sidewalk", "terrain", "manmade", "vegetation",
)
PREFIX = {
    "L2": "EXP-L2__seed_20261101_",
    "M1": "REDESIGN-M1-APPEARANCE__redesign_blur_",
    "F0": "REDESIGN-F0-ISOLATED__valid_",
}
CELLS = ("正常A", "正常B", "扰动A", "扰动B")


def comparisons():
    # 只比较同一批次中相邻的干预。四级 control 只列绝对分。
    stages = ("p_center", "p_offset", "p_geom", "p_imgdepth", "p_reject")
    yaw1 = ("yaw_m1", "yaw_p1")
    yaw3 = ("yaw_m3", "yaw_p3")
    conditions = [yaw1, yaw3] + [(c,) for c in (*yaw1, *yaw3, "tx_020")]
    for a, b in zip(stages, stages[1:]):
        for pair in conditions:
            yield "L2", a, b, pair
    yield "M1", "clean", "exposed", ("redesign_blur",)
    yield "M1", "exposed", "consistency", ("redesign_blur",)
    yield "F0", "both", "isolated", ("only_front",)
    yield "F0", "both", "isolated", ("none",)


@lru_cache(maxsize=None)
def summary(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))["artifacts"]["summary.json"]


def scores(path, group):
    data = summary(path)
    if group != "overall":
        data = data["groups"][group]
        data = data.get("segmentation", data)
    if "per_class" in data:  # L2
        classes = data["per_class"]
        support = [classes[k]["support"] for k in CLASSES]
        iou = {k: classes[k]["iou_pct"] for k in CLASSES}
    else:  # M1 和 F0 保留了混淆矩阵
        support = [sum(row) for row in data["confusion"]]
        iou = data["class_iou_pct"]
    return support, {"mIoU": data["miou_pct"], **iou}, data.get("confusion")


def compare(paths, family, a, b, conditions, group):
    row = {"系列": family, "直接对照A": a, "候选B": b,
           "扰动条件": "+".join(conditions), "分组": group}
    methods = {"A": a, "B": b}
    if family == "L2":
        methods["四级control_"] = "control"
    all_scores, matrices, jobs = {}, {}, {}
    support = None
    for arm, method in methods.items():
        for i, cond in enumerate(("clean", *conditions)):
            job = f"{PREFIX[family]}{method}_{cond}"
            jobs[arm + ("正常任务" if i == 0 else f"扰动任务{i}")] = job
            counts, all_scores[arm, cond], matrices[arm, cond] = scores(paths[job], group)
            if support is not None and support != counts:
                raise ValueError(f"{job} {group} 的逐类标注点数与对照不同")
            support = counts

    def cells(metric):
        # 正负角度分别评完再等权平均，不能把两份原始点计为两倍样本。
        normal = [all_scores[arm, "clean"][metric] for arm in methods]
        shifted = [sum(all_scores[arm, c][metric] for c in conditions) / len(conditions)
                   for arm in methods]
        return normal, shifted

    row["有效点数"] = sum(support)
    effects = {}
    for metric in ("mIoU", *CLASSES):
        normal, shifted = cells(metric)
        clean_gain = normal[1] - normal[0]
        shift_gain = shifted[1] - shifted[0]
        effects[metric] = shift_gain - clean_gain
        if metric in ("mIoU", "pedestrian"):
            name = "mIoU" if metric == "mIoU" else "行人IoU"
            values = normal[:2] + shifted[:2] + [clean_gain, shift_gain, effects[metric]]
            for field, value in zip((*CELLS, "正常增量_pp", "扰动增量_pp", "额外增量_pp"), values):
                row[f"{name}_{field}"] = round(value, 6)
            if family == "L2":
                row[f"四级control_正常{name}"] = round(normal[2], 6)
                row[f"四级control_扰动{name}"] = round(shifted[2], 6)

    row["额外增量为正的类别数"] = sum(effects[k] > 0 for k in CLASSES)
    person = CLASSES.index("pedestrian")
    row["行人标注点数"] = support[person]
    if family != "L2":
        cases = [(arm, c) for c in ("clean", conditions[0]) for arm in ("A", "B")]
        for label, pred in (("正确", "pedestrian"), ("错为人造物", "manmade"), ("错为植被", "vegetation")):
            for cell, case in zip(CELLS, cases):
                row[f"行人点{label}_{cell}"] = matrices[case][person][CLASSES.index(pred)]
    row.update(jobs)
    row.update({f"{k}_额外增量_pp": round(effects[k], 6) for k in CLASSES})
    return row


def main():
    with (ANALYSES / "four_branch_evidence_20261212.csv").open(encoding="utf-8-sig", newline="") as file:
        paths = {r["评测任务"]: ROOT / r["指标原件"] for r in csv.DictReader(file) if r["分组"] == "overall"}

    rows = []
    for family, a, b, conditions in comparisons():
        groups = ("overall", "range_lt20", "range_20_40", "range_ge40") if family == "L2" else (
            "overall", "range_0_20m", "range_20_40m", "range_ge40m",
            "small_objects", "semantic_boundary", "semantic_non_boundary", "depth_jump",
        )
        rows.extend(compare(paths, family, a, b, conditions, group) for group in groups)

    # 先放方法和指标，最后放原任务名及逐类差值。
    fields = dict.fromkeys(k for row in rows for k in row)
    jobs = [k for k in fields if "任务" in k]
    per_class = [f"{k}_额外增量_pp" for k in CLASSES]
    columns = [k for k in fields if k not in jobs + per_class] + jobs + per_class
    output = ANALYSES / "paired_condition_effects_20261212.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{summary.cache_info().currsize} 份历史评测，{len(rows)} 行条件对照 → {output.name}")


if __name__ == "__main__":
    main()
