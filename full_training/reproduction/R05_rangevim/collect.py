#!/usr/bin/env python3
"""R05 RangeViM：把官方 console.log 解析成统一 metrics.csv。

只解析**已核实**的官方日志格式（Recorder: ``<save_path>/log/console.log``，格式
``'%(asctime)s %(levelname)s: %(message)s'``）。遇到不认识的内容不会被猜成数字：
若整份日志没有出现任何 epoch 级记录，直接失败退出（格式未核实/版本不符时应当显式失败）。

用法::

    python collect.py --log <out>/train/log/console.log --stage selftrain --out metrics.csv
    python collect.py --self-check          # 用合成日志自测解析器

口径（与 README 一致）::

    写入 metrics.csv 的 mIoU/mAcc 一律是百分数（作者日志是 0..1）；
    主指标 val_miou 取点级 ``IOU_point``（KNN 后处理，作者选模口径）；
    像素级 ``IOU avg``（未过 KNN）另列 pixel_miou，两者来自同一次验证，可直接对照。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR.parent))

from _shared import EpochCSV  # noqa: E402

# 论文专项列：公共列之外固定登记的列（缺就留空，不填 0）
R05_EXTRAS = (
    "pixel_miou",       # 32x2048 有效像素上的 mIoU（未过 KNN）
    "pixel_macc",
    "point_macc",       # KNN 后的点级 mAcc
    "mem_alloc_mib",    # 该 epoch 验证的峰值 allocated 显存
    "mem_reserved_mib",
    "epoch_wall_seconds",  # 由时间戳推导（含验证与逐类表打印），不是纯训练秒数
    "iters_per_epoch",     # 该 epoch 的训练迭代数（= 优化步数，drop_last）
)

RECORD_START = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) (?P<level>[A-Z]+): (?P<text>.*)$")

EVAL_HEAD = re.compile(r"^=+\s+(Pixel|Point)-wise Evaluation Results")
AVG_LINE = re.compile(r"^Acc avg: ([0-9.]+), IOU avg: ([0-9.]+), Recall avg: ([0-9.]+)")
TABLE_ROW = re.compile(
    r"^\|\s*(\d+)\s*\|\s*(\S+)\s*\|\s*([0-9.eE+-]+)\s*\|\s*([0-9.eE+-]+)\s*\|\s*([0-9.eE+-]+)\s*\|")
ITER_LINE = re.compile(
    r"^>>> (Train|Validation) E\[\s*\d+\|\s*(\d+)\] I\[\s*(\d+)\|\s*(\d+)\] "
    r"DT\[[^\]]*\] PT\[[^\]]*\] LR ([0-9.eE+-]+) Loss ([0-9.eE+-]+)")
TRAIN_SUM = re.compile(
    r"^>>> Train Loss ([0-9.]+) Acc ([0-9.]+) IOU ([0-9.]+) Recall_pixel ([0-9.]+)")
VAL_SUM = re.compile(
    r"^>>> Validation Loss ([0-9.]+) Acc ([0-9.]+) IOU ([0-9.]+) Recall_pixel ([0-9.]+) "
    r"\| Acc_point ([0-9.]+) IOU_point ([0-9.]+) Recall_point ([0-9.]+)"
    r"(?: \| Mem_alloc ([0-9.]+)MB Mem_res ([0-9.]+)MB)?")
BEST_LINE = re.compile(r"Get better (\w+) model at epoch (\d+): ([0-9.]+)")
TOTAL_TIME = re.compile(r"^=== Total cost time: (\d+:\d+:\d+)")


def read_records(path):
    """按 logging 记录切分：只有带时间戳的行走新记录，其余行是上一条消息的续行。"""
    records = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        start = RECORD_START.match(line)
        if start:
            records.append({"ts": start.group("ts"), "text": start.group("text")})
        elif records:
            records[-1]["text"] += "\n" + line
        # 记录开始前的内容（例如 stdout 无时间戳部分）忽略
    return records


def _ts(record):
    try:
        return datetime.strptime(record["ts"], "%Y-%m-%d %H:%M:%S,%f")
    except (KeyError, ValueError):
        return None


def _new_epoch(index):
    return {
        "index": index,
        "first_ts": None,
        "lr": [],
        "total_iters": None,
        "train": None,
        "val": None,
        "train_table": None,
        "val_pixel_table": None,
        "val_point_table": None,
        "best_epoch": None,
        "best_miou": None,
    }


def parse_epochs(records):
    epochs = {}
    order = []
    pending = {"pixel": [], "point": []}
    cur_kind = None
    cur_block = None
    current = None
    run_total_seconds = None

    def get(index):
        if index not in epochs:
            epochs[index] = _new_epoch(index)
            order.append(index)
        return epochs[index]

    for record in records:
        text = record["text"]
        lines = text.splitlines()
        first = lines[0] if lines else ""

        head = EVAL_HEAD.match(first)
        if head:
            cur_kind = head.group(1).lower()
            cur_block = {"avg": None, "rows": {}}
            pending[cur_kind].append(cur_block)
            continue
        if cur_kind is not None:
            avg = AVG_LINE.match(first)
            if avg:
                cur_block["avg"] = [float(avg.group(1)), float(avg.group(2)), float(avg.group(3))]
                continue
            for line in lines:
                row = TABLE_ROW.match(line)
                if row:
                    cur_block["rows"][int(row.group(1))] = (
                        row.group(2), float(row.group(3)), float(row.group(4)), float(row.group(5)))
            if "---- Latext Format String ----" in text:
                cur_kind = None
                cur_block = None
            continue

        iteration = ITER_LINE.match(first)
        if iteration:
            mode, epoch_index, _it, total_iters, lr, _loss = iteration.groups()
            entry = get(int(epoch_index))
            if entry["first_ts"] is None:
                entry["first_ts"] = _ts(record)
            if mode == "Train":
                entry["lr"].append(float(lr))
                entry["total_iters"] = int(total_iters)
            current = int(epoch_index)
            continue

        train_sum = TRAIN_SUM.match(first)
        if train_sum:
            index = current if current is not None else (order[-1] if order else 1)
            entry = get(index)
            entry["train"] = {
                "loss": float(train_sum.group(1)),
                "pixel_acc": float(train_sum.group(2)),
                "pixel_iou": float(train_sum.group(3)),
                "pixel_recall": float(train_sum.group(4)),
            }
            if entry["first_ts"] is None:
                entry["first_ts"] = _ts(record)
            if pending["pixel"]:
                entry["train_table"] = pending["pixel"].pop()
            continue

        val_sum = VAL_SUM.match(first)
        if val_sum:
            groups = val_sum.groups()
            index = current if current is not None else (order[-1] if order else 1)
            entry = get(index)
            entry["val"] = {
                "loss": float(groups[0]),
                "pixel_acc": float(groups[1]),
                "pixel_iou": float(groups[2]),
                "pixel_recall": float(groups[3]),
                "point_acc": float(groups[4]),
                "point_iou": float(groups[5]),
                "point_recall": float(groups[6]),
                "mem_alloc": float(groups[7]) if groups[7] else None,
                "mem_reserved": float(groups[8]) if groups[8] else None,
            }
            if pending["pixel"]:
                entry["val_pixel_table"] = pending["pixel"].pop()
            if pending["point"]:
                entry["val_point_table"] = pending["point"].pop()
            pending["pixel"].clear()
            pending["point"].clear()
            continue

        best = BEST_LINE.search(text)
        if best:
            index = current if current is not None else (order[-1] if order else 1)
            entry = get(index)
            entry["best_epoch"] = int(best.group(2))
            entry["best_miou"] = float(best.group(3))
            continue

        total = TOTAL_TIME.match(first)
        if total:
            hours, minutes, seconds = (int(part) for part in total.group(1).split(":"))
            run_total_seconds = hours * 3600 + minutes * 60 + seconds
    return [epochs[i] for i in order], run_total_seconds


def _table_classes(table):
    if not table:
        return {}
    return {name: round(iou * 100.0, 4) for _idx, (name, iou, _acc, _recall)
            in sorted(table["rows"].items())}


def build_rows(epochs, run_total_seconds, source):
    rows = []
    cumulative_updates = 0
    known_updates = True
    for position, entry in enumerate(epochs):
        iters = entry["total_iters"]
        if iters is None:
            known_updates = False
        else:
            cumulative_updates += iters
        val = entry["val"] or {}
        train = entry["train"] or {}
        wall = None
        if position + 1 < len(epochs):
            head, nxt = entry["first_ts"], epochs[position + 1]["first_ts"]
            if head is not None and nxt is not None:
                wall = round((nxt - head).total_seconds(), 3)
        point_iou = val.get("point_iou")
        pixel_iou = val.get("pixel_iou")
        extra = {
            "pixel_miou": round(pixel_iou * 100.0, 4) if pixel_iou is not None else None,
            "point_miou": round(point_iou * 100.0, 4) if point_iou is not None else None,
            "pixel_macc": round(val["pixel_acc"] * 100.0, 4) if val else None,
            "point_macc": round(val["point_acc"] * 100.0, 4) if point_iou is not None else None,
            "pixel_recall": round(val["pixel_recall"] * 100.0, 4) if val else None,
            "point_recall": round(val["point_recall"] * 100.0, 4) if point_iou is not None else None,
            "class_iou_point": _table_classes(entry["val_point_table"]),
            "class_iou_pixel": _table_classes(entry["val_pixel_table"]),
            "train_pixel_miou": round(train["pixel_iou"] * 100.0, 4) if train else None,
            "loss_note": "官方逐 epoch 只打印加权后的 total；focal/lovasz 分量见迭代行 [foc ... lov ...]",
            "run_total_seconds": run_total_seconds,
            "amp_note": "作者日志不打印 GradScaler 跳步数",
        }
        if entry["lr"]:
            extra["lr_first"] = entry["lr"][0]
            extra["lr_last"] = entry["lr"][-1]
        rows.append({
            "stage": None,  # 由调用方填
            "epoch": entry["index"],
            "step": cumulative_updates if known_updates else "",
            "updates": cumulative_updates if known_updates else "",
            "amp_skipped": "",
            "train_loss": train.get("loss", ""),
            "loss_parts": "",
            "lr": json.dumps({"first": extra.get("lr_first"), "last": extra.get("lr_last")},
                             ensure_ascii=False) if entry["lr"] else "",
            "train_seconds": "",
            "val_loss": val.get("loss", ""),
            "val_miou": round(point_iou * 100.0, 4) if point_iou is not None else
                        (round(pixel_iou * 100.0, 4) if pixel_iou is not None else ""),
            "val_macc": round(val["point_acc"] * 100.0, 4) if point_iou is not None else "",
            "val_oa": "",
            "val_seconds": "",
            "peak_memory_mib": val.get("mem_alloc", ""),
            "best_epoch": entry["best_epoch"] or "",
            "best_val_miou": round(entry["best_miou"] * 100.0, 4) if entry["best_miou"] else "",
            "extra": json.dumps({k: v for k, v in extra.items() if v is not None},
                                ensure_ascii=False),
            "source_log": str(source),
            "pixel_miou": extra.get("pixel_miou", ""),
            "pixel_macc": extra.get("pixel_macc", ""),
            "point_macc": extra.get("point_macc", ""),
            "mem_alloc_mib": val.get("mem_alloc", ""),
            "mem_reserved_mib": val.get("mem_reserved", ""),
            "epoch_wall_seconds": wall if wall is not None else "",
            "iters_per_epoch": iters if iters is not None else "",
        })
    return rows


def collect(log_path, stage, out_path, reset=False):
    records = read_records(log_path)
    epochs, run_total_seconds = parse_epochs(records)
    if not epochs:
        raise SystemExit(
            "未在 {} 中解析到任何 epoch 级记录。官方日志应包含 '>>> Train Loss ...' / "
            "'>>> Validation Loss ...| Acc_point ...' 行；若仓库版本或日志格式不同，"
            "请先核对 utils/tools/recorder.py 与 train.py 的打印格式，不要用猜测补齐。".format(log_path))
    missing_summary = [e["index"] for e in epochs if e["train"] is None or e["val"] is None]
    if missing_summary:
        print("[WARN] 以下 epoch 缺 train/val 汇总行（可能日志被截断）：{}".format(missing_summary[:5]),
              file=sys.stderr)
    rows = build_rows(epochs, run_total_seconds, log_path)
    for row in rows:
        row["stage"] = stage
    out_path = Path(out_path)
    if reset and out_path.is_file():
        out_path.unlink()
    table = EpochCSV(out_path, extra_columns=R05_EXTRAS)
    for row in rows:
        table.append(**row)
    return rows, run_total_seconds


# ------------------------------------------------------------- self-check ------
def _fixture():
    """合成 console.log：多行 PrettyTable（续行无时间戳）、两轮、含 best/total 行。"""
    table_pixel = (
        "+----------+------------+-------+-------+--------+\n"
        "| Class ID | Class Name |  IOU  |  Acc  | Recall |\n"
        "+----------+------------+-------+-------+--------+\n"
        "|    1     |  barrier   | 0.700 | 0.800 | 0.850  |\n"
        "|    4     |    car     | 0.900 | 0.950 | 0.940  |\n"
        "+----------+------------+-------+-------+--------+")
    table_point = table_pixel.replace("barrier", "barrier").replace("0.700", "0.748")
    lines = [
        ">> Init a recoder at runs/train",
        "2026-12-15 10:00:00,000 INFO: model = RangeViT(...)",
        "2026-12-15 10:00:01,000 INFO: >>> Train E[120|001] I[0001|1172] DT[0.100] PT[0.200] "
        "LR 0.00003 Loss 4.5000 [foc 2.000 lov 2.500 bndW 0.000 auxW 0.000] Acc 0.1000 IOU 0.0500 RT 1 day",
        "2026-12-15 10:20:00,000 INFO: >>> Train E[120|001] I[1172|1172] DT[0.100] PT[0.200] "
        "LR 0.00030 Loss 1.2000 [foc 0.600 lov 0.600 bndW 0.000 auxW 0.000] Acc 0.6000 IOU 0.4000 RT 0:10:00",
        "2026-12-15 10:20:05,000 INFO: ============ Pixel-wise Evaluation Results (2D Eval) ============",
        "2026-12-15 10:20:05,000 INFO: Acc avg: 0.6000, IOU avg: 0.5000, Recall avg: 0.5500",
        "2026-12-15 10:20:05,000 INFO: " + table_pixel,
        "2026-12-15 10:20:05,000 INFO: ---- Latext Format String ----",
        "2026-12-15 10:20:05,000 INFO:  & 70.0 & 90.0 & 50.0",
        "2026-12-15 10:20:06,000 INFO: >>> Train Loss 1.2000 Acc 0.6000 IOU 0.4000 Recall_pixel 0.5000",
        "2026-12-15 10:45:00,000 INFO: >>> Validation E[120|001] I[0001|06019] DT[0.050] PT[0.040] "
        "LR 0.00030 Loss 1.0000 [foc 0.500 lov 0.500 bndW 0.000 auxW 0.000] Acc 0.7000 IOU 0.6000 RT 0:10:00",
        "2026-12-15 10:45:10,000 INFO: ============ Pixel-wise Evaluation Results (2D Eval) ============",
        "2026-12-15 10:45:10,000 INFO: Acc avg: 0.8800, IOU avg: 0.7500, Recall avg: 0.8000",
        "2026-12-15 10:45:10,000 INFO: " + table_pixel,
        "2026-12-15 10:45:10,000 INFO: ---- Latext Format String ----",
        "2026-12-15 10:45:10,000 INFO:  & 70.0 & 90.0 & 75.0",
        "2026-12-15 10:45:11,000 INFO: ============ Point-wise Evaluation Results (3D Eval) ============",
        "2026-12-15 10:45:11,000 INFO: Acc avg: 0.8831, IOU avg: 0.7688, Recall avg: 0.8100",
        "2026-12-15 10:45:11,000 INFO: " + table_point,
        "2026-12-15 10:45:11,000 INFO: ---- Latext Format String ----",
        "2026-12-15 10:45:11,000 INFO:  & 74.8 & 90.0 & 76.88",
        "2026-12-15 10:45:12,000 INFO: >>> Validation Loss 1.0000 Acc 0.8800 IOU 0.7500 "
        "Recall_pixel 0.8000 | Acc_point 0.8831 IOU_point 0.7688 Recall_point 0.8100 "
        "| Mem_alloc 1083.8MB Mem_res 1200.0MB",
        "2026-12-15 10:45:12,000 INFO: ---- Best result after Epoch 1 (tracking miou_point) ----",
        "2026-12-15 10:45:12,000 INFO: Get better miou_point model at epoch 1: 0.7688",
        "2026-12-15 10:45:12,000 INFO: >>> Best Result (tracking miou_point): miou_point: 0.7688 (epoch 1)",
        "2026-12-15 11:15:01,000 INFO: >>> Train E[120|002] I[0001|1172] DT[0.100] PT[0.200] "
        "LR 0.00004 Loss 1.0000 [foc 0.500 lov 0.500 bndW 0.000 auxW 0.000] Acc 0.7000 IOU 0.6000 RT 0:10:00",
        "2026-12-15 11:15:01,000 INFO: >>> Train Loss 1.0000 Acc 0.7000 IOU 0.6000 Recall_pixel 0.6500",
        "2026-12-15 11:40:00,000 INFO: >>> Validation Loss 0.9000 Acc 0.8900 IOU 0.7600 "
        "Recall_pixel 0.8100 | Acc_point 0.8900 IOU_point 0.7700 Recall_point 0.8200 "
        "| Mem_alloc 1090.0MB Mem_res 1210.0MB",
        "2026-12-15 11:40:01,000 INFO: Get better miou_point model at epoch 2: 0.7700",
        "2026-12-15 12:00:00,000 INFO: === Total cost time: 2:00:00",
    ]
    return "\n".join(lines) + "\n"


def self_check():
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "console.log"
        log.write_text(_fixture(), encoding="utf-8")
        out = Path(tmp) / "metrics.csv"
        rows, total = collect(log, "selftrain", out)
        assert len(rows) == 2, "应解析出 2 个 epoch，实际 {}".format(len(rows))
        first, second = rows[0], rows[1]
        assert first["val_miou"] == 76.88, first["val_miou"]
        assert first["pixel_miou"] == 75.0, first["pixel_miou"]
        assert first["point_macc"] == 88.31, first["point_macc"]
        assert first["best_epoch"] == 1 and first["best_val_miou"] == 76.88
        assert first["iters_per_epoch"] == 1172 and first["updates"] == 1172, first["updates"]
        assert json.loads(first["lr"]) == {"first": 3e-05, "last": 0.0003}, first["lr"]
        classes = json.loads(first["extra"])["class_iou_point"]
        assert classes["car"] == 90.0, classes
        assert first["epoch_wall_seconds"] == 4500.0, first["epoch_wall_seconds"]
        assert second["updates"] == 2344, second["updates"]
        assert second["val_miou"] == 77.0 and second["best_epoch"] == 2
        assert total == 7200, total
        with out.open(encoding="utf-8") as stream:
            header = next(csv.reader(stream))
        for column in ("stage", "epoch", "updates", "val_miou") + R05_EXTRAS:
            assert column in header, "缺列 {}".format(column)
        # 未识别的日志必须显式失败，而不是产出空表
        bad = Path(tmp) / "bad.log"
        bad.write_text("2026-12-15 10:00:00,000 INFO: hello\n", encoding="utf-8")
        try:
            collect(bad, "selftrain", Path(tmp) / "bad.csv")
        except SystemExit:
            pass
        else:
            raise AssertionError("格式不识别的日志应当显式失败")
    print("collect.py --self-check OK：2 个 epoch 的解析值、列对齐、异常输入失败均符合预期")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="R05 RangeViM 日志 → metrics.csv")
    parser.add_argument("--log", help="官方 console.log（<save_path>/log/console.log）")
    parser.add_argument("--stage", default="selftrain", help="阶段标识，写入 metrics.csv 的 stage 列")
    parser.add_argument("--out", default=str(PKG_DIR / "runs" / "metrics.csv"))
    parser.add_argument("--reset", action="store_true", help="先删除目标 metrics.csv")
    parser.add_argument("--self-check", action="store_true", help="用合成日志自测解析器")
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()
    if not args.log:
        parser.error("需要 --log 或 --self-check")
    rows, total = collect(args.log, args.stage, args.out, reset=args.reset)
    print("已写入 {}：{} 行（stage={}）".format(args.out, len(rows), args.stage))
    if rows:
        last = rows[-1]
        print("末行：epoch {} val_miou={} pixel_miou={} updates={}".format(
            last["epoch"], last["val_miou"], last["pixel_miou"], last["updates"]))
    if total:
        print("整轮耗时（日志 'Total cost time'）：{} 秒".format(total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
