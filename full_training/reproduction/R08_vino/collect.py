#!/usr/bin/env python3
"""R08 VINO：把官方训练日志解析成统一 metrics.csv。

官方 VINO 训练日志的**精确格式尚未核实**（本轮未取得一次真实运行日志）。
本解析器按 Volt/Pointcept 风格的正则提取：轮次、训练损失、学习率、验证
``Val result: mIoU/mAcc/allAcc`` 及逐类行。**若真实日志不匹配会显式失败**：
不写猜测值、不填 0。首次服务器训练后按实际日志补/改正则并更新 README。

用法：
    python collect.py --log <train.log> --stage s1_lin --out <run>/metrics.csv
    python collect.py --self-check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG.parent))
from _shared import EpochCSV  # noqa: E402

EXTRAS = ("stage_name", "config", "weight_role", "tta", "class_iou")

RE_EPOCH = re.compile(r"Train:\s*(?:Epoch\s*)?\[(\d+)(?:/\d+)?\]")
RE_LOSS = re.compile(r"\bloss[:=]?\s*([0-9]*\.?[0-9]+)")
RE_LR = re.compile(r"\blr[:=]?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")
RE_VAL = re.compile(r"Val result:\s*mIoU/mAcc/allAcc\s*([0-9]+(?:\.[0-9]+)?)/([0-9]+(?:\.[0-9]+)?)/([0-9]+(?:\.[0-9]+)?)")
RE_CLASS = re.compile(r"Class_(\d+)(?:-.*? Result\s*:\s*iou/accuracy\s+|\s*:\s*)([0-9.]+)")

# 作者协议是 4 卡；项目当前两卡。记录实际 --gpus 与全局 batch，不在此处改写。
ADAPT_NOTES = "VINO 作者 4 卡示例；两卡时保持全局 batch 需核对每卡 batch 与梯度累积，记录在 README。"


def parse_log(text, stage, config="", weight_role="", tta=0):
    """返回逐轮行列表；没有找到任何验证行时抛 ValueError（不静默写空表）。"""
    rows, current = [], None
    classes = {}
    def flush():
        nonlocal current, classes
        if current is not None and current.get("val_miou") is not None:
            current["class_iou"] = json.dumps(classes, ensure_ascii=False) if classes else ""
            rows.append(current)
        current, classes = None, {}

    for raw in text.splitlines():
        line = raw.strip()
        if "Start Precise Evaluation" in line:
            flush()
            current = {"stage": stage, "epoch": "precise", "source_log": "official train log"}
        m = RE_EPOCH.search(line)
        if m:
            epoch = int(m.group(1))
            if current is not None and current["epoch"] != epoch:
                flush()  # 进入新一轮：先收尾上一轮（有验证才落行）
            if current is None:
                current = {"stage": stage, "stage_name": stage, "config": config,
                           "weight_role": weight_role, "tta": tta,
                           "epoch": epoch, "source_log": "official train log"}
            # 同一行常同时含 loss/lr，继续落到下面的提取分支，不要 continue
        val = RE_VAL.search(line)
        if val and current is None and stage.startswith("eval_"):
            current = {"stage": stage, "epoch": "final", "source_log": "official test log"}
        if val and current is not None:
            # 官方日志是 0..1 小数；本表统一百分数（README 已注明）
            current.update(val_miou=round(100 * float(val.group(1)), 4), val_macc=round(100 * float(val.group(2)), 4),
                           val_oa=round(100 * float(val.group(3)), 4))
            continue
        cls = RE_CLASS.search(line)
        if cls and current is not None and current.get("val_miou") is not None:
            classes[cls.group(1)] = round(100 * float(cls.group(2)), 4)
            continue
        if current is not None and current.get("val_miou") is None:
            if "Train result:" in line and (loss := RE_LOSS.search(line)):
                current["train_loss"] = float(loss.group(1))
            lr = RE_LR.search(line)
            if m and lr:
                current["lr"] = lr.group(1)
    if current is not None and current.get("val_miou") is not None:
        flush()
    if not rows:
        raise ValueError(
            "没有解析到任何 'Val result: mIoU/mAcc/allAcc' 行：官方日志格式与已登记正则不符。"
            "请先核对真实日志后更新 collect.py 的正则，再采集；本工具不写猜测值。")
    return rows


def collect(log, stage, out, raw_log=None, reset=False):
    text = log if isinstance(log, str) else Path(log).read_text(encoding="utf-8", errors="replace")
    rows = parse_log(text, stage)
    csv_path = Path(out)
    if reset and csv_path.is_file():
        csv_path.unlink()
    table = EpochCSV(csv_path, EXTRAS)
    for row in rows:
        table.append(**row)
    return rows


def self_check():
    synthetic = "\n".join([
        "[2026-12-15 12:00:00 INFO] Train: [1/2][10/100] Lr: 0.0019 loss: 9.99",
        "[2026-12-15 12:00:00 INFO] Train result: loss: 2.31",
        "Val result: mIoU/mAcc/allAcc 0.5120/0.7010/0.8120.",
        "Class_1-bicycle Result: iou/accuracy 0.40/0.50", "Class_2: 0.55",
        "Train: Epoch [2][20/100] lr: 0.0012 loss: 1.94",
        "Val result: mIoU/mAcc/allAcc 0.6210/0.7830/0.8700",
    ])
    rows = parse_log(synthetic, "s1_lin", config="semseg-vino-lin.py", weight_role="stage1")
    assert [r["epoch"] for r in rows] == [1, 2], rows
    assert abs(rows[0]["val_miou"] - 51.2) < 1e-9 and abs(rows[0]["train_loss"] - 2.31) < 1e-9
    assert json.loads(rows[0]["class_iou"]) == {"1": 40.0, "2": 55.0}
    try:
        parse_log("Train: Epoch [1] loss: 1.0\n", "x")
    except ValueError as error:
        assert "Val result" in str(error)
    else:
        raise AssertionError("缺验证行应及时失败")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "metrics.csv"
        collect(synthetic, "s1_lin", out)
        table = EpochCSV(out, EXTRAS)
        assert len(table.rows()) == 2 and table.rows()[0]["stage"] == "s1_lin"
    print("collect.py --self-check OK：逐轮/验证/逐类解析、缺验证显式失败、CSV 往返")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log")
    parser.add_argument("--stage", default="train")
    parser.add_argument("--out")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()
    if not args.log or not args.out:
        parser.error("需要 --log 与 --out（或 --self-check）")
    rows = collect(args.log, args.stage, args.out, reset=args.reset)
    print(f"已写入 {args.out}：{len(rows)} 行（stage={args.stage}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
