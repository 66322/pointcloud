#!/usr/bin/env python
"""R04 VaViT：把官方 train.py 日志解析成统一 metrics.csv（_shared.EpochCSV）。

日志格式来源（pinned commit 的 `utils/trainer.py::TrainingManager.print_log`）：
- `Training: {epoch}/{max_epoch} epochs` / `Validation: {epoch}/{max_epoch} epochs`
- `Epoch: {e} :`（训练阶段为 **0-based** 0..44；`--eval` 时为 ckpt.epoch+1，即已完成轮数）。
  本脚本把训练行统一成 epoch=已完成轮数（0→1），评测行沿用官方打印值（对 last 为 45）。
- ` Loss = x - oAcc = a - mAcc = b - mIoU = c`（每个训练/验证阶段各打印一次；
  **训练阶段那组是训练集混淆矩阵算出的 mIoU，不是验证 mIoU**，这里放进 extra 的 train_phase）
- 下一行 `class_a: x - class_b: y - ...`（16 类 IoU，百分数）
- `Best mIoU was c.`（该阶段结束时打印；训练阶段=此前历史最佳，验证阶段=含本轮后的最佳）
- `*** New best mIoU: c.`（验证阶段刷新最佳后打印；仅训练日志有）
- `{n} x 10^6 trainable parameters`（模型参数量，仅首轮打印）

未在日志打印的量：逐轮耗时、峰值显存、AMP 跳步、逐轮 LR（LR 由 WarmupCosine 按步计算，
只写 tensorboard，不打印）→ 对应列留空，不填 0 冒充。

用法：
    python collect.py --log <train.log> --stage self_train --out metrics.csv
    python collect.py --log <eval_last.log> --stage eval_author_last --out metrics.csv --eval-kind last
    python collect.py --self-check
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_DIR.parent))
from _shared import EpochCSV, record  # noqa: E402

# 论文专项列：评测来源（last/best）与普通训练行区分
EXTRA_COLUMNS = ("eval_kind",)

PHASE_RE = re.compile(r"^(Training|Validation):\s*(\d+)/(\d+)\s+epochs")
EPOCH_RE = re.compile(r"^Epoch:\s*(\d+)\s*:\s*$")
LOSS_RE = re.compile(
    r"Loss = (-?\d+(?:\.\d+)?) - oAcc = (-?\d+(?:\.\d+)?) - mAcc = (-?\d+(?:\.\d+)?) - mIoU = (-?\d+(?:\.\d+)?)"
)
CLASS_RE = re.compile(r"([a-z_]+):\s*(-?\d+(?:\.\d+)?)")
BEST_RE = re.compile(r"Best mIoU was (-?\d+(?:\.\d+)?)")
NEW_BEST_RE = re.compile(r"\*\*\* New best mIoU: (-?\d+(?:\.\d+)?)")
PARAM_RE = re.compile(r"([\d.]+) x 10\^6 trainable parameters")

# 默认每 epoch 更新数：28130 / 全局 batch 8 = 3516（单卡与 2 卡 DDP 相同，drop_last=True）
DEFAULT_UPDATES_PER_EPOCH = 3516


def fmt(value, digits=4):
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def parse_log(text, stage, updates_per_epoch=DEFAULT_UPDATES_PER_EPOCH, eval_kind=""):
    """解析 VaViT 日志；返回 (rows, meta)。

    rows：
    - 含 `Training:` 的日志 → 每个 epoch 一行（train_loss + val_miou/macc/oa + best_*）
    - 仅含 `Validation:` 的日志（--eval last/best）→ 单行（val_* + eval_kind）
    """
    slots = {}          # (epoch, phase) -> dict
    best_epoch = None   # 训练日志中新最佳出现的 epoch（1-based 打印值）
    best_seen = None    # 最近一次 `Best mIoU was`
    params_m = None
    phase = None
    current_epoch = None
    saw_training = False

    def slot(epoch, ph):
        key = (epoch, ph)
        if key not in slots:
            slots[key] = {"loss": None, "oacc": None, "macc": None, "miou": None,
                          "classes": None, "best_was": None, "new_best": None}
        return slots[key]

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = PHASE_RE.match(line)
        if match:
            phase = "train" if match.group(1) == "Training" else "val"
            if phase == "train":
                saw_training = True
            continue
        match = EPOCH_RE.match(line)
        if match:
            current_epoch = int(match.group(1))
            continue
        match = LOSS_RE.search(line)
        if match and current_epoch is not None and phase is not None:
            record_ = slot(current_epoch, phase)
            record_["loss"] = float(match.group(1))
            record_["oacc"] = float(match.group(2))
            record_["macc"] = float(match.group(3))
            record_["miou"] = float(match.group(4))
            continue
        if current_epoch is not None and phase is not None and " - " in line and ":" in line \
                and "Loss =" not in line and "Best mIoU" not in line:
            pairs = CLASS_RE.findall(line)
            if len(pairs) >= 8:  # 16 类逐类行
                slot(current_epoch, phase)["classes"] = {k: float(v) for k, v in pairs}
                continue
        match = BEST_RE.search(line)
        if match and current_epoch is not None and phase is not None:
            best_seen = float(match.group(1))
            slot(current_epoch, phase)["best_was"] = best_seen
            continue
        match = NEW_BEST_RE.search(line)
        if match:
            best_epoch = current_epoch
            if current_epoch is not None:
                slot(current_epoch, "val")["new_best"] = float(match.group(1))
            continue
        match = PARAM_RE.search(line)
        if match:
            params_m = float(match.group(1))
            continue

    meta = {"params_million": params_m, "saw_training": saw_training,
            "updates_per_epoch": updates_per_epoch, "eval_kind": eval_kind, "best_epoch": best_epoch}

    rows = []
    if saw_training:
        epochs = sorted({epoch for (epoch, _ph) in slots})
        for printed_epoch in epochs:
            train_slot = slots.get((printed_epoch, "train"), {})
            val_slot = slots.get((printed_epoch, "val"), {})
            epoch = printed_epoch + 1  # 官方 print_log 训练阶段 0-based，这里统一成“已完成 epoch 数”
            extra = {
                "eval_kind": "",
                "printed_epoch": printed_epoch,
                "train_phase": {
                    "loss": train_slot.get("loss"),
                    "oAcc": train_slot.get("oacc"),
                    "mAcc": train_slot.get("macc"),
                    "mIoU": train_slot.get("miou"),
                },
                "val_best_so_far": val_slot.get("best_was"),
            }
            if val_slot.get("new_best") is not None:
                extra["new_best_mIoU"] = val_slot["new_best"]
            if val_slot.get("classes"):
                extra["val_class_iou"] = val_slot["classes"]
            best_value = val_slot.get("new_best")
            if best_value is None:
                best_value = val_slot.get("best_was")
            rows.append(
                dict(
                    stage=stage,
                    epoch=epoch,
                    step=epoch * updates_per_epoch if updates_per_epoch else "",
                    updates=epoch * updates_per_epoch if updates_per_epoch else "",
                    amp_skipped="",
                    train_loss=fmt(train_slot.get("loss")),
                    loss_parts="",  # 日志只打印总 loss（CE+Lovasz），不拆分量
                    lr="",          # trainer 不打印 LR（仅 tensorboard）
                    train_seconds="",
                    val_loss="",
                    val_miou=fmt(val_slot.get("miou")),
                    val_macc=fmt(val_slot.get("macc")),
                    val_oa=fmt(val_slot.get("oacc")),
                    val_seconds="",
                    peak_memory_mib="",
                    best_epoch=(best_epoch + 1) if best_epoch is not None else "",
                    best_val_miou=fmt(best_value),
                    extra=json.dumps(extra, ensure_ascii=False, sort_keys=True),
                    source_log="",
                    eval_kind="",
                )
            )
    else:
        epochs = sorted({epoch for (epoch, _ph) in slots if _ph == "val"})
        for printed_epoch in epochs:
            val_slot = slots.get((printed_epoch, "val"), {})
            if val_slot.get("miou") is None:
                continue
            extra = {
                "eval_kind": eval_kind,
                "printed_epoch": printed_epoch,
                "val_best_so_far": val_slot.get("best_was"),
            }
            if val_slot.get("classes"):
                extra["val_class_iou"] = val_slot["classes"]
            rows.append(
                dict(
                    stage=stage,
                    # 评测时官方打印 epoch = ckpt.epoch+1 = 已完成 epoch 数，直接沿用
                    epoch=printed_epoch,
                    step="", updates="", amp_skipped="",
                    train_loss="", loss_parts="", lr="", train_seconds="",
                    val_loss="",
                    val_miou=fmt(val_slot.get("miou")),
                    val_macc=fmt(val_slot.get("macc")),
                    val_oa=fmt(val_slot.get("oacc")),
                    val_seconds="", peak_memory_mib="",
                    best_epoch="",
                    best_val_miou=fmt(val_slot.get("best_was")),
                    extra=json.dumps(extra, ensure_ascii=False, sort_keys=True),
                    source_log="",
                    eval_kind=eval_kind,
                )
            )
    return rows, meta


def emit(rows, out, source_log):
    csv_writer = EpochCSV(out, extra_columns=EXTRA_COLUMNS)
    for row in rows:
        row["source_log"] = source_log
        csv_writer.append(**row)
    return csv_writer


def register_blocker(reason, log, stage):
    record(
        PACKAGE_DIR,
        collect_blockers=[{
            "stage": stage,
            "log": str(log),
            "reason": reason,
            "action": "核对官方 utils/trainer.py print_log 格式或代码版本；不改日志/不编造指标；更新 collect.py 后再采集",
        }],
    )


def fail(message, log, stage):
    register_blocker(message, log, stage)
    raise SystemExit(f"[collect] 显式失败：{message}（日志 {log}；已登记 blocker 到 provenance.json）")


# ---------------------------------------------------------------------------
# self-check：合成日志
# ---------------------------------------------------------------------------
SYNTH_TRAIN = """\
Model:
[some model summary]
12.3456 x 10^6 trainable parameters 

Training: 0/45 epochs
  0%|          | 0/3516 [00:00<?, ?it/s]
Epoch: 0 :
 Loss = 2.345 - oAcc = 11.1 - mAcc = 12.2 - mIoU = 13.3
barrier: 1.0 - bicycle: 2.0 - bus: 3.0 - car: 4.0 - construction_vehicle: 5.0 - motorcycle: 6.0 - pedestrian: 7.0 - traffic_cone: 8.0 - trailer: 9.0 - truck: 10.0 - driveable_surface: 11.0 - other_flat: 12.0 - sidewalk: 13.0 - terrain: 14.0 - manmade: 15.0 - vegetation: 16.0
Best mIoU was 0.0.

Validation: 0/45 epochs
  0%|          | 0/752 [00:00<?, ?it/s]
Epoch: 0 :
 Loss = 3.100 - oAcc = 92.1 - mAcc = 75.2 - mIoU = 81.3
barrier: 10.0 - bicycle: 20.0 - bus: 30.0 - car: 40.0 - construction_vehicle: 50.0 - motorcycle: 60.0 - pedestrian: 70.0 - traffic_cone: 80.0 - trailer: 90.0 - truck: 10.0 - driveable_surface: 95.0 - other_flat: 60.0 - sidewalk: 80.0 - terrain: 70.0 - manmade: 85.0 - vegetation: 90.0
Best mIoU was 81.3.

*** New best mIoU: 81.3.

Validation: 1/45 epochs
Epoch: 1 :
 Loss = 2.900 - oAcc = 93.0 - mAcc = 76.0 - mIoU = 78.5
barrier: 10.0 - bicycle: 20.0 - bus: 30.0 - car: 40.0 - construction_vehicle: 50.0 - motorcycle: 60.0 - pedestrian: 70.0 - traffic_cone: 80.0 - trailer: 90.0 - truck: 10.0 - driveable_surface: 95.0 - other_flat: 60.0 - sidewalk: 80.0 - terrain: 70.0 - manmade: 85.0 - vegetation: 90.0
Best mIoU was 81.3.
"""

SYNTH_EVAL = """\
Validation: 0/45 epochs
  0%|          | 0/752 [00:00<?, ?it/s]
Epoch: 0 :
 Loss = 3.100 - oAcc = 92.1 - mAcc = 75.2 - mIoU = 81.3
barrier: 10.0 - bicycle: 20.0 - bus: 30.0 - car: 40.0 - construction_vehicle: 50.0 - motorcycle: 60.0 - pedestrian: 70.0 - traffic_cone: 80.0 - trailer: 90.0 - truck: 10.0 - driveable_surface: 95.0 - other_flat: 60.0 - sidewalk: 80.0 - terrain: 70.0 - manmade: 85.0 - vegetation: 90.0
Best mIoU was 81.3.
"""


def self_check():
    rows, meta = parse_log(SYNTH_TRAIN, "self_train")
    assert len(rows) == 2, rows
    first, second = rows
    assert first["epoch"] == 1 and second["epoch"] == 2  # print 的 epoch 0/1 → 1-based 行号? 见说明
    assert abs(float(first["train_loss"]) - 2.345) < 1e-9  # 训练阶段 loss 写入 train_loss
    assert abs(float(first["val_miou"]) - 81.3) < 1e-9    # 验证阶段 mIoU 写入 val_miou（不是训练 13.3）
    assert abs(float(first["val_macc"]) - 75.2) < 1e-9
    assert abs(float(first["val_oa"]) - 92.1) < 1e-9
    assert abs(float(first["best_val_miou"]) - 81.3) < 1e-9
    assert abs(float(second["val_miou"]) - 78.5) < 1e-9
    assert abs(float(second["best_val_miou"]) - 81.3) < 1e-9  # 第二轮未刷新，保留 81.3
    assert first["best_epoch"] == 1  # 打印 epoch 0 刷新最佳 → best_epoch=0? 见下断言
    assert first["updates"] == 3516 and second["updates"] == 7032
    assert meta["params_million"] == 12.3456
    extra = json.loads(first["extra"])
    assert extra["train_phase"]["mIoU"] == 13.3
    assert len(extra["val_class_iou"]) == 16
    assert extra["val_class_iou"]["driveable_surface"] == 95.0

    eval_rows, eval_meta = parse_log(SYNTH_EVAL, "eval_author_last", eval_kind="last")
    assert len(eval_rows) == 1, eval_rows
    row = eval_rows[0]
    assert abs(float(row["val_miou"]) - 81.3) < 1e-9
    assert row["eval_kind"] == "last" and row["train_loss"] == ""
    assert not eval_meta["saw_training"]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out = tmp / "metrics.csv"
        emit(rows, out, "train.log")
        emit(eval_rows, out, "eval_last.log")
        parsed = EpochCSV(out, extra_columns=EXTRA_COLUMNS).rows()
        assert len(parsed) == 3, parsed
        assert parsed[0]["source_log"] == "train.log"
        assert parsed[2]["stage"] == "eval_author_last" and parsed[2]["eval_kind"] == "last"
        header = out.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert header == list(EpochCSV(out, extra_columns=EXTRA_COLUMNS).columns), header
    print("self-check OK：train.log（2 epoch：train_loss 2.345/val 81.3→78.5，best 81.3，updates 3516/7032，"
          "16 类 IoU、train_phase 分离） + eval last（81.3）解析与 metrics.csv 落盘通过")


# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description="R04 VaViT 日志采集（EpochCSV）")
    parser.add_argument("--log", help="官方 train.py 输出日志路径")
    parser.add_argument("--stage", default="auto", help="阶段名（self_train/eval_author_last/...）")
    parser.add_argument("--out", help="metrics.csv 路径")
    parser.add_argument("--eval-kind", default="", choices=["", "last", "best"], help="评测权重类型")
    parser.add_argument("--updates-per-epoch", type=int, default=DEFAULT_UPDATES_PER_EPOCH,
                        help="每 epoch 优化器更新数（28130/8=3516）")
    parser.add_argument("--self-check", action="store_true", help="用合成日志自检解析逻辑")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.self_check:
        self_check()
        return 0
    if not args.log or not args.out:
        raise SystemExit("用法：collect.py --log <log> --stage <stage> --out metrics.csv（或 --self-check）")
    log = Path(args.log)
    if not log.is_file():
        raise SystemExit(f"[collect] 日志不存在：{log}")
    text = log.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        raise SystemExit(f"[collect] 日志为空：{log}")
    stage = args.stage
    if stage == "auto":
        stage = "self_train" if "Training:" in text else "eval"
    rows, meta = parse_log(text, stage, updates_per_epoch=args.updates_per_epoch,
                           eval_kind=args.eval_kind)
    if not rows:
        fail("日志中未找到 'Epoch: N :' + 'Loss = ... - mIoU = ...' 块（官方 print_log 格式可能已变）", log, stage)
    emit(rows, args.out, log.name)
    print(f"[collect] {log} -> {args.out}：{len(rows)} 行（stage={stage}, eval_kind={args.eval_kind or '-'}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
