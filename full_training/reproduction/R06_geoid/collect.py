#!/usr/bin/env python3
"""R06 GeoID：把官方 metric.txt 解析成统一 metrics.csv。

只解析**已核实**的官方文本格式（`pipeline/exp.py::write_txt`、`write_txt_corr`、
`pipeline/exp_geoid_corr.py::write_txt_corr_single`，均用 `|` 分隔的纯文本块、块间用长横线分隔）：

- 源训练：`<log_dir>/metric.txt`，每次验证追加两个块：干净视图（``Epoch NN Step NNNNNN``）
  与 GeoID 加噪视图（``Epoch Noised NN Step NNNNNN``）；行首名字依次是
  ``nuscenes``（16 类 + ignore）与 ``average``。
- nuScenes-C 适应：`<log_dir>/metric<corr_type>_<corr_level>.txt`（如 ``metricfog_light.txt``），
  行首名字是 ``nuscenes_c``；另有聚合表 `metric.txt`（``corr_type|corr_level|…``）。
- 表头列顺序（已核实）：``all`` + ``labels_16``（0=noise, 1..16 类），共 18 列；
  作者会用 ``[:10]`` 截断表头名，所以按截断后的名字校验列序，**不匹配就显式失败**。

口径：写入 CSV 的 mIoU/IoU 一律百分数（作者 ``metric.txt`` 是 0..1）。
``val_miou`` = 干净视图 ``average`` 行 × 100（源训练为源域 val mIoU）；适应行的
``val_miou`` = 该 (退化类型, 强度) 组合在 nuScenes-C val 上的 mIoU × 100。

用法::

    python collect.py --log <log_dir>/metric.txt --stage source_train --out metrics.csv
    python collect.py --log <logs_tta 目录> --stage tta_nusc_c_adapt --out metrics.csv
    python collect.py --compare metrics.csv --stage-a tta_nusc_c_test_only --stage-b tta_nusc_c_adapt
    python collect.py --self-check
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR.parent))

from _shared import EpochCSV  # noqa: E402

R06_EXTRAS = (
    "corr_type",     # 适应：退化类型；源训练留空
    "corr_level",    # 适应：强度；源训练留空
    "noised_miou",   # 源训练：GeoID 合成加噪视图的 mIoU（百分数），不是官方 benchmark
    "class_iou",     # JSON：16 类 IoU（百分数，键为 Canonial 名）
)

# 表头（截断到 10 字符）与规范名；顺序来自 configs/label_mapping/nuscenes.yaml labels_16
CANONICAL = ["all", "noise", "barrier", "bicycle", "bus", "car", "construction_vehicle",
             "motorcycle", "pedestrian", "traffic_cone", "trailer", "truck",
             "driveable_surface", "other_flat", "sidewalk", "terrain", "manmade", "vegetation"]
TRUNCATED_HEADER = [name[:10] for name in CANONICAL]
CORR_FILE = re.compile(r"^metric(?P<type>[a-z_]+)_(?P<level>light|moderate|heavy)\.txt$")
EPOCH_LINE = re.compile(r"Epoch\s+(?P<noised>Noised\s+)?(?P<epoch>\d+)\s+Step\s+(?P<step>\d+)")


class FormatError(SystemExit):
    """格式不符时显式失败（不猜、不产出半成品）。"""


def read_blocks(path):
    blocks, current = [], []
    for line in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        stripped = line.strip()
        if stripped and set(stripped) == {"-"}:
            if current:
                blocks.append(current)
                current = []
            continue
        if stripped:
            current.append(stripped)
    if current:
        blocks.append(current)
    return blocks


def split_row(line):
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return cells


def parse_block(block, source, kind_hint=None):
    """把一个 `|---|` 块解析成 {epoch, step, noised, header, rows, average}。"""
    if len(block) < 3:
        raise FormatError("{}：块过短，无法解析：{!r}".format(source, block[:2]))
    match = EPOCH_LINE.search(block[0])
    if not match:
        raise FormatError("{}：块首行不是 'Epoch .. Step ..'（已核实格式）：{!r}".format(source, block[0]))
    epoch = int(match.group("epoch"))
    step = int(match.group("step"))
    noised = bool(match.group("noised"))
    header = split_row(block[1])
    rows, average = {}, None
    for line in block[2:]:
        cells = split_row(line)
        if not cells:
            continue
        if cells[0] == "average":
            average = float(cells[1])
            continue
        if cells[0] in ("target", "corr_type"):
            continue  # 表头（旧式块里可能重复出现）
        rows[cells[0]] = cells[1:]
    return {"epoch": epoch, "step": step, "noised": noised, "header": header,
            "rows": rows, "average": average, "kind": kind_hint}


def _value_map(block, source):
    """校验表头（作者写成 ``|target|all|…|``）并按规范名返回 {name: IoU 百分数}。"""
    header = block["header"]
    expected = ["target"] + TRUNCATED_HEADER
    if header and header[0] == "corr_type":
        raise FormatError("{}：corr_type 聚合表不能按单块解析".format(source))
    if header != expected:
        raise FormatError(
            "{}：metric.txt 表头与已核实列序不一致（作者会截断到 10 字符）。\n"
            "  实际：{}\n  期望：{}".format(source, header, expected))
    row = None
    key = "nuscenes" if "nuscenes" in block["rows"] else (
        "nuscenes_c" if "nuscenes_c" in block["rows"] else None)
    if key is None:
        raise FormatError("{}：找不到目标行（nuscenes / nuscenes_c）；现有行：{}".format(
            source, sorted(block["rows"])))
    row = block["rows"][key]
    if len(row) != len(CANONICAL):
        raise FormatError("{}：数值列数 {} 与类数 {} 不一致".format(source, len(row), len(CANONICAL)))
    return {name: round(float(value) * 100.0, 4) for name, value in zip(CANONICAL, row)}


def _validated_blocks(path, kind_hint=None):
    source = str(path)
    blocks = []
    for raw in read_blocks(path):
        block = parse_block(raw, source, kind_hint)
        # 只校验带目标行的块（忽略可能的空块）
        if not block["rows"]:
            continue
        blocks.append(block)
    if not blocks:
        raise FormatError("{}：没有任何可解析的度量块；若日志格式变了，请先核对 "
                          "pipeline/exp.py::write_txt，不要用猜测补齐".format(path))
    return blocks


def parse_source_metric(path):
    """源训练 metric.txt -> [(epoch, step, clean_row, noised_row)]"""
    blocks = _validated_blocks(path, "train")
    clean, noised = {}, {}
    for block in blocks:
        gt = _value_map(block, path)
        entry = {"miou": round(block["average"] * 100.0, 4) if block["average"] is not None
                 else gt["all"], "class_iou": gt, "step": block["step"]}
        target = noised if block["noised"] else clean
        target[(block["epoch"], block["step"])] = entry
    if not clean:
        raise FormatError("{}：只有 noised 块、没有干净视图块".format(path))
    rows = []
    for key in sorted(clean):
        rows.append((key[0], key[1], clean[key], noised.get(key)))
    return rows


def parse_adapt_file(path):
    """nuScenes-C 适应单文件 -> (corr_type, corr_level, epoch, step, miou, class_iou)。"""
    match = CORR_FILE.match(Path(path).name)
    blocks = _validated_blocks(path, "adapt")
    clean = [b for b in blocks if not b["noised"]]
    if not clean:
        raise FormatError("{}：没有干净视图块".format(path))
    block = clean[-1]
    gt = _value_map(block, path)
    corr_type = match.group("type") if match else None
    corr_level = match.group("level") if match else None
    return corr_type, corr_level, block["epoch"], block["step"], \
        (round(block["average"] * 100.0, 4) if block["average"] is not None else gt["all"]), gt


def parse_adapt_table(path):
    """聚合 metric.txt（write_txt_corr）：表头 corr_type|corr_level|all|…；块首可能没有 Epoch 行。

    作者 `write_txt_corr` 的块首是 ``<target>_c`` 而不是 ``Epoch … Step …``，所以这里只按
    ``|corr_type|`` 表头定位，不要求 Epoch 行（这是它与单文件格式的唯一差别，已核实）。
    """
    expected = ["corr_type", "corr_level"] + TRUNCATED_HEADER
    rows = []
    found_header = False
    for raw in read_blocks(path):
        header_index = None
        for index, line in enumerate(raw):
            cells = split_row(line)
            if cells and cells[0] == "corr_type":
                header_index = index
                break
        if header_index is None:
            continue
        found_header = True
        header = split_row(raw[header_index])
        if header != expected:
            raise FormatError("{}：聚合表表头不符：{} vs {}".format(path, header, expected))
        for line in raw[header_index + 1:]:
            cells = split_row(line)
            if not cells or cells[0] in ("target", "average"):
                continue
            if len(cells) != len(expected):
                raise FormatError("{}：{} 行列数 {} 不符".format(path, cells[0], len(cells)))
            numbers = cells[2:]
            gt = {name: round(float(value) * 100.0, 4) for name, value in zip(CANONICAL, numbers)}
            rows.append((cells[0], cells[1], gt["all"], gt))
    if not found_header:
        raise FormatError("{}：找不到 |corr_type| 表头，无法按聚合表解析".format(path))
    if not rows:
        raise FormatError("{}：聚合表没有任何数据行".format(path))
    return rows


def _row(stage, source, epoch="", step="", miou="", extra=None, **fields):
    payload = {
        "stage": stage, "epoch": epoch, "step": step, "updates": "", "amp_skipped": "",
        "train_loss": "", "loss_parts": "", "lr": "", "train_seconds": "",
        "val_loss": "", "val_miou": miou, "val_macc": "", "val_oa": "", "val_seconds": "",
        "peak_memory_mib": "", "best_epoch": "", "best_val_miou": "",
        "extra": json.dumps(extra or {}, ensure_ascii=False), "source_log": str(source),
        "corr_type": "", "corr_level": "", "noised_miou": "", "class_iou": "",
    }
    payload.update(fields)
    return payload


def collect(log_path, stage, out_path, mode="auto", reset=False):
    path = Path(log_path)
    if not path.exists():
        raise SystemExit("日志路径不存在：{}".format(path))
    candidates = []
    if path.is_dir():
        candidates = sorted(p for p in path.rglob("metric*.txt") if p.is_file())
        if not candidates:
            raise FormatError("目录 {} 下没有 metric*.txt（author logger 目录通常是 "
                              "logs_tta/<logdir>/version_N/）".format(path))
    else:
        candidates = [path]

    rows = []
    for file_path in candidates:
        name = file_path.name
        if name == "metric.txt":
            blocks = read_blocks(file_path)
            if not blocks:
                raise FormatError("{}：空文件".format(file_path))
            is_aggregate = any(split_row(line) and split_row(line)[0] == "corr_type"
                               for raw in blocks for line in raw)
            if is_aggregate:
                for corr_type, corr_level, miou, gt in parse_adapt_table(file_path):
                    rows.append(_row(stage, file_path, miou=miou, corr_type=corr_type,
                                     corr_level=corr_level,
                                     extra={"class_iou": gt},
                                     class_iou=json.dumps(gt, ensure_ascii=False)))
            elif mode == "adapt":
                # 适应运行通常只有 metric<type>_<level>.txt，不该出现训练格式的 metric.txt
                raise FormatError("{}：出现在 adapt 模式下但不是 corr_type 聚合表".format(file_path))
            else:
                for epoch, step, clean, noised in parse_source_metric(file_path):
                    extra = {"class_iou": clean["class_iou"]}
                    if noised:
                        extra["noised_miou"] = noised["miou"]
                        extra["noised_class_iou"] = noised["class_iou"]
                    rows.append(_row(stage, file_path, epoch=epoch, step=step,
                                     updates=step, miou=clean["miou"], extra=extra,
                                     noised_miou=noised["miou"] if noised else "",
                                     class_iou=json.dumps(clean["class_iou"], ensure_ascii=False)))
        elif CORR_FILE.match(name):
            corr_type, corr_level, epoch, step, miou, gt = parse_adapt_file(file_path)
            rows.append(_row(stage, file_path, epoch=epoch, step=step, miou=miou,
                             corr_type=corr_type or "", corr_level=corr_level or "",
                             extra={"class_iou": gt, "step_note":
                                    "Step 是 PL 的 global_step；手动优化下是否等于更新数未验证，"
                                    "协议上每帧 1 次更新（grad_steps=1）"},
                             class_iou=json.dumps(gt, ensure_ascii=False)))
        else:
            raise FormatError("{}：不认识的度量文件名（已核实：metric.txt 或 "
                              "metric<corr>_<level>.txt）".format(file_path))
    if not rows:
        raise FormatError("没有解析出任何行")
    out_path = Path(out_path)
    if reset and out_path.is_file():
        out_path.unlink()
    table = EpochCSV(out_path, extra_columns=R06_EXTRAS)
    for row in rows:
        table.append(**row)
    return rows


def compare(path, stage_a, stage_b, diff_out=None):
    """按 (corr_type, corr_level) 对齐两个阶段的 mIoU，输出适应前后差。"""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    grouped = {}
    for row in rows:
        key = (row.get("corr_type", ""), row.get("corr_level", ""))
        if not key[0] or not row.get("val_miou"):
            continue
        grouped.setdefault(row["stage"], {})[key] = float(row["val_miou"])
    if stage_a not in grouped or stage_b not in grouped:
        raise SystemExit("CSV 中没有阶段 {} 或 {}；现有：{}".format(
            stage_a, stage_b, sorted(grouped)))
    a, b = grouped[stage_a], grouped[stage_b]
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit("两个阶段没有可对齐的 (corr_type, corr_level)")
    deltas = {}
    print("{:<16} {:<9} {:>10} {:>10} {:>9}".format("corr_type", "corr_level", stage_a, stage_b, "delta"))
    for key in keys:
        delta = round(b[key] - a[key], 4)
        deltas["{}/{}".format(*key)] = {"before": a[key], "after": b[key], "delta": delta}
        print("{:<16} {:<9} {:>10.2f} {:>10.2f} {:>+9.2f}".format(
            key[0], key[1], a[key], b[key], delta))
    mean = round(sum(v["delta"] for v in deltas.values()) / len(deltas), 4)
    print("平均 delta：{:+.2f}（{} 个组合）".format(mean, len(deltas)))
    summary = {"stage_before": stage_a, "stage_after": stage_b,
               "per_combination": deltas, "mean_delta": mean}
    if diff_out:
        Path(diff_out).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                  encoding="utf-8")
        print("差异已写入：{}".format(diff_out))
    return summary


# ------------------------------------------------------------- self-check -----
def _header_line():
    return "|" + "|".join([name.ljust(10) for name in ["target"] + TRUNCATED_HEADER]) + "|"


def _row_line(label, values):
    return "|" + label.ljust(10) + "".join("|{:<10}".format("{:.4f}".format(v)) for v in values)


def _values(miou, class_iou):
    vals = [miou, 0.0] + [class_iou.get(name, 0.0) for name in CANONICAL[2:]]
    # 规整长度：all + noise + 16 类
    assert len(vals) == len(CANONICAL), len(vals)
    return vals


def _fixture_metric_txt():
    class_a = {"barrier": 0.60, "car": 0.90, "vegetation": 0.80}
    class_b = {"barrier": 0.61, "car": 0.89, "vegetation": 0.81}
    dash = "-" * 120
    lines = [dash,
             "|" + " " * 60 + "Epoch 00   Step 007032" + " " * 60 + "|",
             _header_line(),
             _row_line("nuscenes", _values(0.7000, class_a)),
             "|average   |0.7000    |",
             dash,
             "|" + " " * 60 + "Epoch 01   Step 014064" + " " * 60 + "|",
             _header_line(),
             _row_line("nuscenes", _values(0.7100, class_b)),
             "|average   |0.7100    |",
             dash,
             "|" + " " * 60 + "Epoch Noised 00   Step 007032" + " " * 60 + "|",
             _header_line(),
             _row_line("nuscenes", _values(0.6900, class_a)),
             "|average   |0.6900    |",
             dash]
    return "\n".join(lines) + "\n"


def _fixture_adapt_file(miou, class_iou):
    dash = "-" * 120
    return "\n".join([
        dash,
        "|" + " " * 60 + "Epoch 00   Step 000123" + " " * 60 + "|",
        _header_line(),
        _row_line("nuscenes_c", _values(miou, class_iou)),
        "|average   |{:.4f}    |".format(miou),
        dash]) + "\n"


def self_check():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "logs" / "nuscenes_source_train" / "version_0"
        src.mkdir(parents=True)
        (src / "metric.txt").write_text(_fixture_metric_txt(), encoding="utf-8")
        out = tmp / "metrics.csv"
        rows = collect(src, "source_train", out)
        assert len(rows) == 2, len(rows)
        first = rows[0]
        assert first["val_miou"] == 70.0, first["val_miou"]
        assert first["updates"] == 7032 and first["step"] == 7032
        assert first["noised_miou"] == 69.0, first["noised_miou"]
        classes = json.loads(first["class_iou"])
        assert classes["car"] == 90.0 and classes["noise"] == 0.0, classes
        assert rows[1]["epoch"] == 1 and rows[1]["val_miou"] == 71.0

        # 适应：三个组合，其中两个阶段用于 --compare
        for stage, scale in (("tta_nusc_c_test_only", 0.60), ("tta_nusc_c_adapt", 0.65)):
            tta = tmp / "logs_tta" / stage / "version_0"
            tta.mkdir(parents=True)
            for corr, level in (("fog", "light"), ("snow", "heavy")):
                (tta / "metric{}_{}.txt".format(corr, level)).write_text(
                    _fixture_adapt_file(scale + (0.01 if corr == "snow" else 0.0),
                                        {"car": 0.9}), encoding="utf-8")
            got = collect(tta, stage, out)
            assert len(got) == 2, got
            assert got[0]["corr_type"] == "fog" and got[0]["corr_level"] == "light"
            assert got[0]["val_miou"] == round((scale) * 100.0, 4), got[0]["val_miou"]

        diff = tmp / "diff.json"
        summary = compare(out, "tta_nusc_c_test_only", "tta_nusc_c_adapt", diff_out=diff)
        assert summary["mean_delta"] == 5.0, summary["mean_delta"]
        assert summary["per_combination"]["fog/light"]["delta"] == 5.0
        assert json.loads(diff.read_text(encoding="utf-8"))["mean_delta"] == 5.0

        # 聚合表 write_txt_corr 也要能解析
        agg = tmp / "agg" / "version_0"
        agg.mkdir(parents=True)
        dash = "-" * 120
        header = "|" + "|".join([name.ljust(10) for name in ["corr_type", "corr_level"] + TRUNCATED_HEADER]) + "|"
        line1 = "|" + "fog".ljust(10) + "|" + "light".ljust(10) + \
            "".join("|{:<10}".format("{:.4f}".format(v)) for v in _values(0.61, {"car": 0.9})) + "|"
        (agg / "metric.txt").write_text("\n".join([dash, header, line1, dash]) + "\n",
                                        encoding="utf-8")
        agg_rows = collect(agg, "tta_nusc_c_adapt", tmp / "agg.csv")
        assert agg_rows[0]["corr_type"] == "fog" and agg_rows[0]["val_miou"] == 61.0, agg_rows[0]

        # 表头不符/空输入必须显式失败
        bad = tmp / "bad" / "version_0"
        bad.mkdir(parents=True)
        (bad / "metric.txt").write_text("\n".join([
            "-" * 20, "|  Epoch 00   Step 000001  |", "|target    |all       |car       |",
            "|nuscenes  |0.5000    |0.6000    |", "|average   |0.5000    |", "-" * 20]) + "\n",
            encoding="utf-8")
        try:
            collect(bad, "source_train", tmp / "bad.csv")
        except SystemExit:
            pass
        else:
            raise AssertionError("表头列序不符必须显式失败")
        empty = tmp / "empty" / "version_0"
        empty.mkdir(parents=True)
        (empty / "metric.txt").write_text("", encoding="utf-8")
        try:
            collect(empty, "source_train", tmp / "empty.csv")
        except SystemExit:
            pass
        else:
            raise AssertionError("空输入必须显式失败")
    print("collect.py --self-check OK：源训练(干净/加噪)、适应单文件、聚合表、前后差、异常输入均符合预期")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="R06 GeoID metric.txt → metrics.csv")
    parser.add_argument("--log", help="metric.txt / metric<corr>_<level>.txt / 含它们的目录")
    parser.add_argument("--stage", default="source_train")
    parser.add_argument("--out", default=str(PKG_DIR / "runs" / "metrics.csv"))
    parser.add_argument("--mode", choices=["auto", "train", "adapt"], default="auto")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--compare", metavar="CSV", help="对已采集 CSV 计算阶段间差")
    parser.add_argument("--stage-a", default="tta_nusc_c_test_only")
    parser.add_argument("--stage-b", default="tta_nusc_c_adapt")
    parser.add_argument("--diff-out", default=None)
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()
    if args.compare:
        compare(args.compare, args.stage_a, args.stage_b, args.diff_out)
        return 0
    if not args.log:
        parser.error("需要 --log、--compare 或 --self-check")
    rows = collect(args.log, args.stage, args.out, mode=args.mode, reset=args.reset)
    print("已写入 {}：{} 行（stage={}）".format(args.out, len(rows), args.stage))
    return 0


if __name__ == "__main__":
    sys.exit(main())
