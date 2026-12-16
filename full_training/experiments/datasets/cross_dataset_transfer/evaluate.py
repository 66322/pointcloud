"""跨库冻结迁移主入口（只评测，不训练）：nuScenes 源模型 → SemanticKITTI 08 / SemanticSTF。

口径见 ``docs/EXPERIMENT_PROPOSALS.md`` §9「冻结源模型直接迁移」「共同类」与 §10.1、§10.3：

- 源模型权重、阈值、PCA、BN 全部冻结，目标库不做任何调整；
- 每批 1 帧、单帧、原始点一次，测试期单次恒等变换（沿用源评测种子 28024989）；
- 模型先在全部 16 个源类上预测，再映射到目标库原生 19 类与共同九类，两套表分开记账；
- 共同九类只在共同类真值点计分，集合外预测记「其他」并计该真值类漏检；另报去掉道路的结果；
- 距离分层 [0,20)、[20,40)、[40,∞) m，用传感器原始坐标。

用法（服务器，两条命令各一库）：

    python experiments/datasets/cross_dataset_transfer/evaluate.py \\
        --paths configs/paths.local.json --target semantickitti --gpu 0 --out runs/xfer_sk08
    python experiments/datasets/cross_dataset_transfer/evaluate.py \\
        --paths configs/paths.local.json --target semanticstf --gpu 0 --out runs/xfer_stf_val

本机 smoke 用 ``--limit`` 走真实前缀，输出里 ``subset`` 会标 true。
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import metrics
import paths as paths_module
import source_model

TARGETS = {"semantickitti": "kitti_target", "semanticstf": "stf_target"}


def absolute_path(path):
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", choices=tuple(TARGETS), required=True)
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--paths", default="configs/paths.local.json",
                        help="paths.local.json；默认取仓库根 configs/paths.local.json")
    parser.add_argument("--config", default=str(HERE / "configs/transfer.json"),
                        help="本方案的迁移协议（默认 configs/transfer.json）")
    parser.add_argument("--limit", type=int, help="真实前缀帧数（smoke/冒烟用，输出标 subset）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    return parser.parse_args()


def main():
    args = parse_args()
    output = absolute_path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    status_path.write_text(json.dumps({"status": "running", "target": args.target,
                                       "gpu": args.gpu}, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8")
    try:
        _main(args, output)
    except BaseException as error:
        status_path.write_text(json.dumps(
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise
    status_path.write_text(json.dumps({"status": "completed", "target": args.target},
                                      ensure_ascii=False) + "\n", encoding="utf-8")


def _main(args, output):
    transfer = json.loads(absolute_path(args.config).read_text(encoding="utf-8"))
    loaded = paths_module.load(args.paths)
    target = importlib.import_module(TARGETS[args.target])
    seed = int(transfer["seed"])
    if int(transfer["batch_size"]) != 1:
        raise SystemExit(f"本协议要求每批 1 帧，transfer.json 登记 {transfer['batch_size']}")

    reader = target.Reader(loaded, limit=args.limit)
    handles = reader.handles()
    if not handles:
        raise SystemExit("目标库没有可评帧")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("HF_HOME", loaded["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, loaded["ditr_root"])
    os.chdir(loaded["ditr_root"])

    import torch
    from pointcept.utils.env import set_seed

    if not torch.cuda.is_available():
        raise SystemExit("跨库评测需要 GPU：本机没有可用 CUDA 时不要用 CPU 假装跑完")
    device = torch.device("cuda")
    model, api, cfg, feat_key, source = source_model.build(loaded, transfer, output, device)
    dataset = source_model.dataset(cfg, handles, reader.read, feat_key,
                                   loaded[target.ROOT_KEY])
    if len(dataset) != len(handles):
        raise ValueError(f"数据集帧数 {len(dataset)} 与读取列表 {len(handles)} 不一致")
    test_aug_count = len(cfg.data.test.test_cfg.aug_transform)
    if test_aug_count != 1:
        raise ValueError(f"测试期增强数为 {test_aug_count}，本协议要求单次恒等变换（原始点一次）")
    set_seed(seed)

    tally = metrics.Tally()
    group_tallies = {}
    intensity_probe = {}
    for index in range(len(handles)):
        transformed = dataset[index]
        predicted_source = source_model.predict(model, transformed, device,
                                                classes=source["classes"],
                                                probe=intensity_probe)
        frame = reader.read(handles[index])
        origin_label = transformed.get("origin_segment")
        if origin_label is None:
            raise ValueError(f"{frame['name']}: 测试帧没有 origin_segment，无法核对其后原始点顺序")
        origin_label = np.asarray(origin_label).reshape(-1)
        if len(origin_label) != len(frame["native"]) or not np.array_equal(origin_label,
                                                                           frame["native"]):
            raise ValueError(f"{frame['name']}: 测试期标签顺序与原始点标签不一致")
        predicted_native = metrics.map_predictions(predicted_source, metrics.SOURCE_TO_NATIVE,
                                                  source["classes"])
        predicted_common = metrics.map_predictions(predicted_source, metrics.SOURCE_TO_COMMON,
                                                   source["classes"])
        tally.add_frame(frame["coord"], frame["native"], predicted_native,
                        frame["common"], predicted_common)
        group = reader.group(handles[index])
        if group is not None:
            group_tallies.setdefault(str(group), metrics.Tally()).add_frame(
                frame["coord"], frame["native"], predicted_native,
                frame["common"], predicted_common)
        if (index + 1) % 200 == 0:
            print(f"  {args.target}: {index + 1}/{len(handles)} 帧", flush=True)

    result = tally.result()
    summary = {
        "experiment": "CROSS-DATASET-TRANSFER",
        "proposal": transfer["proposal"],
        "target": args.target,
        "dataset": target.DATASET,
        "source_model": source,
        "protocol": {
            "seed": seed,
            "batch_size": 1,
            "point_pass": transfer["point_pass"],
            "test_aug_count": test_aug_count,
            "frozen": transfer["frozen"],
            "camera_used": False,
            "native_class_names": list(target.NATIVE),
            "common9_class_names": list(metrics.COMMON9),
            "source_class_names": list(metrics.SOURCE16),
            "strata_m": transfer["strata_m"],
            "intensity_channel_probe": intensity_probe,
            "point_level": "片段 softmax 按 index 累加 → 质量归一化 → inverse 还原原始点 → "
                           "在全部 16 个源类上 argmax → 映射到目标类",
        },
        "target_provenance": reader.provenance(),
        "frames": int(len(handles)),
        "frames_expected": target.EXPECTED_FRAMES,
        "subset": args.limit is not None,
        "retention": result["retention"],
        "native_table": result["native"],
        "native_reachable_only": result["native_reachable_only"],
        "common9_table": result["common9"],
        "common9_without_road": result["common9_without_road"],
        "strata": result["strata"],
        "native_reachable_classes": result["native_reachable_classes"],
        "native_unreachable_classes": result["native_unreachable_classes"],
        "native_unreachable_with_support": result["native_unreachable_with_support"],
        "groups": ({name: entry.result() for name, entry in sorted(group_tallies.items())}
                   if group_tallies else {"not_applicable": "本库没有分组维度"}),
        "group_label": target.GROUP_LABEL,
        "three_library": transfer["three_library"],
        "reading_order": [
            "native_table: 目标库原生类自己的一套分数（与任何其它库不可相减）",
            "native_reachable_only: 原生 19 类里只留源类空间能到达的类（缺类不进均值，另列）",
            "common9_table: 九类交集，本节跨库比较只用这张表",
            "common9_without_road: 去掉道路的敏感性",
            "strata: [0,20)/[20,40)/[40,∞) m 固定分母",
            "retention: 原始点 → 原生有效标签点 → 共同类真值点 的分母去向",
        ],
        "notes": [
            "跨库不可相减：nuScenes 16 类与目标库原生 19 类不是同一类空间",
            "原生表里 reachable_from_source=false 且 support>0 的类 IoU 必然为 0，"
            "是源类空间缺类，不是普通分类错误",
            "共同九类只在共同类真值点计分；集合外预测记「其他」并计该真值类漏检",
            "源模型是纯点，推理不读图；目标库图像只用于逐帧对齐核对",
        ],
    }
    if group_tallies and target.SMALL_GROUP:
        name, frames = target.SMALL_GROUP
        summary["notes"].append(
            f"{name} 组只有 {frames} 帧（官方名单实测），分组数字的标准误明显更大，"
            "不与其它分组并列排序")
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
        encoding="utf-8")

    arrays = {"native": tally.native, "common9": tally.common}
    for name, entry in tally.strata.items():
        arrays[f"strata_{name}_native"] = entry["native"]
        arrays[f"strata_{name}_common9"] = entry["common"]
    for name, entry in group_tallies.items():
        arrays[f"group_{name}_native"] = entry.native
        arrays[f"group_{name}_common9"] = entry.common
    np.savez_compressed(output / "confusions.npz", **arrays)

    def percent(value):
        return "n/a" if value is None else f"{value:.2f}"

    print(f"[{args.target}] frames={len(handles)} "
          f"原生{len(target.NATIVE)}类 mIoU={percent(result['native']['miou_pct'])} "
          f"共同九类 mIoU={percent(result['common9']['miou_pct'])} "
          f"去道路={percent(result['common9_without_road']['miou_pct'])}", flush=True)
    for name, entry in sorted(group_tallies.items()):
        grouped = entry.result()
        print(f"[{args.target}/{name}] frames={grouped['frames']} "
              f"原生 mIoU={percent(grouped['native']['miou_pct'])} "
              f"共同九类 mIoU={percent(grouped['common9']['miou_pct'])}", flush=True)
    print(f"评测完成：{output}", flush=True)
    return summary


if __name__ == "__main__":
    main()
