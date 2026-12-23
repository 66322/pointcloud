"""同机 GPU 0、同一批原始帧、交错顺序的 V3 主头推理时延与活跃参数实测。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import socket
import time

import numpy as np
import torch

from .decision import load_protocol
from .reports import atomic_write_json


def paired_indices(frame_count, warmup, timed):
    """固定、覆盖全开发集的无重复抽样。预热帧和计时帧不相交。"""
    count = warmup + timed
    if warmup < 1 or timed < 1 or frame_count < count:
        raise ValueError("开发集帧数不足以提供不重复的预热与配对计时帧")
    return np.linspace(0, frame_count - 1, count, dtype=np.int64).tolist()


def interleaved_order(slots, frame_number):
    """相邻帧交替 A→B 与 B→A，多候选时同样反转整个模型顺序。"""
    return list(slots) if frame_number % 2 == 0 else list(reversed(slots))


def parameter_counts(model, family):
    """统计 clean 推理已接通的参数，包括非 Module 包装的冻结 DINO。"""
    parameters = {id(value): value for value in model.parameters()}
    encoder = model.backbone.img_enc
    visual_parameters = encoder.vit.parameters() if hasattr(encoder, "vit") else encoder.parameters()
    parameters.update({id(value): value for value in visual_parameters})
    total = sum(value.numel() for value in parameters.values())
    inactive = set()
    runtime = getattr(model, "v3_conditions", None)
    teacher_head = getattr(runtime, "b3", None)
    if teacher_head is not None:
        inactive.update(id(value) for value in teacher_head.parameters())
    if family == "point_independent_correction":
        missing = getattr(model.backbone, "missing_feature_embedding", None)
        if isinstance(missing, torch.nn.Parameter):
            inactive.add(id(missing))
    active = total - sum(parameters[key].numel() for key in inactive if key in parameters)
    if family == "scale_division":
        audit = model.lab_scale_division
        active -= audit["projection_parameters_total"] - audit["projection_parameters_active"]
    if active <= 0 or active > total:
        raise RuntimeError("活跃参数统计异常")
    return int(total), int(active)


class TimedForward:
    """记录实际片段网络前向的 GPU 时间，帧结束统一同步并汇总。"""

    def __init__(self, model):
        self.model = model
        self.events = []

    def __call__(self, data):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        result = self.model(data)
        stop.record()
        self.events.append((start, stop))
        return result

    def elapsed_ms(self):
        return sum(start.elapsed_time(stop) for start, stop in self.events)


def frame_once(model, dataset, index, family, device):
    from experiments.fusion._ditr_base import record

    timed = TimedForward(model)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    frame = dataset[index]
    if family == "point_independent_correction":
        from experiments.fusion.point_independent_correction.evaluate import frame_outputs

        reader = dataset.get_data
        frame.update(original_mask=reader.original[1], original_views=reader.origin_legal_views)
        result = frame_outputs(timed, frame, device, camera_names=reader.camera_names,
                               collect_stats=False)["fused"]
    else:
        result = record.frame_probabilities(timed, frame, device, with_loss=False)[0]
    result.argmax(-1).cpu().numpy()  # 真实原点回填与预测传回 CPU
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return elapsed_ms, timed.elapsed_ms(), len(timed.events)


def rng_state(device):
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state(device))


def restore_rng(state, device):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state(state[3], device)


def measure(paths, jobs, output):
    from experiments.fusion._ditr_base import pipeline, record
    from .data_wiring import configure_evaluation_dataset
    from .replay import load_runtime, load_weights

    spec = load_protocol()
    warmup = int(spec["telemetry"]["latency_warmup_frames"])
    timed = int(spec["telemetry"]["latency_min_frames"])
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    models = {}
    datasets = {}
    receipts = {}
    all_names = None
    for slot, config, run_dir in jobs:
        config_dir = output / "configs" / slot
        config_dir.mkdir(parents=True, exist_ok=True)
        protocol, _, cfg, model, _ = load_runtime(config, paths, config_dir)
        v3 = protocol["v3"]
        if v3["slot"] != slot or v3["train_view"] != "six" or v3["seed"] != spec["train"]["s1"]:
            raise RuntimeError(f"{slot} 不是已登记的 s1 六路候选")
        identity = load_weights(model, protocol, run_dir)
        from pointcept.datasets import build_dataset

        cfg.data.test.test_cfg.aug_transform = record.tta_pipelines(protocol, 1)
        dataset = configure_evaluation_dataset(build_dataset(cfg.data.test), protocol, "clean", pipeline=pipeline)
        names = [str(dataset.get_data_name(i)) for i in range(len(dataset))]
        if len(names) != spec["data"]["development_frames"] or len(set(names)) != len(names):
            raise RuntimeError("时延测量要求完整且无重复的正式开发帧索引")
        if all_names is not None and names != all_names:
            raise RuntimeError("候选的开发帧集合或顺序不同，无法配对计时")
        all_names = names
        models[slot], datasets[slot] = model, dataset
        family = v3["family"]
        total, active = parameter_counts(model, family)
        receipts[slot] = {"identity": identity, "run_id": v3["run_id"], "label": slot,
                          "model": v3["model"], "family": family, "params_total": total,
                          "params_active": active, "active_params": active, "e2e_ms": [],
                          "network_ms": [], "image_calls": 0, "batch": 1, "warmup_frames": warmup,
                          "timed_frames": timed, "role": "last", "tta": 1, "condition": "clean",
                          "head": "fused" if family == "point_independent_correction" else "main",
                          "machine": f"{socket.gethostname()}:{torch.cuda.get_device_name(device)}:GPU0",
                          "precision": "formal_fp32_eval_with_upstream_internal_casts",
                          "order": "AB/BA (multiple candidates: forward/reverse)", "diagnostics_enabled": False}
    indices = paired_indices(len(all_names), warmup, timed)
    # 对同一帧的各模型复用相同的 RNG 状态，避免抽样随机性随执行顺序偏置。
    seed = int(spec["train"]["s1"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    slots = list(models)
    with torch.inference_mode():
        for number, index in enumerate(indices):
            initial_state = rng_state(device)
            next_state = None
            for slot in interleaved_order(slots, number):
                restore_rng(initial_state, device)
                receipt = receipts[slot]
                e2e, network, image_calls = frame_once(models[slot], datasets[slot], index, receipt["family"], device)
                if next_state is None:
                    next_state = rng_state(device)
                if number >= warmup:
                    receipt["e2e_ms"].append(e2e)
                    receipt["network_ms"].append(network)
                    receipt["image_calls"] += image_calls
            restore_rng(next_state, device)
            if (number + 1) % 50 == 0:
                print(f"[latency] completed matched frame {number + 1}/{len(indices)}", flush=True)

    d0_p50 = float(np.median(receipts["E01"]["e2e_ms"]))
    if not np.isfinite(d0_p50) or d0_p50 <= 0:
        raise RuntimeError("D0 端到端 P50 实测异常")
    for item in receipts.values():
        e2e = item["e2e_ms"]
        network = item["network_ms"]
        if len(e2e) != timed or len(network) != timed or not np.isfinite(e2e + network).all():
            raise RuntimeError("配对计时回执缺失或非有限")
        p50 = float(np.median(e2e))
        item.update(p50_ms=p50, e2e_p50_ms=p50, e2e_p95_ms=float(np.percentile(e2e, 95)),
                    network_p50_ms=float(np.median(network)), network_p95_ms=float(np.percentile(network, 95)),
                    p50_increase_ratio_vs_d0=(p50 - d0_p50) / d0_p50,
                    notes="纯网络为各实际片段模型前向 CUDA event 时间之和；端到端含数据读取、预处理、回填和 CPU 输出。所有候选同时驻显存，未以此宣称独立模型显存峰值。")
    result = {"schema": "v3_paired_latency_v1", "runs": receipts, "d0_p50_ms": d0_p50,
              "warmup_frame_names": [all_names[i] for i in indices[:warmup]],
              "timed_frame_names": [all_names[i] for i in indices[warmup:]],
              "measurement_order": slots}
    atomic_write_json(output / "latency.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--run", action="append", nargs=3, metavar=("SLOT", "CONFIG", "RUN_DIR"), required=True)
    args = parser.parse_args(argv)
    slots = [job[0] for job in args.run]
    if slots[0] != "E01" or len(slots) < 2 or len(set(slots)) != len(slots):
        parser.error("--run 必须从 E01 开始，且包含至少一个不同的候选")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("V3 接续计时应显式限制 CUDA_VISIBLE_DEVICES=0")
    jobs = [(slot, Path(config).resolve(), Path(run_dir).resolve()) for slot, config, run_dir in args.run]
    paths, output = args.paths.resolve(), args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    measure(paths, jobs, output)


if __name__ == "__main__":
    main()
