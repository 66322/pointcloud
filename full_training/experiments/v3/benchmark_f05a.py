"""F05a 真实更新基准入口（10 次成功更新预热 + 50 次成功更新计时）。

本工具只在用户明确授权、具备 GPU/数据的服务器上运行；`--dry-run` 只打印计划。
三种日志模式使用同一配置/种子/输入顺序，分别启动进程即可做交替 AB/BA 复测：

  old: 旧 F05a 每批 Python 标量转换（4 个损失 + 11 个 LAB_SCALARS）
  new: V3 DeviceAccumulator（设备端 detached 累计）+ 首 5 成功更新 GradientProbe
  off: 不做新增标量日志（原有 loss/finite/AMP 安全逻辑保留）

用法（cwd=full_training；先经授权生成 V3 F05a 配置并测 paths）：
  python -B -m experiments.v3.benchmark_f05a --config runs/v3/configs/E02_s1_f05a_v3_r01.json \
      --out runs/v3/benchmark/E02_old --logging old --gpu 1
  python -B -m experiments.v3.benchmark_f05a --config runs/v3/configs/E02_s1_f05a_v3_r01.json \
      --out runs/v3/benchmark/E02_new --logging new --gpu 1
  python -B -m experiments.v3.benchmark_f05a --config ... --dry-run

报告写 `<out>/benchmark.json`；旧 `--probe-batch` 保留，不由此工具替代。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
FUSION = PROJECT_ROOT / "experiments" / "fusion"
DITR_BASE = FUSION / "_ditr_base"
F05A = FUSION / "point_independent_correction"
for _entry in (str(F05A), str(DITR_BASE), str(PROJECT_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

LAB_SCALARS = (
    "lab_layer_rows_40cm", "lab_layer_rows_20cm", "lab_layer_rows_10cm", "lab_layer_rows_5cm",
    "lab_layer_valid_40cm", "lab_layer_valid_20cm", "lab_layer_valid_10cm", "lab_layer_valid_5cm",
    "lab_gate_mean", "lab_corrected_points", "lab_outside_changes",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="V3 生成的 F05a 有效配置")
    parser.add_argument("--paths", default="configs/paths.local.json")
    parser.add_argument("--out", help="本次基准输出目录（不得覆盖已有）")
    parser.add_argument("--logging", choices=("old", "new", "off"), default="new")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--timed", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不读数据/不建模")
    return parser.parse_args()


def _plan(args):
    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    v3 = protocol.get("v3") or {}
    if not v3.get("enabled") or v3.get("family") != "point_independent_correction":
        raise SystemExit("benchmark_f05a 需要 V3 F05a 有效配置（先 configgen generate）")
    if args.warmup < 10 or args.timed < 50:
        raise SystemExit("基准至少 10 次成功更新预热 + 50 次成功更新计时（协议下限，不静默缩短）")
    return protocol


def main():
    args = parse_args()
    protocol = _plan(args)
    if args.dry_run:
        print(json.dumps({
            "mode": "dry_run", "launched": False, "auto_train": False,
            "cwd": str(PROJECT_ROOT), "config": str(Path(args.config).resolve()),
            "paths": args.paths, "out": args.out, "logging": args.logging, "gpu": args.gpu,
            "env": {"CUDA_VISIBLE_DEVICES": args.gpu, "PYTHONIOENCODING": "utf-8",
                    "HF_HUB_OFFLINE": "1", "NO_ALBUMENTATIONS_UPDATE": "1"},
            "command": [sys.executable, "-B", "-m", "experiments.v3.benchmark_f05a",
                        "--config", args.config, "--paths", args.paths, "--out", args.out,
                        "--logging", args.logging, "--gpu", args.gpu,
                        "--warmup", str(args.warmup), "--timed", str(args.timed)],
            "warmup_updates": args.warmup, "timed_updates": args.timed,
            "logs": ["first_updates.jsonl (new only)", "events.jsonl (new only)", "benchmark.json"],
            "note": "dry-run 不读取数据、不进行前向/反向/优化器更新、不连接服务器",
        }, ensure_ascii=False, indent=2))
        return
    if not args.out:
        raise SystemExit("真实基准需要 --out（--dry-run 除外）")
    selected = os.environ.get("CUDA_VISIBLE_DEVICES")
    if selected is not None and selected != str(args.gpu):
        raise SystemExit(f"benchmark 不得二次覆盖已选卡：环境={selected} 参数={args.gpu}")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("当前无 CUDA；真实基准只能在已授权 GPU 上运行，不用 CPU 结果冒充")
    import numpy as np
    import pipeline
    import record
    import setup
    from model import freeze_vision, install, vision_encoder, vision_parameters
    import paths as paths_module
    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger
    import pointcept.models.point_transformer_v3.point_transformer_v3m1_image as image_api

    from experiments.v3 import benchmark as v3_benchmark
    from experiments.v3 import telemetry as v3_telemetry

    output = paths_module.absolute(args.out)
    if output.exists():
        raise SystemExit(f"基准输出目录已存在，拒绝覆盖：{output}")
    output.mkdir(parents=True, exist_ok=False)
    paths = paths_module.load(args.paths)
    body = protocol["protocol"]
    cfg, audit = setup.build_config(paths, protocol, output, evaluate=False)
    provenance = paths_module.enter_upstream(paths)
    cfg = default_setup(cfg)
    set_seed(body["seed"])
    logger = get_root_logger(log_file=str(output / "benchmark.log"), file_mode="w")
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)

    model, vision_init = setup.build_training_model(cfg.model, paths, probe=False)
    frozen = freeze_vision(model)
    conditions = tuple((protocol.get("v3") or {}).get("conditions") or ())
    correction = install(model, image_api, loss_weight=protocol["fusion"]["point_loss_weight"],
                         width=protocol["fusion"]["projection_width"],
                         hidden=protocol["fusion"]["hidden_width"], conditions=conditions)
    model = model.cuda(0).train()
    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")
    sampler = pipeline.build_sampler(dataset, body, 0, 1)
    sampler.set_epoch(0)
    loader = pipeline.build_train_loader(body, dataset, sampler,
                                         pipeline.mix3d_collator(cfg), pipeline.spawn_context())
    total_steps = body["epochs"] * len(loader)
    cfg.scheduler.total_steps = total_steps
    optimizer = setup.build_training_optimizer(cfg, model)
    scheduler = setup.build_training_scheduler(cfg.scheduler, body, optimizer, total_steps)
    scaler = setup.build_scaler(cfg)
    amp = setup.amp_enabled(cfg)
    clip_grad = cfg.get("clip_grad")
    base_model = getattr(model, "module", model)
    named = dict(base_model.named_parameters())

    state = {"iterator": iter(loader), "loader_epoch": 0, "attempts": 0, "updates": 0}
    accumulator = probe = None
    if args.logging == "new":
        accumulator = v3_telemetry.DeviceAccumulator(device=device, progress_every=100)
        watched = {}
        for name, parameter in named.items():
            if not parameter.requires_grad:
                continue
            if "lab_correction.delta.weight" in name and "new_correction_head" not in watched:
                watched["new_correction_head"] = name
            if "backbone.dec" in name and ".proj." in name and name.endswith(".weight") \
                    and "adjacent_shared_decoder" not in watched:
                watched["adjacent_shared_decoder"] = name
        probe = v3_telemetry.GradientProbe(
            model, watched=({label: named[name] for label, name in watched.items()} or None),
            frozen_parameters={"img_enc": vision_parameters(vision_encoder(model))})

    def next_batch():
        try:
            packed = next(state["iterator"])
        except StopIteration:
            state["loader_epoch"] += 1
            sampler.set_epoch(state["loader_epoch"])
            state["iterator"] = iter(loader)
            packed = next(state["iterator"])
        return {key: (value.cuda(0, non_blocking=True) if isinstance(value, torch.Tensor) else value)
                for key, value in packed.items()}

    def step(logging_enabled):
        wait_started = time.perf_counter()
        batch = next_batch()
        data_wait = time.perf_counter() - wait_started
        log_before = sum(path.stat().st_size for path in output.glob("*.jsonl"))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp):
            result = model(batch)
            loss = result["loss"]
        if not bool(torch.isfinite(loss.detach())):
            raise RuntimeError("基准 loss 非有限，停止")
        if scaler is not None:
            scaler.scale(loss).backward()
            if probe is not None and probe.active:
                probe.capture_pre_unscale(scaler=scaler)
            scaler.unscale_(optimizer)
        else:
            loss.backward()
            if probe is not None and probe.active:
                probe.capture_pre_unscale(scaler=None)
        if probe is not None and probe.active:
            probe.capture_unscaled(scaler=scaler)
        learning_rates = [group["lr"] for group in optimizer.param_groups]
        total_norm = None
        if clip_grad is not None:
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        if probe is not None and probe.active:
            probe.capture_clipped(total_norm, lr=learning_rates)
        successful, before_scale, after_scale = setup.apply_optimizer_step(
            scaler, optimizer, scheduler)
        state["attempts"] += 1
        if successful:
            state["updates"] += 1
        log_bytes = 0
        if logging_enabled and args.logging == "old":
            # 与旧 F05a/train.py 相同的逐批 Python 标量转换（对照基线，仅 CPU 侧累计）。
            old_totals = {"loss": float(loss.detach()),
                          "fused": float(result["lab_fused_loss"]),
                          "point": float(result["lab_point_loss"]),
                          "weighted": float(result["lab_point_loss_weighted"])}
            for key in LAB_SCALARS:
                old_totals[key] = float(result[key])
            state["old_last"] = old_totals
        elif logging_enabled and args.logging == "new":
            accumulator.add(result, successful=successful,
                            samples=int(batch["coord"].shape[0]), epoch=state["loader_epoch"] + 1)
            if probe is not None and probe.active:
                vp = result.get("lab_valid_points")
                vp_value = float(vp.detach()) if vp is not None else None
                rec = probe.finish_attempt(
                    attempt=state["attempts"], update=state["updates"], successful=successful,
                    optimizer=optimizer, scaler=scaler, before_scale=before_scale,
                    after_scale=after_scale, lr=learning_rates,
                    valid_inputs={"image_points": vp_value,
                                  "points": int(batch["coord"].shape[0])},
                    has_image_support=None if vp_value is None else vp_value > 0,
                    epoch=state["loader_epoch"] + 1, batch=state["updates"] - 1,
                    loss=float(loss.detach()), extra={"mode": "benchmark_f05a"})
                if rec is not None:
                    v3_telemetry.write_jsonl(output / "first_updates.jsonl", [rec], mode="a")
        log_after = sum(path.stat().st_size for path in output.glob("*.jsonl"))
        log_bytes = max(log_after - log_before, 0)
        return {"successful": successful, "samples": int(batch["coord"].shape[0]),
                "data_wait_s": float(data_wait), "log_bytes": int(log_bytes)}

    meta = {
        "purpose": "F05a V3 logging old/new/off benchmark; not a training result",
        "mode": args.logging, "config": str(Path(args.config).resolve()),
        "protocol_hash": (protocol.get("v3") or {}).get("protocol_hash"),
        "init": {"initial_weight": "empty", "dino": vision_init, "frozen": frozen,
                 "conditions": list(conditions), "audit": audit},
        "seed": body["seed"], "gpu": args.gpu, "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "provenance": provenance,
        "command": " ".join([sys.executable, "-B", "-m", "experiments.v3.benchmark_f05a",
                             *sys.argv[1:]]),
    }
    report = v3_benchmark.run_update_benchmark(
        step, warmup_updates=args.warmup, timed_updates=args.timed,
        logging=(args.logging != "off"), device="cuda",
        report_path=output / "benchmark.json", meta=meta)
    if accumulator is not None:
        v3_telemetry.write_jsonl(output / "telemetry_epochs.jsonl",
                                 [accumulator.epoch_merge(reset=True)], mode="a")
    logger.info("基准完成：mode=%s attempts=%d updates=%d report=%s", args.logging,
                state["attempts"], state["updates"], output / "benchmark.json")
    print(json.dumps({"out": str(output), "mode": args.logging,
                      "timed": report["timed"], "warmup": report["warmup"],
                      "attempts_total": report["attempts_total"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:  # noqa: BLE001
        pass
    main()
