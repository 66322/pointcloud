"""Fine-tune the existing DITR checkpoint; the first real update checks gradients."""
import argparse
from contextlib import ExitStack, nullcontext
import importlib
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

from .common import fresh_dir, git_state, read_json, timestamp, write_json
from .phase4_methods import (INCIDENCE_METHODS, LIDAR_DISTILL_METHODS, AUTONOMOUS_EXTERNAL_VISION, AUTONOMOUS_FUSED, AUTONOMOUS_LITE, DEPTH_METHODS, DINO_TRAINABLE_METHODS, FRESH_POINT_METHODS, NAMED_ROUTE_METHODS,
                             CAMERA_LAYOUT_METHODS, PURE_DETAIL_METHODS, RING_METHODS, TEMPORAL_METHODS, PAST_IMAGE_METHODS, POINT_ONLY_METHODS)
from .point_lineage import C0_METHODS, PARENT, completed_point_receipt, point_inputs, validate_c0
from .training_protocol import METHODS, validate_protocol
from .performance import PerformanceWindow, add_arguments, set_visible_gpu, validate_window


def build_train_loader(torch, protocol, *, dataset, sampler, context, collate_fn, worker_init_fn):
    kwargs = dict(dataset=dataset, sampler=sampler, collate_fn=collate_fn,
                  batch_size=protocol["batch_size"], num_workers=protocol["workers"],
                  drop_last=True, pin_memory=True,
                  generator=torch.Generator().manual_seed(protocol["seed"] + 503))
    if protocol["workers"]:
        kwargs.update(multiprocessing_context=context, persistent_workers=True,
                      prefetch_factor=protocol["prefetch_factor"], worker_init_fn=worker_init_fn)
    return torch.utils.data.DataLoader(**kwargs)


def loader_receipt(loader, *, resumed=False):
    return {"num_workers": loader.num_workers, "prefetch_factor": loader.prefetch_factor,
            "persistent_workers": loader.persistent_workers, "pin_memory": loader.pin_memory,
            "batch_size": loader.batch_size, "non_blocking": True,
            "threads_per_worker": 1 if loader.worker_init_fn else 0,
            "multiprocessing": loader.multiprocessing_context.get_start_method()
            if loader.multiprocessing_context else None,
            "transport": "numpy_pipe", "resumed": resumed,
            "thread_environment": {name: os.environ.get(name) for name in
                                   ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true", help="Resume this run's own last checkpoint")
    parser.add_argument("--qualification-frame", type=int,
                        help="Stop after one verified production update. On resume, also test inference on this frame")
    parser.add_argument("--split-checkpoint", action="store_true",
                        help="Keep rolling resume state separate from terminal evaluation weights")
    parser.add_argument("--benchmark-stop-step", type=int,
                        help="Stop a fresh performance trial at this attempted training step without saving weights")
    parser.add_argument("--audit-first-update", action="store_true",
                        help="Trace the first attempted update and exit without weights")
    parser.add_argument("--audit-steps", type=int, choices=(1, 2, 3), default=1,
                        help="Maximum attempted updates in a visual candidate audit")
    parser.add_argument("--visual-candidate-audit", action="store_true",
                        help="Trace geometry, sampling and assignment in the first-update audit")
    parser.add_argument("--frozen-visual-source", action="store_true",
                        help="Use the Phase 4 assignment modules archived with this diagnostic run")
    parser.add_argument("--legacy-visual-csr", action="store_true",
                        help="Use the historical visual Max implementation in a first-update audit")
    add_arguments(parser)
    parser.add_argument("--checkpoint-probe", action="store_true",
                        help="Time one temporary real checkpoint after a module window")
    args = parser.parse_args()
    qualifying = args.qualification_frame is not None
    if qualifying and (args.qualification_frame < 0 or args.audit_first_update or args.benchmark_stop_step is not None
                       or args.performance_mode):
        parser.error("Qualification uses the unmodified production loop and a nonnegative view-test frame")
    try:
        performance_steps = validate_window(args.performance_mode, args.performance_warmup,
                                            args.performance_steps, args.performance_record_shapes)
    except ValueError as error:
        parser.error(str(error))
    if performance_steps and args.benchmark_stop_step != args.performance_warmup + performance_steps:
        parser.error("Performance windows require a matching fresh benchmark stop step")
    if args.checkpoint_probe and (args.performance_mode != "modules" or args.split_checkpoint):
        parser.error("The checkpoint probe requires a module window and writes a temporary combined checkpoint")
    benchmark_stop = args.benchmark_stop_step
    if benchmark_stop is not None and (benchmark_stop < 2 or args.resume):
        parser.error("A benchmark needs a fresh output and at least two attempted steps")
    if args.visual_candidate_audit:
        from .visual_numeric import METHODS as visual_methods

        if not args.audit_first_update or args.method not in visual_methods:
            parser.error("The visual candidate audit needs --audit-first-update and a registered method")
    elif args.frozen_visual_source or args.audit_steps != 1:
        parser.error("Frozen assignment and multi-step audit require --visual-candidate-audit")
    if args.audit_first_update and (args.resume or benchmark_stop is not None or
                                    (not args.visual_candidate_audit
                                     and args.method not in ("control", "valid_pool", "valid_both"))):
        parser.error("The first-update audit needs a fresh registered diagnostic run")
    if args.legacy_visual_csr and (not args.audit_first_update or args.method not in ("valid_pool", "valid_both")):
        parser.error("The legacy visual CSR comparison requires a masked-pool first-update audit")
    set_visible_gpu(args.gpu, args.performance_mode)
    paths, protocol = read_json(args.paths), validate_protocol(read_json(args.protocol))
    if args.method not in protocol["methods"]:
        raise ValueError("Method is absent from the selected training protocol")
    if args.performance_mode and protocol.get("profile_steps", 0):
        parser.error("Disable legacy Event profiling in the diagnostic protocol")
    output = Path(args.out).resolve() if args.resume else fresh_dir(args.out)
    if args.resume:
        saved = read_json(output / "experiment.json")
        if saved != {"method": args.method, "protocol": protocol}:
            raise ValueError("Resume requires the identical saved method and training protocol")
    else:
        write_json(output / "experiment.json", {"method": args.method, "protocol": protocol})
    write_json(output / "status.json", {"status": "running", "started_at": timestamp()})
    print(f"BOOT {timestamp()}: method={args.method}, GPU={args.gpu}, output={output}", flush=True)
    instrumentation = ExitStack()
    batch_observation = None
    qualification = None
    try:
        diagnostic_source = None
        saved_provenance = read_json(output / "provenance.json") if args.resume and args.method in (
            C0_METHODS | {PARENT}) else {}
        track_point_source = (args.method == PARENT and not (args.audit_first_update or benchmark_stop)
                              and (not args.resume or saved_provenance.get("point_inputs") is not None))
        if (qualifying or args.performance_mode or args.visual_candidate_audit or track_point_source
                or args.method in (C0_METHODS | {"autonomy_a_sync"})):
            from .diagnostic_upstream import runtime_audit, verify_imports

            diagnostic_source = runtime_audit(paths, output)
        if qualifying:
            from .diagnostic_upstream import configure_hf_cache

            configure_hf_cache(paths)
        else:
            os.environ.setdefault("HF_HOME", paths["hf_cache"])
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        sys.path.insert(0, paths["ditr_root"])
        os.chdir(paths["ditr_root"])
        import torch
        import timm
        from pointcept.engines.defaults import default_config_parser, default_setup
        from pointcept.utils.env import set_seed
        from pointcept.utils.logger import get_root_logger
        from pointcept.models import build_model
        from pointcept.datasets import build_dataset, point_collate_fn
        from .model_init import checkpoint_only_dino_init
        from .training_checkpoint import milestone_path, restore_training_checkpoint, save_milestone, save_training_checkpoint
        from .training_models import after_treatment_update, backward_treatment, install_treatment, load_full_state
        from .training_data import PairedDataset, EpochSampler, PairedCollator, initialize_worker
        from .training_setup import (ForwardPhaseProfile, build_training_optimizer, build_training_scheduler,
                                     configure_optimizer, write_training_provenance)
        from .phase4_data import PastFrameReader, PointMetadataReader, configure_phase4_data, configure_point_backbone

        cfg = default_config_parser(paths["config"], {
            "save_path": str(output), "weight": paths["weight"], "resume": False,
            "seed": protocol["seed"], "epoch": protocol["epochs"], "eval_epoch": protocol["epochs"],
            "batch_size": protocol["batch_size"], "num_worker": protocol["workers"],
            "model.backbone.dinov2_frozen": False, "wandb_project": None, "evaluate": False,
        })
        for split in ("train", "val", "test"):
            cfg.data[split].data_root = paths["data_root"]
        named = protocol.get("het_training")
        if args.method in {"redesign_point_votes", "redesign_patch_votes"}:
            cfg.mix_prob = 0.
        distilling = args.method in LIDAR_DISTILL_METHODS
        configure_phase4_data(cfg.data.train, {args.method}, named_views=bool(named),
                              teacher_training=distilling)
        configure_point_backbone(cfg.model.backbone, args.method)
        from .training_protocol import CALIBRATED_OFFSET_METHODS, RANGE_CONTEXT_METHODS

        camera_calibration = protocol.get("proposal_training") == "se3_calibration"
        point_range = args.method in RANGE_CONTEXT_METHODS
        metric_intrinsics = args.method in CALIBRATED_OFFSET_METHODS
        if protocol.get("proposal_inputs"):
            from .proposal_data import configure_fields
            configure_fields(cfg.data.train, calibration=camera_calibration, intrinsics=metric_intrinsics,
                             point_range=point_range)
        cfg.hooks = []  # This adapter owns checkpoints/progress; no extra per-epoch validation.
        configure_optimizer(cfg, protocol)
        cfg = default_setup(cfg)
        # Do not multiply the model seed by a performance-related worker count.
        set_seed(protocol["seed"])
        cfg.dump(str(output / "config.py"))
        logger = get_root_logger(log_file=str(output / "train.log"), file_mode="a" if args.resume else "w")

        # This is the actual training load, not a separate scan or preflight.
        dataset = build_dataset(cfg.data.train)
        from .raw_cache import attach_raw_cache
        read_rgb = args.method not in POINT_ONLY_METHODS or distilling
        upstream = git_state(paths["ditr_root"])
        if diagnostic_source is not None:
            upstream = {"sha": diagnostic_source[0]["sha"], "dirty": ""}
        parent_input = None
        if track_point_source:
            if dataset.split != "train" or dataset.with_images:
                raise ValueError("Pure PTv3 requires the registered image-free train split")
            parent_input = point_inputs(paths, train_info=dataset.get_info_path("train"))
            if args.resume and saved_provenance["point_inputs"] != parent_input:
                raise ValueError("Pure PTv3 resume requires the same data and upstream config inputs")
        parent_source = None
        if args.method in C0_METHODS:
            parent_source = saved_provenance.get("c0_source") if args.resume else validate_c0(paths, protocol)
            if not parent_source or paths.get("c0_source", parent_source) != parent_source:
                raise ValueError("C0 parent differs from the recorded training identity")
            if parent_source["inputs"] != point_inputs(paths, train_info=dataset.get_info_path("train")):
                raise ValueError("C0 comparison data differs from the qualified parent")
            paths["c0_source"] = parent_source
        if args.method == "autonomy_a_sync" and (upstream["sha"] != paths["expected_upstream_commit"]
                                                 or upstream["dirty"]):
            raise ValueError("A1 requires the clean registered DITR v1m1 source")
        cached = attach_raw_cache(dataset, paths.get("decoded_train_cache") if read_rgb else None,
                                  split="train", upstream=upstream)
        if protocol.get("proposal_inputs"):
            from .proposal_data import ProposalReader
            dataset.get_data = ProposalReader(dataset, "train", cached,
                                              protocol.get("proposal_training", "mixed"),
                                              calibration=camera_calibration, intrinsics=metric_intrinsics, point_range=point_range)
        elif args.method in DEPTH_METHODS | INCIDENCE_METHODS | RING_METHODS:
            dataset.get_data = PointMetadataReader(dataset, args.method, cached)
        logger.info("Dataset ready: frames=%d workers=%d prefetch=%d decoded_cache=%s",
                    len(dataset), protocol["workers"], protocol["prefetch_factor"],
                    paths.get("decoded_train_cache"))
        if not len(dataset):
            raise ValueError("Training split is empty")
        context = mp.get_context("spawn")
        epoch_value = context.Value("q", 0)
        if named or args.method in CAMERA_LAYOUT_METHODS:
            from .het_coverage import NamedCameraReader

            dataset.get_data = NamedCameraReader(dataset, dataset.get_data, named or "clean", epoch_value,
                                                 route_cameras=args.method in NAMED_ROUTE_METHODS,
                                                 camera_metadata=args.method in CAMERA_LAYOUT_METHODS)
        if args.method in TEMPORAL_METHODS:
            dataset.get_data = PastFrameReader(dataset, paths.get("nuscenes_samples"), dataset.get_data,
                                               read_images=args.method in PAST_IMAGE_METHODS,
                                               point_history=args.method != "b21_previous_image_persistent")
        paired = PairedDataset(dataset, epoch_value, protocol["seed"], cached,
                               measure_cpu=args.performance_mode == "modules")
        loader = build_train_loader(
            torch, protocol, dataset=paired,
            sampler=EpochSampler(paired, epoch_value, protocol["seed"]), context=context,
            collate_fn=PairedCollator(point_collate_fn, cfg.mix_prob, protocol["seed"]),
            worker_init_fn=initialize_worker,
        )
        loader_details = loader_receipt(loader, resumed=args.resume)
        write_json(output / ("loader_resume.json" if args.resume else "loader.json"), loader_details)
        if not len(loader):
            raise ValueError("Training split is smaller than the configured batch")
        if args.audit_first_update and args.audit_steps > len(loader):
            raise ValueError("The numerical audit window must fit within the first epoch")
        if benchmark_stop is not None and benchmark_stop >= len(loader):
            raise ValueError("The performance trial must finish inside the first epoch")

        image_module = importlib.import_module(
            "pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
        if diagnostic_source is not None:
            verify_imports(diagnostic_source)
        logger.info("Building model structure with checkpoint-only DINO initialization")
        with checkpoint_only_dino_init(timm):
            model = build_model(cfg.model)
        if cfg.sync_bn:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if distilling or (not args.resume and args.method not in FRESH_POINT_METHODS):
            logger.info("Loading initial checkpoint strictly")
            load_full_state(model, paths["weight"])
        with ExitStack() as install:
            if args.visual_candidate_audit:
                from unittest.mock import patch

                from . import phase4_hooks
                from .visual_numeric import assignment_for_audit, mask_diagnostic_camera

                frozen = (Path(__file__).with_name("_frozen_visual") if args.frozen_visual_source else None)
                assignment, visual_source = assignment_for_audit(frozen)
                install.enter_context(patch.object(phase4_hooks, "CorrespondenceAssignment", assignment))
            policy = install_treatment(model, image_module, args.method, protocol,
                                       resources=paths, reloading=args.resume, teacher_training=distilling)
        if args.audit_first_update:
            from .first_update import (candidate_coverage_failure, first_batch_fingerprint,
                                       first_update_failure, grid_gradient_audit, tensor_fingerprints,
                                       trace_first_forward)

            backend = "csr" if args.method == "control" or args.legacy_visual_csr else "torch.scatter_reduce"
            if args.visual_candidate_audit:
                backend = "shared_native"
            if args.legacy_visual_csr:
                for layer in model.backbone.modules():
                    if isinstance(layer, image_module.SerializedPooling):
                        layer.lab_legacy_visual_csr = True
            audit_metadata = {
                "method": args.method, "visual_max_backend": backend,
                "amp": bool(cfg.enable_amp), "initial_seed": protocol["seed"],
            }
            if args.visual_candidate_audit:
                audit_metadata.update(
                    visual_source=visual_source, camera_mask_disabled_indices=[5],
                    checkpoint_identity=diagnostic_source[0]["inputs"]["weight"],
                    upstream_config=diagnostic_source[0]["inputs"]["config"],
                    upstream_commit=diagnostic_source[0]["sha"],
                    training_protocol=protocol,
                    torch_version=str(torch.__version__), torch_cuda_version=torch.version.cuda,
                    cuda_device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    initial_head=tensor_fingerprints(model.seg_head.state_dict()),
                    initial_assignment=tensor_fingerprints(model.lab_phase4.state_dict()))
            audit_path = output / "first_update_audit.json"
            write_json(audit_path, dict(audit_metadata, attempt=1, backward_observed=False))
        weights_path = output / "model/model_last.pth"
        resume_path = output / "model/model_resume.pth" if args.split_checkpoint else weights_path
        model = model.cuda()
        optimizer = build_training_optimizer(cfg, model)
        cfg.scheduler.total_steps = len(loader) * protocol["epochs"]
        scheduler = build_training_scheduler(cfg.scheduler, optimizer)
        scaler = torch.amp.GradScaler("cuda") if cfg.enable_amp else None
        start_epoch = next_batch = attempts = updates = 0
        if args.resume:
            start_epoch, next_batch, attempts, updates = restore_training_checkpoint(
                resume_path, model, optimizer, scheduler, scaler, policy, method=args.method, protocol=protocol,
            )
        if qualifying:
            from .qualification import TrainingQualification

            cursor = (start_epoch, next_batch, attempts, updates)
            if args.resume and (updates != 1 or not optimizer.state):
                raise RuntimeError("Qualification needs the first verified checkpoint and its optimizer state")
            tag = "resumed" if args.resume else "initial"
            qualification = TrainingQualification(output / f"qualification-{tag}.json", model, cfg, protocol,
                                                  args.method, args.gpu, cursor, loader)
            instrumentation.callback(qualification.close)
            optimizer_fields = ("lr", "weight_decay", "betas", "eps", "momentum", "fused", "foreach")
            qualification.report.update(upstream=diagnostic_source[0], cuda_amp_state=scaler.state_dict(),
                                        scheduler_lr=scheduler.get_last_lr(),
                                        optimizer=type(optimizer).__name__,
                                        optimizer_groups=[{field: group[field] for field in optimizer_fields if field in group}
                                                          for group in optimizer.param_groups])
            qualification.write("running")
        total_attempts = len(loader) * protocol["epochs"]
        point_initialization = None
        if args.method in FRESH_POINT_METHODS:
            point_initialization = {"kind": "random", "seed": protocol["seed"],
                                    "family": "litept_s" if args.method in AUTONOMOUS_LITE or "_litept_" in args.method
                                    else "ptv3" if args.method in (*AUTONOMOUS_FUSED, *PURE_DETAIL_METHODS, "b9_fresh_lidar")
                                    or "_ptv3_" in args.method else args.method}
        if parent_source is not None:
            point_initialization = {"kind": "independent_c0_checkpoint", "run": parent_source["run_id"],
                                    "train_id": parent_source["train_id"], "bytes": parent_source["weight_bytes"]}
        visual_initialization = None
        if args.method in AUTONOMOUS_FUSED:
            key = {"autonomy_dinov3_l": "dinov3_vitl16_weight", "autonomy_dinov2_g": "dinov2_vitg14_reg_weight"}.get(args.method, "weight")
            visual = Path(paths[key])
            visual_initialization = {"family": args.method if args.method in AUTONOMOUS_EXTERNAL_VISION else "dinov2_l",
                                     "basename": visual.name, "bytes": visual.stat().st_size}
            if args.method in AUTONOMOUS_EXTERNAL_VISION:
                visual_initialization["source_commit"] = paths["dinov3_commit" if args.method.endswith("v3_l") else "dinov2_commit"]
        write_training_provenance(output / "provenance.json", {
            "method": args.method, "protocol": protocol, "created_at": timestamp(),
            "lab_git": git_state(Path(__file__).resolve().parents[1]),
            "source_snapshot": (
                read_json(Path(__file__).resolve().parents[1] / "snapshot.json")
                if (Path(__file__).resolve().parents[1] / "snapshot.json").is_file() else None),
            "upstream_git": upstream,
            **({"diagnostic_upstream": verify_imports(diagnostic_source)} if diagnostic_source is not None else {}),
            "torch": str(torch.__version__), "gpu_model": torch.cuda.get_device_name(0),
            **({"point_inputs": parent_input} if parent_input is not None else {}),
            **({"c0_source": parent_source} if parent_source is not None else {}),
            "initial_checkpoint": None if args.method in FRESH_POINT_METHODS else paths["weight"],
            "physical_gpu": args.gpu,
            **({"point_initialization": point_initialization} if point_initialization else {}),
            **({"visual_initialization": visual_initialization} if visual_initialization else {}),
            "external_visual": ({"model": "dinov3_vitl16", "source_commit": paths["dinov3_commit"],
                                 "weight_name": Path(paths["dinov3_vitl16_weight"]).name}
                                if args.method == "b5_dinov3_vitl16" else None),
            "initial_weight_name": None if args.method in FRESH_POINT_METHODS else Path(paths["weight"]).name,
            "initial_weight_bytes": None if args.method in FRESH_POINT_METHODS else Path(paths["weight"]).stat().st_size,
            "upstream_config_name": Path(paths["config"]).name,
            "train_frames_per_epoch": len(dataset), "steps_per_epoch": len(loader),
            "samples_used_per_epoch": len(loader) * protocol["batch_size"],
            "total_attempted_steps": total_attempts, "amp": bool(cfg.enable_amp),
            "trainable_parameter_elements": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "gate_parameter_elements": sum(p.numel() for name, p in model.named_parameters() if "lab_gate" in name),
            "local_parameter_elements": sum(p.numel() for name, p in model.named_parameters() if "lab_local" in name),
            "dino_trainable_elements": sum(p.numel() for p in model.backbone.img_enc.parameters() if p.requires_grad),
            "checkpoint_loading": "strict; pretrained state first, then declared treatment; resume restores treatment",
            "local_attention_definition": ({
                "query": "raw xyz+strength, four inputs", "visual_channels": 1024,
                "hidden": protocol["gate_hidden"], "window": "3x3 nearest-token neighborhood",
                "temperature": 0.2, "residual": "tanh(alpha), alpha initialized zero",
                "point_chunk": 2048, "training_value_memory": "non-reentrant activation checkpointing",
            } if args.method == "local_attention" else None),
            "loader_transport": "numpy pipe; main-process pinning; no shared tensor storage",
            "loader": loader_details,
            "decoded_raw_cache": paths.get("decoded_train_cache"),
            "empty_cache_per_step": bool(cfg.empty_cache),
            "profile_definition": "CUDA stream intervals during attempted iterations 21 onward in this invocation",
            "camera_dropout_effective_probability": (
                policy.probability if args.method in {
                    "camera_dropout", "camera_dropout_half", "whole_camera_dropout"} else None),
            "uniform_camera_keep_count": args.method == "uniform_camera_dropout",
            "augmentation_seed": "sample_seed(seed, epoch, row); model CPU/CUDA RNG isolated",
            "evaluation": ("registered intermediate and final checkpoints, original full validation TTA"
                           if protocol.get("checkpoint_epochs") else
                           "final checkpoint only, original full validation TTA, separate process"),
        }, cfg.scheduler)

        def save_checkpoint(epoch, batch):
            if batch == 0 and epoch in protocol.get("checkpoint_epochs", ()):
                save_milestone(milestone_path(output, epoch), model, method=args.method, protocol=protocol,
                               epoch=epoch, attempts=attempts, updates=updates)
            save_training_checkpoint(
                resume_path, model, optimizer, scheduler, scaler, policy, method=args.method,
                protocol=protocol, epoch=epoch, next_batch=batch, attempts=attempts, updates=updates,
            )

        checked = (output / "first_step.json").is_file() if args.resume else False
        covered_attempts = []
        started = time.perf_counter()
        resumed_attempts, wait_seconds = attempts, 0.0
        loaded_frames = processed_points = cache_hits = cache_requests = 0
        phase_profile = ForwardPhaseProfile(model) if protocol.get("profile_steps", 0) else None
        last_log_time, last_log_step, last_log_wait = started, attempts, 0.0
        perf = PerformanceWindow(torch, args.performance_mode, args.performance_warmup,
                                 performance_steps, output, args.performance_record_shapes)
        instrumentation.callback(perf.close)
        perf.install(instrumentation, model, image_module, training=True, optimizer=optimizer)
        profile_events, profiled_steps = [], 0
        profile_ms = {key: 0.0 for key in ("h2d", "forward", "backward", "optimizer")}
        torch.cuda.reset_peak_memory_stats()
        logger.info("TRAIN %s: %d frames/epoch; %d epochs; batch=%d; total=%d steps; GPU=%s",
                    args.method, len(dataset), protocol["epochs"], protocol["batch_size"], total_attempts, args.gpu)
        with (output / "trajectory.jsonl").open("a", encoding="utf-8", buffering=1) as trajectory:
            import json
            for epoch in range(start_epoch, protocol["epochs"]):
                epoch_value.value = epoch
                model.train()
                iterator = iter(loader)
                for batch_index in range(len(loader)):
                    batch_observation = None
                    perf.begin(attempts)
                    sync_ms = None
                    final_log_sync_ms = None
                    waiting = time.perf_counter()
                    with perf.scope("data_loader_wait", cuda=False):
                        batch = next(iterator).tensors()
                    step_wait = time.perf_counter() - waiting
                    wait_seconds += step_wait
                    if epoch == start_epoch and batch_index < next_batch:
                        continue
                    perf.cpu_samples_for_step(batch.pop("_lab_worker_profile", ()))
                    frame_hits, frame_requests = batch.pop("_lab_decoded_cache", (0, 0))
                    cache_hits += frame_hits
                    cache_requests += frame_requests
                    loaded_frames += protocol["batch_size"]
                    step_points = len(batch["coord"])
                    if args.performance_mode == "throughput":
                        batch_observation = {"epoch": epoch, "attempt": attempts + 1,
                                             "model_points": step_points, "batch_size": protocol["batch_size"]}
                    processed_points += step_points
                    if args.audit_first_update:
                        audit_output = output
                        if attempts:
                            audit_output = output / f"step_{attempts + 1:03}"
                            audit_output.mkdir()
                        audit_path = audit_output / "first_update_audit.json"
                        if args.visual_candidate_audit:
                            mask_diagnostic_camera(batch)
                        first_audit = dict(audit_metadata, attempt=attempts + 1, backward_observed=False,
                                           optimizer_step_observed=False, amp_skipped=None,
                                           input_fingerprint=first_batch_fingerprint(batch))
                        write_json(audit_path, first_audit)
                    profiling = 20 <= attempts - resumed_attempts < 20 + protocol.get("profile_steps", 0)
                    if profiling:
                        events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                        events[0].record()
                    with perf.scope("host_to_device", points=step_points):
                        for key, value in batch.items():
                            if isinstance(value, torch.Tensor):
                                batch[key] = value.cuda(non_blocking=True)
                    if profiling:
                        events[1].record()
                    if qualification:
                        qualification.begin(batch, scaler, attempts + 1)
                    with perf.scope("zero_grad"):
                        optimizer.zero_grad()
                    if args.method == "b19_progressive_independent":
                        model.lab_training_fraction = attempts / total_attempts
                    if phase_profile:
                        phase_profile.active = profiling
                    trace = (trace_first_forward(model, image_module, batch, audit_output,
                                                 audit_assignment=args.visual_candidate_audit)
                             if args.audit_first_update else nullcontext())
                    mechanism_logged = (args.method == "ptv3_b34_boundary" or args.method.startswith(
                        ("autonomy_c_pmm", "autonomy_c_prop_"))) and (
                            attempts == 0 or (attempts + 1) % 20 == 0 or attempts + 1 == total_attempts)
                    if mechanism_logged:
                        batch["lab_mechanism_stats"] = True
                    with perf.scope("forward", points=step_points), trace as first_forward, torch.autocast("cuda", enabled=cfg.enable_amp):
                        result = model(batch)
                        loss = result["loss"]
                    if phase_profile:
                        phase_profile.active = False
                    if profiling:
                        events[2].record()
                    if not checked or args.audit_first_update or qualification:
                        finite_loss = bool(torch.isfinite(loss.detach()))
                        if qualification:
                            qualification.rows[-1]["loss"] = float(loss.detach()) if finite_loss else None
                        if args.audit_first_update:
                            first_audit.update(
                                finite_loss=finite_loss,
                                loss=float(loss.detach()) if finite_loss else None,
                                first_forward_finite=first_forward["first_uncontained_boundary"] is None,
                                first_nonfinite_boundary=first_forward["first_nonfinite_boundary"],
                                first_uncontained_boundary=first_forward["first_uncontained_boundary"],
                                visual_boundaries=first_forward["visual_boundaries"])
                            if args.visual_candidate_audit:
                                first_audit["candidate_boundaries"] = first_forward["candidate_boundaries"]
                            if not finite_loss:
                                first_audit["failure"] = first_update_failure(first_audit)
                            write_json(audit_path, first_audit)
                        if not finite_loss:
                            raise RuntimeError("Non-finite first training loss")
                    with perf.scope("backward", points=step_points):
                        backward_treatment(model, result, scaler)
                    if scaler:
                        with perf.scope("amp_unscale"):
                            scaler.unscale_(optimizer)
                    watched = qualification.gradients(model, loss) if qualification else None
                    if profiling:
                        events[3].record()
                    if not checked or args.audit_first_update:
                        dino = model.backbone.img_enc
                        frozen_dino = args.method not in DINO_TRAINABLE_METHODS
                        if frozen_dino and (dino.training or any(
                                p.requires_grad or p.grad is not None for p in dino.parameters())):
                            raise RuntimeError("Frozen DINO state/gradient check failed")
                        if not frozen_dino and not any(
                                p.requires_grad and p.grad is not None for p in dino.parameters()):
                            raise RuntimeError("Trainable vision adaptation is disconnected from the task")
                        trainable_grads = [(name, p.grad) for name, p in model.named_parameters()
                                           if p.requires_grad and p.grad is not None]
                        if args.audit_first_update:
                            grad_finite = (torch.stack([grad.isfinite().all() for _, grad in trainable_grads]).tolist()
                                           if trainable_grads else [])
                            bad = [name for (name, _), good in zip(trainable_grads, grad_finite) if not good]
                            finite = bool(trainable_grads) and not bad
                            target_prefixes = {"b12_dynamic": ("offset.",),
                                               "b14_semantic_only": ("image_classes.", "point_classes."),
                                               "b23_attn": ("views.scorer.",)}
                            prefixes = target_prefixes.get(args.method, ())
                            targets = {name: param for name, param in model.lab_phase4.named_parameters()
                                       if name.startswith(prefixes)} if prefixes else {}
                            target_before = {name: param.detach().clone() for name, param in targets.items()}
                            head = model.seg_head.weight
                            head_before = head.detach().clone()
                            first_audit.update(
                                backward_observed=True, finite_unscaled_gradients=finite,
                                nonfinite_unscaled_gradient_parameters=bad,
                                unscaled_gradient_tensors=len(trainable_grads),
                                point_backbone_gradient=any(
                                    p.grad is not None and bool(p.grad.detach().any())
                                    for name, p in model.backbone.named_parameters()
                                    if not name.startswith("img_enc.") and ".proj_image_feat." not in name),
                                head_gradient_nonzero=head.grad is not None and bool(head.grad.detach().ne(0).any()),
                                candidate_parameters={name: {
                                    "gradient_present": param.grad is not None,
                                    "finite_gradient": (bool(param.grad.isfinite().all())
                                                        if param.grad is not None else None),
                                    "nonzero_gradient": param.grad is not None and bool(
                                        (param.grad.isfinite() & param.grad.ne(0)).any()),
                                    "changed": None,
                                } for name, param in targets.items()})
                            if args.visual_candidate_audit:
                                first_audit["grid_gradient"] = grid_gradient_audit(first_forward)
                            write_json(audit_path, first_audit)
                        else:
                            finite = bool(trainable_grads) and all(bool(torch.isfinite(grad).all())
                                                                  for _, grad in trainable_grads)
                        if args.method == "gate" and not any(
                            p.grad is not None for name, p in model.named_parameters() if "lab_gate" in name
                        ):
                            raise RuntimeError("Gate is not connected to loss")
                        if args.method == "local_attention" and model.backbone.lab_local.alpha.grad is None:
                            raise RuntimeError("Local attention is not connected to loss")
                        if args.method in {"camera_dropout", "whole_camera_dropout",
                                           "camera_dropout_half", "uniform_camera_dropout"} and not policy.calls:
                            raise RuntimeError("Camera dropout policy was not called")
                    else:
                        finite = True
                    if cfg.clip_grad is not None:
                        with perf.scope("gradient_clip"):
                            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
                    successful = True
                    if scaler:
                        with perf.scope("amp_get_scale_before", cuda=False):
                            before_scale = scaler.get_scale()
                        with perf.scope("amp_step"):
                            scaler.step(optimizer)
                        with perf.scope("amp_update"):
                            scaler.update()
                        with perf.scope("amp_get_scale_after", cuda=False):
                            successful = before_scale <= scaler.get_scale()
                    else:
                        if not finite:
                            raise RuntimeError("Non-finite first training gradients")
                        optimizer.step()
                    if successful:
                        with perf.scope("treatment_after_update"):
                            after_treatment_update(model)
                        with perf.scope("scheduler", cuda=False):
                            scheduler.step()
                        updates += 1
                    attempts += 1
                    if qualification:
                        qualification.finish_attempt(scaler, successful, watched, updates)
                    if args.audit_first_update:
                        first_audit.update(first_attempt_updated=bool(successful),
                                           optimizer_step_observed=True,
                                           amp_skipped=not successful if scaler else None,
                                           segmentation_head_changed=not torch.equal(head_before, head.detach()),
                                           amp_scale_before=before_scale if scaler else None,
                                           amp_scale_after=scaler.get_scale() if scaler else None)
                        for name, param in targets.items():
                            first_audit["candidate_parameters"][name]["changed"] = not torch.equal(
                                target_before[name], param.detach())
                        failure = first_update_failure(first_audit)
                        if args.visual_candidate_audit and failure is None:
                            coverage = candidate_coverage_failure(first_audit)
                            first_audit["coverage_failure"] = coverage
                            if coverage is None:
                                covered_attempts.append(attempts)
                        first_audit["failure"] = failure
                        write_json(audit_path, first_audit)
                        if failure:
                            raise RuntimeError(failure)
                    if profiling:
                        events[4].record()
                        profile_events.append(events)
                    if not checked and successful:
                        if not finite:
                            raise RuntimeError("First successful step has non-finite gradients")
                        write_json(output / "first_step.json", {
                            "status": "passed", "loss": float(loss.detach()),
                            "dino_frozen_and_eval": frozen_dino, "backward": True,
                            "kind": "first actual optimizer update; no extra smoke training pass",
                        })
                        checked = True
                        logger.info("First actual update passed: forward/backward connected, DINO frozen/eval%s",
                                    "; saving checkpoint" if benchmark_stop is None and not args.audit_first_update else "")
                        if benchmark_stop is None and not args.audit_first_update and not qualification:
                            if batch_index + 1 == len(loader):
                                save_checkpoint(epoch + 1, 0)
                            else:
                                save_checkpoint(epoch, batch_index + 1)
                    if qualification:
                        if successful:
                            cursor = (epoch + 1, 0) if batch_index + 1 == len(loader) else (epoch, batch_index + 1)
                            save_checkpoint(*cursor)
                            if args.resume:
                                row = args.qualification_frame
                                sample = paired[row]
                                sample.pop("_lab_sample")
                                sample.pop("_lab_decoded_cache_hit", None)
                                sample = point_collate_fn([sample], mix_prob=0.)
                                sample = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in sample.items()}
                                names = tuple(dataset.data_list[row % len(dataset.data_list)].get("cams", ()))
                                qualification.check_views(model, sample, names)
                            qualification.write("passed", checkpoint_cursor=[*cursor, attempts, updates],
                                                checkpoint_scaler=scaler.state_dict(), checkpoint_lr=scheduler.get_last_lr())
                            write_json(output / "status.json", {"status": "qualification_passed", "ended_at": timestamp()})
                            return
                        if len(qualification.rows) == 16:
                            raise RuntimeError("Qualification exceeded 16 attempts without a verified AMP optimizer update")
                    if args.audit_first_update and attempts == args.audit_steps:
                        write_json(output / "summary.json", {
                            "kind": "first_optimizer_update_audit", "method": args.method,
                            "visual_max_backend": backend,
                            **({"coverage_verified_on_attempts": covered_attempts,
                                "verdict": "passed" if covered_attempts else "coverage_insufficient"}
                               if args.visual_candidate_audit else {}),
                            "counts": {"attempts": attempts, "optimizer_updates": updates,
                                       "amp_skipped_steps": attempts - updates},
                        })
                        write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
                        return
                    if cfg.empty_cache:
                        with perf.scope("empty_cache", cuda=False):
                            torch.cuda.empty_cache()
                    if attempts == 1 or attempts % 20 == 0 or attempts in (total_attempts, benchmark_stop):
                        sync_start = time.perf_counter() if benchmark_stop is not None else None
                        boundary_log = attempts == benchmark_stop and attempts % 20 != 0
                        label = "benchmark_exit_log_sync" if boundary_log else "periodic_cuda_sync"
                        with perf.scope(label, cuda=False):
                            torch.cuda.synchronize()
                        sync_seconds = time.perf_counter() - sync_start if sync_start is not None else None
                        if sync_seconds is not None:
                            if boundary_log:
                                final_log_sync_ms = sync_seconds * 1000
                            else:
                                sync_ms = sync_seconds * 1000
                        with perf.scope("training_log", cuda=False):
                            for events in profile_events:
                                for key, start, end in zip(profile_ms, events, events[1:]):
                                    profile_ms[key] += start.elapsed_time(end)
                                profiled_steps += 1
                            profile_events.clear()
                            elapsed = time.perf_counter() - started
                            rate = elapsed / max(1, attempts - resumed_attempts)
                            now = time.perf_counter()
                            window_steps = max(1, attempts - last_log_step)
                            row = {"epoch": epoch + 1, "step": attempts, "updates": updates,
                                   "loss": float(loss.detach()), "wall_seconds": elapsed,
                                   "data_wait_seconds": wait_seconds,
                                   "seconds_per_step": rate, "eta_minutes": (total_attempts - attempts) * rate / 60,
                                   "window_seconds_per_step": (now - last_log_time) / window_steps,
                                   "window_data_wait_seconds_per_step": (wait_seconds - last_log_wait) / window_steps,
                                   "profiled_steps": profiled_steps,
                                   "profile_h2d_ms_per_step": profile_ms["h2d"] / profiled_steps if profiled_steps else None,
                                   "profile_model_stream_ms_per_step": sum(profile_ms[k] for k in ("forward", "backward", "optimizer")) / profiled_steps if profiled_steps else None,
                                   "profile_cuda_ms_per_step": {key: value / profiled_steps for key, value in profile_ms.items()}
                                   if profiled_steps else None,
                                   "profile_forward_modules_ms_per_step": phase_profile.summary(profiled_steps) if phase_profile else {},
                                   "samples_per_second": loaded_frames / elapsed,
                                   "sampled_points_per_second": processed_points / elapsed,
                                   "decoded_cache_hits": cache_hits if cache_requests else None,
                                   "decoded_cache_requests": cache_requests if cache_requests else None}
                            if "lab_distillation_loss" in result:
                                row["distillation_loss"] = float(result["lab_distillation_loss"])
                                row["distillation_points"] = int(result["lab_distillation_points"])
                            if "lab_mechanism_stats" in result:
                                stats = {key: float(value) for key, value in result["lab_mechanism_stats"].items()}
                                for kind in ("same", "different"):
                                    if stats.get(kind + "_pairs"):
                                        stats[kind + "_cosine_mean"] = stats[kind + "_cosine_sum"] / stats[kind + "_pairs"]
                                if "lab_pmm_loss" in result:
                                    stats["pmm_loss_weighted"] = float(result["lab_pmm_loss"])
                                    norms = [p.grad.detach().float().norm() for name, p in model.backbone.named_parameters()
                                             if p.grad is not None and not name.startswith("img_enc.")]
                                    stats["point_backbone_total_gradient_l2_after_clip"] = (
                                        torch.stack(norms).norm().item() if norms else 0.)
                                if "lab_boundary_loss" in result:
                                    stats["boundary_loss_weighted"] = float(result["lab_boundary_loss"])
                                row["mechanism"] = stats
                            if benchmark_stop is not None:
                                row.update(at=timestamp(), sampled_cuda_sync_seconds=sync_seconds,
                                           peak_allocated_bytes=max(perf.peak_allocated, torch.cuda.max_memory_allocated()))
                            cosine = result.get("lab_gradient_cosine")
                            if cosine is not None:
                                row["shared_head_gradient_cosine"] = float(cosine) if cosine.isfinite() else None
                            if "lab_modality_gradient_cosines" in result:
                                row["modality_gradient_cosines"] = {
                                    key: float(value) if value.isfinite() else None
                                    for key, value in result["lab_modality_gradient_cosines"].items()}
                            if "lab_sam_weights" in result:
                                row["modality_contributions"] = {
                                    key: float(value) for key, value in result["lab_sam_weights"].items()}
                            if "lab_calibration_loss" in result:
                                value = result["lab_calibration_loss"]
                                row["camera_calibration_loss"] = float(value) if value.isfinite() else None
                            trajectory.write(json.dumps(row) + "\n")
                            last_log_time, last_log_step, last_log_wait = now, attempts, wait_seconds
                            logger.info("Train %s: [%d/%d] loss=%.5f wall/step=%.3fs wait/step=%.3fs ETA=%.1fmin",
                                        args.method, attempts, total_attempts, row["loss"], rate,
                                        wait_seconds / max(1, attempts - resumed_attempts), row["eta_minutes"])
                            logger.info("Recent: wall/step=%.3fs wait/step=%.3fs; profile=%d H2D=%s model_stream=%s ms",
                                        row["window_seconds_per_step"], row["window_data_wait_seconds_per_step"],
                                        profiled_steps, row["profile_h2d_ms_per_step"],
                                        row["profile_model_stream_ms_per_step"])
                    perf.end(frames=protocol["batch_size"], model_points=step_points,
                             updates=int(successful), amp_skips=int(not successful),
                             decoded_cache_hits=frame_hits, decoded_cache_requests=frame_requests,
                             periodic_cuda_sync_ms=sync_ms, benchmark_exit_log_sync_ms=final_log_sync_ms,
                             blocking_data_wait_ms=step_wait * 1000)
                    if attempts == benchmark_stop:
                        if not checked:
                            raise RuntimeError("No successful optimizer update in performance trial")
                        if args.performance_mode:
                            checkpoint = None
                            if args.checkpoint_probe:
                                start = time.perf_counter()
                                try:
                                    save_checkpoint(epoch, batch_index + 1)
                                    checkpoint = {"wall_ms": (time.perf_counter() - start) * 1000,
                                                  "bytes": resume_path.stat().st_size, "calls": 1,
                                                  "scope": "one atomic combined checkpoint after measurement"}
                                finally:
                                    resume_path.unlink(missing_ok=True)
                                    Path(str(resume_path) + ".tmp").unlink(missing_ok=True)
                            perf.save(unit="attempted_training_step", loader=loader_details,
                                      method=args.method, checkpoint_probe=checkpoint)
                        write_json(output / "status.json", {
                            "status": "benchmark_completed", "ended_at": timestamp(),
                            "attempts": attempts, "optimizer_updates": updates})
                        return
                next_batch = 0
                if not args.audit_first_update:
                    save_checkpoint(epoch + 1, 0)
                if cfg.empty_cache_per_epoch:
                    torch.cuda.empty_cache()
        if not checked:
            raise RuntimeError("No successful optimizer update")
        if args.split_checkpoint:
            payload = {"state_dict": model.state_dict(), "epoch": protocol["epochs"],
                       "lab": {"method": args.method, "protocol": protocol, "layout": "weights_only_final"}}
            torch.save(payload, str(weights_path) + ".tmp")
            os.replace(str(weights_path) + ".tmp", weights_path)
        if parent_input is not None and args.split_checkpoint:
            write_json(output / "point_source.json", completed_point_receipt(
                weights_path, parent_input, frames=len(dataset), steps=len(loader),
            ))
        write_json(output / "summary.json", {
            "kind": "training_completed_pending_full_validation", "method": args.method,
            "epochs": protocol["epochs"], "attempts": attempts, "optimizer_updates": updates,
            "amp_skipped_steps": attempts - updates,
            "wall_seconds_this_invocation": time.perf_counter() - started,
            "samples_processed_this_invocation": loaded_frames,
            "sampled_points_this_invocation": processed_points,
            "decoded_cache_hits_this_invocation": cache_hits if cache_requests else None,
            "decoded_cache_requests_this_invocation": cache_requests if cache_requests else None,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "checkpoint": str(weights_path), "first_step_passed": checked,
            "checkpoint_layout": "split" if args.split_checkpoint else "combined",
            "resume_checkpoint": str(resume_path),
            "camera_dropout_forward_calls": policy.calls, "cameras_dropped": policy.dropped,
        })
        write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
    except BaseException as error:
        failure = {"status": "failed", "ended_at": timestamp(), "error": str(error)}
        if qualification and qualification.rows:
            try:
                qualification.write("failed", error=str(error))
            except Exception as audit_error:
                failure["qualification_evidence_error"] = str(audit_error)
        if args.performance_mode == "throughput":
            failure.update(last_loaded_batch=batch_observation,
                           cuda_oom=type(error).__name__ == "OutOfMemoryError"
                           or "cuda out of memory" in str(error).lower())
        write_json(output / "status.json", failure)
        raise
    finally:
        instrumentation.close()


if __name__ == "__main__":
    main()
