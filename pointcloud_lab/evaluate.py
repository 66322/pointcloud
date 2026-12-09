"""Run a fresh, single-GPU upstream tester with an isolated runtime intervention."""
import argparse
import importlib
import os
import sys
from pathlib import Path
from types import MethodType

from .common import fresh_dir, git_state, read_json, select_infos, timestamp, write_json
from .eval_conditions import (COMPETITIVE_DARK, COMPETITIVE_SHIFT_X, HET_CONDITIONS, HET_EXTRA_CONDITIONS, UNIMODAL_DARK_CONDITIONS, condition_description,
                              local_occlusion_description, proposal_condition_description)
from .phase4_methods import (INCIDENCE_METHODS, AUTONOMOUS_FUSED, DEPTH_METHODS, NAMED_ROUTE_METHODS, NATIVE_HOOK_METHODS, RING_METHODS,
                             TEMPORAL_METHODS, PAST_IMAGE_METHODS, POINT_ONLY_METHODS,
                             CAMERA_LAYOUT_METHODS, RESTORATION_METHODS, UNIMODAL_WEATHER_METHODS, VISUAL_POOL_METHODS)


def build_nuscenes_validation_dataset(build_dataset, config, tokens, *, point_only=False, cache=None, upstream=None):
    from .raw_cache import attach_raw_cache

    dataset = build_dataset(config)
    full_infos = dataset.data_list
    dataset.data_list = select_infos(full_infos, tokens=tokens)
    cached = attach_raw_cache(dataset, None if point_only else cache, split=("val", "test"), upstream=upstream)
    return dataset, full_infos, cached


def main():
    from .eval_conditions import REDESIGN_BLUR, VISUAL_PLACEBOS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu", required=True, choices=("0", "1"))
    parser.add_argument("--tokens", required=True, help="JSON list; same for every paired condition")
    parser.add_argument("--expected-frames", type=int)
    parser.add_argument("--io-workers", type=int, default=2,
                        help="Parallel raw reads only; stochastic transforms remain sequential")
    parser.add_argument("--prefetch-frames", type=int, default=1)
    parser.add_argument("--image-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reference-predictions",
                        help="Optional existing result directory; same one-frame point prediction comparison")
    parser.add_argument("--single-augmentation", action="store_true",
                        help="Use identity geometric augmentation with the normal test voxelization")
    parser.add_argument("--feature-audit", type=Path,
                        help="Profile original-point DINO patches and darkening; compare this matched no-vision cache")
    parser.add_argument("--ordered-memory-config", type=Path, help="Evaluate causal score memory after full TTA")
    parser.add_argument("--resume-temporal", action="store_true", help="Continue the registered ordered evaluation")
    parser.add_argument("--local-occlusion", choices=("box", "stripe"))
    parser.add_argument("--local-occlusion-fraction", type=float, choices=(.25, .5))
    parser.add_argument("--metrics-only", action="store_true", help="Stream native TTA metrics without dense predictions")
    parser.add_argument("--trained-run", help="Completed lab training directory; install its saved treatment")
    parser.add_argument("--checkpoint-epoch", type=int, help="Evaluate a registered intermediate adaptation snapshot")
    parser.add_argument("--camera-count", type=int, choices=(0, 1, 3, 6), default=6)
    parser.add_argument("--pixel-shift-x", type=float, default=0.0)
    parser.add_argument("--injection-stages", choices=("all", "none", "0", "1", "2", "3",
                                                       "drop0", "drop1", "drop2", "drop3"), default="all")
    parser.add_argument("--counterfactual", choices=("center_erase", "center_texture", "class_erase", "class_texture"))
    parser.add_argument("--counterfactual-class", type=int, choices=range(16), action="append",
                        help="nuScenes train ID of a projected semantic region; can be repeated")
    parser.add_argument("--calibration-samples-per-frame", type=int,
                        help="Export B20 TTA scores instead of hard predictions, 0 keeps all labeled points")
    parser.add_argument("--scene-confusions", action="store_true",
                        help="Stream matched nuScenes proposal metrics and export scene evidence")
    parser.add_argument("--visual-placebo", choices=VISUAL_PLACEBOS, help="Change token content at fixed native projection")
    parser.add_argument("--proposal-condition", help="Named input condition from the proposal matrix")
    parser.add_argument("--het-condition", choices=(*HET_CONDITIONS, *HET_EXTRA_CONDITIONS,
                                                     *UNIMODAL_DARK_CONDITIONS, *COMPETITIVE_SHIFT_X, COMPETITIVE_DARK,
                                                     REDESIGN_BLUR, "point_only"))
    parser.add_argument("--visual-pool-intervention",
                        choices=("control", "valid_pool", "valid_mask", "valid_both", *VISUAL_POOL_METHODS))
    parser.add_argument("--sparse-unpooling", choices=("original", "synchronized"),
                        help="Paired strict official-checkpoint DITR decoder intervention")
    parser.add_argument("--autonomous-profile", action="store_true",
                        help="Measure the first 20 model forwards after five warmup forwards")
    parser.add_argument("--propagation-strata", action="store_true",
                        help="Add separate original-point semantic boundary and depth jump strata")
    parser.add_argument("--instance-strata", action="store_true",
                        help="Add the real annotated less-than-one-cubic-metre stratum")
    parser.add_argument("--archive-paired-predictions", action="store_true",
                        help="Save one byte per original point for a registered paired diagnostic")
    parser.add_argument("--allow-upstream-drift", action="store_true",
                        help="Compatibility option; upstream commit is now recorded, not gated")
    from .inference_profile import MODES, NO_RGB, POINT_RUNS, PROJECTED_MODE, SKIP_FUSION_MODE
    from .performance import PerformanceWindow, add_arguments, set_visible_gpu, validate_window

    parser.add_argument("--deployment-profile", choices=(*MODES, PROJECTED_MODE, SKIP_FUSION_MODE),
                        help="Used by locked EXP-EFF-1 entry")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=1)
    add_arguments(parser)
    parser.add_argument("--eval-study-spec", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    study = read_json(args.eval_study_spec) if args.eval_study_spec else None
    try:
        performance_steps = validate_window(args.performance_mode, args.performance_warmup,
                                            args.performance_steps, args.performance_record_shapes)
    except ValueError as error:
        parser.error(str(error))
    deploy = args.deployment_profile
    if study:
        from .eval_study import verify_worker_admission

        verify_worker_admission(study["admission"])
        if args.gpu != study["physical_gpu"] or os.environ.get("DITR_DIAGNOSTIC_GPU_UUID") != study["device_uuid"]:
            raise ValueError("Worker physical device does not match the dispatch registration")
    if study and (not args.trained_run or args.metrics_only or deploy or performance_steps or args.single_augmentation
                  or args.het_condition or args.pixel_shift_x or args.ordered_memory_config
                  or args.injection_stages != "all" or args.counterfactual or args.local_occlusion):
        parser.error("Evaluation study requires a registered trained checkpoint and native full TTA")
    if performance_steps and (
            deploy or args.trained_run or args.metrics_only or args.het_condition or args.proposal_condition
            or args.single_augmentation or args.camera_count != 6 or args.pixel_shift_x
            or args.injection_stages != "all" or args.local_occlusion or args.counterfactual
            or args.ordered_memory_config or args.feature_audit or args.reference_predictions
            or args.calibration_samples_per_frame is not None):
        parser.error("Performance measurement uses the compatible original checkpoint, six cameras and native TTA")
    if (args.propagation_strata or args.instance_strata or args.archive_paired_predictions) and not args.het_condition:
        parser.error("Paired propagation evidence uses a named evaluation condition")
    if deploy and (not args.metrics_only or args.het_condition or args.proposal_condition
                   or args.io_workers or args.prefetch_frames or args.image_cache or args.feature_audit
                   or args.camera_count != 6 or args.pixel_shift_x or args.injection_stages != "all"
                   or args.local_occlusion or args.counterfactual or args.ordered_memory_config
                   or args.warmup < 0 or args.repeats < 1):
        parser.error("Use the locked EXP-EFF-1 entry with only its controlled runtime options")
    if bool(args.local_occlusion) != bool(args.local_occlusion_fraction):
        parser.error("Local occlusion needs both a pattern and a fraction")
    if args.local_occlusion and (args.camera_count != 6 or args.pixel_shift_x or args.counterfactual
                                 or args.proposal_condition or args.ordered_memory_config or args.feature_audit
                                 or args.calibration_samples_per_frame is not None):
        parser.error("Use an independent complete-camera local-occlusion condition")
    if args.resume_temporal and args.ordered_memory_config is None:
        parser.error("Temporal resume requires the saved ordered memory protocol")
    if args.het_condition and (not args.metrics_only or args.camera_count != 6 or args.pixel_shift_x
                               or args.injection_stages != "all"
                               or args.counterfactual or args.proposal_condition or args.local_occlusion):
        parser.error("Phase 5 requires streaming with its registered input condition")
    if args.metrics_only and ((not args.trained_run and not args.het_condition and not deploy) or args.ordered_memory_config
                              or args.reference_predictions or args.calibration_samples_per_frame is not None
                              or args.feature_audit):
        parser.error("Streaming metrics require an independent native trained-checkpoint evaluation")
    if args.ordered_memory_config and (
            args.trained_run or args.feature_audit or args.proposal_condition or args.counterfactual
            or args.single_augmentation or args.injection_stages != "all" or args.pixel_shift_x
            or args.reference_predictions or args.calibration_samples_per_frame is not None):
        parser.error("Ordered memory uses the registered pretrained DITR TTA conditions")
    memory_config = read_json(args.ordered_memory_config) if args.ordered_memory_config else None
    if args.feature_audit:
        args.feature_audit = args.feature_audit.resolve(strict=True)
        if (args.trained_run or args.camera_count != 6 or args.pixel_shift_x or args.injection_stages != "all"
                or args.counterfactual or args.reference_predictions or args.calibration_samples_per_frame is not None):
            parser.error("Feature audit requires the official complete-modality encoder and paired no-vision predictions")
    if args.io_workers < 0 or args.prefetch_frames < 0:
        parser.error("I/O workers and prefetch frames must be nonnegative")
    if args.calibration_samples_per_frame is not None and (
            args.calibration_samples_per_frame < 0 or args.proposal_condition or args.reference_predictions
            or args.pixel_shift_x or args.injection_stages != "all" or args.counterfactual):
        parser.error("Calibration export requires a nonnegative sample cap and fixed nuScenes camera conditions")
    # Must happen before ANY import of torch, timm, or upstream pointcept.
    set_visible_gpu(args.gpu, args.performance_mode or ("study" if study else None))
    paths, experiment, tokens = read_json(args.paths), read_json(args.experiment), read_json(args.tokens)
    if performance_steps and len(tokens) != args.performance_warmup + performance_steps:
        parser.error("The token list must cover exactly the warmup and measured TTA frames")
    trained = milestone = None
    if args.checkpoint_epoch is not None and (not args.trained_run or study or deploy):
        parser.error("An adaptation epoch requires a completed trained run and standard evaluation")
    if args.trained_run:
        trained_root = Path(args.trained_run).resolve()
        if read_json(trained_root / "status.json")["status"] != "completed":
            raise ValueError("Training must finish before final evaluation")
        trained = read_json(trained_root / "experiment.json")
        paths = dict(paths, weight=str(trained_root / "model/model_last.pth"))
        if args.checkpoint_epoch is not None:
            from .training_checkpoint import milestone_path

            if args.checkpoint_epoch not in trained["protocol"].get("checkpoint_epochs", ()):
                raise ValueError("Evaluation requested an unregistered adaptation epoch")
            milestone = milestone_path(trained_root, args.checkpoint_epoch).resolve(strict=True)
        if experiment.get("assignment", "official") != "official":
            raise ValueError("Trained-run evaluation installs its own saved assignment treatment")
    if study:
        from .eval_study import token_digest

        expected = study["identity"]
        if (trained != expected["training_experiment"] or token_digest(tokens) != study["token_digest"]
                or (args.proposal_condition or "clean") != expected["condition"] or args.camera_count != 6):
            raise ValueError("Study worker inputs differ from the registered model, condition or token order")
    if args.sparse_unpooling and (trained or args.het_condition != "clean" or not args.metrics_only
                                   or args.visual_pool_intervention):
        raise ValueError("Sparse unpooling uses the official checkpoint and clean camera protocol")
    if args.autonomous_profile and (not trained or not args.het_condition or not args.single_augmentation
                                    or args.image_cache or not args.metrics_only):
        raise ValueError("Autonomous timing uses trained weights, identity augmentation and no image cache")
    if args.visual_pool_intervention and (trained or args.het_condition != "only_front" or not args.metrics_only):
        raise ValueError("Same-weight pooling uses the untouched official checkpoint and fixed-front protocol")
    if args.visual_placebo and (trained or args.het_condition != "clean" or not args.metrics_only
                                or args.visual_pool_intervention or args.sparse_unpooling
                                or args.injection_stages != "all"):
        raise ValueError("Visual placebos require the official DITR checkpoint and native clean-camera evaluation")
    if args.het_condition in UNIMODAL_DARK_CONDITIONS:
        method = (trained or {}).get("method")
        if method not in RESTORATION_METHODS or (
                args.het_condition == "uni_dark_skip" and method != "b15_corrupt_control"):
            raise ValueError("UNI-4 needs a matched completed restoration/control training")
    proposal = bool(trained and trained["protocol"].get("proposal_inputs"))
    from .training_protocol import CALIBRATED_OFFSET_METHODS, RANGE_CONTEXT_METHODS

    camera_calibration = bool(trained and trained["protocol"].get("proposal_training") == "se3_calibration")
    metric_intrinsics = bool(trained and (trained["method"] in CALIBRATED_OFFSET_METHODS
                                         or (args.scene_confusions and trained["method"] == "p_offset")))
    phase4 = bool(trained and trained["method"] in NATIVE_HOOK_METHODS)
    named_route = bool(args.het_condition and trained and trained["method"] in NAMED_ROUTE_METHODS)
    point_only = bool(trained and trained["method"] in POINT_ONLY_METHODS)
    if deploy and (proposal or (trained or {}).get("method") != POINT_RUNS.get(deploy)):
        raise ValueError("Use official DITR or the matching completed pure-point training experiment")
    if args.het_condition and ((args.het_condition == "point_only") != point_only or proposal):
        raise ValueError("Phase 5 needs a native fusion checkpoint or a registered point-only checkpoint")
    point_range = bool(trained and trained["method"] in RANGE_CONTEXT_METHODS)
    condition = args.proposal_condition or "clean"
    external = condition == "stf_val"
    if args.scene_confusions and (not (proposal or args.het_condition) or external or camera_calibration
                                  or not args.metrics_only or deploy or args.injection_stages != "all"
                                  or args.counterfactual or args.feature_audit or args.ordered_memory_config):
        raise ValueError("Scene evidence requires a registered streamed nuScenes evaluation")
    if args.metrics_only and proposal and not (external or camera_calibration or args.scene_confusions):
        raise ValueError("nuScenes proposal metrics require its registered routing strata")
    if camera_calibration and external:
        raise ValueError("SE(3) compensation uses registered nuScenes calibration conditions")
    native_weather = external and trained and trained["method"] in (*UNIMODAL_WEATHER_METHODS, *AUTONOMOUS_FUSED) and args.metrics_only
    if args.proposal_condition and not (proposal or native_weather):
        raise ValueError("Named proposal conditions require a proposal-trained checkpoint")
    if proposal:
        from .proposal_data import CONDITIONS
        if (condition not in (*CONDITIONS, "stf_val") or args.camera_count != 6 or args.pixel_shift_x):
            raise ValueError("Use one registered proposal evaluation condition")
    if args.injection_stages != "all" and trained is not None and trained["method"] != "control":
        raise ValueError("Stage ablation uses the official or matched DITR control structure")
    if (proposal or point_only) and args.counterfactual:
        raise ValueError("Counterfactual patch commands use the native DITR evaluation pipeline")
    class_intervention = args.counterfactual in {"class_erase", "class_texture"}
    if class_intervention != bool(args.counterfactual_class):
        parser.error("Semantic counterfactuals require --counterfactual-class train IDs")
    if args.expected_frames is not None and len(tokens) != args.expected_frames:
        raise ValueError("Token count differs from --expected-frames")
    if args.reference_predictions and len(tokens) != 1:
        parser.error("Reference comparison is only for the existing single smoke frame")
    reference_predictions = Path(args.reference_predictions).resolve() if args.reference_predictions else None
    allowed = {"id", "assignment", "camera_order", "dx", "dy", "seed", "description"}
    if set(experiment) - allowed:
        raise ValueError("Unrecognized experiment keys")
    mode = experiment.get("assignment", "official")
    if (args.het_condition or deploy or performance_steps) and mode != "official":
        raise ValueError("Phase 5 uses official image assignment with a named camera mask")
    if mode not in {"official", "last", "first", "mean", "zero_features"}:
        raise ValueError("Unsupported assignment")
    if mode == "official" and any(experiment.get(k, v) != v
                                 for k, v in (("camera_order", "normal"), ("dx", 0), ("dy", 0))):
        raise ValueError("Official assignment cannot silently apply an intervention")
    upstream = git_state(paths["ditr_root"])
    if (deploy or args.sparse_unpooling) and (
            upstream["sha"] != paths["expected_upstream_commit"] or upstream["dirty"]):
        raise ValueError("The fixed-weight intervention requires the clean registered DITR checkout")
    output = Path(args.out).resolve() if args.resume_temporal else fresh_dir(args.out)
    if args.resume_temporal and read_json(output / "status.json")["status"] != "running":
        raise ValueError("Only an interrupted ordered evaluation can be resumed")
    write_json(output / "status.json", {"status": "running", "started_at": timestamp()})
    try:
        diagnostic_source = None
        if performance_steps or study:
            from .diagnostic_upstream import runtime_audit, verify_imports

            diagnostic_source = runtime_audit(paths, output)
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(variable, "1")
        sys.path.insert(0, paths["ditr_root"])
        # Preserve all relative paths expected by author's saved configuration.
        os.chdir(paths["ditr_root"])
        import torch
        from pointcept.engines.defaults import default_config_parser, default_setup
        from pointcept.engines.test import SemSegTester
        from pointcept.datasets import build_dataset
        from .interventions import assign_variant
        from .model_init import checkpoint_only_dino_init
        from .data_pipeline import (
            FrameImageCache, TimedFrameLoader, OrderedRawReader, OrderedFramePrefetch,
        )
        from .phase4_data import (
            PastFrameReader, PointMetadataReader, SemanticInterventionReader, configure_phase4_data,
            configure_point_backbone,
        )
        from pointcept.utils.logger import get_root_logger

        prepared, source_tokens = None, tokens
        if memory_config is not None:
            from .ordered_memory import prepare

            prepared = prepare(paths, tokens, output, memory_config, condition_description(args.camera_count, 0),
                               args.resume_temporal)
            source_tokens = tokens[prepared[0].cursor:]

        cfg = default_config_parser(paths["config"], {
            "save_path": output.as_posix(), "weight": paths["weight"],
            "seed": experiment.get("seed", 20261101),
            "model.backbone.dinov2_frozen": False,
        })
        cfg.data.test.data_root = paths["semanticstf_root"] if external else paths["data_root"]
        if proposal:
            from .proposal_data import configure_fields
            configure_fields(cfg.data.test, calibration=camera_calibration, intrinsics=metric_intrinsics,
                             point_range=point_range)
            if external:
                cfg.data.test.type = "ProposalSemanticSTF"
        if phase4:
            configure_phase4_data(cfg.data.test, {trained["method"]}, named_views=named_route)
            configure_point_backbone(cfg.model.backbone, trained["method"])
        if deploy == "fusion_no_rgb":
            configure_phase4_data(cfg.data.test, {"b9_lidar_only"})
        if args.single_augmentation or deploy:
            cfg.data.test.test_cfg.aug_transform = [[]]
        cfg.resume = False
        cfg = default_setup(cfg)
        # Save EFFECTIVE config after all overrides, including data root.
        cfg.dump(str(output / "config.py"))
        original = importlib.import_module(
            "pointcept.models.point_transformer_v3.point_transformer_v3m1_image"
        )
        if diagnostic_source is not None:
            verify_imports(diagnostic_source)
        if (study and max(study["options"]["fragment_batch"], study["options"]["frame_batch"]) > 1
                and cfg.model.backbone.get("shuffle_orders", True)):
            from .eval_study_worker import IncompatibleEvaluation

            raise IncompatibleEvaluation("native PTv3 draws serialization permutations per forward, including during evaluation")
        extract = original.get_image_feat
        cache_type = FrameImageCache
        camera_counts = {"encoded": 0, "skipped": 0}
        if study:
            from .eval_study_worker import HostVerifiedCache

            if study["options"]["skip_views"]:
                if trained["method"] not in {"control", "gate"}:
                    from .eval_study_worker import IncompatibleEvaluation

                    raise IncompatibleEvaluation("camera compaction is unverified for this graph or already handled by the proposal")
            if study["options"]["host_cache"]:
                cache_type = HostVerifiedCache
        image_cache = cache_type(extract) if args.image_cache and not point_only else None
        evaluated_extract = image_cache
        if study and study["options"]["skip_views"]:
            from .eval_study_worker import visible_camera_extractor

            evaluated_extract = visible_camera_extractor(image_cache, camera_counts)
        if evaluated_extract is not None and trained is None:
            original.get_image_feat = evaluated_extract
        if mode != "official":
            def intervention(data, feats, patch, missing=None):
                return assign_variant(
                    data, feats, patch, missing, mode=mode,
                    order=experiment.get("camera_order", "normal"),
                    dx=float(experiment.get("dx", 0)), dy=float(experiment.get("dy", 0)),
                )
            original.assign_image_feat = intervention
        audit = {}

        class LabTester(SemSegTester):
            def build_model(self):
                # Upstream loads checkpoint with strict=True. No conversion or skipped keys here.
                # Registered image weights are already in the compatible checkpoint.
                import timm
                with checkpoint_only_dino_init(timm):
                    if trained is None:
                        model = super().build_model()
                        if args.visual_placebo:
                            from .redesign import visual_placebo
                            from .training_models import install_treatment

                            base = model.module if hasattr(model, "module") else model
                            install_treatment(base, original, "control", {"seed": 20261101, "camera_dropout": .2},
                                              extract=visual_placebo(evaluated_extract or extract,
                                                                     args.visual_placebo, 20261101),
                                              reloading=True)
                        if args.sparse_unpooling == "synchronized":
                            from .autonomous import install_sparse_unpool_sync

                            install_sparse_unpool_sync(model.module if hasattr(model, "module") else model, original)
                        if args.visual_pool_intervention not in (None, "control"):
                            from .training_models import install_treatment

                            install_treatment(model, original, args.visual_pool_intervention,
                                              {"seed": 20261101, "camera_dropout": .2}, extract=evaluated_extract,
                                              reloading=True)
                    else:
                        from pointcept.models import build_model
                        from .training_models import install_treatment, load_full_state
                        model = build_model(cfg.model)
                        assign = None
                        if not phase4 and not proposal and (args.camera_count != 6 or args.pixel_shift_x):
                            from .eval_conditions import EvaluationAssignment
                            # Apply the same input intervention outside the trained model.
                            condition_adapter = EvaluationAssignment(None, args.camera_count, args.pixel_shift_x)
                        else:
                            condition_adapter = None
                        trained_extract = evaluated_extract
                        if trained["method"] == "control" and args.propagation_strata:
                            from .phase4_hooks import audit_original_visual_grid

                            trained_extract = audit_original_visual_grid(model.backbone.img_enc, evaluated_extract or extract)
                        install_treatment(model, original, trained["method"], trained["protocol"],
                                          extract=trained_extract, assign=assign, resources=paths, reloading=True)
                        load_full_state(model, paths["weight"])
                        if milestone is not None:
                            from .training_checkpoint import load_milestone

                            load_milestone(milestone, model, experiment=trained, epoch=args.checkpoint_epoch)
                        if (phase4 and not point_only and not args.het_condition) or condition_adapter is not None:
                            from .eval_conditions import EvaluationAssignment
                            condition_adapter = EvaluationAssignment(None, args.camera_count, args.pixel_shift_x)
                            forward = model.forward

                            def forward_conditioned(self, data):
                                return forward(condition_adapter.prepare(data))

                            model.forward = MethodType(forward_conditioned, model)
                        model = model.cuda()
                backbone = model.module.backbone if hasattr(model, "module") else model.backbone
                if args.injection_stages != "all":
                    from .diagnostics_suite import install_stagewise_injection
                    name = args.injection_stages
                    stages = tuple((False if name == "none" else
                                    str(stage) != name[-1] if name.startswith("drop")
                                    else str(stage) == name) for stage in range(4))
                    install_stagewise_injection(model, original, stages)
                if args.counterfactual and not class_intervention:
                    forward = model.forward

                    def forward_intervened(self, data):
                        images = data["image"].clone()
                        h, w = images.shape[-2:]
                        patch = images[..., h // 4:3 * h // 4, w // 4:3 * w // 4]
                        if args.counterfactual == "center_erase":
                            patch.zero_()  # The normalized ImageNet mean color.
                        else:
                            patch.copy_(patch.roll(patch.shape[-1] // 2, dims=-1))
                        return forward(dict(data, image=images))

                    model.forward = MethodType(forward_intervened, model)
                if args.local_occlusion:
                    from .phase4_multimodal import local_image_condition

                    forward = model.forward

                    def forward_occluded(self, data):
                        generator = torch.Generator(device="cpu").manual_seed(experiment.get("seed", 20261101) + 137)
                        occluded = local_image_condition(data, generator, args.local_occlusion, args.local_occlusion_fraction)
                        return forward(occluded)

                    model.forward = MethodType(forward_occluded, model)
                if trained is None and (args.camera_count != 6 or args.pixel_shift_x):
                    from .eval_conditions import EvaluationAssignment
                    original.assign_image_feat = EvaluationAssignment(
                        original.assign_image_feat, args.camera_count, args.pixel_shift_x)
                if deploy:
                    from .inference_profile import deploy_path

                    deploy_path(model.module if hasattr(model, "module") else model, original, deploy)
                if args.het_condition == REDESIGN_BLUR:
                    from .redesign import center_blur

                    base = model.module if hasattr(model, "module") else model
                    forward = base.forward

                    def blurred(self, data):
                        return forward(dict(data, image=center_blur(data["image"])))

                    base.forward = MethodType(blurred, base)
                elif args.het_condition in COMPETITIVE_SHIFT_X:
                    base = model.module if hasattr(model, "module") else model
                    forward = base.forward
                    shift = COMPETITIVE_SHIFT_X[args.het_condition]

                    def shifted(self, data):
                        coords = data["image_coord"].clone()
                        coords[..., 0] += shift
                        w = data["image"].shape[-1]
                        keep = (coords[..., 0] >= 0) & (coords[..., 0] < w)
                        return forward(dict(data, image_coord=coords, image_mask=data["image_mask"] & keep))

                    base.forward = MethodType(shifted, base)
                elif args.het_condition in (*UNIMODAL_DARK_CONDITIONS, COMPETITIVE_DARK):
                    from .visual_restoration import darken_center, rgb_squared_error

                    base = model.module if hasattr(model, "module") else model
                    if args.het_condition == "uni_dark_skip":
                        from .visual_restoration import install_dino_skip

                        install_dino_skip(base, original)
                    else:
                        forward = base.forward
                        encoder = backbone.img_enc

                        def degraded(self, data):
                            clean = data["image"]
                            corrupt = darken_center(clean)
                            if args.het_condition == COMPETITIVE_DARK:
                                return forward(dict(data, image=corrupt))
                            error = rgb_squared_error(corrupt, clean).detach()
                            previous, count = getattr(encoder, "lab_rgb_input_error", (0., 0))
                            encoder.lab_rgb_input_error = (previous + error, count + 1)
                            return forward(dict(data, image=corrupt, lab_synthetic_clean_rgb=clean))

                        base.forward = MethodType(degraded, base)
                backbone.img_enc.requires_grad_(False)
                backbone.img_enc.eval()
                params = list(backbone.img_enc.parameters())
                audit.update({
                    "load_state_dict_strict": True,
                    "dino_initialization": "architecture_only_then_full_strict_checkpoint",
                    "model_state_dict_entries": len(model.state_dict()),
                    "dino_parameter_elements": sum(x.numel() for x in params),
                    "dino_trainable_elements": sum(x.numel() for x in params if x.requires_grad),
                    "dino_training_flag": backbone.img_enc.training,
                    "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                    "test_aug_count": len(cfg.data.test.test_cfg.aug_transform),
                    "parameters": sum(x.numel() for x in model.parameters()),
                })
                write_json(output / "model_audit.json", audit)
                return model

            def build_test_loader(self):
                if external:
                    from .semanticstf import build_dataset as build_stf
                    from .common import load_infos
                    source_front = load_infos(paths["info"])[0]["cams"]["CAM_FRONT"]
                    dataset = build_stf(cfg.data.test, paths["semanticstf_root"], tokens, source_front,
                                        intrinsics=metric_intrinsics, point_range=point_range)
                else:
                    dataset, full_infos, cached = build_nuscenes_validation_dataset(
                        build_dataset, cfg.data.test, source_tokens, point_only=point_only,
                        cache=None if deploy else paths.get("decoded_val_cache"), upstream=upstream,
                    )
                    if proposal:
                        from .proposal_data import ProposalReader
                        dataset.get_data = ProposalReader(dataset, condition, cached, calibration=camera_calibration,
                                                          intrinsics=metric_intrinsics, point_range=point_range)
                    elif phase4 and trained["method"] in DEPTH_METHODS | INCIDENCE_METHODS | RING_METHODS:
                        dataset.get_data = PointMetadataReader(dataset, trained["method"], cached)
                    camera_metadata = trained is not None and trained["method"] in CAMERA_LAYOUT_METHODS
                    if (args.het_condition and not point_only) or camera_metadata:
                        from .het_coverage import NamedCameraReader

                        dataset.get_data = NamedCameraReader(dataset, dataset.get_data, args.het_condition or "clean",
                                                             route_cameras=named_route, camera_metadata=camera_metadata)
                    if phase4 and trained["method"] in TEMPORAL_METHODS:
                        dataset.get_data = PastFrameReader(dataset, paths.get("nuscenes_samples"), dataset.get_data,
                                                           full_infos, read_images=trained["method"] in PAST_IMAGE_METHODS,
                                                           point_history=trained["method"] != "b21_previous_image_persistent")
                    if class_intervention:
                        # Preserve any installed depth/history reader and the
                        # projection/point alignment of the current raw frame.
                        existing = dataset.get_data
                        dataset.get_data = SemanticInterventionReader(
                            dataset, args.counterfactual, args.counterfactual_class, existing)
                if deploy:
                    from .inference_profile import DeploymentDataset

                    return torch.utils.data.DataLoader(
                        DeploymentDataset(dataset), collate_fn=self.__class__.collate_fn,
                        batch_size=1, shuffle=False, num_workers=0, pin_memory=True,
                    )
                raw_reader = None
                if args.io_workers:
                    if not external and type(dataset).__name__ != "NuScenesDataset":
                        raise ValueError("Raw I/O prefetch has only been audited for NuScenesDataset")
                    raw_reader = OrderedRawReader(dataset.get_data, len(dataset), args.io_workers,
                                                  measure=args.performance_mode == "modules")
                    dataset.get_data = raw_reader
                if args.performance_mode == "modules":
                    from .data_pipeline import ProfiledFrameDataset

                    dataset = ProfiledFrameDataset(dataset, raw_reader)
                loader = torch.utils.data.DataLoader(
                    dataset, collate_fn=self.__class__.collate_fn,
                    batch_size=1, shuffle=False, num_workers=0, pin_memory=True,
                )
                loader = OrderedFramePrefetch(
                    loader, args.prefetch_frames, raw_reader.close if raw_reader else None,
                )
                return TimedFrameLoader(loader, image_cache, get_root_logger().info)

        evidence_condition = (proposal_condition_description(condition) if proposal or native_weather
                              else condition_description(args.camera_count, args.pixel_shift_x))
        if args.het_condition:
            from .het_coverage import condition_description as het_description

            evidence_condition = het_description(args.het_condition)
        if args.local_occlusion:
            evidence_condition["local_occlusion"] = local_occlusion_description(
                args.local_occlusion, args.local_occlusion_fraction)
        write_json(output / "provenance.json", {
            "created_at": timestamp(), "experiment": experiment, "paths": paths,
            **({"visual_placebo": args.visual_placebo} if args.visual_placebo else {}),
            "lab_git": git_state(Path(__file__).resolve().parents[1]), "upstream_git": upstream,
            "source_snapshot": (
                read_json(Path(__file__).resolve().parents[1] / "snapshot.json")
                if (Path(__file__).resolve().parents[1] / "snapshot.json").is_file() else None),
            "weight_bytes": Path(paths["weight"]).stat().st_size,
            "tokens": tokens,
            "torch": torch.__version__, "gpu_model": torch.cuda.get_device_name(0),
            "physical_gpu_requested": args.gpu,
            "kind": "trained_checkpoint_full_validation" if trained else "evaluation_intervention_not_retrained_method",
            "training_experiment": trained,
            **({"checkpoint_epoch": args.checkpoint_epoch, "checkpoint_milestone": str(milestone)}
               if milestone is not None else {}),
            "injection_stages": args.injection_stages,
            "single_augmentation": args.single_augmentation,
            **({"visual_pool_intervention": args.visual_pool_intervention} if args.visual_pool_intervention else {}),
            **({"sparse_unpooling": args.sparse_unpooling} if args.sparse_unpooling else {}),
            **({"autonomous_profile": True} if args.autonomous_profile else {}),
            "dense_prediction_cache": (not args.metrics_only and not performance_steps)
            or args.archive_paired_predictions,
            "original_point_pred_cache": args.archive_paired_predictions,
            "propagation_strata": args.propagation_strata,
            **({"instance_strata": True} if args.instance_strata else {}),
            "ordered_memory": memory_config,
            "feature_audit_no_vision": str(args.feature_audit) if args.feature_audit else None,
            "counterfactual": args.counterfactual,
            "counterfactual_train_ids": args.counterfactual_class,
            "evaluation_condition": ({"deployment_profile": deploy, "tta": False}
                                     if deploy else evidence_condition),
            "execution": {
                "raw_io_threads": args.io_workers, "prefetch_frames": args.prefetch_frames,
                "dataloader_processes": 0, "transform_order_and_rng": "original sequential",
                "cpu_thread_environment": {k: os.environ.get(k) for k in
                                           ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                "frame_image_cache": image_cache is not None, "cache_match": "exact torch.equal; no hashes",
                "model_rgb_input": not (point_only or deploy in NO_RGB),
                "rgb_headers_for_fixed_reference_metrics": bool(point_only and args.het_condition),
                "latency_scope": ("inference_and_reference_geometry" if args.het_condition else "inference"),
            },
        })
        tester = LabTester(cfg=cfg)
        if diagnostic_source is not None:
            write_json(output / "upstream_runtime.json", verify_imports(diagnostic_source))
        if audit["dino_trainable_elements"] or audit["dino_training_flag"]:
            raise RuntimeError("DINO freeze audit failed")
        torch.cuda.reset_peak_memory_stats()
        import time
        if study:
            from .eval_study_worker import evaluate_trial

            result = evaluate_trial(tester, paths, tokens, condition, image_cache, study, output)
            result["effective"]["camera_compaction"] = camera_counts if study["options"]["skip_views"] else None
            write_json(output / "summary.json", result)
            write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
            return
        if performance_steps:
            from contextlib import ExitStack
            from .calibration import measure_tta

            perf = PerformanceWindow(torch, args.performance_mode, args.performance_warmup,
                                     performance_steps, output, args.performance_record_shapes)
            with ExitStack() as stack:
                stack.callback(perf.close)
                model = tester.model.module if hasattr(tester.model, "module") else tester.model
                perf.install(stack, model, original)
                result = measure_tta(tester, tokens, perf, image_cache)
            write_json(output / "summary.json", result)
            write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
            return
        if deploy:
            from .inference_profile import run_profile

            write_json(output / "summary.json", run_profile(tester, deploy, args.warmup, args.repeats))
            write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
            return
        if args.metrics_only:
            started = time.perf_counter()
            base = tester.model.module if hasattr(tester.model, "module") else tester.model
            encoder = base.backbone.img_enc
            dino_calls = 0

            def count_encoder(*_args):
                nonlocal dino_calls
                dino_calls += 1

            autonomous = bool(trained and trained["method"].startswith("autonomy_"))
            from .phase4_methods import AUTONOMOUS_PROPAGATION

            visual_propagation = bool(trained and trained["method"] in AUTONOMOUS_PROPAGATION)
            timing = None
            if args.autonomous_profile:
                from .autonomous import AutonomousTiming

                timing = AutonomousTiming(base)
            counter = (encoder.register_forward_pre_hook(count_encoder)
                       if autonomous or args.het_condition in UNIMODAL_DARK_CONDITIONS else None)
            if args.het_condition:
                from .het_coverage import stream_nuscenes

                prediction_dir = output / "result" if args.archive_paired_predictions else None
                if prediction_dir is not None:
                    prediction_dir.mkdir()
                pre_propagation = bool(args.propagation_strata and trained and (
                    trained["method"] in AUTONOMOUS_PROPAGATION or trained["method"].startswith(("b31_", "b37_"))))
                scene_protocol = ({"condition": evidence_condition, "upstream_sha": upstream["sha"],
                                   "evaluation": "native_original_point_tta_argmax_v1",
                                   "augmentation": list(cfg.data.test.test_cfg.aug_transform)}
                                  if args.scene_confusions else None)
                result = stream_nuscenes(tester, paths, tokens, args.het_condition,
                                         propagation_strata=args.propagation_strata, prediction_dir=prediction_dir,
                                         instance_strata=args.instance_strata,
                                         point_reference=bool(autonomous and hasattr(base, "lab_visual_audit")
                                                              and not pre_propagation),
                                         pre_propagation=pre_propagation,
                                         visual_propagation=visual_propagation and pre_propagation,
                                         scene_protocol=scene_protocol)
                if args.scene_confusions:
                    from .campaign import atomic_json
                    from .scene_metrics import SCENE_CONFUSIONS

                    scenes = result.pop("scene_evidence_payload")
                    atomic_json(output / SCENE_CONFUSIONS, scenes)
                    result.update(scene_evidence=SCENE_CONFUSIONS, scene_evidence_scope=scenes["scope"])
                base = tester.model.module if hasattr(tester.model, "module") else tester.model
                stats = getattr(getattr(base, "lab_phase4", None), "statistics", None)
                if stats is not None:
                    result["boundary_propagation" if trained and trained["method"].startswith("b30_")
                           else "prototype_match"] = stats()
            elif external:
                from .proposal_metrics import stream_semanticstf

                result = stream_semanticstf(tester, paths["semanticstf_root"], tokens,
                                            visual_propagation=visual_propagation)
            elif args.scene_confusions:
                from .campaign import atomic_json
                from .proposal_metrics import stream_proposal_scores
                from .scene_metrics import SCENE_CONFUSIONS

                protocol = {
                    "condition": evidence_condition, "upstream_sha": upstream["sha"],
                    "evaluation": "original_point_tta_argmax_v1",
                    "augmentation": list(cfg.data.test.test_cfg.aug_transform),
                }
                result, scenes = stream_proposal_scores(tester, paths, tokens, condition, protocol)
                atomic_json(output / SCENE_CONFUSIONS, scenes)
                result.update(scene_evidence=SCENE_CONFUSIONS, scene_evidence_scope=scenes["scope"])
            elif camera_calibration:
                from .proposal_metrics import stream_extrinsic_scores

                result = stream_extrinsic_scores(tester, paths, tokens)
            else:
                from .calibration import stream_tta_metrics

                result = stream_tta_metrics(tester, tokens)
            fusion = getattr(tester.model, "lab_fusion", None)
            if (camera_calibration or args.scene_confusions or metric_intrinsics) and fusion is not None:
                result["fusion_diagnostics"] = fusion.diagnostics()
            if autonomous:
                result["dino_encoder_calls"] = dino_calls
                if (visual := getattr(base, "lab_visual_audit", None)) is not None:
                    result["visual_queries"] = {key: int(count) if count is not None else 0 for key, count in visual.items()}
                    if "propagated_points" in visual:
                        result["visual_queries"]["points_counted_over_evaluation_fragments"] = True
                if args.het_condition == "none" and hasattr(base, "lab_visual_audit") and dino_calls:
                    raise RuntimeError("Missing-image architecture must reach its independent point path")
                if counter is not None:
                    counter.remove()
            elif counter is not None:
                import math

                counter.remove()
                if args.het_condition == "uni_dark_skip" and dino_calls != 0:
                    raise RuntimeError("UNI-4 short circuit must execute zero DINO forwards")
                restoration = {}
                for key, attr in (("input", "lab_rgb_input_error"), ("restored", "lab_rgb_restored_error")):
                    if (squares := getattr(encoder, attr, None)) is not None:
                        error = float(squares[0]) / squares[1]
                        restoration[key] = {"mse": error, "psnr_db": -10 * math.log10(error) if error else None,
                                            "observations": squares[1]}
                result["restoration_rgb_synthetic"] = restoration
                result["dino_encoder_calls"] = dino_calls
            route = [module.lab_route_audit for module in base.modules() if hasattr(module, "lab_route_audit")]
            if route:
                result["visual_route_coarse_to_fine"] = [
                    dict(calls=calls, projected_rows=rows, stage_points=points) for calls, rows, points in route
                ]
            if hasattr(encoder, "lab_layer_audit"):
                audit["visual_layers_last_extraction"] = encoder.lab_layer_audit
                write_json(output / "model_audit.json", audit)
            if recovery := getattr(encoder, "lab_recovery_audit", None):
                result["visual_feature_recovery"] = {"samples": recovery, "max_sampled_forwards": 5}
            write_json(output / "runtime.json", {"wall_seconds": time.perf_counter() - started,
                                                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                                  "loader": tester.test_loader.stats(),
                                                  "image_cache": image_cache.stats() if image_cache else None,
                                                  **({"autonomous_timing": timing.summary()} if timing else {})})
            write_json(output / "summary.json", result)
            write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
            return
        if prepared is not None:
            from .ordered_memory import evaluate as evaluate_memory

            started = time.perf_counter()
            result = evaluate_memory(tester, prepared, paths, tokens)
            write_json(output / "runtime.json", {"wall_seconds_this_invocation": time.perf_counter() - started,
                                                  "peak_allocated_bytes": torch.cuda.max_memory_allocated()})
            write_json(output / "summary.json", result)
            write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
            return
        if args.feature_audit:
            from .run_diagnostics import run_feature_audit

            started = time.perf_counter()
            result = run_feature_audit(cfg.data.test, tester.model, paths, tokens, args.feature_audit)
            write_json(output / "runtime.json", {"wall_seconds": time.perf_counter() - started,
                                                  "peak_allocated_bytes": torch.cuda.max_memory_allocated()})
            write_json(output / "summary.json", result)
            write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
            return
        if args.calibration_samples_per_frame is not None:
            from .calibration import export_tta

            weight = Path(paths["weight"]).resolve()
            info = weight.stat()
            identity = f"{weight}:{info.st_size}:{info.st_mtime_ns}"
            started = time.perf_counter()
            result = export_tta(tester, output, args.calibration_samples_per_frame,
                                condition_description(args.camera_count, 0), identity)
            write_json(output / "runtime.json", {
                "wall_seconds_with_io_tta_logging": time.perf_counter() - started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated()})
            write_json(output / "summary.json", result)
            write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
            return
        torch.cuda.synchronize()
        started = time.perf_counter()
        tester.test()
        torch.cuda.synchronize()
        duration = time.perf_counter() - started
        prediction_count = sum(1 for _ in (output / "result").glob("*_pred.npy"))
        if prediction_count != len(tokens):
            raise RuntimeError("Incomplete output prediction cache")
        if reference_predictions:
            import numpy as np
            filename = f"{tokens[0]}_pred.npy"
            same = np.array_equal(
                np.load(reference_predictions / filename, allow_pickle=False),
                np.load(output / "result" / filename, allow_pickle=False),
            )
            write_json(output / "smoke_equivalence.json", {
                "identical_point_predictions": same, "reference": str(reference_predictions / filename),
                "kind": "same single frame, no extra inference pass",
            })
            if not same:
                raise RuntimeError("Fast single-frame prediction differs from reference")
        write_json(output / "runtime.json", {
            "wall_seconds_with_io_tta_logging": duration,
            "frames": prediction_count,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "timing_note": "End-to-end tester wall time, not isolated model latency",
            "pipeline": tester.test_loader.stats(),
            "image_cache": image_cache.stats() if image_cache is not None else None,
        })
        from .results import read_test_metrics
        if proposal:
            from .proposal_metrics import evaluate_predictions
            summary = evaluate_predictions(paths, tokens, output / "result", condition)
            if not external:
                summary["upstream_log_miou_pct"] = read_test_metrics(output / "test.log")["miou_pct"]
                if abs(summary["miou_pct"] - summary["upstream_log_miou_pct"]) > .011:
                    raise ValueError("Original-point confusion and upstream mIoU disagree")
            fusion = getattr(tester.model, "lab_fusion", None)
            if fusion is not None:
                summary["fusion_diagnostics"] = fusion.diagnostics()
        else:
            summary = read_test_metrics(output / "test.log")
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
    except Exception as error:
        write_json(output / "status.json", {
            "status": "failed", "ended_at": timestamp(), "error": str(error),
        })
        raise


if __name__ == "__main__":
    main()
