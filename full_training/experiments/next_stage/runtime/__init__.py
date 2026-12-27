"""Runtime package exports."""
from .gpu_env import (
    CUDAPrefetcher,
    MultiLayerFrozenDINOv2,
    enforce_gpu0_environment,
    load_local_paths,
    verify_sam2_assets,
)
from .fast_data import (
    CLASS_NAMES,
    NUM_CLASSES,
    RING_CAMERAS,
    FastNuScenesDataset,
    build_gpu0_dataloaders,
    fast_mix3d_collate_fn,
    make_synthetic_batch,
)
from .fast_eval import (
    GPUBincountSliceEvaluator,
    compute_metrics_from_confusion,
    paired_scene_bootstrap_ci,
)
from .trainer import UnifiedGPU0Trainer, build_standard_argparser
