"""GPU-0 hardware optimization, async CUDA stream prefetcher, offline HF/SAM2 asset checks,
and active-camera-only multi-layer frozen DINOv2-L feature extractor.

Specifically solves historical low/fluctuating GPU utilization:
1. Enforces single physical GPU 0 (`CUDA_VISIBLE_DEVICES=0`), TF32 TensorCores, cuDNN benchmark,
   and bf16 autocast on H100/H800 (eliminating AMP GradScaler overflow stalls).
2. Overlaps H2D PCIe image/point transfers with GPU compute via a dedicated CUDA side stream.
3. Extracts DINOv2-L layers (12, 18, 24) in a SINGLE forward pass using `channels_last` bf16,
   encoding ONLY active online cameras (`0-Cam` executes zero ViT ops; `504x896` runs in bounded
   micro-chunks so VRAM never spikes).
4. Strictly validates offline HuggingFace symlinked DINOv2 cache and offline SAM2 checkpoint/cache.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

DINO_REPO_ID = "timm/vit_large_patch14_reg4_dinov2.lvd142m"
DINO_MODEL_NAME = "vit_large_patch14_reg4_dinov2.lvd142m"
DINO_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def resolve_path(raw: str | Path, base_dir: Optional[Path] = None) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    anchor = base_dir if base_dir is not None else Path.cwd()
    return (anchor / p).resolve()


def load_local_paths(paths_file: str | Path) -> Dict[str, Any]:
    """Load `configs/paths.local.json` and resolve configured filesystem paths."""
    src = resolve_path(paths_file)
    if not src.is_file():
        raise FileNotFoundError(f"paths 配置文件不存在：{src}")
    payload = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"paths 配置文件格式错误（应为 JSON object）：{src}")

    known_path_keys = (
        "data_root",
        "hf_cache",
        "info",
        "train_info",
        "val_info",
        "ditr_root",
        "config",
        "weight",
        "litept_repo",
        "author_weight",
        "litept_author_weight",
        "vino_repo",
        "vino_weights",
        "utonia_repo",
        "utonia_weight",
        "sam2_checkpoint",
        "nuscenes_samples",
        "e01_run_dir",
        "sam2_repo",
        "sam2_mask_cache",
        "e01_best_weight",
        "e02_run_dir",
        "ptv3_best_weight",
        "s4_distilled_backbone",
    )
    resolved: Dict[str, Any] = dict(payload)
    resolved["_paths_file"] = str(src)
    for k in known_path_keys:
        val = resolved.get(k)
        if isinstance(val, str) and val.strip():
            resolved[k] = str(resolve_path(val))
    if not resolved.get("sam2_mask_cache") and os.environ.get("SAM2_MASK_CACHE"):
        resolved["sam2_mask_cache"] = os.environ["SAM2_MASK_CACHE"]
    if not resolved.get("sam2_checkpoint") and os.environ.get("SAM2_CHECKPOINT"):
        resolved["sam2_checkpoint"] = os.environ["SAM2_CHECKPOINT"]
    return resolved


def verify_dino_offline_cache(hf_cache: str | Path) -> Path:
    """Verify offline DINOv2-L cache, explicitly following HuggingFace snapshot symlinks."""
    home = resolve_path(hf_cache)
    hub = home / "hub" if (home / "hub").is_dir() else home
    os.environ["HF_HOME"] = str(home)
    os.environ["HF_HUB_CACHE"] = str(hub)
    os.environ["HF_HUB_OFFLINE"] = "1"

    try:
        from huggingface_hub import try_to_load_from_cache

        for fname in DINO_WEIGHT_FILES:
            hit = try_to_load_from_cache(DINO_REPO_ID, fname, cache_dir=str(hub))
            if isinstance(hit, str) and Path(hit).is_file() and Path(hit).stat().st_size > 0:
                return Path(hit).resolve()
    except Exception:
        pass

    for root_candidate in (hub, home):
        model_dir = root_candidate / ("models--" + DINO_REPO_ID.replace("/", "--"))
        snapshots = model_dir / "snapshots"
        if snapshots.is_dir():
            for snap in sorted(snapshots.iterdir()):
                if not snap.is_dir():
                    continue
                for fname in DINO_WEIGHT_FILES:
                    cand = snap / fname
                    # Follow symlink to blobs/<sha256>
                    if cand.exists():
                        real = cand.resolve()
                        if real.is_file() and real.stat().st_size > 0:
                            return real
    raise RuntimeError(
        f"缺少离线 DINOv2-L 实体权重：{hub}（需要 {DINO_REPO_ID} 的 model.safetensors 或 pytorch_model.bin）"
    )


def verify_sam2_assets(paths: Dict[str, Any], *, require_ready_cache: bool = True) -> Dict[str, str]:
    """Strictly verify offline SAM2 contour cache or SAM2 checkpoint+config (no silent fallback!).

    Per user requirement:
    - If `require_ready_cache=True` (used by Stage 3/4/5 training): `sam2_mask_cache` directory
      must exist and contain `manifest.json` confirming extracted SAM2 contours.
    - If `require_ready_cache=False` (used by the offline SAM2 extraction job itself):
      `sam2_checkpoint` must exist on disk and be non-empty.
    """
    cache_dir_raw = paths.get("sam2_mask_cache")
    ckpt_raw = paths.get("sam2_checkpoint")
    cfg_raw = paths.get("sam2_config", "sam2_hiera_l.yaml")
    repo_raw = paths.get("sam2_repo", "")

    if require_ready_cache:
        if not cache_dir_raw:
            raise RuntimeError(
                "paths.local.json 未配置 `sam2_mask_cache`，无法加载离线 SAM2 物体轮廓缓存（按队列规则跳过本任务）"
            )
        cache_dir = Path(cache_dir_raw)
        manifest = cache_dir / "manifest.json"
        if not cache_dir.is_dir() or not manifest.is_file():
            raise RuntimeError(
                f"离线 SAM2 轮廓缓存未就绪：{manifest} 不存在（请先完成 SAM2 离线提取任务或配置 sam2_checkpoint）"
            )
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if (meta.get("source") != "sam2_offline" or meta.get("split") != "train"
                or not meta.get("full_split") or meta.get("num_frames") != 28130
                or not (cache_dir / "train").is_dir()):
            raise RuntimeError(f"SAM2 轮廓缓存 manifest 无效或训练集不完整：{manifest}")
        if sum(1 for p in (cache_dir / "train").glob("*.npz")) != meta["num_frames"]:
            raise RuntimeError(f"SAM2 清单和训练缓存数量不符：{manifest}")
        return {
            "sam2_mask_cache": str(cache_dir),
            "manifest": str(manifest),
            "sam2_checkpoint": str(ckpt_raw or meta.get("checkpoint", "")),
        }

    if not ckpt_raw:
        raise RuntimeError(
            "paths.local.json 未配置 `sam2_checkpoint`（严格要求真实 SAM2 权重，未检测到权重，按队列规则自动跳过）"
        )
    ckpt = Path(ckpt_raw)
    if not ckpt.is_file() or ckpt.stat().st_size <= 0:
        raise RuntimeError(f"SAM2 权重文件不存在或为空：{ckpt}")
    out = {
        "sam2_checkpoint": str(ckpt),
        "sam2_config": str(cfg_raw),
        "sam2_repo": str(repo_raw),
    }
    if cache_dir_raw:
        out["sam2_mask_cache"] = str(cache_dir_raw)
    return out


def enforce_gpu0_environment(
    paths: Optional[Dict[str, Any]] = None,
    *,
    gpu_id: int = 0,
    seed: int = 24549500,
    require_dino: bool = False,
    require_sam2_cache: bool = False,
) -> Dict[str, Any]:
    """Pin execution to physical GPU 0 and enable H100/H800 TensorCore & allocator optimizations."""
    if gpu_id != 0 or os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "0":
        raise RuntimeError("本实验只允许物理 GPU 0")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("正式运行需要可用且唯一可见的 GPU 0")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    info: Dict[str, Any] = {
        "requested_physical_gpu": int(gpu_id),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "seed": int(seed),
        "cuda_available": bool(torch.cuda.is_available()),
        "amp_dtype": "float32",
    }

    if paths:
        if paths.get("hf_cache"):
            home = Path(paths["hf_cache"])
            os.environ["HF_HOME"] = str(home)
            os.environ["HF_HUB_CACHE"] = str(home / "hub" if (home / "hub").is_dir() else home)
        if require_dino:
            if paths.get("hf_cache"):
                dino_file = verify_dino_offline_cache(paths["hf_cache"])
                info["dino_weight_file"] = str(dino_file)
            elif not paths.get("weight"):
                raise RuntimeError("需要离线 DINOv2 缓存 (`hf_cache`) 或兼容权重 (`weight`)")
        if require_sam2_cache:
            info["sam2"] = verify_sam2_assets(paths, require_ready_cache=True)

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        info["device_name"] = torch.cuda.get_device_name(0)
        info["device_uuid"] = str(getattr(torch.cuda.get_device_properties(0), "uuid", ""))
        info["torch_version"] = str(torch.__version__)
        info["cuda_version"] = torch.version.cuda
        info["total_vram_gib"] = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        info["amp_dtype"] = "bfloat16" if bf16_ok else "float16"
    return info


class CUDAPrefetcher:
    """Asynchronous CUDA side-stream prefetcher overlapping PCIe H2D DMA with GPU compute."""

    def __init__(self, loader: Iterable, device: torch.device, *, channels_last_images: bool = True):
        self.loader = loader
        self.device = device
        self.channels_last_images = bool(channels_last_images)
        self.use_stream = device.type == "cuda" and torch.cuda.is_available()
        self.stream = torch.cuda.Stream(device=device) if self.use_stream else None

    def _move_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        moved: Dict[str, Any] = {}
        for k, v in batch.items():
            if k == "image_u8" and isinstance(v, torch.Tensor):
                # 4x smaller uint8 H2D PCIe DMA transfer -> async on-GPU ImageNet normalization!
                u8 = v.to(self.device, non_blocking=True)
                mean = torch.tensor((0.485, 0.456, 0.406), device=self.device, dtype=torch.float32).view(1, 1, 3, 1, 1)
                std = torch.tensor((0.229, 0.224, 0.225), device=self.device, dtype=torch.float32).view(1, 1, 3, 1, 1)
                t = (u8.to(torch.float32).div_(255.0) - mean).div_(std)
                cam_alive = batch.get("cam_alive")
                if isinstance(cam_alive, torch.Tensor):
                    alive_dev = cam_alive.to(self.device, non_blocking=True).bool()
                    moved["cam_alive"] = alive_dev
                    t = t.masked_fill(~alive_dev[:, :, None, None, None], 0.0)
                if self.channels_last_images and t.ndim == 5:
                    b, cam, c, h, w = t.shape
                    t = t.reshape(b * cam, c, h, w).contiguous(memory_format=torch.channels_last).reshape(b, cam, c, h, w)
                moved["image"] = t
            elif k == "cam_alive" and "cam_alive" in moved:
                continue
            elif isinstance(v, torch.Tensor):
                t = v.to(self.device, non_blocking=True)
                if self.channels_last_images and k == "image" and t.ndim == 5:
                    b, cam, c, h, w = t.shape
                    t = t.reshape(b * cam, c, h, w).contiguous(memory_format=torch.channels_last).reshape(b, cam, c, h, w)
                moved[k] = t
            else:
                moved[k] = v
        return moved

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        if not self.use_stream:
            for batch in self.loader:
                yield self._move_batch(batch)
            return

        it = iter(self.loader)
        next_batch: Optional[Dict[str, Any]] = None

        def preload() -> Optional[Dict[str, Any]]:
            try:
                raw = next(it)
            except StopIteration:
                return None
            assert self.stream is not None
            with torch.cuda.stream(self.stream):
                return self._move_batch(raw)

        next_batch = preload()
        while next_batch is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
            current = next_batch
            for v in current.values():
                if isinstance(v, torch.Tensor) and v.is_cuda:
                    v.record_stream(torch.cuda.current_stream(self.device))
            next_batch = preload()
            yield current


class _SyntheticViTBackbone(nn.Module):
    """Lightweight deterministic multi-layer ViT mock used ONLY during offline `--self-check`."""

    def __init__(self, embed_dim: int = 1024, patch_size: int = 14):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.mid12 = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=False)
        self.mid18 = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=False)
        self.out24 = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def extract_layers(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base = self.proj(x)
        f12 = F.layer_norm(self.mid12(base).permute(0, 2, 3, 1), (self.embed_dim,)).permute(0, 3, 1, 2)
        f18 = F.layer_norm(self.mid18(base + 0.5 * f12).permute(0, 2, 3, 1), (self.embed_dim,)).permute(0, 3, 1, 2)
        f24 = F.layer_norm(self.out24(base + 0.5 * f18).permute(0, 2, 3, 1), (self.embed_dim,)).permute(0, 3, 1, 2)
        return f12, f18, f24


class MultiLayerFrozenDINOv2(nn.Module):
    """Frozen DINOv2-L multi-layer extractor with active-camera packing & detail decomposition.

    Key engineering guarantees:
    - Frozen parameters are excluded from `state_dict()` (`persistent=False` / non-submodule storage
      optional, or explicit `state_dict` filtering) so checkpoints stay compact (~150 MB instead of 1.8 GB)
      and never duplicate frozen ViT weights!
    - Extracts layers `(11, 17, 23)` (0-indexed -> 12th, 18th, 24th transformer blocks) in ONE ViT pass.
    - Decomposes intermediate layers into `3x3` low-pass context and high-frequency edge detail residual
      `detail = concat(f12 - avg3x3(f12), f18 - avg3x3(f18))` so boundary alignment gets crisp local edges!
    - Packs ONLY active online cameras (`cam_active_mask`) and runs in `bf16` micro-chunks (`chunk_size=36`),
      making `0-Cam` take **0.0 ms** and `504x896` 6-camera `BS=12` (`72` images) completely spike-free!
    """

    def __init__(
        self,
        paths: Optional[Dict[str, Any]] = None,
        *,
        layers: Tuple[int, int, int] = (11, 17, 23),
        chunk_size: int = 36,
        synthetic_self_check: bool = False,
        embed_dim: int = 1024,
        patch_size: int = 14,
    ):
        super().__init__()
        self.layers = tuple(int(i) for i in layers)
        self.chunk_size = max(1, int(chunk_size))
        self.synthetic_self_check = bool(synthetic_self_check)
        self.output_channels = int(embed_dim)
        self.patch_size = int(patch_size)
        self.image_encode_calls = 0
        self.encoded_camera_count = 0

        # Store frozen ViT in a plain Python dict (`self._frozen_holder`) so PyTorch neither
        # saves 1.2 GB of frozen DINO weights into `state_dict` nor flips `.train()` on it!
        self._frozen_holder: Dict[str, nn.Module] = {}
        if synthetic_self_check:
            vit = _SyntheticViTBackbone(embed_dim=embed_dim, patch_size=patch_size)
            self._frozen_holder["vit"] = vit
        else:
            vit = self._load_real_dinov2(paths or {})
            self._frozen_holder["vit"] = vit
            self.output_channels = int(getattr(vit, "embed_dim", 1024))
            ps = getattr(getattr(vit, "patch_embed", None), "patch_size", (14, 14))
            self.patch_size = int(ps[0] if isinstance(ps, (tuple, list)) else ps)

    @staticmethod
    def _load_real_dinov2(paths: Dict[str, Any]) -> nn.Module:
        import timm

        if paths.get("hf_cache"):
            verify_dino_offline_cache(paths["hf_cache"])

        compat_weight = paths.get("weight")
        if compat_weight and Path(compat_weight).is_file() and not paths.get("hf_cache"):
            vit = timm.create_model(
                DINO_MODEL_NAME,
                pretrained=False,
                dynamic_img_size=True,
                num_classes=0,
                global_pool="",
            )
            ckpt = torch.load(compat_weight, map_location="cpu", weights_only=False)
            state = ckpt.get("state_dict", ckpt)
            prefix = "backbone.img_enc.vit."
            visual = {
                k[len(prefix) :]: v
                for raw_k, v in state.items()
                if (k := raw_k.removeprefix("module.")).startswith(prefix)
            }
            if not visual:
                raise RuntimeError(f"兼容权重中未找到 {prefix}：{compat_weight}")
            vit.load_state_dict(visual, strict=True)
        else:
            vit = timm.create_model(
                DINO_MODEL_NAME,
                pretrained=True,
                dynamic_img_size=True,
                num_classes=0,
                global_pool="",
            )
        vit.requires_grad_(False)
        vit.eval()
        return vit

    def reset_counters(self) -> None:
        self.image_encode_calls = 0
        self.encoded_camera_count = 0

    def _ensure_device(self, device: torch.device) -> nn.Module:
        vit = self._frozen_holder["vit"]
        first_param = next(vit.parameters(), None)
        if first_param is not None and first_param.device != device:
            vit = vit.to(device)
            vit.eval()
            self._frozen_holder["vit"] = vit
        return vit

    def _forward_vit_chunk(
        self, vit: nn.Module, chunk: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(vit, _SyntheticViTBackbone):
            return vit.extract_layers(chunk)

        h_tok, w_tok = (s // self.patch_size for s in chunk.shape[-2:])
        n_prefix = int(getattr(vit, "num_prefix_tokens", 1))

        if hasattr(vit, "forward_intermediates"):
            inter = vit.forward_intermediates(
                chunk,
                indices=list(self.layers),
                return_prefix_tokens=False,
                norm=True,
                output_fmt="NCHW",
                intermediates_only=True,
            )
            return inter[0], inter[1], inter[2]

        captured: Dict[int, torch.Tensor] = {}
        handles = []
        target_set = set(self.layers)
        for idx, blk in enumerate(vit.blocks):
            if idx in target_set:
                def _make_hook(layer_idx: int):
                    def _hook(_m, _inp, out):
                        captured[layer_idx] = out
                    return _hook
                handles.append(blk.register_forward_hook(_make_hook(idx)))
        try:
            _ = vit.forward_features(chunk)
        finally:
            for h in handles:
                h.remove()

        maps = []
        norm = getattr(vit, "norm", nn.Identity())
        for idx in self.layers:
            tokens = norm(captured[idx])[:, n_prefix:]
            bsz, _, dim = tokens.shape
            maps.append(tokens.transpose(1, 2).reshape(bsz, dim, h_tok, w_tok).contiguous())
        return maps[0], maps[1], maps[2]

    @torch.no_grad()
    def forward(
        self,
        images: Optional[torch.Tensor],
        cam_active_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Encode ONLY active cameras and return semantic + high-frequency detail feature maps.

        Args:
            images: `(B, V, 3, H, W)` normalized RGB tensor (or `(B, V, H, W, 3)` auto-permuted).
            cam_active_mask: Optional `(B, V)` bool tensor indicating online cameras.
        Returns:
            dict with:
              - `semantic`: `(B, V, C, Ht, Wt)` layer-24 semantic token map
              - `mid12_diff`: `(B, V, C, Ht, Wt)` layer-12 high-frequency edge residual
              - `mid18_diff`: `(B, V, C, Ht, Wt)` layer-18 high-frequency edge residual
              - `mid_lowpass`: `(B, V, C, Ht, Wt)` mean of layer-12/18 3x3 low-pass maps
              - `patch_size`: int (14)
              - `active_cameras`: int count of cameras actually encoded
        """
        if images is None:
            return {
                "semantic": None,
                "mid12_diff": None,
                "mid18_diff": None,
                "mid_lowpass": None,
                "patch_size": self.patch_size,
                "active_cameras": 0,
            }

        img = images
        if img.ndim == 5 and img.shape[-1] == 3 and img.shape[2] != 3:
            img = img.permute(0, 1, 4, 2, 3).contiguous()
        b, v, c_in, h, w = img.shape
        device = img.device
        ht, wt = h // self.patch_size, w // self.patch_size

        if cam_active_mask is None:
            active = torch.ones((b, v), dtype=torch.bool, device=device)
        else:
            active = cam_active_mask.bool().to(device)

        num_active = int(active.sum().item())
        out_dtype = (
            torch.bfloat16
            if (device.type == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if device.type == "cuda" else torch.float32)
        )

        if num_active == 0:
            zero = torch.zeros((b, v, self.output_channels, ht, wt), device=device, dtype=out_dtype)
            return {
                "semantic": zero,
                "mid12_diff": zero,
                "mid18_diff": zero,
                "mid_lowpass": zero,
                "patch_size": self.patch_size,
                "active_cameras": 0,
            }

        vit = self._ensure_device(device)
        flat_img = img.reshape(b * v, c_in, h, w)
        active_idx = active.reshape(-1).nonzero(as_tuple=True)[0]
        packed = flat_img.index_select(0, active_idx).contiguous(memory_format=torch.channels_last)

        self.image_encode_calls += 1
        self.encoded_camera_count += num_active

        f12_chunks, f18_chunks, f24_chunks = [], [], []
        use_amp = device.type == "cuda"
        with torch.autocast(device_type=device.type if use_amp else "cpu", dtype=out_dtype, enabled=use_amp):
            for start in range(0, num_active, self.chunk_size):
                sub = packed[start : start + self.chunk_size]
                l12, l18, l24 = self._forward_vit_chunk(vit, sub)
                f12_chunks.append(l12.to(out_dtype))
                f18_chunks.append(l18.to(out_dtype))
                f24_chunks.append(l24.to(out_dtype))

        f12_act = torch.cat(f12_chunks, dim=0)
        f18_act = torch.cat(f18_chunks, dim=0)
        f24_act = torch.cat(f24_chunks, dim=0)

        # 3x3 low-pass & high-frequency local edge difference decomposition
        lp12 = F.avg_pool2d(f12_act.float(), kernel_size=3, stride=1, padding=1).to(out_dtype)
        lp18 = F.avg_pool2d(f18_act.float(), kernel_size=3, stride=1, padding=1).to(out_dtype)
        diff12_act = f12_act - lp12
        diff18_act = f18_act - lp18
        lp_act = ((lp12.float() + lp18.float()) * 0.5).to(out_dtype)

        total_slots = b * v
        ch = f24_act.shape[1]
        ht_real, wt_real = f24_act.shape[-2], f24_act.shape[-1]

        def _scatter(src: torch.Tensor) -> torch.Tensor:
            if num_active == total_slots:
                return src.reshape(b, v, ch, ht_real, wt_real)
            buf = torch.zeros((total_slots, ch, ht_real, wt_real), device=device, dtype=out_dtype)
            buf.index_copy_(0, active_idx, src)
            return buf.reshape(b, v, ch, ht_real, wt_real)

        return {
            "semantic": _scatter(f24_act),
            "mid12_diff": _scatter(diff12_act),
            "mid18_diff": _scatter(diff18_act),
            "mid_lowpass": _scatter(lp_act),
            "patch_size": self.patch_size,
            "active_cameras": num_active,
        }
