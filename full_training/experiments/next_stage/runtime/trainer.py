"""Unified GPU-0 50-epoch training, telemetry, atomic resume, and evaluation engine.

Shared across Stage 3, Stage 4, and Stage 5/6 deep composite models so every experiment has:
- Single-GPU full global batch (`BS=12`, or configurable `grad_accum_steps`), `bf16` autocast,
  OneCycleLR (`block` 0.0002 / main 0.002 / optional LoRA 0.00015), and `CUDAPrefetcher`;
- `<2 min/epoch` multi-worker GPU `torch.bincount` validation across all 14 slices + 150 scenes;
- Standardized `<10 MB` telemetry (`first_updates.jsonl`, `epochs.csv`, `val_slices_epochs.csv`,
  `trajectory.jsonl`, `mechanism_probes.jsonl`, `scene_confusion.npz`);
- Best-checkpoint selection by raw-point `clean/tta1` mIoU (`model/model_best.pth`, tie-break earlier)
  + atomic `model/model_resume.pth` + `completion.json` & `summary.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from .fast_data import (
    CLASS_NAMES,
    RING_CAMERAS,
    FastNuScenesDataset,
    build_gpu0_dataloaders,
    make_synthetic_batch,
)
from .fast_eval import SLICE_NAMES, GPUBincountSliceEvaluator
from .gpu_env import CUDAPrefetcher, enforce_gpu0_environment, load_local_paths


def build_standard_argparser(description: str, default_config: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--paths", type=str, help="configs/paths.local.json 路径")
    parser.add_argument("--config", type=str, default=str(default_config), help="实验配置 JSON")
    parser.add_argument("--out", type=str, help="运行输出目录")
    parser.add_argument("--weight", type=str, help="评测或热启动权重路径")
    parser.add_argument("--resume", action="store_true", help="从 model/model_resume.pth 断点续训")
    parser.add_argument("--probe-batch", type=int, metavar="N", help="单帧/小批真实数据冒烟（3步更新+2批验证）")
    parser.add_argument("--epochs", type=int, help="可选覆盖实际运行轮数（OneCycle 仍按总轮数构建）")
    parser.add_argument("--gpu", type=int, default=0, help="物理 GPU 编号（默认固定 0）")
    parser.add_argument("--condition", type=str, default="clean", choices=("clean", "only_front", "zero_cam"))
    parser.add_argument("--eval-only", action="store_true", help="仅对 --weight 执行统一单次原点评测")
    parser.add_argument("--self-check", action="store_true", help="无服务器数据/离线 CPU+GPU 完整前向反向与契约自检")
    return parser


def _atomic_replace(tmp: Path, dst: Path) -> None:
    for attempt in range(6):
        try:
            tmp.replace(dst)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 5:
                raise
            time.sleep(0.03 * (attempt + 1))


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _atomic_replace(tmp, path)


def _atomic_save_torch(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(payload, tmp)
    _atomic_replace(tmp, path)


def build_grouped_optimizer_and_scheduler(
    model: nn.Module,
    protocol: Dict[str, Any],
    total_steps: int,
) -> Tuple[AdamW, OneCycleLR, List[Dict[str, Any]]]:
    """Split trainable parameters into `backbone_block` (0.0002), `lora` (0.00015), and `main` (0.002)."""
    max_lr = float(protocol.get("max_lr", 0.002))
    block_lr = float(protocol.get("block_lr", 0.0002))
    lora_lr = float(protocol.get("lora_lr", 0.00015))
    wd = float(protocol.get("weight_decay", 0.005))

    fusion_new_tags = (
        "film_blocks",
        "dual_lora_blocks",
        "fusion_",
        "adapter",
        "region_matcher",
        "conflict_gate",
        "blind_",
        "gate",
        "delta",
    )
    block_params, lora_params, main_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        is_fusion_new = any(tag in lname for tag in fusion_new_tags)
        if "lora_" in lname:
            lora_params.append(p)
        elif (not is_fusion_new) and ("block" in lname or "enc_stages" in lname or "dec_blocks" in lname):
            block_params.append(p)
        else:
            main_params.append(p)

    groups = []
    max_lrs = []
    audit = []
    for gname, plist, glr in (
        ("main_and_fusion", main_params, max_lr),
        ("backbone_blocks", block_params, block_lr),
        ("multimodal_lora", lora_params, lora_lr),
    ):
        if plist:
            groups.append({"params": plist, "lr": glr, "weight_decay": wd, "group_name": gname})
            max_lrs.append(glr)
            audit.append({
                "name": gname,
                "num_tensors": len(plist),
                "num_params": int(sum(t.numel() for t in plist)),
                "configured_max_lr": glr,
                "weight_decay": wd,
            })

    if not groups:
        raise RuntimeError("模型没有任何可训练参数！")

    optimizer = AdamW(groups, lr=max_lr, weight_decay=wd)
    sched_cfg = protocol.get("scheduler", {})
    scheduler = OneCycleLR(
        optimizer,
        max_lr=max_lrs if len(max_lrs) > 1 else max_lrs[0],
        total_steps=max(1, int(total_steps)),
        pct_start=float(sched_cfg.get("pct_start", 0.04)),
        div_factor=float(sched_cfg.get("div_factor", 10.0)),
        final_div_factor=float(sched_cfg.get("final_div_factor", 100.0)),
        anneal_strategy=str(sched_cfg.get("anneal_strategy", "cos")),
    )
    return optimizer, scheduler, audit


def training_budget(batches, grad_accum, protocol):
    if batches <= 0:
        raise ValueError("没有完整训练批次")
    updates_per_epoch = (batches + grad_accum - 1) // grad_accum
    target = protocol.get("target_updates")
    if target is None:
        epochs = int(protocol["epochs"])
        return epochs, epochs * updates_per_epoch
    target = int(target)
    if target <= 0:
        raise ValueError("target_updates must be positive")
    return (target + updates_per_epoch - 1) // updates_per_epoch, target


def check_validation(report, *, probe=False):
    if report["labelled_points"] <= 0 or not np.isfinite(report["val_loss"]):
        raise RuntimeError("验证集没有有效点或损失非有限")
    if not probe and (report["frames"], len(report["scene_confusion"]), report["labelled_points"]) != (6019, 150, 150248550):
        raise RuntimeError(f"nuScenes 验证集不完整: {report['frames']} 帧 / "
                           f"{len(report['scene_confusion'])} 场景 / {report['labelled_points']} 有效点")


def save_training_state(model):
    # S4 deliberately excludes training-only heads from deployment checkpoints.
    return {"state_dict": nn.Module.state_dict(model),
            "ema": {k: v.state_dict() for k, v in getattr(model, "_ema_holder", {}).items()},
            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state()}


def restore_training_state(model, saved):
    nn.Module.load_state_dict(model, saved["state_dict"], strict=True)
    if saved["ema"]:
        model.ema_teacher().load_state_dict(saved["ema"]["teacher"], strict=True)
    torch.set_rng_state(saved["rng"])
    torch.cuda.set_rng_state_all(saved["cuda_rng"])
    random.setstate(saved["python_rng"])
    np.random.set_state(saved["numpy_rng"])


def load_backbone(model, checkpoint):
    raw_state = checkpoint["state_dict"]
    weights = {k.removeprefix("module.").removeprefix("backbone."): v
               for k, v in raw_state.items()
               if k.removeprefix("module.").startswith("backbone.")}
    if not weights:
        raise ValueError("热启动权重不含 backbone")
    model.backbone.load_state_dict(weights, strict=True)
    # Also warm-start `point_head` when loading from a pure-point checkpoint (`seg_head` or `point_head`)
    pt_head = getattr(model, "point_head", None)
    if isinstance(pt_head, nn.Linear):
        for prefix in ("point_head.", "seg_head."):
            head_w = {k.removeprefix("module.").removeprefix(prefix): v
                      for k, v in raw_state.items()
                      if k.removeprefix("module.").startswith(prefix)}
            if set(head_w.keys()) == {"weight", "bias"} and head_w["weight"].shape == pt_head.weight.shape:
                pt_head.load_state_dict(head_w, strict=True)
                break


class UnifiedGPU0Trainer:
    """High-throughput GPU 0 trainer + unified `clean/tta1` raw-point evaluator."""

    def __init__(
        self,
        experiment_id: str,
        config: Dict[str, Any],
        model_builder: Callable[[Dict[str, Any], Dict[str, Any], bool], nn.Module],
        *,
        require_dino: bool = True,
        require_sam2_cache: bool = False,
        pure_point_inference: bool = False,
    ):
        self.experiment_id = str(experiment_id)
        self.config = config
        self.protocol = config.get("protocol", config)
        self.model_builder = model_builder
        self.require_dino = bool(require_dino)
        self.require_sam2_cache = bool(require_sam2_cache)
        self.pure_point_inference = bool(pure_point_inference)

    def run_self_check(self) -> Dict[str, Any]:
        """Thorough CPU/GPU contract verification: Step-0 safety, forward+backward, non-zero grads,
        zero-image inference check (when `pure_point_inference=True`), and GPU bincount slice eval.
        """
        torch.manual_seed(int(self.protocol.get("seed", 24549500)))
        device = torch.device("cpu")
        model = self.model_builder(self.config, {}, True).to(device)
        image_hw = tuple(self.protocol.get("image_hw", [84, 140]))
        if image_hw[0] > 168:
            image_hw = (84, 140)  # Fast synthetic multiple-of-14 resolution for self-check

        batch = make_synthetic_batch(
            batch_size=2,
            raw_points_per_frame=180,
            with_images=not self.pure_point_inference or bool(self.protocol.get("train_uses_images", False)),
            image_hw=image_hw,
            with_sam2=self.require_sam2_cache,
            with_sweeps=int(self.protocol.get("num_sweeps", 1)) > 1,
            mix_prob=1.0,
        )
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

        # 1. Step-0 0-Cam safety check (if model supports both point_logits & seg_logits)
        model.eval()
        zero_cam_diff = 0.0
        with torch.no_grad():
            zero_batch = dict(batch)
            zero_batch["cam_alive"] = torch.zeros_like(batch["cam_alive"])
            zero_batch["image_mask"] = torch.zeros_like(batch["image_mask"])
            if self.pure_point_inference:
                zero_batch.pop("image", None)
                zero_batch.pop("sam2_region_map", None)
            out0 = model(zero_batch)
            if "point_logits" in out0:
                zero_cam_diff = float((out0["seg_logits"] - out0["point_logits"]).abs().max().item())

        # 2. Training step forward + backward + optimizer update verification
        model.train()
        opt, sched, group_audit = build_grouped_optimizer_and_scheduler(model, self.protocol, total_steps=10)
        opt.zero_grad(set_to_none=True)
        out = model(batch)
        loss = out["loss"]
        if not bool(torch.isfinite(loss.detach())):
            raise RuntimeError(f"{self.experiment_id} 自检出现非有限 loss：{loss}")
        loss.backward()

        grad_norms: Dict[str, float] = {}
        non_zero_params = 0
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                if not bool(torch.isfinite(p.grad).all()):
                    raise RuntimeError(f"{self.experiment_id} 参数梯度含 NaN/Inf：{name}")
                gn = float(p.grad.detach().norm().item())
                if gn > 0.0:
                    non_zero_params += 1
                top = name.split(".")[0]
                grad_norms[top] = grad_norms.get(top, 0.0) + gn
        if non_zero_params == 0:
            raise RuntimeError(f"{self.experiment_id} 没有任何参数收到非零梯度！")
        opt.step()
        sched.step()

        # 3. Validation slice evaluator & pure-point state_dict audit
        model.eval()
        val_batch = dict(batch)
        if self.pure_point_inference:
            val_batch.pop("image", None)
            val_batch.pop("image_vitality", None)
            val_batch.pop("sam2_region_map", None)
            val_batch.pop("sam2_conf_map", None)
            state_keys = list(model.state_dict().keys())
            forbidden = [k for k in state_keys if "teacher" in k.lower() or "dino" in k.lower() or "sam2" in k.lower()]
            if forbidden:
                raise RuntimeError(f"纯点部署模型 state_dict 残留教师/视觉参数：{forbidden[:5]}")

        evaluator = GPUBincountSliceEvaluator(num_scenes=3, device=device)
        with torch.no_grad():
            eval_out = model(val_batch)
            evaluator.update(val_batch, eval_out)
        val_report = evaluator.finalize()

        summary = {
            "experiment_id": self.experiment_id,
            "status": "self_check_passed",
            "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "state_dict_tensors": len(model.state_dict()),
            "param_groups": group_audit,
            "step0_0cam_max_logit_diff": round(zero_cam_diff, 7),
            "train_loss": round(float(loss.detach().item()), 5),
            "non_zero_grad_tensors": non_zero_params,
            "top_module_grad_norms": {k: round(v, 5) for k, v in grad_norms.items()},
            "val_origin_miou": val_report["origin_miou"],
            "labelled_points": val_report["labelled_points"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return summary

    def _build_datasets(
        self, paths: Dict[str, Any], *, eval_only: bool = False, condition: str = "clean"
    ) -> Tuple[Optional[FastNuScenesDataset], FastNuScenesDataset]:
        data_root = paths.get("data_root")
        if not data_root:
            raise RuntimeError("paths.local.json 缺少 `data_root`")

        image_hw = tuple(self.protocol.get("image_hw", [378, 672]))
        num_sweeps = int(self.protocol.get("num_sweeps", 1))
        intra_spin = bool(self.protocol.get("intra_spin_sync", False))
        subset_frac = float(self.protocol.get("scene_subset_fraction", 1.0))

        configured_cams = tuple(self.protocol.get("active_cameras", RING_CAMERAS))
        if condition == "only_front":
            eval_cams: Tuple[str, ...] = ("CAM_FRONT",)
        elif condition == "zero_cam":
            eval_cams = ()
        else:
            eval_cams = configured_cams

        sam2_dir = paths.get("sam2_mask_cache") if self.require_sam2_cache else None
        samples_json = paths.get("nuscenes_samples")
        use_u8_ipc = bool(self.protocol.get("ipc_uint8_images", torch.cuda.is_available()))
        keep_raw_tr = bool(self.protocol.get("keep_raw_in_train", True))
        ram_cache = str(self.protocol.get("lidar_ram_cache", "off"))

        train_ds = None
        if not eval_only:
            train_with_img = (not self.pure_point_inference) or bool(self.protocol.get("train_uses_images", False))
            train_ds = FastNuScenesDataset(
                data_root,
                split="train",
                with_images=train_with_img,
                image_hw=image_hw,
                active_cameras=configured_cams,
                sam2_cache_dir=sam2_dir,
                require_sam2=self.require_sam2_cache,
                num_sweeps=num_sweeps,
                intra_spin_sync=intra_spin,
                perturb_projection=bool(self.protocol.get("perturb_projection", False)),
                camera_failure_aug=str(self.protocol.get("camera_failure_aug", "none")),
                scene_subset_fraction=subset_frac,
                subset_seed=int(self.protocol.get("seed", 24549500)),
                samples_json_path=samples_json,
                ipc_uint8_images=use_u8_ipc,
                keep_raw_in_train=keep_raw_tr,
                lidar_ram_cache=ram_cache,
            )

        val_with_img = (not self.pure_point_inference) and (len(eval_cams) > 0)
        val_ds = FastNuScenesDataset(
            data_root,
            split="val",
            with_images=val_with_img,
            image_hw=image_hw,
            active_cameras=eval_cams,
            sam2_cache_dir=None,  # Validation NEVER reads training SAM2 contours!
            require_sam2=False,
            num_sweeps=num_sweeps,
            intra_spin_sync=intra_spin,
            perturb_projection=False,
            camera_failure_aug="none",
            samples_json_path=samples_json,
            ipc_uint8_images=use_u8_ipc,
            keep_raw_in_train=True,
            lidar_ram_cache=ram_cache if eval_only else "off",
        )
        return train_ds, val_ds

    def evaluate_checkpoint(
        self,
        paths: Dict[str, Any],
        weight_path: Path,
        out_dir: Path,
        *,
        condition: str = "clean",
        gpu_id: int = 0,
    ) -> Dict[str, Any]:
        env_info = enforce_gpu0_environment(
            paths,
            gpu_id=gpu_id,
            seed=int(self.protocol.get("seed", 24549500)),
            require_dino=self.require_dino and (not self.pure_point_inference) and condition != "zero_cam",
            require_sam2_cache=False,
        )
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        _, val_ds = self._build_datasets(paths, eval_only=True, condition=condition)
        _, val_loader = build_gpu0_dataloaders(
            val_ds,
            val_ds,
            batch_size=1,
            val_batch_size=int(self.protocol.get("val_batch_size", 2 if not self.pure_point_inference else 4)),
            train_workers=0,
            val_workers=int(self.protocol.get("val_workers", 8)),
        )

        model = self.model_builder(self.config, {} if self.pure_point_inference else paths, False).to(device)
        ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        clean_state = {k.removeprefix("module."): v for k, v in state.items()}
        if ckpt.get("experiment_id") != self.config["id"]:
            raise ValueError(f"评测权重与实验不匹配: {weight_path}")
        model.load_state_dict(clean_state, strict=True)
        model.eval()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        evaluator = GPUBincountSliceEvaluator(num_scenes=len(val_ds.scene_tokens), device=device)
        amp_dtype = torch.bfloat16 if env_info["amp_dtype"] == "bfloat16" else torch.float16
        use_amp = device.type == "cuda"

        with torch.inference_mode():
            for batch in CUDAPrefetcher(val_loader, device):
                with torch.autocast(device_type=device.type if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                    outputs = model(batch)
                evaluator.update(batch, outputs)

        elapsed = time.perf_counter() - t0
        report = evaluator.finalize()
        check_validation(report)
        scene_conf = report.pop("scene_confusion")
        overall_conf = report.pop("overall_confusion")
        vis_conf = report.pop("visible_confusion", None)
        invis_conf = report.pop("invisible_confusion", None)
        pt_overall_conf = report.pop("point_head_overall_confusion", None)
        pt_vis_conf = report.pop("point_head_visible_confusion", None)
        pt_invis_conf = report.pop("point_head_invisible_confusion", None)

        peak_gib = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
        )
        # Hard verification for pure-point inference models (Stage 4)
        dino_mod = getattr(model, "vision_backbone", None)
        enc_calls = int(getattr(dino_mod, "image_encode_calls", 0)) if dino_mod is not None else 0
        if self.pure_point_inference and enc_calls != 0:
            raise RuntimeError(f"纯点推理硬约束违反：图像编码调用次数为 {enc_calls}（必须为 0）")

        payload = {
            "experiment_id": self.experiment_id,
            "condition": condition,
            "tta": 1,
            "weight": str(weight_path),
            "wall_seconds": round(elapsed, 2),
            "ms_per_frame": round(1000.0 * elapsed / max(report["frames"], 1), 2),
            "peak_allocated_gib": peak_gib,
            "image_encode_calls": enc_calls,
            "metrics": report,
            "road_fp_to_vehicles": int(overall_conf[CLASS_NAMES.index("driveable_surface"),
                                                   [CLASS_NAMES.index("car"), CLASS_NAMES.index("truck")]].sum()),
        }
        cond_dir = out_dir / condition
        cond_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(cond_dir / "summary.json", payload)
        npz_extra: Dict[str, Any] = {}
        if vis_conf is not None:
            npz_extra["visible_confusion"] = vis_conf
        if invis_conf is not None:
            npz_extra["invisible_confusion"] = invis_conf
        if pt_overall_conf is not None:
            npz_extra["point_head_overall_confusion"] = pt_overall_conf
        if pt_vis_conf is not None:
            npz_extra["point_head_visible_confusion"] = pt_vis_conf
        if pt_invis_conf is not None:
            npz_extra["point_head_invisible_confusion"] = pt_invis_conf
        np.savez_compressed(
            cond_dir / "confusion_matrices.npz",
            scenes=np.array(val_ds.scene_tokens),
            scene_confusion=scene_conf,
            overall_confusion=overall_conf,
            **npz_extra,
        )
        _atomic_write_json(cond_dir / "status.json", {"status": "completed", "origin_miou": report["origin_miou"]})
        return payload

    def train(self, args: argparse.Namespace) -> Dict[str, Any]:
        if args.self_check:
            return self.run_self_check()
        if not args.paths or not args.out:
            raise SystemExit("正式运行需要 --paths 与 --out（或使用 --self-check）")

        paths = load_local_paths(args.paths)
        out_dir = Path(args.out).expanduser().resolve()
        if args.eval_only:
            weight = Path(args.weight).expanduser().resolve() if args.weight else (out_dir / "model" / "model_best.pth")
            return self.evaluate_checkpoint(paths, weight, out_dir / "eval", condition=args.condition, gpu_id=args.gpu)

        resume_path = out_dir / "model" / "model_resume.pth"
        complete_path = out_dir / "completion.json"
        if complete_path.exists():
            done = json.loads(complete_path.read_text(encoding="utf-8"))
            if (done.get("status") != "completed" or done.get("experiment_id") != self.experiment_id
                    or done.get("config") != self.config or not (out_dir / "model/model_best.pth").is_file()
                    or not (out_dir / "eval/clean/confusion_matrices.npz").is_file()):
                raise RuntimeError(f"不能复用不匹配或不完整的结果: {out_dir}")
            print(f"[{self.experiment_id}] 已完成，跳过重复训练：{out_dir}", flush=True)
            return done
        if args.probe_batch and out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError("实测需要独立的空目录")
        if args.resume and not resume_path.is_file():
            raise ValueError(f"指定恢复，但缺少断点: {resume_path}")
        prior = out_dir / "run_config.json"
        if prior.is_file():
            previous = json.loads(prior.read_text(encoding="utf-8"))
            if previous.get("config") != self.config or previous.get("warmstart") != args.weight:
                raise ValueError(f"训练配置或初始化与原目录不符: {out_dir}")
        recorded = False
        if (out_dir / "epochs.csv").is_file():
            with (out_dir / "epochs.csv").open(encoding="utf-8", newline="") as stream:
                recorded = next(csv.DictReader(stream), None) is not None
        if not resume_path.is_file() and (recorded or (out_dir / "model/model_best.pth").exists()):
            raise RuntimeError(f"已有训练记录却缺少恢复权重，请保留目录并排查: {out_dir}")
        if args.epochs is not None and args.epochs < 1:
            raise ValueError("epochs 必须为正数")

        env_info = enforce_gpu0_environment(
            paths,
            gpu_id=args.gpu,
            seed=int(self.protocol.get("seed", 24549500)),
            require_dino=self.require_dino,
            require_sam2_cache=self.require_sam2_cache,
        )
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        out_dir.mkdir(parents=True, exist_ok=True)
        telemetry_dir = out_dir / "telemetry"
        telemetry_dir.mkdir(parents=True, exist_ok=True)

        _atomic_write_json(out_dir / "status.json", {
            "experiment_id": self.experiment_id,
            "status": "probing" if args.probe_batch else "running",
            "environment": env_info,
        })

        bsz = int(args.probe_batch or self.protocol.get("batch_size", 12))
        grad_accum = max(1, int(self.protocol.get("grad_accum_steps", 1)))
        env_info["batch_size"] = bsz
        env_info["grad_accum_steps"] = grad_accum

        train_ds, val_ds = self._build_datasets(paths, eval_only=False, condition="clean")
        assert train_ds is not None
        if prior.is_file() and (previous["scenes"] != train_ds.scene_tokens
                                or previous["train_frames"] != len(train_ds)):
            raise ValueError("原训练场景或帧数不匹配")
        _atomic_write_json(out_dir / "run_config.json", {
            "config": self.config, "environment": env_info, "paths": paths["_paths_file"],
            "scenes": train_ds.scene_tokens, "train_frames": len(train_ds),
            "warmstart": args.weight,
        })
        train_loader, val_loader = build_gpu0_dataloaders(
            train_ds,
            val_ds,
            batch_size=bsz,
            val_batch_size=int(self.protocol.get("val_batch_size", 2 if not self.pure_point_inference else 4)),
            mix_prob=float(self.protocol.get("mix_prob", 0.8)),
            mix_mode=str(self.protocol.get("mix_mode", "mix3d")),
            train_workers=int(self.protocol.get("workers", 12)),
            val_workers=int(self.protocol.get("val_workers", 8)),
            prefetch_factor=int(self.protocol.get("prefetch_factor", 4)),
            seed=int(self.protocol.get("seed", 24549500)),
        )

        model = self.model_builder(self.config, paths, False).to(device)
        if args.weight and not resume_path.is_file():
            warm = torch.load(Path(args.weight).expanduser().resolve(), map_location="cpu", weights_only=False)
            allowed_warm = tuple(self.config.get("allowed_warmstart_ids", ["S4_litept_sam2_vino_point_teacher_50ep"]))
            if warm.get("experiment_id") not in allowed_warm:
                raise ValueError(f"热启动权重 experiment_id={warm.get('experiment_id')} 不在允许列表 {allowed_warm}")
            load_backbone(model, warm)
            del warm

        plan_epochs, total_steps = training_budget(len(train_loader), grad_accum, self.protocol)
        target_updates = self.protocol.get("target_updates")
        run_epochs = min(plan_epochs, args.epochs or plan_epochs)
        optimizer, scheduler, group_audit = build_grouped_optimizer_and_scheduler(model, self.protocol, total_steps)
        use_amp = device.type == "cuda"
        use_bf16 = env_info["amp_dtype"] == "bfloat16"
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        scaler = torch.amp.GradScaler("cuda") if (use_amp and not use_bf16) else None
        clip_grad = float(self.protocol.get("clip_grad", 3.0))

        best_path = out_dir / "model" / "model_best.pth"
        start_epoch = 0
        attempts = 0
        updates = 0
        amp_skips = 0
        best_miou = -1.0
        best_epoch = 0

        if resume_path.is_file():
            saved = torch.load(resume_path, map_location="cpu", weights_only=False)
            if (saved.get("config") != self.config or saved.get("total_steps") != total_steps
                    or saved.get("train_scenes") != train_ds.scene_tokens or not best_path.is_file()):
                raise RuntimeError(f"续训配置、场景、预算或最佳权重不匹配: {resume_path}")
            restore_training_state(model, saved)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            if scaler is not None and saved.get("scaler"):
                scaler.load_state_dict(saved["scaler"])
            start_epoch = int(saved["epoch"])
            attempts = int(saved.get("attempts", 0))
            updates = int(saved.get("updates", 0))
            amp_skips = int(saved.get("amp_skips", 0))
            best_miou = float(saved.get("best_miou", -1.0))
            best_epoch = int(saved.get("best_epoch", 0))
            print(f"[{self.experiment_id}] 从第 {start_epoch} 轮恢复 (best={best_miou:.4f}% @ ep {best_epoch})", flush=True)

        epochs_csv = out_dir / "epochs.csv"
        slices_csv = telemetry_dir / "val_slices_epochs.csv"
        traj_jsonl = telemetry_dir / "trajectory.jsonl"
        first_jsonl = telemetry_dir / "first_updates.jsonl"
        probes_jsonl = telemetry_dir / "mechanism_probes.jsonl"

        epoch_cols = [
            "epoch", "updates", "amp_skips", "train_loss", "data_sec", "compute_sec",
            "val_sec", "val_loss", "origin_miou", "visible_miou", "invisible_miou",
            "rep_5cm_miou", "origin_macc", "origin_oa",
            "point_head_miou", "point_head_visible_miou", "point_head_invisible_miou",
            "w2r_points", "r2w_points", "vis_net_gain", "invis_net_gain",
            "best_miou", "best_epoch",
            "lr_main", "peak_gib", "peak_reserved_gib",
        ] + [f"iou_{c}" for c in CLASS_NAMES]
        slice_cols = ["epoch"] + [f"miou_{s}" for s in SLICE_NAMES]

        if not args.probe_batch and not epochs_csv.is_file():
            with epochs_csv.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(epoch_cols)
        if not args.probe_batch and not slices_csv.is_file():
            with slices_csv.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(slice_cols)

        first_audit_count = min(5, updates)
        scene_archive: Dict[str, Any] = {"scenes": np.array(val_ds.scene_tokens)}

        if start_epoch:
            with np.load(out_dir / "scene_confusion.npz", allow_pickle=False) as history:
                if history["scenes"].tolist() != val_ds.scene_tokens:
                    raise ValueError("续训验证场景不匹配")
                for i in range(1, start_epoch + 1):
                    key = f"epoch_{i:03d}"
                    scene_archive[key] = history[key]
            # An interrupted write may leave a row missing after the checkpoint is durable.
            for csv_path, row in ((epochs_csv, saved["epoch_row"]), (slices_csv, saved["slice_row"])):
                with csv_path.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.reader(stream))
                if len(rows) == start_epoch:
                    with csv_path.open("a", encoding="utf-8", newline="") as stream:
                        csv.writer(stream).writerow(row)
                elif len(rows) != start_epoch + 1 or int(rows[-1][0]) != start_epoch:
                    raise ValueError(f"断点和逐轮记录不一致: {csv_path}")
            del saved
        finished_epoch = start_epoch
        for epoch in range(start_epoch, run_epochs):
            if target_updates and updates >= total_steps:
                break
            train_ds.epoch.fill_(epoch)
            train_loader.sampler.generator.manual_seed(int(self.protocol["seed"]) + 503 + epoch)
            model.train()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            ep_t0 = time.perf_counter()
            data_sec = 0.0
            compute_sec = 0.0
            loss_sum = 0.0
            loss_cnt = 0
            opt_zeroed = False

            t_iter = time.perf_counter()
            for step_idx, batch in enumerate(CUDAPrefetcher(train_loader, device)):
                t_got = time.perf_counter()
                data_sec += t_got - t_iter
                if not opt_zeroed:
                    optimizer.zero_grad(set_to_none=True)
                    opt_zeroed = True

                with torch.autocast(device_type=device.type if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                    outputs = model(batch)
                    raw_loss = outputs["loss"]
                    chunk = min(grad_accum, len(train_loader) - (step_idx // grad_accum) * grad_accum)
                    scaled_loss = raw_loss / chunk

                if not bool(torch.isfinite(raw_loss.detach())):
                    raise RuntimeError(f"Epoch {epoch + 1} step {step_idx} 非有限损失：{raw_loss}")

                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                loss_sum += float(raw_loss.detach().item())
                loss_cnt += 1

                is_step_boundary = ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(train_loader))
                if is_step_boundary:
                    attempts += 1
                    step_lrs = [float(group["lr"]) for group in optimizer.param_groups]
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                        before_sc = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        stepped = before_sc <= scaler.get_scale()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad, error_if_nonfinite=True)
                        optimizer.step()
                        stepped = True

                    if stepped:
                        updates += 1
                        if updates <= total_steps:
                            scheduler.step()
                        if first_audit_count < 5:
                            first_audit_count += 1
                            with first_jsonl.open("a", encoding="utf-8") as fj:
                                fj.write(json.dumps({
                                    "update": updates,
                                    "loss": round(float(raw_loss.detach().item()), 5),
                                    "param_groups": group_audit if first_audit_count == 1 else None,
                                    "diagnostics": getattr(model, "last_diagnostics", {}),
                                }, ensure_ascii=False) + "\n")
                    else:
                        amp_skips += 1
                    opt_zeroed = False

                    if updates % 50 == 0 or args.probe_batch:
                        with traj_jsonl.open("a", encoding="utf-8") as tj:
                            tj.write(json.dumps({
                                "epoch": epoch + 1,
                                "updates": updates,
                                "loss": round(float(raw_loss.detach().item()), 5),
                                "lrs": step_lrs,
                            }, ensure_ascii=False) + "\n")

                compute_sec += time.perf_counter() - t_got
                t_iter = time.perf_counter()

                if (args.probe_batch and updates >= 3) or (target_updates and updates >= total_steps):
                    break

            # Fast Multi-Worker + GPU bincount Validation
            val_t0 = time.perf_counter()
            model.eval()
            evaluator = GPUBincountSliceEvaluator(num_scenes=len(val_ds.scene_tokens), device=device)
            with torch.inference_mode():
                for v_idx, vbatch in enumerate(CUDAPrefetcher(val_loader, device)):
                    with torch.autocast(device_type=device.type if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                        vout = model(vbatch)
                    evaluator.update(vbatch, vout)
                    if args.probe_batch and v_idx >= 1:
                        break

            val_report = evaluator.finalize()
            check_validation(val_report, probe=bool(args.probe_batch))
            if args.probe_batch and updates < 3:
                raise RuntimeError("实测未完成 3 次更新")
            val_sec = time.perf_counter() - val_t0
            peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0

            reserved_gib = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
            if args.probe_batch:
                probe_res = {
                    "experiment_id": self.experiment_id,
                    "status": "probe_passed",
                    "updates": updates,
                    "origin_miou": val_report["origin_miou"],
                    "peak_gib": peak_gib, "peak_reserved_gib": reserved_gib,
                }
                _atomic_write_json(out_dir / "status.json", probe_res)
                return probe_res

            cur_miou = float(val_report["origin_miou"])
            scene_conf = val_report.pop("scene_confusion")
            for _mat_k in (
                "overall_confusion",
                "visible_confusion",
                "invisible_confusion",
                "point_head_overall_confusion",
                "point_head_visible_confusion",
                "point_head_invisible_confusion",
            ):
                val_report.pop(_mat_k, None)
            scene_archive[f"epoch_{epoch + 1:03d}"] = scene_conf
            temp_archive = out_dir / f"scene_confusion.{os.getpid()}.tmp.npz"
            np.savez_compressed(temp_archive, **scene_archive)
            _atomic_replace(temp_archive, out_dir / "scene_confusion.npz")

            # Strictly `>` preserves earlier epoch on exact ties
            if cur_miou > best_miou:
                best_miou = cur_miou
                best_epoch = epoch + 1
                # Save inference-clean state_dict (models with training-only teachers filter them in state_dict()!)
                _atomic_save_torch(best_path, {
                    "experiment_id": self.experiment_id,
                    "epoch": best_epoch,
                    "origin_miou": best_miou,
                    "state_dict": model.state_dict(),
                    "protocol": self.protocol,
                })

            tr_all = val_report.get("transitions", {}).get("overall", {})
            uc_rep = val_report.get("unified_coverage", {})
            ep_row = {
                "epoch": epoch + 1,
                "updates": updates,
                "amp_skips": amp_skips,
                "train_loss": round(loss_sum / max(loss_cnt, 1), 6),
                "data_sec": round(data_sec, 2),
                "compute_sec": round(compute_sec, 2),
                "val_sec": round(val_sec, 2),
                "val_loss": val_report["val_loss"],
                "origin_miou": cur_miou,
                "visible_miou": val_report.get("visible_miou", ""),
                "invisible_miou": val_report.get("invisible_miou", ""),
                "rep_5cm_miou": val_report["rep_5cm_miou"],
                "origin_macc": val_report["origin_macc"],
                "origin_oa": val_report["origin_oa"],
                "point_head_miou": val_report.get("point_head_origin_miou", ""),
                "point_head_visible_miou": val_report.get("point_head_visible_miou", ""),
                "point_head_invisible_miou": val_report.get("point_head_invisible_miou", ""),
                "w2r_points": tr_all.get("wrong_to_right", ""),
                "r2w_points": tr_all.get("right_to_wrong", ""),
                "vis_net_gain": uc_rep.get("visible_points", {}).get("net_gain_points", ""),
                "invis_net_gain": uc_rep.get("invisible_points", {}).get("net_gain_points", ""),
                "best_miou": best_miou,
                "best_epoch": best_epoch,
                "lr_main": round(step_lrs[0], 10),
                "peak_gib": peak_gib, "peak_reserved_gib": reserved_gib,
            }
            for cname in CLASS_NAMES:
                ep_row[f"iou_{cname}"] = val_report["per_class"][cname]["iou_pct"]

            sl_row = {"epoch": epoch + 1}
            for sname in SLICE_NAMES:
                sl_row[f"miou_{sname}"] = val_report["slices"][sname]["miou_pct"]
            epoch_row = [ep_row.get(col, "") for col in epoch_cols]
            slice_row = [sl_row.get(col, "") for col in slice_cols]
            finished_epoch = epoch + 1
            _atomic_save_torch(resume_path, {
                "experiment_id": self.experiment_id, "config": self.config, "total_steps": total_steps,
                "train_scenes": train_ds.scene_tokens, "epoch": finished_epoch,
                "attempts": attempts, "updates": updates, "amp_skips": amp_skips,
                "best_miou": best_miou, "best_epoch": best_epoch,
                "epoch_row": epoch_row, "slice_row": slice_row,
                **save_training_state(model),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
            })
            for csv_path, row in ((epochs_csv, epoch_row), (slices_csv, slice_row)):
                with csv_path.open("a", encoding="utf-8", newline="") as stream:
                    csv.writer(stream).writerow(row)
            _atomic_write_json(out_dir / "status.json", {
                "status": "running", "epoch": finished_epoch, "updates": updates,
                "best_miou": best_miou, "peak_gib": peak_gib, "peak_reserved_gib": reserved_gib,
                "environment": env_info,
            })

            if (epoch + 1) in (1, 5, 10, 15, 20, 30, 40, 50) or (epoch + 1 == run_epochs):
                with probes_jsonl.open("a", encoding="utf-8") as pj:
                    pj.write(json.dumps({
                        "epoch": epoch + 1,
                        "origin_miou": cur_miou,
                        "unified_coverage": val_report.get("unified_coverage", {}),
                        "diagnostics": getattr(model, "last_diagnostics", {}),
                        "transitions": val_report.get("transitions", {}).get("by_slice", {}),
                    }, ensure_ascii=False) + "\n")

            vis_m = val_report.get("visible_miou", 0.0)
            invis_m = val_report.get("invisible_miou", 0.0)
            io_pct = 100.0 * data_sec / max(data_sec + compute_sec, 1e-6)
            print(
                f"[{self.experiment_id}] Ep {epoch + 1:02d}/{run_epochs} "
                f"loss={ep_row['train_loss']:.4f} all={cur_miou:.4f}% "
                f"(有图={vis_m:.2f}% 无图={invis_m:.2f}% best={best_miou:.4f}%@{best_epoch}) "
                f"data={data_sec:.1f}s({io_pct:.1f}%) comp={compute_sec:.1f}s val={val_sec:.1f}s "
                f"alloc={peak_gib:.2f}GiB reserved={reserved_gib:.2f}GiB",
                flush=True,
            )

        if finished_epoch < plan_epochs or (target_updates and updates != total_steps):
            partial = {"status": "incomplete", "epochs_completed": finished_epoch, "total_updates": updates}
            _atomic_write_json(out_dir / "status.json", partial)
            if target_updates and run_epochs == plan_epochs:
                raise RuntimeError(f"未达到固定更新数: {updates}/{total_steps}")
            return partial
        if not updates or not best_path.is_file():
            raise RuntimeError("没有成功更新或缺少最佳权重")
        # Release persistent training workers and GPU allocations before building the final evaluator.
        del train_loader, val_loader, train_ds, val_ds, optimizer, scheduler, model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        final_eval = self.evaluate_checkpoint(paths, best_path, out_dir / "eval", condition="clean", gpu_id=args.gpu)
        completion = {
            "experiment_id": self.experiment_id,
            "status": "completed",
            "epochs_completed": finished_epoch,
            "config": self.config,
            "total_updates": updates,
            "best_epoch": best_epoch,
            "best_val_origin_miou": best_miou,
            "best_weight": str(best_path),
            "final_clean_tta1_miou": final_eval["metrics"]["origin_miou"],
        }
        _atomic_write_json(out_dir / "summary.json", {**completion, "final_eval": final_eval})
        _atomic_write_json(out_dir / "status.json", {"status": "completed", "best_miou": best_miou})
        _atomic_write_json(out_dir / "completion.json", completion)
        if resume_path.is_file() and best_path.is_file():
            resume_path.unlink()
        return completion
