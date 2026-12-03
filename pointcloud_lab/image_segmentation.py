"""Independent 2D segmentation with frozen DINOv2-S/14 and native pixel masks."""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .common import fresh_dir, read_json, sha256, timestamp, write_json
from .metrics import CLASS_NAMES, confusion, scores


SEED, SIZE, IGNORE = 20261101, 224, 255
METHODS = ("pixel_prior", "dino_linear")


def manifest_rows(manifest, root):
    if manifest.get("annotation") != "native_dense" or tuple(manifest.get("classes", ())) != CLASS_NAMES:
        raise ValueError("Expected native 2D masks registered in the project 16-class order")
    seen_ids, seen_paths, seen_scenes = set(), set(), set()
    result = {}
    for split in ("train", "val"):
        rows = manifest[split]
        if not rows:
            raise ValueError(f"{split} must be nonempty")
        scenes = {row["scene"] for row in rows}
        if not all(isinstance(scene, str) and scene for scene in scenes) or scenes & seen_scenes:
            raise ValueError("2D training and validation must use disjoint nonempty scene identities")
        result[split] = []
        for row in rows:
            image, mask = (Path(row[key]) for key in ("image", "mask"))
            if image.is_absolute() or mask.is_absolute():
                raise ValueError("2D manifest paths must be relative to the data directory")
            image, mask = (root / image).resolve(strict=True), (root / mask).resolve(strict=True)
            if not (image.is_relative_to(root) and mask.is_relative_to(root) and image.is_file() and mask.is_file()):
                raise ValueError("2D manifest paths must stay within the data directory")
            sample = row["id"]
            if not isinstance(sample, str) or not sample or sample in seen_ids or image == mask or {image, mask} & seen_paths:
                raise ValueError("2D manifest repeats a sample, image, or mask")
            seen_ids.add(sample)
            seen_paths.update((image, mask))
            result[split].append((image, mask))
        seen_scenes.update(scenes)
    return result


class PixelDataset(Dataset):
    def __init__(self, rows, *, training):
        self.rows, self.training = rows, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        rgb, mask = self.rows[index]
        with Image.open(rgb) as photo, Image.open(mask) as label:
            if label.size != photo.size or label.format != "PNG" or label.mode not in {"P", "L"}:
                raise ValueError("Native pixel mask must be an aligned indexed or grayscale PNG")
            target = np.array(label)
            if not np.all((target < len(CLASS_NAMES)) | (target == IGNORE)) or not np.any(target != IGNORE):
                raise ValueError("Pixel target must contain semantic IDs 0–15 or ignore 255, with labeled support")
            if self.training:
                target = np.array(label.resize((SIZE, SIZE), Image.Resampling.NEAREST))
                if not np.any(target != IGNORE):
                    raise ValueError("Pixel target lost all labeled support under training resize")
            image = np.array(photo.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        image = torch.from_numpy(image).permute(2, 0, 1).float().div_(255)
        mean = image.new_tensor([.485, .456, .406])[:, None, None]
        std = image.new_tensor([.229, .224, .225])[:, None, None]
        return (image - mean) / std, torch.from_numpy(target).long()


class RGBSegmentor(nn.Module):
    def __init__(self, encoder, channels, method):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval() if encoder is not None else None
        self.method = method
        if method == "dino_linear":
            self.head = nn.Conv2d(channels, len(CLASS_NAMES), 1)
        else:
            self.head = nn.ParameterDict({"bias": nn.Parameter(torch.zeros(len(CLASS_NAMES)))})

    def forward(self, image, output_size):
        if self.method == "pixel_prior":
            return self.head["bias"][None, :, None, None].expand(len(image), -1, *output_size)
        self.encoder.eval()
        with torch.no_grad():
            features, _ = self.encoder(image)
        return F.interpolate(self.head(features), size=output_size, mode="bilinear", align_corners=False)


@torch.inference_mode()
def evaluate_pixels(model, loader, device):
    model.eval()
    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    images = 0
    for rgb, target in loader:
        pred = model(rgb.to(device), tuple(target.shape[-2:])).argmax(1).cpu().numpy()
        labels = target.numpy()
        cm += confusion(pred.reshape(-1), np.where(labels == IGNORE, -1, labels).reshape(-1))
        images += len(rgb)
    if not cm.sum():
        raise ValueError("No labeled pixels available for validation")
    return {**scores(cm), "images": images, "valid_pixels": int(cm.sum()), "confusion": cm.tolist()}


def execute(args, rows, output, *, device="cuda"):
    from .official_upsamplers import DinoV2Small

    resources = read_json(args.paths)
    weight = Path(resources["dinov2_s14_weight"]).resolve(strict=True) if args.method == "dino_linear" else None
    torch.manual_seed(SEED)
    using_cuda = torch.device(device).type == "cuda"
    if using_cuda and torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one explicitly selected physical GPU")
    model = RGBSegmentor(DinoV2Small(weight, initialize=True) if weight else None,
                         DinoV2Small.output_channels, args.method).to(device)
    identity = {"method": args.method, "manifest_sha256": sha256(args.manifest),
                "encoder_sha256": sha256(weight) if weight else None, "seed": SEED, "pixels": SIZE}
    if args.mode == "train":
        generator = torch.Generator().manual_seed(SEED)
        dataset = PixelDataset(rows["train"], training=True)
        loader = DataLoader(dataset, args.batch, shuffle=True, generator=generator, num_workers=args.workers,
                            pin_memory=using_cuda)
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=.001, weight_decay=.01)
        protocol = {"epochs": args.epochs, "batch_size": args.batch, "workers": args.workers}
        resume_path = output / "head_resume.pth"
        start_epoch = steps = 0
        if args.resume:
            state = torch.load(resume_path, map_location="cpu", weights_only=True)
            if state["identity"] != identity or state["protocol"] != protocol:
                raise ValueError("Resume requires the original 2D dataset, initialization, and training protocol")
            model.head.load_state_dict(state["head"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            generator.set_state(state["sampler_rng"])
            start_epoch, steps = state["epoch"], state["steps"]
        model.train()
        for epoch in range(start_epoch, args.epochs):
            for rgb, target in loader:
                target = target.to(device, non_blocking=using_cuda)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(rgb.to(device, non_blocking=using_cuda), (SIZE, SIZE)), target, ignore_index=IGNORE)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite 2D segmentation loss")
                loss.backward()
                optimizer.step()
                steps += 1
            save = output / "head_resume.pth.tmp"
            torch.save({"head": model.head.state_dict(), "optimizer": optimizer.state_dict(),
                        "sampler_rng": generator.get_state(), "identity": identity, "protocol": protocol,
                        "epoch": epoch + 1, "steps": steps}, save)
            os.replace(save, resume_path)
        temp = output / "head_last.pth.tmp"
        torch.save({"head": model.head.state_dict(), "identity": identity, "epochs": args.epochs,
                    "batch_size": args.batch, "steps": steps}, temp)
        os.replace(temp, output / "head_last.pth")
    else:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("2D checkpoint differs from the registered method, labels, or encoder weight")
        model.head.load_state_dict(checkpoint["head"], strict=True)
        steps = checkpoint["steps"]
    loader = DataLoader(PixelDataset(rows["val"], training=False), 1, num_workers=args.workers, pin_memory=using_cuda)
    return {**evaluate_pixels(model, loader, device), "identity": identity, "optimizer_updates": steps,
            "physical_gpu": args.gpu, "peak_allocated_bytes": torch.cuda.max_memory_allocated() if using_cuda else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.json"))
    parser.add_argument("--gpu", choices=("0", "1"))
    parser.add_argument("--after", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume training from this run's last complete epoch")
    args = parser.parse_args()
    if args.resume and args.mode != "train":
        parser.error("Only image training can be resumed")
    if args.batch < 1 or args.epochs < 1 or args.workers < 0:
        parser.error("Positive batch and epochs and nonnegative workers are required")
    rows = manifest_rows(read_json(args.manifest), args.data_root.resolve(strict=True))
    if args.preview:
        print({key: len(split) for key, split in rows.items()})
        return
    if not (args.out and args.after and args.gpu) or (args.mode == "evaluate" and args.checkpoint is None):
        parser.error("Execution needs --out, --after, --gpu, and evaluation needs --checkpoint")

    from .campaign import controller_lock, gpu_idle, project_gpu_lock, validate_server_output, wait_for_prior

    validate_server_output(args.out)
    validate_server_output(args.after)
    if args.out.resolve().is_relative_to(args.after.resolve(strict=True)):
        parser.error("Output must be separate from the previous batch")
    output = args.out.resolve(strict=True) if args.resume else fresh_dir(args.out)
    with controller_lock(output):
        if args.resume and (not (output / "head_resume.pth").is_file()
                            or read_json(output / "status.json").get("status") == "completed"):
            raise ValueError("Expected a native 2D interrupted run with an epoch checkpoint")
        try:
            wait_for_prior(args.after.resolve(), output)
            with project_gpu_lock(output):
                if not gpu_idle(args.gpu):
                    raise RuntimeError(f"Physical GPU {args.gpu} is occupied")
                os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
                write_json(output / "status.json", {"status": "running", "started_at": timestamp()})
                write_json(output / "summary.json", execute(args, rows, output))
                write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
        except BaseException as error:
            write_json(output / "status.json", {"status": "failed", "ended_at": timestamp(), "error": str(error)})
            raise


if __name__ == "__main__":
    main()
