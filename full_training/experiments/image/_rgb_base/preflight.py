"""Offline RGB/DINOv2 preflight used before any full training run.

This command intentionally builds the exact timm model named by the RGB protocol.
It does not train, read nuScenes frames, or download weights.  A missing cache or a
model-name/cache mismatch fails here instead of after hours of DataLoader startup.
"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import paths as pathmod  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True, help="服务器 paths.local.json")
    parser.add_argument("--config", default=str(pathmod.PROTOCOL_CONFIG))
    parser.add_argument("--gpu", choices=("cpu", "0", "1"), default="cpu",
                        help="默认只建网；指定 GPU 时额外做一张 dummy 前向")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(config)
    paths = pathmod.load(args.paths)
    offline = pathmod.configure_offline_environment(paths)
    # Set the visibility mask before importing/constructing the model.  This
    # keeps ``--gpu 1`` tied to the requested physical card even when a future
    # timm version probes CUDA during import or model construction.
    if args.gpu != "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    # Import timm only after HF variables are fixed and offline mode is explicit.
    import timm

    from model import FrozenDino

    encoder = FrozenDino().eval()
    model = encoder.vit
    trainable = [name for name, value in model.named_parameters() if value.requires_grad]
    if trainable:
        raise SystemExit(f"DINO 编码器未冻结：{trainable[:4]}")
    if model.training:
        raise SystemExit("DINO 编码器未处于 eval()")
    channels = int(getattr(model, "embed_dim", getattr(model, "num_features", -1)))
    patch = getattr(getattr(model, "patch_embed", None), "patch_size", None)
    if isinstance(patch, (tuple, list)):
        patch = patch[0] if len(set(patch)) == 1 else list(patch)
    if channels != pathmod.DINO_CHANNELS or patch != pathmod.PATCH:
        raise SystemExit(
            f"DINOv2 结构不符合 RGB 协议：name={pathmod.DINO_NAME} "
            f"channels={channels} patch={patch}，期望 {pathmod.DINO_CHANNELS}/{pathmod.PATCH}")

    result = {
        "status": "passed", "model": pathmod.DINO_NAME,
        "channels": channels, "patch": patch,
        "input_hw": list(pathmod.INPUT_HW), "grid": list(pathmod.GRID),
        "num_prefix_tokens": int(getattr(model, "num_prefix_tokens", -1)),
        "trainable_parameters": 0,
        "parameter_elements": int(sum(value.numel() for value in model.parameters())),
        "weight_fingerprint": encoder.fingerprint(),
        "hf": offline, "timm": getattr(timm, "__version__", None),
        "config": str(Path(args.config).resolve()),
        "protocol_seed": values["seed"],
    }
    if args.gpu != "cpu":
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("指定了 GPU，但 CUDA 不可用")
        encoder.cuda()
        dummy = torch.zeros((1, 3, *pathmod.INPUT_HW), device="cuda")
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            features = encoder(dummy)
        expected = (1, pathmod.DINO_CHANNELS, *pathmod.GRID)
        if tuple(features.shape) != expected or not torch.isfinite(features).all():
            raise SystemExit(f"DINO 输出形状异常或非有限：{tuple(features.shape)}，期望 {expected}")
        result["dummy_tokens"] = list(features.flatten(2).transpose(1, 2).shape)
        result["extractor"] = encoder.extractor
        result["gpu"] = args.gpu
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
