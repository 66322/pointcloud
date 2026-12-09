"""Load and apply the pinned author AnchorUp with DITR's 2× token geometry."""
from importlib import import_module
from pathlib import Path
import sys

import torch

from .camera_layout import require_finite_visual
from .common import git_state, sha256


ANCHORUP_COMMIT = "8e899109dab1d6f09577b9c81923a34eac4633f2"
ANCHORUP_WEIGHT_SHA256 = "5f0deb4d14bab3088bde642c8649eb2a36b92e6d0d346d2ee4f5d1375441805c"
ANCHORUP_CONFIG = dict(name="anchorup", dim=128, heads_attn=4, heads_rope=4, kernel_size=9,
                       use_encoder=True, img_layers=2, rope_base=100., base_mode="bilinear")


def anchorup_resources(resources, *, initialize):
    repo = Path(resources["anchorup_repo"]).resolve(strict=True)
    if resources["anchorup_commit"] != ANCHORUP_COMMIT or git_state(repo) != {"sha": ANCHORUP_COMMIT, "dirty": ""}:
        raise ValueError("AnchorUp requires the clean registered author source")
    source = repo / "src/model/anchorup.py"
    if not source.is_file() or source.resolve() != source:
        raise ValueError("AnchorUp source does not match the registered module path")
    checkpoint = None
    if initialize:
        weight = Path(resources["anchorup_weight"]).resolve(strict=True)
        if sha256(weight) != ANCHORUP_WEIGHT_SHA256:
            raise ValueError("AnchorUp weight differs from the registered bilinear d128 25k release")
        checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
        if checkpoint.get("checkpoint_format_version") != 2 or checkpoint.get("model_config") != ANCHORUP_CONFIG:
            raise ValueError("AnchorUp checkpoint does not match the registered author configuration")
    return repo, checkpoint


def load_anchorup(resources, *, initialize):
    repo, checkpoint = anchorup_resources(resources, initialize=initialize)
    # The author uses absolute src imports; refuse to mix two installed copies.
    existing = sys.modules.get("src")
    if existing is not None and [Path(p).resolve() for p in getattr(existing, "__path__", ())] != [repo / "src"]:
        raise ImportError("Another src package is loaded; use the isolated AnchorUp environment")
    sys.path.insert(0, str(repo))
    try:
        implementation = import_module("src.model.anchorup")
    except (ImportError, OSError) as error:
        raise RuntimeError("AnchorUp requires the pinned source with a compatible NATTEN installation") from error
    finally:
        sys.path.pop(0)
    if Path(implementation.__file__).resolve() != repo / "src/model/anchorup.py":
        raise ValueError("Imported AnchorUp is outside the registered checkout")
    model = implementation.AnchorUp(**ANCHORUP_CONFIG)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.requires_grad_(False).eval()


def anchorup_grid(model, features, rgb):
    if (rgb.ndim != 4 or rgb.shape[:2] != (len(features), 3) or features.shape[1] % ANCHORUP_CONFIG["heads_attn"]
            or rgb.shape[-2:] != tuple(pixels * 14 for pixels in features.shape[-2:])):
        raise ValueError("AnchorUp expects aligned normalized RGB and the DINOv2 patch-14 grid")
    size = tuple(pixels * 2 for pixels in features.shape[-2:])
    if min(size) < 2 * ANCHORUP_CONFIG["kernel_size"]:
        raise ValueError("AnchorUp's dilated neighborhood does not fit the restored grid")
    with torch.no_grad(), torch.autocast(device_type=features.device.type, enabled=False):
        outputs = [model(require_finite_visual(image[None].float(), "RGB pixels"),
                         require_finite_visual(value[None].float(), "DINOv2 features"), size)
                   for image, value in zip(rgb, features, strict=True)]
    output = torch.cat(outputs).to(features.dtype)
    if output.shape != (*features.shape[:2], *size):
        raise ValueError("Author AnchorUp changed channels or returned an unexpected spatial grid")
    return require_finite_visual(output, "AnchorUp output")
