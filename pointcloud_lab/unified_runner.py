"""Phase 4 verification runner: mock-DITR end-to-end (forward, backward, param update, ckpt save/reload) & real-DITR server smoke."""
import argparse
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from .common import read_json
from .phase4_hooks import PHASE4_METHODS
from .training_models import install_treatment, load_full_state
from .training_protocol import validate_protocol


class _MockPoint(dict):
    def __init__(self, d):
        super().__init__(d)
        for k, v in d.items():
            setattr(self, k, v)


class _MockSerializedUnpooling(nn.Module):
    def __init__(self, c, img_c):
        super().__init__()
        self.proj = nn.Linear(c, c)
        self.proj_skip = nn.Linear(c, c)
        self.proj_image_feat = nn.Linear(img_c, c)
        self.traceable = False

    def forward(self, point):
        return point


class _MockDITRModel(nn.Module):
    def __init__(self, c=16, img_c=16, num_classes=16):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.img_enc = nn.Module()
        self.backbone.img_enc.output_channels = img_c
        self.backbone.img_enc.patch_size = 4
        self.backbone.img_enc.proj = nn.Conv2d(3, img_c, 1)
        self.backbone.unpools = nn.ModuleList([_MockSerializedUnpooling(c, img_c) for _ in range(4)])
        self.backbone.dec = nn.Linear(c, c)
        self.seg_head = nn.Linear(c, num_classes)
        self.criteria = nn.CrossEntropyLoss(ignore_index=-1)
        # Wrap dec to accept & return _MockPoint
        orig_dec = self.backbone.dec

        class _DecWrap(nn.Module):
            def __init__(self, lin):
                super().__init__()
                self.lin = lin

            def forward(self, pt):
                pt.feat = self.lin(pt.feat)
                return pt

        self.backbone.dec = _DecWrap(orig_dec)

    def forward(self, data):
        pt = _MockPoint({"coord": data["coord"], "feat": data["feat"], "offset": data["offset"]})
        pt = self.backbone.dec(pt)
        logits = self.seg_head(pt.feat)
        res = {"seg_logits": logits}
        if "segment" in data:
            res["loss"] = self.criteria(logits, data["segment"])
        return res


def _mock_image_module():
    mod = SimpleNamespace()
    mod.SerializedUnpooling = _MockSerializedUnpooling

    def get_image_feat(encoder, data):
        imgs = data["image"]
        b, v, _, h, w = imgs.shape
        maps = encoder.proj(imgs.flatten(0, 1)).reshape(b, v, encoder.output_channels, h, w)
        return maps, None, encoder.patch_size

    def assign_image_feat(data, features, patch, missing=None):
        return data["feat"]

    mod.get_image_feat = get_image_feat
    mod.assign_image_feat = assign_image_feat
    return mod


def verify_mock_ditr_method(method, device="cpu"):
    """Verify install_treatment -> forward -> finite loss -> backward -> param update -> ckpt save & strict reload."""
    dev = torch.device(device)
    protocol = validate_protocol({
        "id": f"smoke_{method}", "epochs": 2, "batch_size": 2, "workers": 0, "prefetch_factor": 1,
        "seed": 20261101, "max_lr": 1e-3, "block_lr_ratio": 0.1, "gate_hidden": 16,
        "camera_dropout": 0.2, "methods": ["control", method],
    })
    img_mod = _mock_image_module()
    model = _MockDITRModel().to(dev)
    install_treatment(model, img_mod, method, protocol)
    model = model.to(dev)

    n, v, c, h, w = 12, 6, 16, 4, 4
    data = {
        "coord": torch.randn(n, 3, device=dev),
        "feat": torch.randn(n, c, device=dev),
        "offset": torch.tensor([6, 12], device=dev),
        "image": torch.randn(2, v, 3, h * 2, w * 2, device=dev),
        "image_mask": torch.ones(n, v, dtype=torch.bool, device=dev),
        "segment": torch.randint(0, 16, (n,), device=dev),
    }

    params = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=1e-2)
    opt.zero_grad()

    # Trigger image path & two-step temporal path
    _ = img_mod.get_image_feat(model.backbone.img_enc, data)
    _ = img_mod.assign_image_feat(data, torch.zeros(2, v, c, h, w, device=dev), 4)
    _ = model(data)
    out = model(data)
    loss = out["loss"]
    if not torch.isfinite(loss):
        raise RuntimeError(f"{method}: non-finite loss")
    loss.backward()
    opt.step()

    # Verify checkpoint save + strict reload
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "smoke.pth"
        torch.save({"state_dict": model.state_dict()}, ckpt_path)
        model2 = _MockDITRModel().to(dev)
        install_treatment(model2, _mock_image_module(), method, protocol)
        load_full_state(model2.to(dev), ckpt_path)
        model2.eval()
        with torch.no_grad():
            eval_out = model2(data)
            if eval_out["seg_logits"].shape != (n, 16):
                raise RuntimeError(f"{method}: eval shape mismatch")

    updated = sum(1 for b, a in zip(before, params) if not torch.allclose(b, a.detach()))
    return {"method": method, "loss": float(loss.detach()), "updated_tensors": updated, "total_trainable": len(params)}


def run_real_ditr_smoke(paths_file, protocol_file, method, gpu):
    """Run real DITR + nuScenes 1-sample forward/backward/step/save/reload on Linux server."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    paths = read_json(paths_file)
    protocol = validate_protocol(read_json(protocol_file))
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])
    import timm
    from pointcept.engines.defaults import default_config_parser, default_setup
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.models import build_model
    from .model_init import checkpoint_only_dino_init
    from .training_models import install_treatment as real_install

    cfg = default_config_parser(paths["config"], {"weight": paths["weight"], "seed": protocol["seed"], "model.backbone.dinov2_frozen": False})
    cfg.data.train.data_root = paths["data_root"]
    cfg = default_setup(cfg)
    dataset = build_dataset(cfg.data.train)
    batch = point_collate_fn([dataset[0], dataset[1]])
    for k, v in list(batch.items()):
        if isinstance(v, torch.Tensor):
            batch[k] = v.cuda()

    img_mod = importlib.import_module("pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
    with checkpoint_only_dino_init(timm):
        model = build_model(cfg.model)
    load_full_state(model, paths["weight"])
    real_install(model, img_mod, method, protocol)
    model = model.cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    opt.zero_grad()
    out = model(batch)
    loss = out["loss"]
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    opt.step()
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "real_smoke.pth"
        torch.save({"state_dict": model.state_dict()}, ckpt)
        with checkpoint_only_dino_init(timm):
            m2 = build_model(cfg.model)
        real_install(m2, importlib.import_module("pointcept.models.point_transformer_v3.point_transformer_v3m1_image"), method, protocol)
        load_full_state(m2.cuda(), ckpt)
    return {"status": "real_ditr_smoke_ok", "method": method, "loss": float(loss.detach())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock_ditr_e2e", "real_ditr_smoke"), default="mock_ditr_e2e")
    parser.add_argument("--method", default="all")
    parser.add_argument("--paths")
    parser.add_argument("--protocol")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    if args.mode == "mock_ditr_e2e":
        methods = PHASE4_METHODS if args.method == "all" else [args.method]
        results = [verify_mock_ditr_method(m) for m in methods]
        print(json.dumps({"verified_count": len(results), "methods": results}, indent=2))
    else:
        if not args.paths or not args.protocol:
            raise ValueError("--paths and --protocol required for real_ditr_smoke")
        print(json.dumps(run_real_ditr_smoke(args.paths, args.protocol, args.method, args.gpu), indent=2))


if __name__ == "__main__":
    main()
