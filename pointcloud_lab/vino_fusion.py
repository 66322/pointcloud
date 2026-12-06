"""Native Volt/Pointcept probe with an optional realtime RGB feature residual."""
from hashlib import blake2b
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import load_infos, resolve_raw
from .eval_conditions import RING
from .proposal_data import camera_geometry


DINO_MODEL = "vit_small_patch14_dinov2.lvd142m"
SIZE = 224
POINT_VISUAL = ("lab_uv", "lab_visible")
FRAME_VISUAL = "lab_rgb"


def load_visual_encoder(path):
    import timm
    from timm.models import load_checkpoint

    # Keep the released positional embedding grid for strict loading.
    encoder = timm.create_model(DINO_MODEL, pretrained=False, num_classes=0, dynamic_img_size=True)
    load_checkpoint(encoder, str(path), use_ema=False, strict=True)
    return encoder


def strict_author_backbone(backbone, path):
    weights = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    if weights and all(name.startswith("module.") for name in weights):
        weights = {name.removeprefix("module."): value for name, value in weights.items()}
    backbone.load_state_dict(weights, strict=True)


class OnlineVisualResidual(nn.Module):
    def __init__(self, encoder, width):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.project = nn.Linear(encoder.num_features, width, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, points, data):
        rgb, uv, visible = (data[name] for name in (FRAME_VISUAL, *POINT_VISUAL))
        if (rgb.ndim != 5 or rgb.shape[1] != len(RING) or uv.shape != (*visible.shape, 2)
                or visible.shape != (len(points), len(RING)) or len(data["offset"]) != len(rgb)):
            raise ValueError("VINO RGB inputs must follow the native fragment and frame order")
        offsets = [0, *data["offset"].tolist()]
        if offsets[-1] != len(points) or any(b <= a for a, b in zip(offsets, offsets[1:])):
            raise ValueError("Invalid VINO RGB source-frame offsets")
        visits = [(b, c, torch.where(visible[a:end, c])[0] + a)
                  for b, (a, end) in enumerate(zip(offsets, offsets[1:])) for c in range(rgb.shape[1])]
        visits = [(b, c, rows) for b, c, rows in visits if len(rows)]
        if not visits:
            # Keep the residual in the training graph even on zero-camera batches.
            return points + self.project.weight.sum().to(points.dtype) * 0.
        active = torch.stack([rgb[b, c] for b, c, _ in visits]).float().div(255.)
        mean = active.new_tensor([.485, .456, .406])[None, :, None, None]
        std = active.new_tensor([.229, .224, .225])[None, :, None, None]
        self.encoder.eval()
        with torch.no_grad():
            tokens = torch.cat([self.encoder.forward_features((rgb_chunk - mean) / std)
                                [:, self.encoder.num_prefix_tokens:] for rgb_chunk in active.split(len(RING))])
        side = SIZE // 14
        maps = tokens.transpose(1, 2).reshape(len(visits), self.encoder.num_features, side, side)
        total = points.new_zeros((len(points), self.encoder.num_features), dtype=torch.float32)
        count = points.new_zeros((len(points), 1), dtype=torch.float32)
        for grid, (_, camera, rows) in zip(maps, visits, strict=True):
            query = ((uv[rows, camera].float() + .5) * (2. / SIZE) - 1.).view(1, 1, -1, 2)
            values = F.grid_sample(grid[None].float(), query, align_corners=False, padding_mode="border")
            total.index_add_(0, rows, values[0, :, 0].T)
            count.index_add_(0, rows, count.new_ones((len(rows), 1)))
        return points + self.project(total / count.clamp_min(1.)).to(points.dtype)


def use_views(condition, token):
    if condition == "mixed":
        byte = blake2b(f"20261101:{token}".encode(), digest_size=1).digest()[0]
        condition = "none" if byte < 64 else "only_front" if byte < 128 else "clean"
    return {"clean": RING, "only_front": ("CAM_FRONT",), "none": ()}[condition]


def add_rgb_projection(native, cameras, camera_root, condition):
    from PIL import Image

    xyz = native["coord"]
    uv = np.zeros((len(xyz), len(RING), 2), dtype=np.float32)
    valid = np.zeros((len(xyz), len(RING)), dtype=bool)
    images = np.zeros((1, len(RING), 3, SIZE, SIZE), dtype=np.uint8)
    for name in use_views(condition, str(native["name"])):
        camera = cameras[name]
        slot = RING.index(name)
        with Image.open(resolve_raw(camera_root, camera["data_path"])) as source:
            width, height = source.size
            geometry = camera_geometry(xyz, {name: camera}, (height, width), "clean")
            uv[:, slot] = ((geometry["image_coord"][:, 0] + .5)
                           * np.array([SIZE / width, SIZE / height], dtype=np.float32) - .5)
            valid[:, slot] = geometry["image_mask"][:, 0]
            images[0, slot] = np.asarray(source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)).transpose(2, 0, 1)
    indexed = native.setdefault("index_valid_keys", ["coord", "color", "normal", "superpoint",
                                                     "strength", "segment", "instance"])
    native["index_valid_keys"] = list(dict.fromkeys([*indexed, *POINT_VISUAL]))
    # Pointcept's ToTensor upcasts NumPy integers to int64.
    native.update(lab_uv=uv, lab_visible=valid, lab_rgb=torch.from_numpy(images))
    return native


def configure_project_probe(cfg, *, data_root, output, point_weights, rgb_weights,
                            camera_root, train_info, val_info, eval_views, checkpoint=None,
                            freeze_backbone=True):
    """Edit only the independent project probe; keep the published transform order."""
    cfg.seed, cfg.batch_size, cfg.epoch, cfg.eval_epoch, cfg.mix_prob = 20261101, 6, 2, 1, 0.
    cfg.num_worker = 8
    cfg.save_path = str(output)
    cfg.weight = str(checkpoint) if checkpoint else None
    cfg.data.train.loop = 2
    cfg.model.type = "ProjectVinoProbe"
    cfg.model.freeze_backbone = freeze_backbone
    cfg.model.point_weights = str(point_weights) if point_weights else None
    cfg.model.rgb_weights = str(rgb_weights) if rgb_weights else None
    for split in ("train", "val", "test"):
        config = cfg.data[split]
        config.data_root = str(data_root)
        if rgb_weights is None:
            continue
        config.type = "ProjectVinoViews"
        config.camera_root = str(camera_root)
        config.camera_info = str(train_info if split == "train" else val_info)
        config.camera_condition = "mixed" if split == "train" else eval_views
        transforms = config.test_cfg.post_transform if split == "test" else config.transform
        collectors = [step for step in transforms if step["type"] == "Collect"]
        if len(collectors) != 1:
            raise ValueError("Expected a single Collect in the native VINO point transform")
        collector = collectors[0]
        collector["keys"] = (*collector["keys"], *POINT_VISUAL, FRAME_VISUAL)


def register_adapters():
    from pointcept.datasets.builder import DATASETS
    from pointcept.datasets.nuscenes import NuScenesDataset
    from pointcept.models.builder import MODELS
    from pointcept.models.default import DefaultSegmentorV2

    @DATASETS.register_module()
    class ProjectVinoViews(NuScenesDataset):
        def __init__(self, camera_root, camera_info, camera_condition, **kwargs):
            super().__init__(**kwargs)
            self.camera_root = Path(camera_root)
            self.camera_condition = camera_condition
            infos = load_infos(camera_info)
            self.camera_info = {str(i["lidar_token"]): i for i in infos}
            if len(self.camera_info) != len(infos):
                raise ValueError("Duplicate LiDAR tokens in the VINO camera index")

        def get_data(self, idx):
            native = super().get_data(idx)
            if self.camera_condition == "none":
                return add_rgb_projection(native, {}, self.camera_root, "none")
            info = self.camera_info[str(native["name"])]
            source = self.data_list[idx % len(self.data_list)]
            if Path(info["lidar_path"]) != Path(source["lidar_path"]):
                raise ValueError("VINO camera join refers to a different raw point scan")
            return add_rgb_projection(native, info["cams"], self.camera_root, self.camera_condition)

    @MODELS.register_module()
    class ProjectVinoProbe(DefaultSegmentorV2):
        def __init__(self, point_weights, rgb_weights, backbone_out_channels, **kwargs):
            super().__init__(backbone_out_channels=backbone_out_channels, **kwargs)
            if point_weights:
                strict_author_backbone(self.backbone, point_weights)
            self.online_rgb = None
            if rgb_weights:
                with torch.random.fork_rng(devices=[]):
                    self.online_rgb = OnlineVisualResidual(load_visual_encoder(rgb_weights), backbone_out_channels)
                self.backbone.register_forward_hook(self.add_online_rgb)

        def train(self, mode=True):
            super().train(mode)
            if self.freeze_backbone:
                self.backbone.eval()
            if self.online_rgb is not None:
                self.online_rgb.encoder.eval()
            return self

        def add_online_rgb(self, _backbone, inputs, features):
            return self.online_rgb(features, inputs[0])
