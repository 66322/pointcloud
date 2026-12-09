"""Camera identities and the Pointcept projection boundary for autonomous models."""
from dataclasses import dataclass, replace
from itertools import pairwise
from operator import index
from pathlib import Path, PureWindowsPath


CAMERA_FIELDS = ("cam_valid_mask", "lab_image_sizes")


def camera_asset(root, relative):
    """Validate index paths before opening files; let I/O and decoder errors propagate."""
    relative = Path(relative)
    windows = PureWindowsPath(relative)
    if windows.anchor or relative.anchor or ".." in windows.parts or ".." in relative.parts:
        raise ValueError("Camera asset must be a relative path inside its dataset")
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Camera asset escapes its dataset")
    return path


class CollectCameraMetadata:
    """Capture the actual transformed canvas immediately before Pointcept Collect."""

    def __call__(self, data):
        import torch

        image = data["image"]
        if image.ndim != 5 or image.shape[0] != 1:
            raise ValueError("Camera metadata must be collected after Pointcept ToTensor and before collation")
        _, views, _, height, width = image.shape
        available = data.get("cam_valid_mask")
        if available is None:
            available = image.new_ones((1, views), dtype=torch.bool)
        if available.shape != (1, views):
            raise ValueError("Reader camera availability must have one entry per native slot")
        data["cam_valid_mask"] = available
        # An explicit canvas supplied by an adapter can carry smaller valid planes.
        if "lab_image_sizes" not in data:
            data["lab_image_sizes"] = available.long().new_tensor((height, width)).expand(1, views, 2).clone()
        return data


@dataclass(frozen=True)
class CameraLayout:
    dataset: str
    native_names: tuple[str, ...]
    front: str | None
    calibration_source: str

    def __post_init__(self):
        if not self.native_names or len(set(self.native_names)) != len(self.native_names):
            raise ValueError("Native camera names must be nonempty and unique")
        if self.front is not None and self.front not in self.native_names:
            raise ValueError("The front camera must be part of the native layout")

    @property
    def native_count(self):
        return len(self.native_names)

    def frame(self, *, order=None, sizes_hw=None, calibration_refs=None, available=None, image_present=True):
        """Bind frame metadata by camera name before producing positional masks."""
        order = self.native_names if order is None else tuple(order)
        names = set(self.native_names)
        if len(order) != self.native_count or set(order) != names:
            raise ValueError("Camera order must be a permutation of the native camera names")
        selected = (names if image_present else set()) if available is None else set(available)
        if selected - names or (selected and not image_present):
            raise ValueError("Available cameras must belong to a present image modality")
        if any(mapping is not None and mapping.keys() - names for mapping in (sizes_hw, calibration_refs)):
            raise ValueError("Frame metadata must use native camera names")
        sizes = tuple(None if sizes_hw is None or name not in sizes_hw else tuple(map(index, sizes_hw[name]))
                      for name in order)
        if any(size is not None and (len(size) != 2 or min(size) <= 0) for size in sizes):
            raise ValueError("Native image sizes must be positive (height, width) pairs")
        refs = calibration_refs or {}
        return FrameCameras(self, order, sizes, tuple(refs.get(name, self.calibration_source) for name in order),
                            tuple(name in selected for name in order), image_present)


@dataclass(frozen=True)
class FrameCameras:
    layout: CameraLayout
    names: tuple[str, ...]
    sizes_hw: tuple[tuple[int, int] | None, ...]
    calibration_refs: tuple[object, ...]
    available: tuple[bool, ...]
    image_present: bool

    @property
    def front_index(self):
        return self.names.index(self.layout.front) if self.layout.front is not None else None

    def select(self, names):
        """Apply a named intervention to existing availability while retaining camera slots."""
        selected = set(names)
        if selected - set(self.names):
            raise ValueError("Selected cameras must belong to the native layout")
        return replace(self, available=tuple(active and name in selected
                                             for name, active in zip(self.names, self.available, strict=True)))


def projected_batch(data, image, xy, geometric_mask, available, sizes_hw, offsets, point_count, patch):
    """Validate padded image planes and mask invalid point-camera pairs in original row order."""
    import torch
    from torch.nn import functional as F

    if image is None or "image_mask" not in data:
        return None
    if image.ndim != 5:
        raise ValueError("Use B x V x C x H x W images and aligned point projections")
    batch, views, channels, height, width = image.shape
    if views == 0:
        return None
    if min(batch, channels, height, width, patch) <= 0:
        raise ValueError("Images and visual patches need positive dimensions")
    mask = data["image_mask"]
    if (xy is None or geometric_mask is None or xy.shape != (point_count, views, 2)
            or geometric_mask.shape != (point_count, views) or mask.shape != (point_count, views)):
        raise ValueError("Point projections must match the point and camera axes")
    if offsets.shape != (batch,) or offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError("Frame offsets must contain one cumulative point count per image frame")
    ends = offsets.tolist()
    if ends[-1] != point_count or any(start > end for start, end in pairwise([0, *ends])):
        raise ValueError("Frame offsets must be nondecreasing and end at the point count")
    if available is not None and (available.shape != (batch, views) or available.dtype != torch.bool):
        raise ValueError("Camera availability requires a B x V boolean mask")
    if sizes_hw is not None:
        if sizes_hw.shape != (batch, views, 2):
            raise ValueError("Image sizes require a B x V x 2 array in height-width order")
        if not (torch.isfinite(sizes_hw) & (sizes_hw >= 0)
                & (sizes_hw <= sizes_hw.new_tensor((height, width)))).all():
            raise ValueError("Image sizes must fit the unpadded batch canvas")
    valid = mask.bool() & geometric_mask.bool() & torch.isfinite(xy).all(-1)
    valid &= (xy[..., 0] >= 0) & (xy[..., 0] < width) & (xy[..., 1] >= 0) & (xy[..., 1] < height)
    active = []
    start = 0
    for frame, end in enumerate(ends):
        pairs, pixels = valid[start:end], xy[start:end]
        if available is not None:
            pairs &= available[frame]
        if sizes_hw is not None:
            pairs &= (pixels < sizes_hw[frame].flip(-1)).all(-1)
        active.append(pairs.any(0))
        start = end
    indices = torch.stack(active).flatten().nonzero(as_tuple=True)[0]
    if indices.numel() == 0:
        return None
    pad_h, pad_w = -height % patch, -width % patch
    if pad_h or pad_w:
        image = F.pad(image, (0, pad_w, 0, pad_h))
    return dict(data, image=image, image_coord=xy.masked_fill(~valid[..., None], 0), image_mask=valid,
                lab_projected_camera_indices=indices)


def require_finite_visual(values, boundary):
    import torch

    if not torch.isfinite(values).all():
        raise FloatingPointError(f"Nonfinite {boundary} in an active camera")
    return values


def projected_feature_maps(encoder, inputs, extract):
    """Encode only camera slots that can contribute, then restore the original axes."""
    indices = inputs["lab_projected_camera_indices"]
    images = inputs["image"]
    slots = images.shape[0] * images.shape[1]
    complete = indices.numel() == slots
    encoded = images if complete else images.flatten(0, 1).index_select(0, indices).unsqueeze(0)
    maps, _, patch = extract(encoder, {"image": require_finite_visual(encoded, "RGB pixels")})
    require_finite_visual(maps, "visual features")
    if complete:
        return maps, patch
    maps = maps[0]
    full = maps.new_zeros((slots, *maps.shape[1:])).index_copy(0, indices, maps)
    return full.reshape(*images.shape[:2], *maps.shape[1:]), patch
