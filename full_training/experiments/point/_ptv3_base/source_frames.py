import torch


def source_frames(point):
    """沿真实池化索引恢复原帧。None 表示未混帧，-1 表示格内已经合并多帧。"""
    levels = []
    while "pooling_parent" in point:
        levels.append((point["pooling_inverse"].reshape(-1).long(), len(point["feat"])))
        point = point["pooling_parent"]
    offset = point.get("unmix3d_offset")
    if offset is None:
        return None
    sizes = torch.diff(offset.long(), prepend=offset.new_zeros(1).long())
    frames = torch.arange(len(offset), device=offset.device).repeat_interleave(sizes)
    for inverse, count in reversed(levels):
        low = frames.new_full((count,), len(offset)).scatter_reduce_(0, inverse, frames, "amin")
        high = frames.new_full((count,), -1).scatter_reduce_(0, inverse, frames, "amax")
        frames = low.masked_fill(low != high, -1)
    return frames
