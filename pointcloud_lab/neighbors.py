"""Frame-local exact neighbor reference and an opt-in PointOps CUDA candidate."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from .point_branch import exact_neighbors


_BACKEND = ContextVar("r03_neighbor_backend", default="scipy")


@contextmanager
def neighbor_backend(backend):
    if backend not in {"scipy", "pointops", "compare"}:
        raise ValueError("Unknown neighbor diagnostic backend")
    token = _BACKEND.set(backend)
    try:
        yield
    finally:
        _BACKEND.reset(token)


def pointops_neighbors(query, keys, k, *, operation=None):
    """Exact exhaustive FP32 search, with reference resolution of ambiguous ranks."""
    if (query.ndim != 2 or keys.ndim != 2 or query.shape[1] != 3 or keys.shape[1] != 3
            or query.device != keys.device or not isinstance(k, int) or not 1 <= k <= 127):
        raise ValueError("PointOps needs same-device XYZ arrays and 1 <= k <= 127")
    width = min(k, len(keys))
    if not len(query) or not width:
        return exact_neighbors(query, keys, k)
    if operation is None:
        if not query.is_cuda:
            raise ValueError("PointOps neighbor candidate requires CUDA")
        from pointops import knn_query as operation
    # The pinned kernel exhaustively scans the source frame into a heap of size K+1.
    # It uses a squared-distance sentinel of 1e10; invalid output is rejected below.
    count = min(width + 1, len(keys))
    source, target = keys.detach().float().contiguous(), query.detach().float().contiguous()
    source_end = torch.tensor([len(source)], dtype=torch.int32, device=source.device)
    target_end = source_end.new_tensor([len(target)])
    indices, _ = operation(count, source, source_end, target, target_end)
    indices = indices.long()
    if indices.shape != (len(target), count) or not ((indices >= 0) & (indices < len(source))).all():
        raise RuntimeError("PointOps did not return valid frame-local neighbor indices")
    # Match the reference's double-precision Euclidean distance, then cast at the API boundary.
    distance = (source[indices].double() - target[:, None].double()).norm(dim=-1)
    distance, order = distance.sort(dim=1, stable=True)
    indices = indices.gather(1, order)
    first, second = distance[:, :-1], distance[:, 1:]
    # Close ranks can be reversed or excluded by FP32 heap ordering. Resolve those
    # queries using cKDTree, including ties at the cutoff and duplicate/self points.
    ambiguous = ((second - first) <= 2e-6 * second.clamp_min(1)).any(dim=1)
    distance, indices = distance[:, :width].float(), indices[:, :width].contiguous()
    if ambiguous.any():
        distance[ambiguous], indices[ambiguous] = exact_neighbors(query[ambiguous], keys, width)
    return distance, indices


def research_neighbors(query, keys, k):
    """Formal training keeps SciPy; only the explicit smoke diagnostic switches backend."""
    backend = _BACKEND.get()
    if backend == "scipy":
        return exact_neighbors(query, keys, k)
    distances, indices = pointops_neighbors(query, keys, k)
    if backend == "compare":
        reference, reference_indices = exact_neighbors(query, keys, k)
        torch.testing.assert_close(distances, reference, rtol=0, atol=0)
        torch.testing.assert_close(indices, reference_indices, rtol=0, atol=0)
    return distances, indices
