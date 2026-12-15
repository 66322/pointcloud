"""训练集固定 PCA：DINOv2-L/14 的 1024 维块向量 → 64 维（不白化）。

口径（docs/EXPERIMENT_PROPOSALS.md §6.3）：按训练样本 ID 排序等间隔取 **1,024 帧**，各取最多
**128** 个有投影块，记录均值、基与解释方差；两个学生共用同一份 npz；**禁止在验证集拟合**。

特征只用冻结视觉编码器的末层归一化 patch token，与点学生无关，因此 T0/T3 两行共用同一个 npz。
文件里同时保存帧数、块数与解释方差，服务器上可直接核对信息损失。
"""
from pathlib import Path

import numpy as np

DEFAULTS = {"dims": 64, "whiten": False}


def fit(vectors, dims=64):
    """用协方差特征分解拟合 PCA；返回均值、基、解释方差与样本数。"""
    data = np.asarray(vectors, dtype=np.float32)
    if data.ndim != 2 or data.shape[1] <= dims:
        raise ValueError(f"PCA 输入应为 [样本, 1024] 且维度大于 {dims}：{data.shape}")
    total = data.shape[1]
    mean = data.mean(0, dtype=np.float64)
    covariance = np.zeros((total, total), dtype=np.float64)
    for start in range(0, len(data), 8192):
        block = data[start:start + 8192].astype(np.float64) - mean
        covariance += block.T @ block
    covariance /= len(data)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    values = np.clip(eigenvalues[order], 0.0, None)
    components = eigenvectors[:, order[:dims]].T.copy()
    # 符号规范化：每个主成分绝对值最大的分量取正，保证跨机器可复现
    signs = np.sign(components[np.arange(dims), np.abs(components).argmax(1)])
    signs[signs == 0] = 1.0
    components *= signs[:, None]
    explained = values[:dims] / max(values.sum(), 1e-12)
    return {"mean": mean.astype(np.float32), "components": components.astype(np.float32),
            "explained_variance_ratio": explained.astype(np.float32),
            "eigenvalues": values[:dims].astype(np.float32),
            "samples": int(len(data)), "dims": int(dims), "whiten": False}


def transform(state, vectors, dims=64):
    """(x - mean) @ 基^T；不白化（与拟合口径一致）。"""
    if bool(state["whiten"]):
        raise ValueError("协议要求不白化，npz 里却记录了 whiten=True")
    data = np.asarray(vectors, dtype=np.float32)
    if data.ndim != 2 or data.shape[1] != state["mean"].shape[0]:
        raise ValueError(f"块向量维度应为 {state['mean'].shape[0]}：{data.shape}")
    projected = (data.astype(np.float64) - state["mean"].astype(np.float64)) @ \
        state["components"].astype(np.float64).T
    return projected.astype(np.float32)


def to_torch(state, device=None):
    """把均值与基放到设备上；公式与 ``transform`` 相同（smoke 里核对两者一致）。"""
    import torch

    mean = torch.as_tensor(np.asarray(state["mean"]), dtype=torch.float32, device=device)
    components = torch.as_tensor(np.asarray(state["components"]), dtype=torch.float32,
                                 device=device)
    return mean, components


def save(path, state, *, frames, blocks_per_frame, source):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    np.savez(temporary, frames=int(frames), blocks_per_frame=int(blocks_per_frame),
             source=str(source), **state)
    temporary.replace(path)
    return path


def load(path, dims=64):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"找不到 PCA 文件：{path}（先跑一次 train.py --fit-pca）")
    with np.load(path, allow_pickle=False) as archive:
        state = {key: archive[key] for key in archive.files}
    if int(state.get("dims", -1)) != dims:
        raise SystemExit(f"PCA 维度 {state.get('dims')} 与协议要求的 {dims} 不一致：{path}")
    if bool(state.get("whiten", True)):
        raise SystemExit(f"PCA 文件记录了 whiten=True，协议要求不白化：{path}")
    return state


def summary(state):
    explained = np.asarray(state["explained_variance_ratio"], dtype=np.float64)
    return {"dims": int(state["dims"]), "samples": int(state["samples"]),
            "frames": int(state.get("frames", 0)),
            "blocks_per_frame": int(state.get("blocks_per_frame", 0)),
            "explained_variance_total": float(explained.sum()),
            "explained_variance_64": [round(float(value), 6) for value in explained],
            "whiten": bool(state["whiten"]), "source": str(state.get("source", ""))}
