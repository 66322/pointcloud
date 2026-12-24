"""训练集固定 PCA：冻结 DINOv2 块向量 → 64 维（不白化），并绑定特征契约。

口径（六路 FSC 包链；原单路 §6.3 口径的扩展）：

- 只允许在**训练集**拟合；按训练样本 ID 排序等间隔取 **1,024 帧**，每帧在全部合法视角里按
  ``(view, block)`` 排序后等间隔取最多 **128 个**有投影块；记录均值、基与解释方差。
- 输入维度 = ``token_dims × len(layers)``：第 12/18/24 层（1-based）空间 token 拼接后一起 PCA，
  输出仍为 64 维（P/V 的输入维度保持 128，参数量 9,296 不变）。
- npz 绑定**层数/层号、目标分辨率、token 网格、采样方式、PCA 维度与代码 SHA**；加载时逐项核对，
  不一致直接报错退出，不能拿旧 PCA 配新特征。
- 代码 SHA 覆盖特征提取/采样/掩码所依赖的 ``pipeline.py``、``frozen.py``、``pca.py`` 源文件。
"""
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULTS = {"dims": 64, "whiten": False}
CODE_FILES = ("pipeline.py", "frozen.py", "pca.py")


def code_sha(directory=HERE, files=CODE_FILES):
    """特征/采样相关代码的 SHA-256：文件内容变化即改变，PCA 加载时会核对。"""
    digest = hashlib.sha256()
    root = Path(directory)
    for name in files:
        path = root / name
        if not path.is_file():
            raise SystemExit(f"PCA 代码 SHA 需要读取源文件：{path}")
        digest.update(str(name).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def contract_from_protocol(protocol):
    """从生效协议构造 PCA 契约；配置里若显式写了绑定字段，必须与 image 段一致。"""
    image = protocol.get("image") or {}
    pca = protocol.get("pca") or {}
    layers = tuple(int(value) for value in image.get("layers", (24,)))
    if sorted(set(layers)) != sorted(layers):
        raise SystemExit(f"image.layers 不应重复：{layers}")
    if any(number not in (12, 18, 24) for number in layers):
        raise SystemExit(f"image.layers 只支持 DINOv2 第 12/18/24 层，实际 {layers}")
    sampling = str(image.get("sampling", "floor"))
    if sampling not in ("floor", "bilinear"):
        raise SystemExit(f"image.sampling 只支持 floor / bilinear，实际 {sampling!r}")
    contract = {
        "layers": layers,
        "layer_count": len(layers),
        "sampling": sampling,
        "input_hw": tuple(int(value) for value in image.get("input_hw", (378, 672))),
        "token_hw": tuple(int(value) for value in image.get("token_hw", (27, 48))),
        "token_dims": int(image.get("token_dims", 1024)),
        "dims": int(pca.get("dims", DEFAULTS["dims"])),
        "code_sha": code_sha(),
        "code_files": list(CODE_FILES),
    }
    contract["feature_dims"] = contract["token_dims"] * contract["layer_count"]
    if "layers" in pca and tuple(int(value) for value in pca["layers"]) != layers:
        raise SystemExit(f"pca.layers {pca['layers']} 与 image.layers {layers} 不一致")
    if "sampling" in pca and str(pca["sampling"]) != sampling:
        raise SystemExit(f"pca.sampling {pca['sampling']!r} 与 image.sampling {sampling!r} 不一致")
    for key, value in (("input_hw", contract["input_hw"]), ("token_hw", contract["token_hw"])):
        if key in pca and tuple(int(item) for item in pca[key]) != value:
            raise SystemExit(f"pca.{key} {pca[key]} 与 image.{key} {value} 不一致")
    if "token_dims" in pca and int(pca["token_dims"]) != contract["token_dims"]:
        raise SystemExit(f"pca.token_dims {pca['token_dims']} 与 image.token_dims "
                         f"{contract['token_dims']} 不一致")
    if "feature_dims" in pca and int(pca["feature_dims"]) != contract["feature_dims"]:
        raise SystemExit(f"pca.feature_dims {pca['feature_dims']} 与层数×token 维度 "
                         f"{contract['feature_dims']} 不一致")
    return contract


def fit(vectors, dims=64):
    """用协方差特征分解拟合 PCA；返回均值、基、解释方差与样本数。"""
    data = np.asarray(vectors, dtype=np.float32)
    if data.ndim != 2 or data.shape[1] <= dims:
        raise ValueError(f"PCA 输入应为 [样本, 特征维] 且维度大于 {dims}：{data.shape}")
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


def save(path, state, *, frames, blocks_per_frame, source, contract=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    extra = {}
    if contract is not None:
        extra = {
            "layers": np.asarray(contract["layers"], dtype=np.int64),
            "layer_count": int(contract["layer_count"]),
            "sampling": str(contract["sampling"]),
            "input_hw": np.asarray(contract["input_hw"], dtype=np.int64),
            "token_hw": np.asarray(contract["token_hw"], dtype=np.int64),
            "token_dims": int(contract["token_dims"]),
            "feature_dims": int(contract["feature_dims"]),
            "code_sha": str(contract["code_sha"]),
            "code_files": ",".join(contract["code_files"]),
        }
    np.savez(temporary, frames=int(frames), blocks_per_frame=int(blocks_per_frame),
             source=str(source), **state, **extra)
    temporary.replace(path)
    return path


def _stored_contract(state):
    if "layers" not in state:
        return None
    return {
        "layers": tuple(int(value) for value in np.asarray(state["layers"]).reshape(-1)),
        "layer_count": int(state.get("layer_count", len(np.asarray(state["layers"]).reshape(-1)))),
        "sampling": str(state.get("sampling", "")),
        "input_hw": tuple(int(value) for value in np.asarray(state["input_hw"]).reshape(-1)),
        "token_hw": tuple(int(value) for value in np.asarray(state["token_hw"]).reshape(-1)),
        "token_dims": int(state.get("token_dims", -1)),
        "feature_dims": int(state.get("feature_dims", -1)),
        "code_sha": str(state.get("code_sha", "")),
    }


def load(path, dims=64, contract=None):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"找不到 PCA 文件：{path}（先跑一次 train.py --fit-pca）")
    with np.load(path, allow_pickle=False) as archive:
        state = {key: archive[key] for key in archive.files}
    if int(state.get("dims", -1)) != dims:
        raise SystemExit(f"PCA 维度 {state.get('dims')} 与协议要求的 {dims} 不一致：{path}")
    if bool(state.get("whiten", True)):
        raise SystemExit(f"PCA 文件记录了 whiten=True，协议要求不白化：{path}")
    if contract is not None:
        stored = _stored_contract(state)
        if stored is None:
            raise SystemExit(f"PCA 文件没有绑定层数/分辨率/采样方式/代码 SHA，拒绝使用：{path}"
                             "（请重新运行 train.py --fit-pca）")
        for key in ("layers", "sampling", "input_hw", "token_hw", "token_dims",
                    "feature_dims", "code_sha"):
            if stored[key] != contract[key]:
                raise SystemExit(f"PCA 绑定不一致（{key}）：文件 {stored[key]!r} ≠ 当前协议/代码 "
                                 f"{contract[key]!r}；请在新代码/新特征口径下重新拟合 PCA：{path}")
        if int(contract["feature_dims"]) != int(state["mean"].shape[0]):
            raise SystemExit(f"PCA 均值维数 {state['mean'].shape[0]} 与特征契约 "
                             f"{contract['feature_dims']} 不一致：{path}")
    return state


def summary(state):
    explained = np.asarray(state["explained_variance_ratio"], dtype=np.float64)
    stored = _stored_contract(state) or {}
    return {"dims": int(state["dims"]), "samples": int(state["samples"]),
            "frames": int(state.get("frames", 0)),
            "blocks_per_frame": int(state.get("blocks_per_frame", 0)),
            "explained_variance_total": float(explained.sum()),
            "explained_variance_64": [round(float(value), 6) for value in explained],
            "whiten": bool(state["whiten"]), "source": str(state.get("source", "")),
            "layers": list(stored.get("layers", ())),
            "sampling": stored.get("sampling", ""),
            "input_hw": list(stored.get("input_hw", ())),
            "token_hw": list(stored.get("token_hw", ())),
            "token_dims": int(stored.get("token_dims", 0)),
            "feature_dims": int(stored.get("feature_dims", 0)),
            "code_sha": stored.get("code_sha", "")}
