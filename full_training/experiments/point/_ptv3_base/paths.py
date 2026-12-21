"""PTv3 纯点底座的路径解析与协议常量（train/evaluate/自检共用，集中一处）。

`paths.local.json`（服务器本地，不入库）需要 `ditr_root`、`data_root`；可选 `ptv3_config`、
`hf_cache`、`info`、`nuscenes_samples`。`ptv3_config` 缺省按官方 base 配置相对 `ditr_root` 解析为
`<ditr_root>/configs/nuscenes/semseg-pt-v3m1-0-base.py`，与 docs/EXPERIMENT_PROPOSALS.md §2.1 一致；
实际取自 paths 还是缺省会写进 `ptv3_config_source` 并落盘到训练 summary。

协议常量来自 docs/EXPERIMENT_PROPOSALS.md §2.1/§2.2 与 reproduction/ptv3/README.md；
`configs/ptv3_50ep.json` 记录同一协议，二者由 `verify_protocol` 逐项核对，改协议必须两边同时改。
"""
import json
from pathlib import Path

# 协议常量（改这里必须同步 configs/ptv3_50ep.json，自检会核对）
EPOCHS = 50
BATCH_SIZE = 12
SEED = 28024989
BASE_LR = 0.002
BLOCK_LR = 0.0002
WEIGHT_DECAY = 0.005
PCT_START = 0.04
DIV_FACTOR = 10.0
FINAL_DIV_FACTOR = 100.0
MIX_PROB = 0.8
WORKERS = 16
PREFETCH_FACTOR = 2
VALIDATION_FRAMES = 6019
CONDITIONS = ("clean",)
TTA_COUNTS = (1, 10)
TTA_SCALES = (0.9, 0.95, 1.0, 1.05, 1.1)
# 五尺度 × 原向/翻转 = 十组（顺序沿用官方 base 配置的 aug_transform，本包不重排）
TTA_AUGMENTS = tuple((scale, flip) for scale in TTA_SCALES for flip in (False, True))
OBSERVATION_EPOCHS = (2, 6, 10, 20, 50)
TREATMENT = "ptv3_base"
DEFAULT_PTV3_CONFIG = ("configs", "nuscenes", "semseg-pt-v3m1-0-base.py")

PATH_KEYS = ("ditr_root", "data_root", "ptv3_config", "hf_cache")
OPTIONAL_PATH_KEYS = ("info", "nuscenes_samples")


def absolute_path(path):
    """相对路径以调用者当前目录解析；必须在 os.chdir(ditr_root) 之前调用。"""
    path = Path(path).expanduser()
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def prepare_output(path, resume):
    """新运行不得覆盖已有目录；只有 --resume 才复用原目录。"""
    path = absolute_path(path)
    if resume:
        if not path.is_dir():
            raise SystemExit(f"--resume 但目录不存在：{path}")
        return path
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"输出目录已存在，拒绝覆盖：{path}（续训请加 --resume）") from None
    return path


def load(paths_file):
    """读取并解析 paths.local.json；返回含绝对路径的完整字典（其余键原样保留）。"""
    source = absolute_path(paths_file)
    if not source.is_file():
        raise SystemExit(f"找不到 paths 文件：{source}")
    data = json.loads(source.read_text(encoding="utf-8"))
    for key in ("ditr_root", "data_root"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise SystemExit(f"paths 缺少 {key}（{source}）")
    for key in PATH_KEYS + OPTIONAL_PATH_KEYS:
        if isinstance(data.get(key), str) and data[key]:
            data[key] = str(Path(data[key]).expanduser().resolve())
    if data.get("ptv3_config"):
        data["ptv3_config_source"] = "paths.ptv3_config"
    else:
        data["ptv3_config"] = str(Path(data["ditr_root"], *DEFAULT_PTV3_CONFIG))
        data["ptv3_config_source"] = "默认：<ditr_root>/configs/nuscenes/semseg-pt-v3m1-0-base.py"
    if not Path(data["ditr_root"]).is_dir():
        raise SystemExit(f"ditr_root 不是目录：{data['ditr_root']}")
    if not Path(data["ptv3_config"]).is_file():
        raise SystemExit(f"找不到官方 PTv3 base 配置：{data['ptv3_config']}"
                         "（可在 paths.local.json 加 ptv3_config 指向官方 semseg-pt-v3m1-0-base.py）")
    if not Path(data["data_root"]).is_dir():
        raise SystemExit(f"data_root 不是目录：{data['data_root']}")
    data["paths_file"] = str(source)
    return data


def scene_samples_path(paths):
    """nuScenes 原始 sample.json：仅用于 lidar_token→sample_token→scene_token 的场景映射。"""
    if paths.get("nuscenes_samples"):
        return paths["nuscenes_samples"]
    candidate = Path(paths["data_root"]) / "v1.0-trainval" / "sample.json"
    if not candidate.is_file():
        candidate = Path(paths["data_root"]) / "raw/v1.0-trainval/sample.json"
    return str(candidate) if candidate.is_file() else None


def protocol_values(protocol_json):
    """把 configs/ptv3_50ep.json 摊平成训练/评测直接使用的值。"""
    block = protocol_json["protocol"]
    scheduler = block["scheduler"]
    v3 = protocol_json.get("v3") or {}
    if v3.get("enabled"):
        tta_raw = protocol_json.get("eval", {}).get("tta_values", [1, 10])
        return {
            "epochs": int(block["epochs"]),
            "batch_size": int(block["batch_size"]),
            "seed": int(block["seed"]),
            "max_lr": float(block["max_lr"]),
            "block_lr": float(block["block_lr"]),
            "weight_decay": float(block["weight_decay"]),
            "mix_prob": float(block["mix_prob"]),
            "workers": int(block["workers"]),
            "prefetch_factor": int(block["prefetch_factor"]),
            "pct_start": float(scheduler["pct_start"]),
            "div_factor": float(scheduler["div_factor"]),
            "final_div_factor": float(scheduler["final_div_factor"]),
            "validation_frames": int(protocol_json["validation_frames"]),
            "conditions": tuple(protocol_json.get("eval", {}).get("conditions", ["none"])),
            "tta": tuple(int(value) for value in tta_raw),
            "v3": True,
        }
    return {
        "epochs": int(block["epochs"]),
        "batch_size": int(block["batch_size"]),
        "seed": int(block["seed"]),
        "max_lr": float(block["max_lr"]),
        "block_lr": float(block["block_lr"]),
        "weight_decay": float(block["weight_decay"]),
        "mix_prob": float(block["mix_prob"]),
        "workers": int(block["workers"]),
        "prefetch_factor": int(block["prefetch_factor"]),
        "pct_start": float(scheduler["pct_start"]),
        "div_factor": float(scheduler["div_factor"]),
        "final_div_factor": float(scheduler["final_div_factor"]),
        "validation_frames": int(protocol_json["validation_frames"]),
        "conditions": tuple(protocol_json["eval"]["conditions"]),
        "tta": tuple(int(value) for value in protocol_json["eval"]["tta"]),
        "v3": False,
    }


def verify_protocol(protocol_json):
    """协议 JSON 与常量逐项核对；不一致直接报错（不允许悄悄改协议）。"""
    values = protocol_values(protocol_json)
    if values.get("v3"):
        v3 = protocol_json["v3"]
        # V3 独立纯点 T0-new 只允许 s1、C03 名额、无视觉输入；旧 28024989 不用于 V3。
        if int(values["seed"]) != 24549500:
            raise SystemExit(f"V3 T0-new 只允许 s1=24549500，实际 seed={values['seed']}")
        if str(v3.get("slot")) != "C03" or str(v3.get("treatment")) != "t0_new":
            raise SystemExit(f"V3 纯点只登记 C03/T0-new，实际 slot={v3.get('slot')} "
                             f"treatment={v3.get('treatment')}")
        if str(v3.get("train_view")) != "none" or str(v3.get("input_strategy")) != "point_only":
            raise SystemExit("V3 T0-new 必须是 train_view=none、input_strategy=point_only（无视觉输入）")
        if values["conditions"] != ("none",):
            raise SystemExit(f"V3 纯点只评 none，实际 conditions={values['conditions']}")
        if values["tta"] != TTA_COUNTS:
            raise SystemExit(f"V3 纯点 TTA 允许 1/10，实际 {values['tta']}")
    expected = {
        "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "seed": 24549500 if values.get("v3") else SEED,
        "max_lr": BASE_LR, "block_lr": BLOCK_LR, "weight_decay": WEIGHT_DECAY,
        "mix_prob": MIX_PROB, "workers": WORKERS, "prefetch_factor": PREFETCH_FACTOR,
        "pct_start": PCT_START, "div_factor": DIV_FACTOR,
        "final_div_factor": FINAL_DIV_FACTOR, "validation_frames": VALIDATION_FRAMES,
        "conditions": ("none",) if values.get("v3") else CONDITIONS, "tta": TTA_COUNTS,
    }
    mismatches = {key: (expected[key], values[key]) for key in expected
                  if values[key] != expected[key]}
    if mismatches:
        detail = "；".join(f"{key}: 配置={actual} 常量={wanted}"
                          for key, (wanted, actual) in mismatches.items())
        raise SystemExit(f"协议与 paths 常量不一致，拒绝按未核对协议训练：{detail}")
    return values
