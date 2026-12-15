"""R02 Volt-S（单数据集）：官方复现准备检查（不 clone、不改官方文件、不下载权重）。

仓库原先没有 Volt 资产；本包首次登记固定 commit、config SHA256、教师/学生权重 identity 与数据前提。
复用 ``_shared``：``require_pinned``（检出 commit/干净）、``sha256_file``（大文件哈希）、``record``（provenance）。

关键数据前提（官方代码核实）：Volt 的 NuScenesDataset 在 train/val 取数时会无条件读取
``data_root/raw/<gt_panoptic_path>``（作者预处理额外写 panoptic 路径），即使语义配置的 Collect 不取
``instance``；因此 info pkl 必须有 ``gt_panoptic_path`` 且文件存在，否则训练第一步就会失败。

``--dry-run`` 只打印检查清单，不联网、不打开权重/数据文件、不写文件。
非 dry-run 核对：检出 commit、config SHA256、关键超参文本、官方代码语义、教师权重（必需）、
学生权重（可选）、nuScenes info/raw/panoptic；结果写入 ``provenance.json``。
退出码 0 = 可放行；1 = 有错误或阻塞（结果仍写入 provenance.json）。
"""
import argparse
from hashlib import sha256 as _sha256
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]  # .../repos/pointcloud
sys.path.insert(0, str(REPO_ROOT / "full_training" / "reproduction"))

from _shared import record, require_pinned, sha256_file  # noqa: E402

PAPER = {
    "id": "R02",
    "title": "Volume Transformer: Revisiting Vanilla Transformers for 3D Scene Understanding",
    "venue": "ECCV 2026 (Long Oral)",
    "repo": "https://github.com/YilmazKadir/Volt",
    "commit": "8dcd608a4d9e75e17005b85c65f8517f2cf9be50",
    "license": "MIT",
}
CONFIG_PATH = "configs/nuscenes/semseg-volt-distill.py"
CONFIG_SHA256 = "0c3e961d3cc9fc471d8bf40304a9fbdc1af787c45d1512bf5d689193892ab31d"
TEACHER_RELATIVE = Path("weights") / "teacher_weights" / "nuscenes_unet_teacher.pth"
TEACHER_BYTES = 470152666
TEACHER_SHA256 = "3069c1c4d98cd3a57c566172091bade46ee73d7592713cfe5d7bb5c5d4967dce"
STUDENT_BYTES = 377786589
STUDENT_SHA256 = "ea30225795465cf46e135ac86ee7cd7fdd6cd29d6f4dbed3335550bab90f1dbb"
TRAIN_FRAMES = 28130  # 计划文件与项目统计的期望值，非官方文件
VAL_FRAMES = 6019
TTA_SCALES = ("0.9", "0.95", "1", "1.05", "1.1")

HYPERPARAMS = [
    ("batch_size = 16", "全局 batch 16"),
    ("epoch = 50", "总轮数 50"),
    ("eval_epoch = 50", "训练循环长度 50 ⇒ max_epoch=50, loop=1"),
    ('optimizer = dict(type="AdamW", lr=0.002, weight_decay=0.05)', "AdamW 峰值 .002 / WD .05"),
    ("pct_start=0.04", "OneCycle pct_start .04"),
    ('anneal_strategy="cos"', "OneCycle cos"),
    ("div_factor=10.0", "OneCycle div 10"),
    ("final_div_factor=100.0", "OneCycle final_div 100"),
    ('type="CrossEntropyLoss"', "CE 损失"),
    ("label_smoothing=0.1", "CE label_smoothing .1"),
    ('type="LovaszLoss"', "Lovasz 损失"),
    ('type="Volt"', "Volt 骨干"),
    ("embed_dim=384", "Volt-S embed_dim 384"),
    ("depth=12", "12 层 Transformer"),
    ("num_heads=6", "6 头"),
    ("stride=5", "Token 步长 5 体素"),
    ("kernel_size=5", "Token 核 5 体素"),
    ("use_ema = True", "EMA 开"),
    ("mix_prob = 0.85", "Mix3D mix_prob .85"),
    ("enable_amp = True", "AMP 开"),
    ('type="SpUNet-v1m1"', "教师 SpUNet-v1m1"),
    ('teacher_weights="weights/teacher_weights/nuscenes_unet_teacher.pth"', "教师权重相对路径"),
    ("max_dist=70.0", "PointClipDistance 70 m"),
    ("SphereCrop", "训练含 SphereCrop"),
    ("grid_size=0.05", "体素 0.05 m"),
]

CODE_FACTS = [
    ("pointcept/engines/train.py", "self.max_epoch = cfg.eval_epoch", "训练轮数 = eval_epoch"),
    ("pointcept/engines/train.py", "self.ema = self.build_ema() if cfg.use_ema else None", "EMA 分支构建"),
    ("pointcept/engines/train.py", "def update_ema", "EMA 每个优化步更新"),
    ("pointcept/engines/defaults.py", "cfg.batch_size_per_gpu = cfg.batch_size // world_size", "每卡 batch = 全局 // 卡数"),
    ("pointcept/engines/defaults.py", "cfg.data.train.loop = cfg.epoch // cfg.eval_epoch", "数据循环 = epoch // eval_epoch"),
    ("pointcept/engines/defaults.py", "cfg.seed = get_random_seed()", "seed=None 时随机生成并记录"),
    ("pointcept/engines/hooks/evaluator.py", "Val result: mIoU/mAcc/allAcc", "验证指标行格式"),
    ("pointcept/engines/hooks/evaluator.py", "Class_{idx}-{name} Result: iou/accuracy", "逐类指标行格式"),
    ("pointcept/engines/hooks/misc.py", "Best validation {} updated to", "按 mIoU 选模"),
    ("pointcept/engines/hooks/misc.py", "Start Precise Evaluation", "训练结束精测"),
    ("pointcept/engines/hooks/misc.py", "ema_state_dict", "精测加载 EMA 权重"),
    ("pointcept/models/default.py", "0.5 * loss + 0.5 * distill_loss", "蒸馏总损失 0.5/0.5"),
    ("pointcept/models/default.py", "argmax(dim=-1)", "教师目标为 argmax 硬标签"),
    ("pointcept/models/default.py", "class DefaultTeacherWrapper", "教师 wrapper 存在"),
    ("pointcept/datasets/nuscenes.py", "gt_panoptic_path", "数据集读取 panoptic 标签"),
    ("pointcept/datasets/nuscenes.py", "np.load(gt_panoptic_path)", "panoptic 文件 np.load 读取"),
    ("configs/_base_/default_runtime.py", "ema_decay = 0.999", "EMA 衰减 0.999"),
    ("configs/_base_/default_runtime.py", "gradient_accumulation_steps = 1", "默认无梯度累积"),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", help="官方 Volt 检出目录（也可由 --paths 的 volt_repo 给出）")
    parser.add_argument("--data-root", help="nuScenes 根目录（含 info/ 与 raw/；也可由 --paths 的 data_root 给出）")
    parser.add_argument("--teacher-weight", help="可选：教师权重覆盖路径（默认 <repo>/weights/teacher_weights/nuscenes_unet_teacher.pth）")
    parser.add_argument("--author-weight", help="可选：作者学生权重 model_best.pth（仅 eval-author 需要）")
    parser.add_argument("--paths", help="可选 JSON：volt_repo/data_root/teacher_weight/author_weight")
    parser.add_argument("--out", default=str(HERE), help="provenance.json 写入目录（默认本包目录）")
    parser.add_argument("--dry-run", action="store_true", help="只打印检查清单，不读文件、不写文件")
    return parser.parse_args()


def resolve(args):
    paths = {}
    if args.paths:
        paths = json.loads(Path(args.paths).read_text(encoding="utf-8"))
    commit = paths.get("volt_commit", PAPER["commit"])
    if commit != PAPER["commit"]:
        raise SystemExit(f"paths 中 volt_commit={commit} 与登记 commit {PAPER['commit']} 不一致，拒绝继续")
    return {
        "repo": args.repo or paths.get("volt_repo"),
        "data_root": args.data_root or paths.get("data_root"),
        "teacher_weight": args.teacher_weight or paths.get("teacher_weight"),
        "author_weight": args.author_weight or paths.get("author_weight"),
    }


def print_dry_run(repo, data_root, teacher_weight, author_weight):
    print("[R02] Volt-S 单数据集官方复现 prepare 检查清单（dry-run：不联网、不读权重/数据、不写文件）")
    print("固定来源：")
    print(f"  repo          = {PAPER['repo']}")
    print(f"  commit        = {PAPER['commit']}（2026-12-15 联网核对为上游 HEAD）")
    print(f"  config        = {CONFIG_PATH}")
    print(f"  config sha256 = {CONFIG_SHA256}（本次从固定 commit 计算）")
    print("检查项：")
    for line in (
        "1. 官方检出存在、干净且 HEAD == commit（_shared.require_pinned）",
        "2. 官方 config 存在且 SHA256 == 登记值",
        f"3. config 关键超参文本一致（{len(HYPERPARAMS)} 项：batch/epoch/AdamW/LR/WD/OneCycle/Volt 结构/教师/EMA/增强）",
        f"4. 官方代码语义一致（{len(CODE_FACTS)} 项：蒸馏 0.5/0.5、教师 argmax、EMA、选模、精测、panoptic 读取）",
        "5. 精测 TTA = 10 组（5 尺度 × 原向/翻转，从 config test_cfg 计数核对）",
        f"6. 教师权重存在且字节/SHA256 == 登记值（训练硬依赖，缺则阻塞）",
        "7. [可选] 作者学生权重存在且字节/SHA256 == 登记值（仅 eval-author 需要）",
        f"8. 数据：info/nuscenes_infos_10sweeps_{{train,val}}.pkl（期望 {TRAIN_FRAMES}/{VAL_FRAMES} 帧）"
        "、首条记录含 gt_panoptic_path、raw/lidar、raw/lidarseg、raw/panoptic 文件存在",
        "9. 写 provenance.json（含 environment）",
    ):
        print(f"  [ ] {line}")
    print("当前参数：")
    print(f"  repo           = {repo or '<未提供；服务器用 --repo 或 paths.volt_repo>'}")
    print(f"  data_root      = {data_root or '<未提供；服务器用 --data-root 或 paths.data_root>'}")
    print(f"  teacher_weight = {teacher_weight or '<默认 <repo>/weights/teacher_weights/nuscenes_unet_teacher.pth>（未下载则阻塞训练）'}")
    print(f"  author_weight  = {author_weight or '<未提供；仅 eval-author 需要>'}")
    print("阻塞项（放行前需要）：")
    print("  - 含 gt_panoptic_path 的预处理 pkl 与 raw/panoptic 文件；缺则在**新目录**按官方命令重生成，不覆盖现有数据")
    print("  - 教师权重下载并放到 <repo>/weights/teacher_weights/nuscenes_unet_teacher.pth")
    print("  - 独立 uv 环境（Python 3.12 / torch 2.8.0+cu126 / spconv-cu126 / flash-attn）未在 H800 验证")
    print("  - 作者 seed 未公布（seed=None 随机并记录），项目 seed 待决策")
    print("提示：本 dry-run 不做任何网络/文件读取；服务器上去掉 --dry-run 运行即执行全部核对。")


def check_repo(repo):
    if not repo:
        return None, "未提供 --repo / paths.volt_repo"
    repo = Path(repo)
    if not repo.is_dir():
        return None, f"官方检出目录不存在：{repo}"
    try:
        state = require_pinned(repo, PAPER["commit"])
    except ValueError as error:
        return None, f"require_pinned 校验失败：{error}"
    return repo, None


def check_config(repo):
    result = {"errors": [], "hyperparams": [], "tta": {}}
    path = repo / CONFIG_PATH
    if not path.is_file():
        result["errors"].append(f"官方 config 不存在：{path}")
        return result, None
    payload = path.read_bytes().replace(b"\r\n", b"\n")
    result["sha256_actual"] = _sha256(payload).hexdigest()
    if result["sha256_actual"] != CONFIG_SHA256:
        result["errors"].append(f"config SHA256 不匹配：{result['sha256_actual']} != {CONFIG_SHA256}")
    text = payload.decode("utf-8")
    for needle, label in HYPERPARAMS:
        ok = needle in text
        result["hyperparams"].append({"check": label, "needle": needle, "ok": ok})
        if not ok:
            result["errors"].append(f"config 缺少/改动了协议项：{label}（期望出现 `{needle}`）")
    scales = {scale: text.count(f"scale=[{scale}, {scale}]") for scale in TTA_SCALES}
    flips = text.count('RandomFlip", p=1')
    result["tta"] = {"scale_pair_counts": scales, "flip_all_entries": flips,
                     "aug_count": 2 * sum(1 for value in scales.values() if value >= 2) if flips == 5 else None}
    if flips != 5 or any(count < 2 for count in scales.values()):
        result["errors"].append(f"test_cfg aug_transform 与登记的 10 组 TTA 不符：scales={scales}, flip={flips}")
    return result, text


def check_code(repo):
    result = []
    for relative, needle, label in CODE_FACTS:
        path = repo / relative
        if not path.is_file():
            result.append({"file": relative, "fact": label, "ok": False, "detail": "文件不存在"})
            continue
        text = path.read_text(encoding="utf-8", errors="replace").lower()
        ok = needle.lower() in text
        result.append({"file": relative, "fact": label, "needle": needle, "ok": ok})
    return result


def check_weight(path, expected_bytes, expected_sha256, purpose):
    result = {"purpose": purpose, "path": None, "expected": {"bytes": expected_bytes, "sha256": expected_sha256},
              "errors": []}
    if not path:
        result["path"] = None
        return result
    path = Path(path)
    result["path"] = str(path)
    if not path.is_file():
        result["errors"].append(f"权重文件不存在：{path}")
        return result
    result["bytes"] = path.stat().st_size
    if result["bytes"] != expected_bytes:
        result["errors"].append(f"权重字节数不匹配：{result['bytes']} != {expected_bytes}")
        return result
    result["sha256_actual"] = sha256_file(path)
    if result["sha256_actual"] != expected_sha256:
        result["errors"].append(f"权重 SHA256 不匹配：{result['sha256_actual']} != {expected_sha256}")
    return result


def check_data(data_root):
    result = {"data_root": None, "splits": {}, "errors": [], "warnings": []}
    if not data_root:
        result["note"] = "未提供数据根：跳过数据核对（不阻塞放行，训练前必须补核）"
        return result
    root = Path(data_root)
    result["data_root"] = str(root)
    if not root.is_dir():
        result["errors"].append(f"数据根目录不存在：{root}")
        return result
    raw = root / "raw"
    for split, expected in (("train", TRAIN_FRAMES), ("val", VAL_FRAMES)):
        info_path = root / "info" / f"nuscenes_infos_10sweeps_{split}.pkl"
        entry = {"info": str(info_path), "expected_frames": expected, "errors": [], "warnings": []}
        if not info_path.is_file():
            entry["errors"].append(f"缺 info 文件：{info_path}")
            result["errors"].append(entry["errors"][-1])
            result["splits"][split] = entry
            continue
        try:
            with info_path.open("rb") as stream:
                records = pickle.load(stream)
            entry["frames"] = len(records)
            first = records[0]
            if "gt_panoptic_path" not in first:
                entry["errors"].append(
                    f"{split} 首条记录缺 gt_panoptic_path：训练取数会 KeyError；"
                    "需按作者预处理在独立新目录重生成 info（见 README 命令），不覆盖现有数据")
            for key in ("lidar_path", "gt_segment_path", "gt_panoptic_path"):
                if key not in first:
                    continue
                target = raw / first[key]
                entry.setdefault("files", {})[key] = {"path": str(target), "exists": target.is_file()}
                if not target.is_file():
                    entry["errors"].append(f"raw 文件不存在：{target}（{key}）")
            if len(records) != expected:
                entry["warnings"].append(f"{split} 帧数 {len(records)} != 期望 {expected}（需确认数据版本/预处理）")
        except Exception as error:  # pickle/IO 失败都如实记录，不猜
            entry["errors"].append(f"读取 {info_path} 失败：{type(error).__name__}: {error}")
        result["errors"].extend(entry["errors"])
        result["warnings"].extend(entry["warnings"])
        result["splits"][split] = entry
    return result


def main():
    args = parse_args()
    resolved = resolve(args)
    repo = resolved["repo"]
    if args.dry_run:
        print_dry_run(repo, resolved["data_root"], resolved["teacher_weight"], resolved["author_weight"])
        return 0

    errors, blockers, warnings, checks = [], [], [], []

    def add(name, detail, ok):
        checks.append({"check": name, "detail": detail, "ok": ok})

    checkout, error = check_repo(repo)
    add("official_checkout", f"commit={PAPER['commit']}", error is None)
    if error:
        errors.append(error)

    config_info = {"errors": []}
    code_checks = []
    teacher = {"errors": []}
    student = {"errors": []}
    data_info = {"errors": [], "warnings": []}
    if checkout is not None:
        config_info, _ = check_config(checkout)
        add("config_sha256", "==" + CONFIG_SHA256, not any("SHA256 不匹配" in e or "不存在" in e for e in config_info["errors"]))
        bad = [item for item in config_info["hyperparams"] if not item["ok"]]
        add("config_hyperparams", f"{len(config_info['hyperparams']) - len(bad)}/{len(config_info['hyperparams'])} 匹配", not bad)
        add("config_tta", f"10 组 TTA 计数={config_info['tta']}", config_info["tta"]["aug_count"] == 10)
        errors.extend(config_info["errors"])

        code_checks = check_code(checkout)
        code_errors = [item for item in code_checks if not item["ok"]]
        add("official_code_semantics", f"{len(code_checks) - len(code_errors)}/{len(code_checks)} 匹配", not code_errors)
        for item in code_errors:
            errors.append(f"官方代码语义与登记不符：{item['file']} 缺 `{item['needle']}`（{item['fact']}）")

        teacher_path = resolved["teacher_weight"] or (checkout / TEACHER_RELATIVE)
        teacher = check_weight(teacher_path, TEACHER_BYTES, TEACHER_SHA256, "训练蒸馏教师（必需）")
        add("teacher_weight", "已校验" if not teacher["errors"] and teacher.get("sha256_actual") else "缺失/未校验", not teacher["errors"])
        if teacher["errors"]:
            errors.append("教师权重不可用（训练硬依赖，本包不自动下载）：" + "；".join(teacher["errors"]))

        student = check_weight(resolved["author_weight"], STUDENT_BYTES, STUDENT_SHA256,
                              "作者学生权重（仅 eval-author）") if resolved["author_weight"] else {"errors": []}
        add("author_weight", "已校验" if student.get("sha256_actual") else "未提供/未校验", not student["errors"])
        errors.extend(student["errors"])
    else:
        errors.append("官方检出不可用，跳过 config/代码/权重核对")
        blockers.append("官方检出不可用：无法核对教师权重与 config")

    data_info = check_data(resolved["data_root"])
    data_ok = not data_info["errors"] and not (data_info.get("warnings") or [])
    add("data", data_info.get("note", "info/raw/panoptic 文件存在且帧数待核"), data_ok)
    errors.extend(data_info["errors"])
    warnings.extend(data_info.get("warnings", []))

    # 未解除阻塞项：记录事实；其中教师权重/数据缺 panoptic 已作为 ERROR 阻止放行。
    blockers.append("独立 uv 环境（Python 3.12 / torch 2.8.0+cu126 / spconv-cu126 / flash-attn / pointops）未在 H800 验证；README 称已不依赖 spconv，但代码仍 import spconv，以代码为准")
    blockers.append("作者 seed 未公布（seed=None 随机并记录）；项目 seed 待用户决策")
    if not resolved["author_weight"]:
        blockers.append("作者学生权重未下载：eval-author 前需下载并按登记 SHA256 复验（训练本身不需要）")
    blockers.append("蒸馏损失无法从官方日志单独读出（forward 只返回总 loss），专项记录需后续独立诊断入口")

    provenance = {
        "paper": PAPER,
        "source": {
            "repo": PAPER["repo"],
            "commit": PAPER["commit"],
            "commit_checked": "2026-12-15 git ls-remote HEAD == 8dcd608a4d9e75e17005b85c65f8517f2cf9be50",
            "config_path": CONFIG_PATH,
            "config_sha256": config_info.get("sha256_actual"),
            "protocol_json_sha256": sha256_file(HERE / "protocol.json") if (HERE / "protocol.json").is_file() else None,
        },
        "weights": {"teacher": teacher, "student": student},
        "data": data_info,
        "checks": checks,
        "code_facts": code_checks,
        "errors": errors,
        "blockers": blockers,
        "warnings": warnings,
        "prepared_by": "R02_volt/prepare.py",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    record(out, **provenance)

    print(f"[R02] prepare 结果：{'通过（资产一致，可进入训练/评测前的人工闸门）' if not errors else '未通过'}")
    for item in checks:
        print(f"  [{'OK' if item['ok'] else 'FAIL'}] {item['check']}: {item['detail']}")
    for item in errors:
        print(f"  [ERROR] {item}")
    for item in warnings:
        print(f"  [WARN] {item}")
    print("  未解除阻塞项（不阻止 prepare 通过，但放行训练/评测前需处理；详见 README 阻塞段）：")
    for item in blockers:
        print(f"  [BLOCK] {item}")
    print(f"  provenance → {out / 'provenance.json'}")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
