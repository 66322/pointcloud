"""R01 LitePT-S：官方复现准备检查（不 clone、不改官方文件、不下载权重）。

复用项目既有资产，不另写一套哈希/校验：
- ``pointcloud_lab.point_backbones.LITEPT_COMMIT`` / ``litept_source``：官方检出必须干净且 HEAD 等于固定 commit；
- ``scripts.check_litept_resources``：官方 config 的 SHA256、作者权重的 revision/字节/SHA256 与校验函数；
- ``_shared.record`` / ``_shared.sha256_file``：provenance 落盘与文件哈希。

``--dry-run`` 只打印检查清单，不联网、不打开权重/数据文件、不写文件。
非 dry-run 会核对：检出 commit、config SHA256、关键超参文本、官方代码语义、可选作者权重、
nuScenes info/raw 数据，并把结果写进 ``provenance.json``（默认本目录，可用 --out 改）。
退出码 0 = 可放行；1 = 有错误或阻塞（结果仍写入 provenance.json）。
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]  # .../repos/pointcloud
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "full_training" / "reproduction"))

from _shared import record, sha256_file  # noqa: E402
from pointcloud_lab.point_backbones import LITEPT_COMMIT, litept_source  # noqa: E402
from scripts.check_litept_resources import (  # noqa: E402
    CONFIG_SHA256,
    OFFICIAL_CONFIG,
    WEIGHT_BYTES,
    WEIGHT_REVISION,
    WEIGHT_SHA256,
    resources as check_litept_resources,
)

PAPER = {
    "id": "R01",
    "title": "LitePT: Lighter Yet Stronger Point Transformer",
    "venue": "CVPR 2026 (Highlight)",
    "repo": "https://github.com/prs-eth/LitePT",
    "commit": LITEPT_COMMIT,
    "license": "MIT",
}
CONFIG_PATH = OFFICIAL_CONFIG  # configs/nuscenes/semseg-litept-small-v1m1.py
TRAIN_FRAMES = 28130  # 计划文件与项目统计的期望值，非官方文件
VAL_FRAMES = 6019

# 官方 config 文本中必须逐字出现的协议事实（来自固定 commit 的联网核对）。
# 任一项不匹配 ⇒ config 与登记协议不一致，拒绝放行。
HYPERPARAMS = [
    ("batch_size = 12", "全局 batch 12"),
    ("epoch = 50", "总轮数 50"),
    ("eval_epoch = 50", "训练循环长度 50 ⇒ max_epoch=50, loop=1"),
    ('optimizer = dict(type="AdamW", lr=0.002, weight_decay=0.005)', "AdamW 峰值 .002 / WD .005"),
    ("max_lr=[0.002, 0.0002]", "OneCycle 两组峰值 .002/.0002"),
    ("pct_start=0.04", "OneCycle pct_start .04"),
    ('anneal_strategy="cos"', "OneCycle cos"),
    ("div_factor=10.0", "OneCycle div 10"),
    ("final_div_factor=100.0", "OneCycle final_div 100"),
    ('param_dicts = [dict(keyword="block", lr=0.0002)]', "block 组 lr .0002"),
    ('type="CrossEntropyLoss"', "CE 损失"),
    ('type="LovaszLoss"', "Lovasz 损失"),
    ("mix_prob = 0.8", "Mix3D mix_prob .8"),
    ("enable_amp = True", "AMP 开"),
    ("enc_conv=(True, True, True, False, False)", "前三阶段 Conv、后两阶段无 Conv"),
    ("enc_attn=(False, False, False, True, True)", "后两阶段 Attention、前三阶段无 Attention"),
    ("dec_depths=(0, 0, 0, 0)", "解码块深度 0"),
    ("dec_conv=(False, False, False, False)", "解码无 Conv"),
    ("dec_attn=(False, False, False, False)", "解码无 Attention"),
    ("grid_size=0.05", "体素 0.05 m"),
]

# 官方代码语义（从固定 commit 读出后写入 protocol.json 的结论），核对检出里确实如此。
CODE_FACTS = [
    ("engines/train.py", "self.max_epoch = cfg.eval_epoch", "训练轮数 = eval_epoch"),
    ("engines/train.py", "len(self.train_loader) * self.cfg.eval_epoch", "OneCycle total_steps"),
    ("engines/defaults.py", "cfg.batch_size_per_gpu = cfg.batch_size // world_size", "每卡 batch = 全局 // 卡数"),
    ("engines/defaults.py", "cfg.data.train.loop = cfg.epoch // cfg.eval_epoch", "数据循环 = epoch // eval_epoch"),
    ("engines/defaults.py", "cfg.seed = get_random_seed()", "seed=None 时随机生成并记录"),
    ("engines/hooks/evaluator.py", "Val result: mIoU/mAcc/allAcc", "验证指标行格式"),
    ("engines/hooks/evaluator.py", "Class_{idx}-{name} Result: iou/accuracy", "逐类指标行格式"),
    ("engines/hooks/misc.py", "Best validation {} updated to", "按 mIoU 选模"),
    ("engines/hooks/misc.py", "Start Precise Evaluation", "训练结束精测"),
    ("engines/hooks/misc.py", "model_best.pth", "最佳权重文件名"),
]
TTA_SCALES = ("0.9", "0.95", "1", "1.05", "1.1")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", help="官方 LitePT 检出目录（也可由 --paths 的 litept_repo 给出）")
    parser.add_argument("--data-root", help="nuScenes 根目录（含 info/ 与 raw/；也可由 --paths 的 data_root 给出）")
    parser.add_argument("--author-weight", help="可选：已下载的作者模型 model_best.pth")
    parser.add_argument("--paths", help="可选 JSON：litept_repo/litept_commit/data_root/author_weight")
    parser.add_argument("--out", default=str(HERE), help="provenance.json 写入目录（默认本包目录）")
    parser.add_argument("--dry-run", action="store_true", help="只打印检查清单，不读文件、不写文件")
    return parser.parse_args()


def resolve(args):
    paths = {}
    if args.paths:
        paths = json.loads(Path(args.paths).read_text(encoding="utf-8"))
    pin = paths.get("litept_commit", LITEPT_COMMIT)
    if pin != LITEPT_COMMIT:
        raise SystemExit(f"paths 中 litept_commit={pin} 与固定 commit {LITEPT_COMMIT} 不一致，拒绝继续")
    return {
        "repo": args.repo or paths.get("litept_repo"),
        "data_root": args.data_root or paths.get("data_root"),
        "author_weight": args.author_weight or paths.get("author_weight"),
    }


def print_dry_run(repo, data_root, author_weight):
    print("[R01] LitePT-S 官方复现 prepare 检查清单（dry-run：不联网、不读权重/数据、不写文件）")
    print("固定来源：")
    print(f"  repo          = {PAPER['repo']}")
    print(f"  commit        = {LITEPT_COMMIT}（2026-12-15 联网核对为上游 HEAD；项目常量 LITEPT_COMMIT 同值）")
    print(f"  config        = {CONFIG_PATH}")
    print(f"  config sha256 = {CONFIG_SHA256}（期望；与 scripts/check_litept_resources.py 登记一致）")
    print("检查项：")
    checks = [
        "1. 官方检出存在、干净且 HEAD == commit（复用 pointcloud_lab.point_backbones.litept_source）",
        "2. 官方 config 存在且 SHA256 == 期望（复用 scripts.check_litept_resources.resources）",
        f"3. config 关键超参文本一致（{len(HYPERPARAMS)} 项：batch/epoch/AdamW/LR/WD/OneCycle/loss/增强/结构）",
        f"4. 官方代码语义一致（{len(CODE_FACTS)} 项：max_epoch=eval_epoch、batch//world、seed 随机、选模、精测）",
        "5. 精测 TTA = 10 组（5 尺度 × 原向/翻转，从 config test_cfg 计数核对）",
        "6. [可选] 作者权重存在且字节/SHA256 == 登记值（复用 check_litept_resources --author-weight 逻辑）",
        f"7. 数据：info/nuscenes_infos_10sweeps_{{train,val}}.pkl（期望 {TRAIN_FRAMES}/{VAL_FRAMES} 帧）"
        " 且首条记录的 raw/lidar、raw/lidarseg 文件存在",
        "8. 写 provenance.json（含 environment）",
    ]
    for line in checks:
        print(f"  [ ] {line}")
    print("当前参数：")
    print(f"  repo          = {repo or '<未提供；服务器用 --repo 或 paths.litept_repo>'}")
    print(f"  data_root     = {data_root or '<未提供；服务器用 --data-root 或 paths.data_root>'}")
    print(f"  author_weight = {author_weight or '<未提供；仅 eval-author 需要，缺省不阻塞训练>'}")
    print("阻塞项（放行前需要）：")
    print("  - 官方检出与 CUDA 算子（Torch 2.4.1/cu124、spconv、FlashAttention、PointROPE sm_90）未在 H800 验证")
    print("  - 作者权重未下载（只登记 URL/SHA）；评测前用 check_litept_resources --author-weight 复验")
    print("  - 服务器 nuScenes 10sweeps 数据（info/raw/lidarseg）未核实")
    print("  - 作者 seed 未公布（seed=None 随机并记录）；拟用项目值 28024989 需用户确认")
    print("提示：本 dry-run 不做任何网络/文件读取；服务器上去掉 --dry-run 运行即执行全部核对。")


def check_repo(repo):
    """复用项目常量与校验函数：检出必须干净且等于固定 commit。"""
    if not repo:
        return None, "未提供 --repo / paths.litept_repo"
    repo = Path(repo)
    if not repo.is_dir():
        return None, f"官方检出目录不存在：{repo}"
    try:
        checkout = litept_source({"litept_repo": str(repo), "litept_commit": LITEPT_COMMIT})
    except ValueError as error:
        return None, f"litept_source 校验失败：{error}"
    return checkout, None


def check_config(checkout):
    """复用 scripts.check_litept_resources.resources 校验 config SHA256，并核对关键超参文本。"""
    result = {"path": str(Path(checkout) / CONFIG_PATH), "errors": [], "hyperparams": [], "tta": {}}
    try:
        info = check_litept_resources(str(checkout))
    except ValueError as error:
        result["errors"].append(f"官方 config 校验失败：{error}")
        return result, None
    result["sha256_expected"] = CONFIG_SHA256
    result["sha256_actual"] = info["config_sha256"]
    result["license"] = info["source_license"]
    text = (Path(checkout) / CONFIG_PATH).read_text(encoding="utf-8").replace("\r\n", "\n")
    for needle, label in HYPERPARAMS:
        ok = needle in text
        result["hyperparams"].append({"check": label, "needle": needle, "ok": ok})
        if not ok:
            result["errors"].append(f"config 缺少/改动了协议项：{label}（期望出现 `{needle}`）")
    scales = {scale: text.count(f"scale=[{scale}, {scale}]") for scale in TTA_SCALES}
    flips = text.count('RandomFlip", p=1')
    result["tta"] = {"scale_pair_counts": scales, "flip_all_entries": flips,
                     "aug_count": 2 * sum(1 for v in scales.values() if v >= 2) if flips == 5 else None}
    if flips != 5 or any(count < 2 for count in scales.values()):
        result["errors"].append(f"test_cfg aug_transform 与登记的 10 组 TTA 不符：scales={scales}, flip={flips}")
    return result, text


def check_code(checkout):
    result = []
    for relative, needle, label in CODE_FACTS:
        path = Path(checkout) / relative
        if not path.is_file():
            result.append({"file": relative, "fact": label, "ok": False, "detail": "文件不存在"})
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        ok = needle in text
        result.append({"file": relative, "fact": label, "needle": needle, "ok": ok})
    return result


def check_weight(checkout, weight):
    result = {"expected": {"revision": WEIGHT_REVISION, "bytes": WEIGHT_BYTES, "sha256": WEIGHT_SHA256},
              "local": None, "verified": None, "errors": []}
    if not weight:
        result["local"] = None
        result["note"] = "未提供作者权重（本包不自动下载；eval-author 前需下载并复验）"
        return result
    path = Path(weight)
    result["local"] = str(path)
    if not path.is_file():
        result["errors"].append(f"作者权重文件不存在：{path}")
        return result
    try:
        info = check_litept_resources(str(checkout), str(path))
    except ValueError as error:
        result["errors"].append(f"作者权重校验失败：{error}")
        return result
    result["verified"] = info.get("official_eval_checkpoint")
    if result["verified"] is None:
        result["errors"].append("check_litept_resources 未返回 official_eval_checkpoint")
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
            entry["keys"] = sorted(k for k in ("lidar_path", "gt_segment_path") if k in first)
            for key in ("lidar_path", "gt_segment_path"):
                if key not in first:
                    entry["errors"].append(f"首条记录缺 {key}")
                    continue
                target = raw / first[key]
                entry.setdefault("files", {})[key] = {"path": str(target), "exists": target.is_file()}
                if not target.is_file():
                    entry["errors"].append(f"raw 文件不存在：{target}")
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
    repo, data_root, author_weight = resolved["repo"], resolved["data_root"], resolved["author_weight"]
    if args.dry_run:
        print_dry_run(repo, data_root, author_weight)
        return 0

    errors, blockers, warnings, checks = [], [], [], []

    def add(name, detail, ok):
        checks.append({"check": name, "detail": detail, "ok": ok})

    checkout, error = check_repo(repo)
    add("official_checkout", f"commit={LITEPT_COMMIT}", error is None)
    if error:
        errors.append(error)

    config_info = {"errors": []}
    code_checks = []
    weight_info = {"errors": []}
    data_info = {"errors": [], "warnings": []}
    if checkout is not None:
        config_info, _ = check_config(checkout)
        add("config_sha256", "==" + CONFIG_SHA256, not any("校验失败" in e for e in config_info["errors"]))
        bad = [h for h in config_info["hyperparams"] if not h["ok"]]
        add("config_hyperparams", f"{len(config_info['hyperparams']) - len(bad)}/{len(config_info['hyperparams'])} 匹配", not bad)
        add("config_tta", f"10 组 TTA 计数={config_info['tta']}", config_info["tta"]["aug_count"] == 10)
        errors.extend(config_info["errors"])

        code_checks = check_code(checkout)
        code_errors = [c for c in code_checks if not c["ok"]]
        add("official_code_semantics", f"{len(code_checks) - len(code_errors)}/{len(code_checks)} 匹配", not code_errors)
        for item in code_errors:
            errors.append(f"官方代码语义与登记不符：{item['file']} 缺 `{item['needle']}`（{item['fact']}）")

        weight_info = check_weight(checkout, author_weight)
        add("author_weight", "已校验" if weight_info.get("verified") else "未提供/未校验", not weight_info["errors"])
        errors.extend(weight_info["errors"])
    else:
        errors.append("官方检出不可用，跳过 config/代码/权重核对")

    data_info = check_data(data_root)
    data_ok = not data_info["errors"] and not (data_info.get("warnings") or [])
    add("data", data_info.get("note", "info/raw 文件存在且帧数待核"), data_ok)
    errors.extend(data_info["errors"])
    warnings.extend(data_info.get("warnings", []))

    # 未解除阻塞项：记录事实，不阻止 prepare 通过（训练/评测放行前必须逐项处理）。
    if not author_weight:
        blockers.append("作者权重未下载：eval-author 前需下载并核对字节/SHA256（训练本身不需要）")
    blockers.append("官方环境（Torch 2.4.1/cu124 + spconv + FlashAttention + PointROPE）未在 H800 验证；需先按 docs/PROPOSAL_RUNBOOK.md 做独立环境冒烟")
    blockers.append("作者 seed 未公布（seed=None 随机并记录）；是否固定项目值 28024989 待用户确认")

    provenance = {
        "paper": PAPER,
        "source": {
            "repo": PAPER["repo"],
            "commit": LITEPT_COMMIT,
            "commit_checked": "2026-12-15 git ls-remote HEAD == 436d04801c8151faebe66a1b2d368a9711e7e6aa",
            "config_path": CONFIG_PATH,
            "config_sha256": config_info.get("sha256_actual"),
            "protocol_json_sha256": sha256_file(HERE / "protocol.json") if (HERE / "protocol.json").is_file() else None,
        },
        "weights": weight_info,
        "data": data_info,
        "checks": checks,
        "code_facts": code_checks,
        "errors": errors,
        "blockers": blockers,
        "warnings": warnings,
        "prepared_by": "R01_litept/prepare.py",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    record(out, **provenance)

    print(f"[R01] prepare 结果：{'通过（资产一致，可进入训练/评测前的人工闸门）' if not errors else '未通过'}")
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
