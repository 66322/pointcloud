"""A01 AnyUp 五方案：离线可行性核对（不训练、不下载、不建模型、不改任何官方仓库）。

只读检查项：
- AnyUp 检出目录 / commit / 干净度 / anyup_paper.pth 的 SHA-256；
- DITR checkout、378×672 配置、固定 checkpoint 是否存在（含 SHA 记录）；
- DINOv2-L/14 的 HF 缓存目录（离线加载前提）；
- 目标网格 37×66 的纯算术假设（518/14、924/14）与『非整数倍率』结论。

``--dry-run`` 永远退出 0（缺件全部记成 verified=false，本机/服务器都能跑）；
不带 ``--dry-run`` 时任一必需项失败退出 1，不静默继续。
provenance 写到本目录 ``provenance.json``（由 ``_shared.record`` 生成，含环境与全部检查项）。
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # full_training/reproduction，供 import _shared

from _shared import git_head, record, sha256_file, write_json  # noqa: E402

REPO = HERE.parents[2]  # A01_anyup -> reproduction -> full_training -> 仓库根

# 固定值：来自 git ls-remote、GitHub releases 发布页与 docs/PROPOSAL_RUNBOOK.md:618-651
ANYUP_PIN = "351807a9c4287368732cc247f26c7c81c9139af4"
ANYUP_WEIGHT_SHA = "9d035c0f27114a6f32bdd3d8ed93b6cd39dad4b8f8bf94e69fddbfbf022901b2"
ANYUP_WEIGHT_URL = "https://github.com/wimmerth/anyup/releases/download/checkpoint/anyup_paper.pth"

PATCH = 14
BASELINE_HW = (378, 672)
TARGET_HW = (518, 924)
EXPECTED_BASELINE_GRID = (27, 48)
EXPECTED_TARGET_GRID = (37, 66)


def absolute(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def grid_of(hw):
    return (hw[0] // PATCH, hw[1] // PATCH)


def check(name, required, ok, detail):
    return {"name": name, "required": bool(required), "ok": bool(ok), "detail": detail}


def path_check(raw, key, *, required, kind):
    """检查 paths.local.json 里的一个路径键。"""
    value = raw.get(key)
    if not value:
        return check(key, required, False, "paths.local.json 未提供该键")
    path = absolute(value)
    if kind == "dir":
        return check(key, required, path.is_dir(), f"{path}")
    return check(key, required, path.is_file(), f"{path}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", default=str(REPO / "configs" / "paths.local.json"),
                        help="paths.local.json（默认 仓库/configs/paths.local.json）")
    parser.add_argument("--out", type=Path, required=True, help="核对结果的服务器目录")
    parser.add_argument("--dry-run", action="store_true",
                        help="只核对不设门槛：缺件记为 verified=false 并退出 0")
    args = parser.parse_args()

    paths_file = absolute(args.paths)
    raw, load_error = {}, None
    if paths_file.is_file():
        try:
            raw = json.loads(paths_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            load_error = f"JSON 解析失败：{error}"
    else:
        load_error = "文件不存在"

    checks = []
    checks.append(check("paths_file", True, paths_file.is_file() and load_error is None,
                        f"{paths_file}" + (f"（{load_error}）" if load_error else "")))

    # ---- AnyUp 检出：commit 必须等于固定值，且工作区干净
    anyup_commit = raw.get("anyup_commit") or ANYUP_PIN
    fallback = "" if raw.get("anyup_commit") else "（paths 未提供 anyup_commit，退回固定默认值）"
    checks.append(check("anyup_commit", True, anyup_commit == ANYUP_PIN,
                        f"paths={anyup_commit} 固定={ANYUP_PIN}{fallback}"))
    anyup_repo = raw.get("anyup_repo")
    if anyup_repo and Path(absolute(anyup_repo)).is_dir():
        try:
            state = git_head(absolute(anyup_repo))
            checks.append(check("anyup_repo_clean", True, not state["dirty"],
                                f"sha={state['sha']} dirty={state['dirty']}"))
            checks.append(check("anyup_repo_commit", True, state["sha"] == ANYUP_PIN,
                                f"HEAD={state['sha']} != {ANYUP_PIN}" if state["sha"] != ANYUP_PIN
                                else f"HEAD={state['sha']}"))
        except ValueError as error:
            checks.append(check("anyup_repo_git", True, False, str(error)))
    else:
        checks.append(check("anyup_repo", True, False,
                            "paths.local.json 未提供 anyup_repo 或目录不存在；"
                            "按 docs/PROPOSAL_RUNBOOK.md:622-649 在服务器检出并写入"))

    # ---- AnyUp 论文权重：SHA 必须与发布页一致
    weight_value = raw.get("anyup_paper_weight")
    if weight_value and Path(absolute(weight_value)).is_file():
        weight_path = absolute(weight_value)
        actual = sha256_file(weight_path)
        checks.append(check("anyup_paper_weight_sha256", True, actual == ANYUP_WEIGHT_SHA,
                            f"{weight_path} sha256={actual}"
                            + ("" if actual == ANYUP_WEIGHT_SHA
                               else f" != {ANYUP_WEIGHT_SHA}（来源 {ANYUP_WEIGHT_URL}）")))
    else:
        checks.append(check("anyup_paper_weight", True, False,
                            "paths.local.json 未提供 anyup_paper_weight 或文件不存在；"
                            f"下载 {ANYUP_WEIGHT_URL} 后按 {ANYUP_WEIGHT_SHA} 校验"))

    # ---- DITR：上游 checkout、378×672 配置、固定 checkpoint
    checks.append(path_check(raw, "ditr_root", required=True, kind="dir"))
    checks.append(path_check(raw, "config", required=True, kind="file"))
    checks.append(path_check(raw, "l2_control_weight", required=True, kind="file"))
    if raw.get("l2_control_weight") and Path(absolute(raw["l2_control_weight"])).is_file():
        weight_path = absolute(raw["l2_control_weight"])
        checks.append(check("ditr_weight_sha256", False, True,
                            f"{weight_path} sha256={sha256_file(weight_path)}"
                            "（记录值；A01 要求五方案共用此 checkpoint，路径/SHA 需写入运行记录）"))
    else:
        checks.append(check("ditr_weight_sha256", False, False, "无可读 checkpoint，未计算 SHA"))

    # ---- 数据与 DINOv2 缓存
    checks.append(path_check(raw, "data_root", required=True, kind="dir"))
    checks.append(path_check(raw, "hf_cache", required=True, kind="dir"))
    checks.append(path_check(raw, "info", required=False, kind="dir"))

    # ---- 目标网格假设（纯算术，不依赖数据）
    baseline_grid = grid_of(BASELINE_HW)
    target_grid = grid_of(TARGET_HW)
    checks.append(check("baseline_grid_27x48", True, baseline_grid == EXPECTED_BASELINE_GRID,
                        f"{BASELINE_HW} / patch {PATCH} = {baseline_grid}"))
    checks.append(check("target_grid_37x66", True, target_grid == EXPECTED_TARGET_GRID,
                        f"{TARGET_HW} / patch {PATCH} = {target_grid}"))
    integer_scale = (target_grid[0] % baseline_grid[0] == 0
                     and target_grid[1] % baseline_grid[1] == 0)
    checks.append(check("target_is_integer_scale_of_native", False, integer_scale,
                        f"scale=({target_grid[0] / baseline_grid[0]:.4f}, "
                        f"{target_grid[1] / baseline_grid[1]:.4f}); "
                        "非整数倍率 → 现有 phase4_hooks._wrap_get_image_feat 的整数 scale "
                        "与 image_branch.official_anyup_grid 的硬编码 2× 都不能直接表达 37×66；"
                        "AnyUp 官方 API 本身支持任意 output_size（见 protocol.json 的 api_verification）"))

    protocol_file = HERE / "protocol.json"
    protocol_ok = protocol_file.is_file()
    protocol_grid = None
    if protocol_ok:
        try:
            protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
            protocol_grid = tuple(protocol.get("grids", {}).get("target", {}).get("feature_grid", []))
        except (json.JSONDecodeError, TypeError):
            protocol_ok = False
    checks.append(check("protocol_target_grid_matches", True,
                        protocol_ok and protocol_grid == target_grid,
                        f"protocol={protocol_grid} 计算={target_grid}"))

    # ---- 汇总与 provenance
    failed_required = [item for item in checks if item["required"] and not item["ok"]]
    summary = {"total": len(checks), "failed_required": len(failed_required),
               "dry_run": bool(args.dry_run),
               "ready": not failed_required}
    print(f"[prepare] paths={paths_file}")
    print(f"[prepare] target_grid={target_grid} native_grid={baseline_grid} patch={PATCH}")
    for item in checks:
        mark = "OK  " if item["ok"] else ("MISS" if item["required"] else "note")
        print(f"[{mark}] {item['name']}: {item['detail']}")
    print(f"[prepare] ready={summary['ready']} failed_required={len(failed_required)}/{len(checks)}")

    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    record(output,
           a01_prepare={
               "summary": summary,
               "checks": checks,
               "pins": {"anyup_commit": ANYUP_PIN,
                        "anyup_paper_sha256": ANYUP_WEIGHT_SHA,
                        "anyup_paper_url": ANYUP_WEIGHT_URL,
                        "ditr_checkpoint_candidates": [
                            {"key": "weight", "meaning": "DITR 作者权重（兼容件，已复评 82.48）"},
                            {"key": "l2_control_weight", "meaning": "EXP-L2 control 末轮（已复评 82.320）"},
                        ]},
               "paths_file": str(paths_file),
               "note": "本次只读核对；未下载权重、未 clone 仓库、未建模型、未训练",
           })
    write_json(output / "prepare_report.json",
               {"summary": summary, "checks": checks, "protocol": str(protocol_file)})

    if args.dry_run:
        return 0
    if failed_required:
        print("[prepare] 必需项未通过，未进入评测；补齐后重跑（不要绕过检查）", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
