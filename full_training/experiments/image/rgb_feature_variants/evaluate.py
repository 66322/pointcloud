"""§4.1/§4.2 四组 RGB 特征变体 —— 稀疏像素评测薄封装（复用底座 ``_rgb_base/evaluate.py``）。

评测口径与底座完全一致，必须原样引用：

    **这是「投影到的标注像素上的稀疏 mIoU」，不是密集图像 mIoU，也不是点云全场 mIoU。**

本文件只做三件事，其余（验证帧、同一批离线投影评测点、逐类/混淆/场景矩阵/覆盖、无 TTA、
记录与权重身份核对）全部原样复用底座评测入口，不改底座任何文件：

1. ``--variant`` 选四组之一，把本包 ``model.build(variant)`` 接到建网点（``model.loop_shim``）；
2. 把底座 ``paths.TREATMENT`` 改成该变体 treatment，使 ``checkpoint.load_best`` 核对权重
   确实来自同一变体（四组权重不能互串）；``summary.json`` 的 ``treatment`` 因此是本组名；
3. 先按本包配置核对协议，再把其余参数原样转给底座 ``evaluate.py``。

权重来自本包 ``train.py`` 的 ``model/model_best.pth``（只含可训练部分；冻结 DINOv2 评测时
重新从 ``paths.hf_cache`` 离线加载）。

用法（服务器；从 ``full_training`` 目录执行）：

    python experiments/image/rgb_feature_variants/evaluate.py --variant semantic_detail \\
        --paths configs/paths.local.json \\
        --config experiments/image/rgb_feature_variants/configs/rgb_feature_variants_50ep.json \\
        --weight runs/image_rgb_feature_variants/semantic_detail/model/model_best.pth \\
        --gpu 0 --out runs/image_rgb_feature_variants/semantic_detail/eval
    # 调试子集：--limit 200 --allow-subset（不得当协议成绩）

产物与底座一致：``metrics.json``、``per_class.csv``、``scene_confusion.npz``、``summary.json``。
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_rgb_base"


def load_module(path, name):
    """按文件路径加载模块（本包与底座同名，不能靠裸 ``import`` 区分）。"""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


own = load_module(HERE / "model.py", "rgb_feature_variants_model")   # 顺便把底座目录插到 sys.path
import paths as base_paths                                          # noqa: E402  底座协议常量
base_evaluate = load_module(BASE / "evaluate.py", "rgb_feature_variants_base_evaluate")


def resolve_config(default, rest):
    """``--config`` 可能给在本包参数里，也可能在转交底座的参数里（后者优先）。"""
    for index, token in enumerate(rest):
        if token == "--config" and index + 1 < len(rest):
            return rest[index + 1]
        if token.startswith("--config="):
            return token.split("=", 1)[1]
    return default


def main():
    parser = argparse.ArgumentParser(
        description="§4.1/§4.2 RGB 特征变体稀疏像素评测（薄封装：复用底座评测，只换模型）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="其余参数原样转给底座 evaluate.py：--paths/--weight/--out/--gpu/"
               "--split/--limit/--allow-subset")
    parser.add_argument("--variant", required=True, choices=own.VARIANTS, help="四组之一")
    parser.add_argument("--config", default=str(own.CONFIG), help="本包协议 JSON（默认本包配置）")
    args, rest = parser.parse_known_args()
    config_path = resolve_config(args.config, rest)
    own.verify_config(own.load_config(config_path), config_path)   # 底座协议 + 本包常量逐项核对
    forwarded = list(rest)
    if "--config" not in rest and not any(t.startswith("--config=") for t in rest):
        forwarded += ["--config", config_path]

    variant_treatment = own.treatment(args.variant)
    original = base_paths.TREATMENT
    base_paths.TREATMENT = variant_treatment          # 权重身份核对（treatment）与 summary 组名
    base_evaluate.modelmod = own.loop_shim(args.variant)
    print(f"[rgb_feature_variants] variant={args.variant} treatment={variant_treatment}\n"
          f"[rgb_feature_variants] config={config_path}\n"
          f"[rgb_feature_variants] 复用底座评测：{BASE / 'evaluate.py'}", flush=True)
    sys.argv = [f"{sys.argv[0]} --variant {args.variant}"] + forwarded
    try:
        base_evaluate.main()
    finally:
        base_paths.TREATMENT = original


if __name__ == "__main__":
    main()
