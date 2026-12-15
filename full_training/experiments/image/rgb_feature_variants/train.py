"""§4.1/§4.2 四组 RGB 特征变体 —— 训练薄封装（复用底座 ``_rgb_base/train.py`` 的完整循环）。

本文件只做三件事，其余（数据、稀疏标签、增强、损失、优化器、预热+余弦、AMP、每轮验证、
按稀疏 mIoU 选模、检查点与记录）全部原样复用底座入口，不改底座任何文件：

1. ``--variant`` 选四组之一，把本包 ``model.build(variant)`` 接到底座的建网点——底座只调用
   ``modelmod.RGBSparseSegmentor.build(hidden=..., classes=...)``，因此换一个 ``modelmod`` 替身
   即可（``model.loop_shim``）；
2. 把底座 ``paths.TREATMENT`` 改成该变体的 treatment，使 ``status.json`` / ``train.log`` /
   ``summary.json`` 与**检查点身份**带上变体名——四组权重因此不能互串（评测端
   ``checkpoint.load_best`` 会核对 treatment）；
3. 先按本包配置核对协议（50 轮 / 单卡全局 12 / seed 24549500 / 同标签与评测点 / 同增强 /
   同调度 / 同选模），再把其余命令行参数原样转给底座入口。

四组共用同一冻结 DINOv2-L/14 与同一分类头初值（底座 ``initialize_head`` + ``HEAD_SEED``），
残差分支末层零初始化，因此 step 0 的输出与「原块语义」逐元素相同（``smoke.py`` 断言）。

用法（服务器，单卡；从 ``full_training`` 目录执行）：

    python experiments/image/rgb_feature_variants/train.py --variant semantic_detail \\
        --paths configs/paths.local.json \\
        --config experiments/image/rgb_feature_variants/configs/rgb_feature_variants_50ep.json \\
        --gpu 0 --out runs/image_rgb_feature_variants/semantic_detail
    # 续训：同一 --out 加 --resume（协议/编码器指纹/变体必须一致）
    # 调试子集：--limit 200 --allow-subset（不得当协议成绩）

产物与底座完全一致：``epochs.csv``、``trajectory.jsonl``、``scene_confusion.npz``、
``summary.json``、``status.json``、``config.py``、``first_step.json``、``train.log``、
``model/model_best.pth``、``model/model_resume.pth``（训练期覆盖式，正常结束后删除）。
其中 ``summary.json`` 的 ``model`` 字段（``model.describe()``）换成该变体的结构与参数量；
``summary.json`` 顶层的 ``group`` 文本沿用底座文件（变体组名见 ``model.group``）。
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
base_train = load_module(BASE / "train.py", "rgb_feature_variants_base_train")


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
        description="§4.1/§4.2 RGB 特征变体训练（薄封装：复用底座循环，只换模型）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="其余参数原样转给底座 train.py：--paths/--out/--gpu/--resume/--limit/--allow-subset")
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
    base_paths.TREATMENT = variant_treatment          # status/日志/检查点身份带上本组名
    base_train.modelmod = own.loop_shim(args.variant)
    print(f"[rgb_feature_variants] variant={args.variant} treatment={variant_treatment}\n"
          f"[rgb_feature_variants] config={config_path}\n"
          f"[rgb_feature_variants] 复用底座循环：{BASE / 'train.py'}", flush=True)
    # sys.argv[0] 里带上 --variant，使底座记录的命令行可追溯（argparse 只把它当 prog 名）
    sys.argv = [f"{sys.argv[0]} --variant {args.variant}"] + forwarded
    try:
        base_train.main()
    finally:
        base_paths.TREATMENT = original


if __name__ == "__main__":
    main()
