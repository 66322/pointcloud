"""冻结学生修正头 —— 真实训练入口（只训练新增分类头；学生全程冻结）。

协议（docs/EXPERIMENT_PROPOSALS.md §6.3；通用约定 §2.1–2.2、§10.1–10.2）：

    学生         T0 自训纯点 PTv3 最佳权重（冻结、eval()、归一化统计冻结）
    头           P（纯点上下文）或 V（DINOv2 块向量 + 训练集 PCA）；128→64→16，末层零初始化
    头参数       单头 9,296（P/V 等容量）；P/V **独立训练、配对初始化**（同 seed、同构造顺序，指纹核对）
    轮数/批量    50 轮完整训练、单卡全局 12、种子 28024989
    优化         AdamW 单参数组 lr 0.001、weight decay 0.005；前 5% 更新线性预热，之后余弦到 1e-5
    数据         当前帧、5 cm 网格采样、固定普通前视；**关闭 Mix3D，保留 §2.2 成对点增强与原始投影**
    损失         只在「合格前视投影且有标签点」上算修正后交叉熵（权重 1；空批跳过并记录）
    选模         每轮固定前视全场验证 mIoU 最高者为最佳（同分保留较早轮）
    记录         每轮一行 metrics.jsonl（§10.1 的 epochs.csv 同等日志）：步数、成功更新、各损失、
                 实测 LR、验证 mIoU/mAcc/OA、逐类 IoU 与 TP/FP/FN、最佳与最佳轮、耗时、
                 显存峰值、PCA 解释方差、可修正点数

冻结学生前向用 fp32 推理模式（与 P1 模板的原始点评测口径一致），AMP 只作用于新增分类头。

子命令（服务器）：

    # 1) 训练集拟合一次 PCA（两个学生共用；禁止在验证集拟合）
    python experiments/fusion/frozen_student_correction/train.py --fit-pca \\
        --paths configs/paths.local.json \\
        --config experiments/fusion/frozen_student_correction/configs/correction_50ep.json \\
        --out runs/fsc_pca --gpu 0

    # 2) 四条训练：t0-p / t0-v（T3 就绪后同理加 t3-p / t3-v）
    python experiments/fusion/frozen_student_correction/train.py \\
        --paths configs/paths.local.json \\
        --config experiments/fusion/frozen_student_correction/configs/correction_50ep.json \\
        --student t0 --head p --gpu 0 --out runs/fsc_t0/p
"""
import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

# §6.3 协议常量：训练入口与 smoke.py 共用同一份断言依据
PROTOCOL = {
    "id": "fusion_frozen_student_correction_50ep",
    "epochs": 50,
    "batch_size": 12,                      # 单卡全局 12
    "gpus": 1,
    "seed": 28024989,
    "max_lr": 0.001,
    "min_lr": 0.00001,
    "weight_decay": 0.005,
    "warmup_ratio": 0.05,                  # 前 5% 更新线性预热
    "mix_prob": 0.0,                       # §6.3 关闭场景混合（Mix3D）
    "feature_dims": 64,
    "classes": 16,
    "parameters": 9296,
    "validation_frames": 6019,
}


def check_protocol(protocol):
    """训练前核对协议常量：与 §6.3 不符即报错退出，不静默沿用旧设置。"""
    mixture, scheduler = protocol.get("mixture"), protocol.get("scheduler")
    if not isinstance(mixture, dict) or not isinstance(scheduler, dict):
        raise SystemExit("协议缺少 mixture/scheduler 结构（§6.3 要求显式登记关闭 Mix3D 与预热+余弦）")
    try:
        observed = {"epochs": int(protocol["epochs"]), "batch_size": int(protocol["batch_size"]),
                    "seed": int(protocol["seed"]), "max_lr": float(protocol["max_lr"]),
                    "min_lr": float(protocol["min_lr"]),
                    "weight_decay": float(protocol["weight_decay"]),
                    "warmup_ratio": float(scheduler["warmup_ratio"]),
                    "mix_prob": float(mixture["mix_prob"])}
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"协议字段缺失或不合法（§6.3）：{error}") from None
    for key, expected in (("epochs", PROTOCOL["epochs"]),
                          ("batch_size", PROTOCOL["batch_size"]),
                          ("seed", PROTOCOL["seed"]),
                          ("max_lr", PROTOCOL["max_lr"]),
                          ("min_lr", PROTOCOL["min_lr"]),
                          ("weight_decay", PROTOCOL["weight_decay"]),
                          ("warmup_ratio", PROTOCOL["warmup_ratio"]),
                          ("mix_prob", PROTOCOL["mix_prob"])):
        if not math.isclose(observed[key], expected):
            raise SystemExit(f"协议不符（docs/EXPERIMENT_PROPOSALS.md §6.3）："
                             f"{key}={observed[key]}，应为 {expected}")
    if mixture.get("mix3d") is not False:
        raise SystemExit("§6.3 要求关闭场景混合（Mix3D）：mixture.mix3d 必须为 false")
    if mixture.get("geometric_augmentation") is not True:
        raise SystemExit("§6.3 要求保留成对的点增强：mixture.geometric_augmentation 必须为 true")
    if "warmup" not in str(scheduler.get("type", "")).lower():
        raise SystemExit(f"§6.3 的调度必须是预热+余弦：{scheduler.get('type')}")
    if not math.isclose(float(protocol.get("loss_weight", 0.0)), 1.0):
        raise SystemExit("§6.3 只在有效前视标注点上算修正后交叉熵（权重 1.0）")
    if int(protocol.get("feature_dims", -1)) != PROTOCOL["feature_dims"] or \
            int(protocol.get("classes", -1)) != PROTOCOL["classes"]:
        raise SystemExit("特征/类别维数与 §6.3 的 64→16 不符")
    if int(protocol.get("validation_frames", 0)) != PROTOCOL["validation_frames"]:
        raise SystemExit(f"验证帧数应为 {PROTOCOL['validation_frames']}")
    return observed


def learning_rate(step, total_steps, peak_lr=PROTOCOL["max_lr"],
                 warmup_ratio=PROTOCOL["warmup_ratio"], final_lr=PROTOCOL["min_lr"]):
    """第 ``step`` 次**已完成更新之后**的目标 LR：前 5% 线性预热，之后余弦到 1e-5。"""
    total_steps = max(int(total_steps), 1)
    warmup = max(1, int(round(total_steps * float(warmup_ratio))))
    if step < warmup:
        return float(peak_lr) * (step + 1) / warmup
    progress = min((step - warmup) / max(1, total_steps - warmup), 1.0)
    return float(final_lr) + 0.5 * (float(peak_lr) - float(final_lr)) * (
        1.0 + math.cos(math.pi * progress))


def build_scheduler(optimizer, total_steps, protocol):
    """预热 + 余弦的 LambdaLR；总步数 = 协议轮数 × 每轮步数（只有成功更新推进）。"""
    peak = float(protocol["max_lr"])
    warmup_ratio = float(protocol["scheduler"]["warmup_ratio"])
    final_lr = float(protocol["min_lr"])
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: learning_rate(step, total_steps, peak, warmup_ratio,
                                             final_lr) / peak)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True,
                        help="训练输出目录（--fit-pca 时为 PCA 输出目录）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--student", choices=("t0", "t3"), default="t0")
    parser.add_argument("--head", choices=("p", "v"), help="训练哪个头（--fit-pca 时不需要）")
    parser.add_argument("--pca", help="PCA npz；默认取配置 pca.npz")
    parser.add_argument("--epochs", type=int,
                        help="只用于服务器链路验证：覆盖实际训练轮数；LR 调度仍按配置的 50 轮总步数构建")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--val-interval", type=int, default=1,
                        help="每多少个 epoch 做全场验证并更新 model_best.pth（默认 1）")
    parser.add_argument("--fit-pca", action="store_true", help="只拟合训练集 PCA，不训练头")
    return parser.parse_args()


def absolute_path(path):
    """相对路径以**调用者当前目录**为准解析；必须在 os.chdir(ditr_root) 之前调用。"""
    target = Path(path).expanduser()
    return (target if target.is_absolute() else Path.cwd() / target).resolve()


def prepare_output(path, resume):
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


def apply_optimizer_step(scaler, optimizer, scheduler):
    """AMP 正常跳步：溢出时跳过本步并降 scale；只有成功更新才推进调度器。"""
    if scaler is None:
        optimizer.step()
        successful, before_scale, after_scale = True, None, None
    else:
        before_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        after_scale = scaler.get_scale()
        successful = before_scale <= after_scale
    if successful:
        scheduler.step()
    return successful, before_scale, after_scale


def check_finite_loss(loss, where):
    if not bool(torch.isfinite(loss.detach())):
        raise RuntimeError(f"非有限 loss：{where}")


def snapshot_parameters(head, limit=4):
    watched = []
    for name, parameter in sorted(head.named_parameters(), key=lambda item: item[1].numel()):
        if parameter.requires_grad and parameter.grad is not None \
                and bool(parameter.grad.detach().ne(0).any()):
            watched.append((name, parameter, parameter.detach().clone()))
            if len(watched) == limit:
                break
    return watched


def require_effective_updates(updates):
    if updates <= 0:
        raise RuntimeError("训练结束但没有任何有效参数更新（全部被 AMP 跳过），不能标记为完成")


def main():
    args = parse_args()
    if not args.fit_pca and not args.head:
        raise SystemExit("训练模式需要 --head p 或 --head v")
    if args.student == "t3":
        raise SystemExit("T3 学生未就绪：本分支只实现 --student t0。"
                         "T3 需先产出最佳权重（docs/EXPERIMENT_PROPOSALS.md §3），"
                         "并把 paths.local.json 的 t3_weight 指向它，另行确认后再开。")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    import paths as paths_module

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    plan_epochs = int(protocol["epochs"])
    check_protocol(protocol)
    loaded = paths_module.load(args.paths)
    weight = paths_module.student_weight(loaded, args.student)
    if args.epochs:
        protocol = dict(protocol, epochs=int(args.epochs), _plan_epochs=plan_epochs)
    # 所有用户路径都在 chdir 之前解析完
    output = prepare_output(args.out, args.resume and not args.fit_pca)
    pca_path = absolute_path(args.pca if args.pca else protocol["pca"]["npz"])
    for key in ("ditr_root", "data_root", "config", "hf_cache"):
        loaded[key] = str(absolute_path(loaded[key]))
    protocol["_student"] = args.student

    if loaded.get("hf_cache"):
        os.environ.setdefault("HF_HOME", loaded["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    sys.path.insert(0, loaded["ditr_root"])
    os.chdir(loaded["ditr_root"])
    status_path = output / "status.json"
    mode = "fit-pca" if args.fit_pca else f"{args.student}-{args.head}"

    def write_status(status, **extra):
        status_path.write_text(json.dumps({"status": status, "mode": mode, **extra},
                                          ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    write_status("running", gpu=args.gpu)
    try:
        if args.fit_pca:
            run_fit_pca(protocol, loaded, output, weight)
        else:
            run_training(protocol, loaded, output, args, weight, pca_path)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}")
        raise
    write_status("completed")


def setup_config(protocol, loaded, output, *, with_validation):
    """上游配置 + 固定前视数据配置 + default_setup；返回 cfg。"""
    import pipeline
    from pointcept.engines.defaults import default_setup
    from pointcept.utils.env import set_seed

    cfg = pipeline.build_config(loaded, protocol, evaluate=False)
    if float(cfg.mix_prob) != 0.0:
        raise SystemExit(f"§6.3 关闭场景混合（Mix3D）：cfg.mix_prob={cfg.mix_prob}，应为 0")
    cfg.save_path = str(output)
    pipeline.configure_front_data(cfg.data.train, protocol["projection"],
                                  expect_augmentation=True)
    if with_validation:
        pipeline.configure_front_data(cfg.data.test, protocol["projection"], test_mode=True)
        cfg.data.test.test_cfg.aug_transform = [[]]
    cfg = default_setup(cfg)
    set_seed(int(protocol["seed"]))
    cfg.dump(str(output / "config.py"))
    return cfg


def build_datasets(protocol, loaded, cfg, *, with_validation):
    """训练集（§2.2 图像变换 + 点增强 + 5 cm 网格）+ 验证集（固定前视全场、无增强）。"""
    import pipeline
    from pointcept.datasets import build_dataset

    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")
    dataset.get_data = pipeline.FrontFrameReader(dataset, loaded["data_root"],
                                                camera=protocol["camera"], condition="clean")
    validation = None
    if with_validation:
        validation = build_dataset(cfg.data.test)
        expected = protocol.get("validation_frames")
        if expected and len(validation) != expected:
            raise SystemExit(f"验证集帧数 {len(validation)} 与协议登记值 {expected} 不一致")
        validation.get_data = pipeline.FrontFrameReader(
            validation, loaded["data_root"], camera=protocol["camera"], condition="clean")
    return dataset, validation


def _evenly_spaced(total, wanted):
    if total <= wanted:
        return np.arange(total)
    picks = np.linspace(0, total - 1, wanted)
    return np.unique(np.round(picks).astype(np.int64))


def run_fit_pca(protocol, loaded, output, weight):
    """训练集 1,024 帧 × 每帧最多 128 个有投影块 → PCA 1024→64（不白化）。"""
    import frozen
    import pca
    from pointcept.models import build_model

    cfg = setup_config(protocol, loaded, output, with_validation=False)
    dataset, _ = build_datasets(protocol, loaded, cfg, with_validation=False)
    api = frozen.api_module()
    device = torch.device("cuda")
    model = build_model(cfg.model)
    image_parameters = sum(parameter.numel()
                           for name, parameter in model.named_parameters()
                           if frozen.is_image_parameter(name))
    if image_parameters == 0:
        raise SystemExit("模型没有冻结图像编码器参数，无法拟合 PCA")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.to(device)

    names = [str(type(dataset).get_data_name(dataset, index)) for index in range(len(dataset))]
    order = np.argsort(np.asarray(names))
    picks = _evenly_spaced(len(order), int(protocol["pca"]["frames"]))
    per_frame = int(protocol["pca"]["blocks_per_frame"])
    token_hw = tuple(protocol["image"]["token_hw"])
    token_dims = int(protocol["image"]["token_dims"])
    dims = int(protocol["pca"]["dims"])
    vectors, used_frames = [], 0
    for picked in picks:
        frame = dataset[int(order[picked])]
        with torch.inference_mode():
            front, patch = frozen.front_tokens(
                model, api, {"image": frozen.image_batch(frame["image"]).to(device)},
                token_hw=token_hw, token_dims=token_dims)
        uv = np.asarray(frame["lab_uv"]).reshape(-1, 2)
        mask = np.asarray(frame["lab_project_mask"]).reshape(-1).astype(bool)
        if not mask.any():
            continue
        columns = np.clip((uv[mask, 0] / patch).astype(np.int64), 0, token_hw[1] - 1)
        rows = np.clip((uv[mask, 1] / patch).astype(np.int64), 0, token_hw[0] - 1)
        blocks = np.unique(rows * token_hw[1] + columns)
        selection = blocks[_evenly_spaced(len(blocks), per_frame)]
        row_selection, column_selection = selection // token_hw[1], selection % token_hw[1]
        tokens = front[0][:, row_selection, column_selection].transpose(0, 1)
        vectors.append(tokens.float().cpu().numpy())
        used_frames += 1
        if used_frames % 64 == 0:
            print(f"PCA 帧 {used_frames}/{len(picks)}", flush=True)
    if used_frames == 0:
        raise SystemExit("没有任何训练帧带合格投影，无法拟合 PCA")
    matrix = np.concatenate(vectors, axis=0)
    state = pca.fit(matrix, dims=dims)
    written = pca.save(output / Path(protocol["pca"]["npz"]).name, state,
                       frames=used_frames, blocks_per_frame=per_frame,
                       source=f"train split, camera={protocol['camera']}, "
                              f"evenly spaced by sample id, {used_frames} frames")
    report = {"mode": "fit-pca", **pca.summary(state), "frames_used": used_frames,
              "vectors": int(matrix.shape[0]), "file": str(written),
              "student_weight_not_used": str(weight)}
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                         encoding="utf-8")
    print(f"PCA 就绪：{written} frames={used_frames} vectors={matrix.shape[0]} "
          f"解释方差合计={report['explained_variance_total']:.4f}", flush=True)


def run_training(protocol, loaded, output, args, weight, pca_path):
    import checkpoint
    import evaluate as evaluation
    import frozen
    import heads
    import pca
    import pipeline
    from pointcept.datasets import point_collate_fn

    head_kind = args.head
    treatment = f"{args.student}-{head_kind}"
    cfg = setup_config(protocol, loaded, output, with_validation=True)
    dataset, validation = build_datasets(protocol, loaded, cfg, with_validation=True)

    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    paired = pipeline.PairedDataset(dataset, epoch_value, protocol["seed"])
    loader = pipeline.build_train_loader(
        torch, protocol, dataset=paired,
        sampler=pipeline.EpochSampler(paired, epoch_value, protocol["seed"]),
        context=context,
        collate_fn=pipeline.FrontCollator(point_collate_fn, protocol["seed"],
                                          mix_probability=protocol["mixture"]["mix_prob"]),
        worker_init_fn=pipeline.initialize_worker)
    if not len(loader):
        raise SystemExit("训练集小于一个 batch")

    api = frozen.api_module()
    student, installed = frozen.build_student(
        cfg, api, weight,
        sha256=protocol["students"][args.student].get("weight_sha256"),
        feature_dims=int(protocol["feature_dims"]), classes=int(protocol["classes"]))
    device = torch.device("cuda")
    student.to(device)
    pca_state = pca.load(pca_path, dims=int(protocol["pca"]["dims"]))
    # 配对初始化（§6.3）：同 student 的 P/V 必须从完全相同的初始头参数出发 ——
    # 显式按协议种子构造，既不受前面数据/模型构造消耗 RNG 的影响，也不扰动训练随机流。
    torch_state = torch.get_rng_state()
    torch.manual_seed(int(protocol["seed"]))
    head = heads.build_head(int(protocol["feature_dims"]),
                            int(protocol["head_architecture"]["hidden"]),
                            int(protocol["classes"]))
    initial_fingerprint = heads.state_fingerprint(head)
    torch.set_rng_state(torch_state)
    head = head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=float(protocol["max_lr"]),
                                  weight_decay=float(protocol["weight_decay"]))
    # 调度按配置的完整轮数构建（--epochs 只用于链路验证，不缩短调度）
    plan_epochs = int(protocol.get("_plan_epochs", protocol["epochs"]))
    total_steps = plan_epochs * len(loader)
    scheduler = build_scheduler(optimizer, total_steps, protocol)
    amp = bool(protocol["amp"])
    scaler = torch.amp.GradScaler("cuda") if amp else None
    token_hw = tuple(protocol["image"]["token_hw"])
    token_dims = int(protocol["image"]["token_dims"])
    warmup_steps = max(1, int(round(total_steps * float(protocol["scheduler"]["warmup_ratio"]))))
    print(f"[{treatment}] 数据就绪 frames={len(dataset)} 验证={len(validation)} "
          f"batch={loader.batch_size} epochs={protocol['epochs']}/{plan_epochs} "
          f"steps={total_steps} warmup={warmup_steps} mix_prob={protocol['mixture']['mix_prob']} "
          f"head_parameters={heads.head_parameters(head)} amp={amp}", flush=True)
    print(f"[{treatment}] 配对初始化指纹 {initial_fingerprint[:16]}… "
          f"（P/V 必须一致；见 initial_parameters.json）", flush=True)

    best_path = output / "model" / "model_best.pth"
    resume_path = output / "model" / "model_resume.pth"
    metrics_path = output / "metrics.jsonl"
    best = {"epoch": None, "validation": None}
    counters = {"attempts": 0, "updates": 0, "empty_batches": 0}
    verified = bool(args.resume and (output / "first_step.json").is_file())
    epoch_stats = {"steps": 0, "updates": 0, "skipped": 0, "empty": 0,
                   "loss_sum": 0.0, "loss_steps": 0, "selected": 0, "lrs": []}
    initial_path = output / "initial_parameters.json"
    if args.resume and initial_path.is_file():
        recorded = json.loads(initial_path.read_text(encoding="utf-8"))
        if recorded.get("fingerprint") != initial_fingerprint:
            raise SystemExit("续训的初始头参数与记录的配对初始化指纹不一致："
                             f"{recorded.get('fingerprint')} vs {initial_fingerprint}")
    else:
        initial_path.write_text(json.dumps({
            "treatment": treatment, "student": args.student, "head": head_kind,
            "seed": int(protocol["seed"]), "fingerprint": initial_fingerprint,
            "head_parameters": heads.head_parameters(head),
            "note": "§6.3 配对初始化：同 student 的 P/V 两头顶层从完全相同的初始参数出发；"
                    "评测入口比对两份指纹"}, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8")

    def train_batch(batch, batch_index, epoch):
        nonlocal verified
        for key, value in list(batch.items()):
            if torch.is_tensor(value):
                batch[key] = value.cuda(non_blocking=True)
        mask = batch.pop("lab_project_mask").reshape(-1).bool()
        uv = batch.pop("lab_uv").reshape(-1, 2).float()
        batch.pop("lab_depth", None)
        with torch.no_grad():
            output = student(batch)
        feature = output["h"].detach().float()
        scores = output["z"].detach().float()
        with torch.autocast("cuda", enabled=amp):
            if head_kind == "p":
                context = heads.aux_p(feature, batch["coord"], batch["offset"],
                                      radius=float(protocol["neighbor_radius_m"]),
                                      neighbors=int(protocol["max_neighbors"]))
            else:
                with torch.no_grad():
                    front, patch = frozen.front_tokens(student, api, batch,
                                                       token_hw=token_hw,
                                                       token_dims=token_dims)
                context = heads.aux_v(pca_state, front, uv, batch["offset"], patch=patch,
                                      token_hw=token_hw, dims=int(protocol["pca"]["dims"]))
            corrected, _, _ = heads.corrected_scores(scores, head, feature, context, mask)
            target = batch["segment"].reshape(-1).long()
            select = mask & (target >= 0)
            if not bool(select.any()):
                counters["empty_batches"] += 1
                epoch_stats["empty"] += 1
                return None
            loss = torch.nn.functional.cross_entropy(corrected[select].float(), target[select])
        check_finite_loss(loss, f"epoch={epoch} batch={batch_index}")
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        watched, finite = [], True
        if not verified:
            grads = [parameter.grad for parameter in head.parameters()
                     if parameter.grad is not None]
            finite = bool(grads) and all(bool(torch.isfinite(grad).all()) for grad in grads)
            if finite:
                watched = snapshot_parameters(head)
        if scaler is None and not finite:
            raise RuntimeError("非有限梯度（无 AMP 时不能安全跳步）")
        used_lr = float(optimizer.param_groups[0]["lr"])      # 本次更新实际使用的 LR
        successful, before_scale, after_scale = apply_optimizer_step(scaler, optimizer, scheduler)
        counters["attempts"] += 1
        epoch_stats["steps"] += 1
        epoch_stats["selected"] += int(select.sum())
        epoch_stats["loss_sum"] += float(loss.detach())
        epoch_stats["loss_steps"] += 1
        epoch_stats["lrs"].append(used_lr)
        if successful:
            counters["updates"] += 1
            epoch_stats["updates"] += 1
        else:
            epoch_stats["skipped"] += 1
        if not verified and successful:
            changed = [name for name, parameter, before in watched
                       if not torch.equal(parameter.detach(), before)]
            if not changed:
                raise RuntimeError("首次优化器更新没有产生任何参数变化")
            (output / "first_step.json").write_text(json.dumps({
                "status": "passed", "treatment": treatment, "epoch": epoch,
                "batch": batch_index, "loss": float(loss.detach()),
                "updates": counters["updates"], "amp": scaler is not None,
                "updated_parameters": changed,
                "selected_points": int(select.sum())}, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8")
            verified = True
            print(f"首步验证通过：loss={float(loss.detach()):.6f} 更新参数={changed}", flush=True)
            save_checkpoint(epoch, batch_index + 1)
        elif not verified and not successful:
            print(f"AMP 跳步 attempt={counters['attempts']} scale={before_scale}->{after_scale}",
                  flush=True)
        return float(loss.detach())

    def save_checkpoint(epoch, batch):
        checkpoint.save_training_checkpoint(
            resume_path, head, optimizer, scheduler, scaler, treatment=treatment,
            protocol=protocol, epoch=epoch, next_batch=batch,
            attempts=counters["attempts"], updates=counters["updates"], best=best)

    start_epoch, next_batch = 0, 0
    if args.resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        start_epoch, next_batch, attempts, updates, restored = \
            checkpoint.restore_training_checkpoint(
                resume_path, head, optimizer, scheduler, scaler, treatment=treatment,
                protocol=protocol)
        counters["attempts"], counters["updates"] = attempts, updates
        on_disk = checkpoint.load_best_metadata(best_path)
        candidates = [item for item in (restored, on_disk)
                      if item and item.get("validation") and item.get("epoch") is not None]
        if candidates:
            best.update(**max(candidates, key=lambda item: (item["validation"]["miou_pct"],
                                                            item["epoch"])))
        print(f"续训：epoch={start_epoch} next_batch={next_batch} updates={updates}", flush=True)

    started = time.perf_counter()
    for epoch in range(start_epoch, int(protocol["epochs"])):
        epoch_value.value = epoch
        epoch_started = time.perf_counter()
        epoch_stats = {"steps": 0, "updates": 0, "skipped": 0, "empty": 0,
                       "loss_sum": 0.0, "loss_steps": 0, "selected": 0, "lrs": []}
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        for batch_index, packed in enumerate(iter(loader)):
            if epoch == start_epoch and batch_index < next_batch:
                continue
            train_batch(packed.tensors(), batch_index, epoch)
        # §10.1：损失记录未加权值、权重与加权值分开；本组只有一个 CE 项（权重 1）
        weight = float(protocol["loss_weight"])
        mean_loss = epoch_stats["loss_sum"] / max(epoch_stats["loss_steps"], 1)
        train_seconds = time.perf_counter() - epoch_started
        validation_metrics, val_seconds = None, None
        if args.val_interval and (epoch + 1) % args.val_interval == 0:
            val_started = time.perf_counter()
            validation_metrics = evaluation.validation_miou(
                student, api, head, head_kind, validation, pca_state, protocol, device)
            val_seconds = time.perf_counter() - val_started
        peak_memory_mb = (float(torch.cuda.max_memory_allocated(device)) / 2 ** 20
                          if torch.cuda.is_available() else None)
        improved = None
        if validation_metrics is not None:
            improved = (best["validation"] is None
                        or validation_metrics["miou_pct"] > best["validation"]["miou_pct"])
            if improved:
                best.update(epoch=epoch + 1, validation=validation_metrics)
                checkpoint.save_best(best_path, head, treatment=treatment, protocol=protocol,
                                     epoch=epoch + 1, validation=validation_metrics)
                print(f"新最佳头权重：epoch={epoch + 1} "
                      f"val_mIoU={validation_metrics['miou_pct']:.4f}", flush=True)
            else:
                print(f"epoch={epoch + 1} val_mIoU={validation_metrics['miou_pct']:.4f}"
                      f"（未超过最佳 {best['validation']['miou_pct']:.4f}）", flush=True)
        lrs = epoch_stats["lrs"]
        row = {
            "epoch": epoch + 1,
            # 步数与更新
            "steps": epoch_stats["steps"], "steps_updated": epoch_stats["updates"],
            "steps_skipped": epoch_stats["skipped"], "empty_batches": epoch_stats["empty"],
            "attempts": counters["attempts"], "updates": counters["updates"],
            "steps_total_planned": total_steps, "warmup_steps": warmup_steps,
            # 损失（§10.1：未加权、权重、加权值分开）
            "loss_ce": mean_loss, "loss_weight": weight, "loss_ce_weighted": mean_loss * weight,
            "loss_total": mean_loss * weight, "mean_train_loss": mean_loss * weight,
            # 实测学习率（成功更新后）
            "lr_first": lrs[0] if lrs else None, "lr_last": lrs[-1] if lrs else None,
            "lr_max": max(lrs) if lrs else None, "lr_min": min(lrs) if lrs else None,
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
            # 验证
            "val_miou": None if validation_metrics is None else validation_metrics["miou_pct"],
            "val_macc": None if validation_metrics is None else validation_metrics["macc_pct"],
            "val_oa": None if validation_metrics is None else validation_metrics["oa_pct"],
            "val_frames": None if validation_metrics is None else validation_metrics["frames"],
            "val_correctable_points": None if validation_metrics is None
            else validation_metrics["correctable_points"],
            "val_outside_points": None if validation_metrics is None
            else validation_metrics["outside_points"],
            "val_labelled_points": None if validation_metrics is None
            else validation_metrics["labelled_points"],
            "per_class_iou": None if validation_metrics is None
            else validation_metrics.get("per_class"),
            # 最佳与耗时、资源、PCA
            "improved": improved, "best_epoch": best["epoch"],
            "best_val_miou": None if best["validation"] is None
            else best["validation"]["miou_pct"],
            "train_seconds": train_seconds, "val_seconds": val_seconds,
            "epoch_seconds": train_seconds + (val_seconds or 0.0),
            "peak_memory_mb": peak_memory_mb,
            "train_selected_points": epoch_stats["selected"],
            "pca_explained_variance_total": pca.summary(pca_state)["explained_variance_total"],
            "resume_from_epoch": start_epoch + 1 if args.resume else None,
        }
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        save_checkpoint(epoch + 1, 0)
        print(f"epoch {epoch + 1}/{protocol['epochs']} steps={row['steps']} "
              f"updates={row['steps_updated']} loss_ce={mean_loss:.6f} "
              f"lr={row['lr_last']:.6g} train={train_seconds:.0f}s "
              f"val={None if validation_metrics is None else round(validation_metrics['miou_pct'], 4)}",
              flush=True)
    require_effective_updates(counters["updates"])
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也未删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳头权重缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    summary = {"status": "completed", "treatment": treatment, "student": args.student,
               "head": head_kind, "epochs": int(protocol["epochs"]), "plan_epochs": plan_epochs,
               "attempts": counters["attempts"], "updates": counters["updates"],
               "empty_batches": counters["empty_batches"],
               "head_parameters": heads.head_parameters(head),
               "initial_fingerprint": initial_fingerprint,
               "paired_initialization": {"seed": int(protocol["seed"]),
                                         "fingerprint": initial_fingerprint},
               "scheduler": {"type": "LambdaLR(warmup+cosine)", "total_steps": total_steps,
                             "warmup_steps": warmup_steps,
                             "peak_lr": float(protocol["max_lr"]),
                             "final_lr": float(protocol["min_lr"]),
                             "warmup_ratio": float(protocol["scheduler"]["warmup_ratio"])},
               "mixture": {"mix_prob": float(protocol["mixture"]["mix_prob"]), "mix3d": False,
                           "augmentations": cfg.data.train.get("_augmentations", {})},
               "frozen_student": {"weight": str(weight), **installed},
               "wall_seconds": time.perf_counter() - started,
               "best_epoch": best["epoch"], "best_validation": best["validation"],
               "best_checkpoint": str(best_path), "pca": pca.summary(pca_state),
               "record_fields": "metrics.jsonl 每轮一行（§10.1 epochs.csv 同等日志）",
               "protocol": protocol}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                         encoding="utf-8")
    if resume_path.is_file():
        resume_path.unlink()
        print(f"已删除本次恢复权重：{resume_path}", flush=True)
    print(f"训练完成：{treatment} best_epoch={best['epoch']} "
          f"val_mIoU={best['validation']['miou_pct']:.4f}", flush=True)


if __name__ == "__main__":
    main()
