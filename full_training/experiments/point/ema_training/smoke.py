"""PTv3 + EMA 0.999 的纯 CPU 结构自检（合成张量，不需要数据/GPU/上游 pointcept）。

只验证**结构与契约**，不代替真实训练或评测：

 1. 协议 JSON 与底座常量逐项一致（`paths.verify_protocol`），EMA 段与 `ema.py` 常量一致，
    主结果在训练前预先指定为 ema；改协议（如 epochs=10）会被拒绝；
 2. 影子**从初始参数复制**：初始时与原参数逐位相同；
 3. EMA 递推手算：三次成功更新后逐元素等于 `0.999×旧值 + 0.001×当前值`；首步是
    `0.999×初始 + 0.001×首步后参数`（与“首次更新后原地初始化”的另一种做法不同，本实验采用前者）；
 4. **AMP 跳步不更新影子**：用假 scaler 复现“溢出 → 跳过 step”与“成功 → step”两条路径，
    跳步时影子与更新计数都不动，且参数本身没被改；
 5. **BN/其它 buffer 不参与**：影子只含可训练参数；训练改变 buffer 后影子不动；换入影子评测时
    buffer 仍是当前模型（原参数）的值；
 6. 影子状态可存取：`state_dict` → 落盘 → 新模型 `load_state_dict` 往返一致（含更新计数/衰减）；
    与模型可训练参数集合不一致时显式报错；
 7. 换入/还原：`shadow_parameters` 期间参数 == 影子，退出后逐位还原原参数（buffer 不变）；
 8. 影子与原参数的差异统计（最大值/均值）与手算一致；
 9. 两份最佳权重互不覆盖：`train.save_best` 写 main（EMA 参数）/ raw 两个文件，角色、轮次与
    权重内容各自独立；主结果文件里存的确实是**影子参数**；
10. `epochs.csv` 列与行对齐，两份指标分列（`val_miou_main` / `val_miou_ema` / `val_miou_raw`），
    写出的表头与行字段一一对应；
11. 同一轮两份验证用同一批样本：`train.validate_pair` 对同一 `dataset` 对象调用两次
    （原参数在前、影子在后），帧数/有效点数不一致直接报错，退出后参数逐位还原。
12. 终评入口的 `--weight main|raw` 解析：角色 → 文件名映射正确，角色不符或不是本实验的
    检查点时显式报错（不静默评测错权重）。

用法：

    python experiments/point/ema_training/smoke.py
"""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))

import torch

import ema as ema_module
import paths as base_paths
import record


def load_local_module(name, filename):
    """按文件加载本目录模块（底座模块会把自己的目录插到 sys.path 最前，
    直接用 `import train` 可能拿到底座 train.py，这里显式按路径加载）。"""
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


training = load_local_module("ema_training_train", "train.py")
evaluation_entry = load_local_module("ema_training_evaluate", "evaluate.py")

TOL = dict(rtol=1e-6, atol=1e-9)


class TinyLinear(torch.nn.Module):
    """两参数的最小模型（weight/bias），用于手算 EMA 递推。"""

    def __init__(self, features=4, classes=3, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.net = torch.nn.Linear(features, classes)
        with torch.no_grad():
            for param in self.net.parameters():
                param.copy_(torch.rand(param.shape, generator=generator) + 0.5)


class TinyBN(torch.nn.Module):
    """带 BN 的最小模型：验证 buffer（running_mean/var/num_batches_tracked）不进入影子。"""

    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(4, 5), torch.nn.BatchNorm1d(5))

    def forward(self, features):
        return self.net(features)


def buffer_values(model):
    return {name: value.detach().clone() for name, value in model.named_buffers()}


def parameter_values(model):
    return {name: param.detach().clone() for name, param in model.named_parameters()}


def same_parameters(left, right):
    return set(left) == set(right) and all(torch.equal(left[name], right[name]) for name in left)


class FakeScaler:
    """复现 GradScaler 的跳步语义：未溢出才真 step；update 后 scale 变成 after。"""

    def __init__(self, before, after):
        self.current = float(before)
        self.after = float(after)

    def get_scale(self):
        return self.current

    def step(self, optimizer):
        if self.current <= self.after:
            optimizer.step()

    def update(self):
        self.current = self.after


class FakeScheduler:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


def main():
    print(f"PTv3 + EMA 0.999 自检（Python {sys.version.split()[0]}，torch {torch.__version__}，CPU）")
    passed = []

    def ok(name, detail=""):
        passed.append(name)
        print(f"[ok] {name}" + (f" — {detail}" if detail else ""))

    # ---------------------------------------------------------------- 1. 协议与常量
    if "pointcept" in sys.modules:
        raise SystemExit("[自检失败] 自检不应导入上游 pointcept")
    protocol_json = json.loads((HERE / "configs" / "ema_50ep.json").read_text(encoding="utf-8"))
    values = base_paths.verify_protocol(protocol_json)      # 与底座常量逐项核对
    ema_block = protocol_json["ema"]
    if float(ema_block["decay"]) != ema_module.EMA_DECAY:
        raise SystemExit(f"[自检失败] 配置 EMA 衰减与 ema.py 常量不一致：{ema_block['decay']}")
    if ema_block["init"] != ema_module.INIT_SOURCE:
        raise SystemExit(f"[自检失败] 配置影子初始化方式与 ema.py 不一致：{ema_block['init']}")
    if ema_block["primary_result"] != ema_module.PRIMARY_RESULT:
        raise SystemExit("[自检失败] 主结果未预先指定为 ema")
    if protocol_json["treatment"] != ema_module.TREATMENT:
        raise SystemExit("[自检失败] 配置 treatment 与 ema.py 常量不一致")
    groups = protocol_json["groups"]
    if groups["base"]["train"] is not False or groups["ema"]["train"] is not True:
        raise SystemExit("[自检失败] 两组（base 复用 P0 不训练 / ema 训练）声明不对")
    if int(protocol_json["validation_runs_per_epoch"]) != 2:
        raise SystemExit("[自检失败] validation_runs_per_epoch 应为 2")
    extra_declared = set(protocol_json["records_extra"]["epochs_csv_extra_columns"])
    if extra_declared != set(training.EXTRA_COLUMNS):
        raise SystemExit("[自检失败] 配置声明的新增列与 train.EXTRA_COLUMNS 不一致")
    broken = json.loads(json.dumps(protocol_json))
    broken["protocol"]["epochs"] = 10
    try:
        base_paths.verify_protocol(broken)
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] 协议被改后 verify_protocol 未报错")
    ok("协议与底座常量一致、EMA 段与 ema.py 一致、主结果预先指定为 ema",
       f"epochs={values['epochs']} batch={values['batch_size']} seed={values['seed']} "
       f"decay={ema_module.EMA_DECAY} init={ema_module.INIT_SOURCE} "
       f"primary={ema_module.PRIMARY_RESULT} 新增列={len(training.EXTRA_COLUMNS)}")

    # ---------------------------------------------------------------- 2/3/8. 递推与差异
    model = TinyLinear()
    initial = parameter_values(model)
    ema = ema_module.ParameterEMA(model, decay=ema_module.EMA_DECAY)
    if not same_parameters(initial, ema.shadow):
        raise SystemExit("[自检失败] 影子没有从初始参数复制")
    ok("影子从初始参数复制（初始与原参数逐位相同）",
       f"{len(ema.shadow)} 个参数 / {sum(v.numel() for v in ema.shadow.values())} 个元素")

    expected = {name: value.clone() for name, value in initial.items()}
    sequence = (0.5, -1.25, 2.0)
    for step, value in enumerate(sequence, start=1):
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(value)
            ema.update(model)
        for name, param in model.named_parameters():
            expected[name] = (ema_module.EMA_DECAY * expected[name]
                              + (1.0 - ema_module.EMA_DECAY) * param.detach())
        if not all(torch.allclose(ema.shadow[name], expected[name], **TOL) for name in expected):
            raise SystemExit(f"[自检失败] 第 {step} 次更新与手算递推不一致")
    if ema.updates != len(sequence):
        raise SystemExit(f"[自检失败] 更新计数错误：{ema.updates}")
    # 首步公式单独核对：0.999×初始 + 0.001×当前（≠ 当前值，说明不是“首步原地初始化”）
    fresh_model = TinyLinear(seed=7)
    fresh_initial = parameter_values(fresh_model)
    fresh = ema_module.ParameterEMA(fresh_model, decay=ema_module.EMA_DECAY)
    with torch.no_grad():
        fresh_model.net.weight.add_(0.25)
        fresh.update(fresh_model)
    hand = {name: (ema_module.EMA_DECAY * fresh_initial[name]
                   + (1.0 - ema_module.EMA_DECAY) * param.detach())
            for name, param in fresh_model.named_parameters()}
    if not all(torch.allclose(fresh.shadow[name], hand[name], **TOL) for name in hand):
        raise SystemExit("[自检失败] 首步 EMA 不是 0.999×初始 + 0.001×当前")
    if torch.allclose(fresh.shadow["net.weight"], fresh_model.net.weight.detach(), **TOL):
        raise SystemExit("[自检失败] 首步影子等于当前参数（说明用了“首步原地初始化”）")
    ok("EMA 递推手算一致（含首步 0.999×初始 + 0.001×当前，区别于首步原地初始化）",
       f"decay={ema_module.EMA_DECAY} 三次更新与首步公式均一致")

    stats = ema.difference_stats(model)
    differences = torch.cat([
        (param.detach() - ema.shadow[name]).abs().reshape(-1)
        for name, param in model.named_parameters()])
    # float32 归约顺序不同会带来 ~1e-7 的差，按相对 1e-5 核对（记录用，不参与训练）
    if (abs(stats["max_abs_diff"] - float(differences.max())) > 1e-5 * max(1.0, float(differences.max()))
            or abs(stats["mean_abs_diff"] - float(differences.mean()))
            > 1e-5 * max(1.0, abs(float(differences.mean())))):
        raise SystemExit(f"[自检失败] 影子与原参数差异统计不一致：{stats}")
    ok("影子与原参数的差异统计与手算一致",
       f"max={stats['max_abs_diff']:.6g} mean={stats['mean_abs_diff']:.6g}")

    # ---------------------------------------------------------------- 4. AMP 跳步
    amp_model = TinyLinear(seed=3)
    amp_ema = ema_module.ParameterEMA(amp_model, decay=ema_module.EMA_DECAY)
    optimizer = torch.optim.SGD(amp_model.parameters(), lr=0.1)
    scheduler = FakeScheduler()
    hand_shadow = {name: value.clone() for name, value in amp_ema.shadow.items()}
    paths = ((1024.0, 1024.0, True),      # scaler 未降 scale：真实成功更新
             (1024.0, 512.0, False),     # scaler 降 scale：AMP 跳步，参数与影子都不动
             (512.0, 512.0, True))
    for before_scale, after_scale, expect_success in paths:
        parameters_before = parameter_values(amp_model)
        shadow_before = {name: value.clone() for name, value in amp_ema.shadow.items()}
        optimizer.zero_grad()
        loss = (amp_model.net.weight ** 2).sum() + amp_model.net.bias.sum()
        loss.backward()
        scaler = FakeScaler(before_scale, after_scale)
        successful, seen_before, seen_after = training.apply_optimizer_step(
            scaler, optimizer, scheduler)
        if successful != expect_success:
            raise SystemExit(f"[自检失败] apply_optimizer_step 成功判定错误："
                             f"{seen_before}->{seen_after} 判成 {successful}")
        if successful:                      # train.py 的契约：只有成功更新才动影子
            amp_ema.update(amp_model)
            for name, param in amp_model.named_parameters():
                hand_shadow[name] = (ema_module.EMA_DECAY * hand_shadow[name]
                                     + (1.0 - ema_module.EMA_DECAY) * param.detach())
        else:                               # 跳步：参数没被改、影子也不动
            if not same_parameters(parameters_before, parameter_values(amp_model)):
                raise SystemExit("[自检失败] AMP 跳步却改动了参数")
            if not all(torch.equal(amp_ema.shadow[name], shadow_before[name])
                       for name in shadow_before):
                raise SystemExit("[自检失败] AMP 跳步却更新了 EMA 影子")
    if amp_ema.updates != 2:
        raise SystemExit(f"[自检失败] 跳步后 EMA 更新计数应为 2，实际 {amp_ema.updates}")
    if not all(torch.allclose(amp_ema.shadow[name], hand_shadow[name], **TOL)
               for name in hand_shadow):
        raise SystemExit("[自检失败] 跳步/成功交替后的影子与“只按成功更新递推”的手算不一致")
    ok("AMP 跳步不更新影子（成功判定与 EMA 更新契约一致）",
       "假 scaler 复现 溢出→跳过 / 未溢出→step；跳步的参数与影子都不动，计数只算成功更新")

    # ---------------------------------------------------------------- 5. buffer 不参与
    bn_model = TinyBN()
    bn_ema = ema_module.ParameterEMA(bn_model, decay=ema_module.EMA_DECAY)
    parameter_names = {name for name, param in bn_model.named_parameters() if param.requires_grad}
    if set(bn_ema.shadow) != parameter_names:
        raise SystemExit(f"[自检失败] 影子参数集合应为可训练参数：{sorted(bn_ema.shadow)}")
    if any("running_" in name or "num_batches_tracked" in name for name in bn_ema.shadow):
        raise SystemExit("[自检失败] BN buffer 进入了影子")
    bn_model.train()
    torch.manual_seed(0)
    bn_model(torch.randn(16, 4))
    buffers_raw = buffer_values(bn_model)
    shadow_before = {name: value.clone() for name, value in bn_ema.shadow.items()}
    with torch.no_grad():
        bn_model.net[0].weight.add_(0.01)
    bn_ema.update(bn_model)
    if not all(torch.equal(buffers_raw[name], value)
               for name, value in buffer_values(bn_model).items()):
        raise SystemExit("[自检失败] EMA 更新改动了 buffer")
    with bn_ema.shadow_parameters(bn_model):
        if not all(torch.equal(bn_ema.shadow[name], param.detach())
                   for name, param in bn_model.named_parameters()
                   if name in bn_ema.shadow):
            raise SystemExit("[自检失败] 换入影子后参数不等于影子")
        swapped_buffers = buffer_values(bn_model)
        if not all(torch.equal(buffers_raw[name], value)
                   for name, value in swapped_buffers.items()):
            raise SystemExit("[自检失败] 换入影子时 BN 统计没有沿用当前模型")
    ok("BN/其它 buffer 不参与影子（更新不动 buffer；EMA 评测沿用当前模型 buffer）",
       f"影子只含 {len(parameter_names)} 个可训练参数")

    # ---------------------------------------------------------------- 7. 换入/还原
    swap_model = TinyLinear(seed=11)
    swap_ema = ema_module.ParameterEMA(swap_model, decay=ema_module.EMA_DECAY)
    with torch.no_grad():
        for param in swap_model.parameters():
            param.add_(0.3)
        swap_ema.update(swap_model)
        for param in swap_model.parameters():
            param.add_(0.7)
    before_swap = parameter_values(swap_model)
    buffers_before = buffer_values(swap_model)
    with swap_ema.shadow_parameters(swap_model):
        if not all(torch.equal(swap_ema.shadow[name], param.detach())
                   for name, param in swap_model.named_parameters()):
            raise SystemExit("[自检失败] shadow_parameters 期间参数不等于影子")
    if not same_parameters(before_swap, parameter_values(swap_model)):
        raise SystemExit("[自检失败] shadow_parameters 退出后没有逐位还原原参数")
    if not same_parameters(buffers_before, buffer_values(swap_model)):
        raise SystemExit("[自检失败] shadow_parameters 改动了 buffer")
    ok("换入影子后退出逐位还原原参数（buffer 不变）",
       f"{len(before_swap)} 个参数逐位相同")

    # ---------------------------------------------------------------- 6. 状态往返
    saved_state = swap_ema.state_dict()
    if any(not torch.equal(saved_state["shadow"][name], swap_ema.shadow[name])
           for name in saved_state["shadow"]):
        raise SystemExit("[自检失败] state_dict 的影子不是独立副本")
    with tempfile.TemporaryDirectory() as directory:
        state_file = Path(directory) / "ema_state.pth"
        torch.save(saved_state, state_file)
        restored_model = TinyLinear(seed=11)
        restored = ema_module.ParameterEMA(restored_model,
                                           decay=ema_module.EMA_DECAY).load_state_dict(
            torch.load(state_file, map_location="cpu", weights_only=False), restored_model)
        if (restored.updates != swap_ema.updates
                or abs(restored.decay - swap_ema.decay) > 0
                or not all(torch.equal(restored.shadow[name], swap_ema.shadow[name])
                           for name in swap_ema.shadow)):
            raise SystemExit("[自检失败] EMA 状态往返不一致（影子/更新计数/衰减）")
        wrong_model = TinyLinear(features=5, classes=2, seed=11)
        try:
            ema_module.ParameterEMA(wrong_model).load_state_dict(
                saved_state, wrong_model)
        except ValueError:
            pass
        else:
            raise SystemExit("[自检失败] 影子与模型参数集合不一致时未报错")
    ok("EMA 状态可存取（落盘往返含影子/更新计数/衰减；参数集合不符时报错）",
       f"updates={swap_ema.updates} decay={swap_ema.decay}")

    # ---------------------------------------------------------------- 9. 两份最佳互不覆盖
    with tempfile.TemporaryDirectory() as directory:
        run = Path(directory) / "run"
        best_main = run / "model" / "model_best.pth"
        best_raw = run / "model" / "model_best_raw.pth"
        main_model = TinyLinear(seed=21)
        main_ema = ema_module.ParameterEMA(main_model, decay=ema_module.EMA_DECAY)
        with torch.no_grad():
            main_model.net.weight.add_(0.5)
            main_ema.update(main_model)
        main_stats = main_ema.difference_stats(main_model)
        with main_ema.shadow_parameters(main_model):     # 主结果权重 = EMA 影子参数
            training.save_best(best_main, main_model, role="main", epoch=7,
                               validation={"miou_pct": 77.5}, ema_stats=main_stats,
                               treatment=ema_module.TREATMENT, protocol={"config": "self-check"},
                               decay=ema_module.EMA_DECAY)
        raw_model = TinyLinear(seed=22)
        with torch.no_grad():
            raw_model.net.bias.add_(0.9)
        raw_ema = ema_module.ParameterEMA(raw_model, decay=ema_module.EMA_DECAY)
        training.save_best(best_raw, raw_model, role="raw", epoch=5,
                           validation={"miou_pct": 76.25},
                           ema_stats=raw_ema.difference_stats(raw_model),
                           treatment=ema_module.TREATMENT, protocol={"config": "self-check"},
                           decay=ema_module.EMA_DECAY)
        main_meta, raw_meta = (training.load_best_metadata(best_main),
                               training.load_best_metadata(best_raw))
        if (main_meta["role"], main_meta["epoch"]) != ("main", 7):
            raise SystemExit(f"[自检失败] 主结果权重元信息错误：{main_meta}")
        if (raw_meta["role"], raw_meta["epoch"]) != ("raw", 5):
            raise SystemExit(f"[自检失败] 对照权重元信息错误：{raw_meta}")
        saved_main = torch.load(best_main, map_location="cpu", weights_only=False)
        if not all(torch.equal(saved_main["state_dict"][name], main_ema.shadow[name])
                   for name in main_ema.shadow):
            raise SystemExit("[自检失败] 主结果权重里存的不是 EMA 影子参数")
        saved_raw = torch.load(best_raw, map_location="cpu", weights_only=False)
        if not all(torch.equal(saved_raw["state_dict"][name], raw_model.state_dict()[name])
                   for name in raw_ema.shadow):
            raise SystemExit("[自检失败] 对照权重里存的不是原参数")
        # 再写一次 main（更新轮次），raw 文件必须原样保持
        training.save_best(best_main, main_model, role="main", epoch=9,
                           validation={"miou_pct": 78.0}, ema_stats=main_stats,
                           treatment=ema_module.TREATMENT, protocol={"config": "self-check"},
                           decay=ema_module.EMA_DECAY)
        if training.load_best_metadata(best_raw)["epoch"] != 5:
            raise SystemExit("[自检失败] 写 main 覆盖了 raw 权重")
        try:
            training.save_best(best_main, main_model, role="unknown", epoch=10,
                               validation={}, ema_stats=main_stats,
                               treatment=ema_module.TREATMENT, protocol={},
                               decay=ema_module.EMA_DECAY)
        except ValueError:
            pass
        else:
            raise SystemExit("[自检失败] 未知权重角色未报错")
    ok("两份最佳权重互不覆盖（main=EMA 参数、raw=原参数，各自独立保存）",
       "model_best.pth / model_best_raw.pth 角色与轮次独立，重写 main 不影响 raw")

    # ---------------------------------------------------------------- 10. epochs.csv 列
    groups_count = 2
    columns = training.epoch_columns(groups_count)
    required = ["val_miou_main", "val_miou_ema", "val_miou_raw", "val_macc_main",
                "val_macc_raw", "val_oa_main", "val_oa_raw", "val_seconds_main",
                "val_seconds_raw", "val_peak_gpu_mb_raw", "ema_updates", "ema_decay",
                "ema_diff_max", "ema_diff_mean", "best_epoch_main", "best_val_miou_main",
                "best_epoch_raw", "best_val_miou_raw"]
    missing = [column for column in required if column not in columns]
    if missing:
        raise SystemExit(f"[自检失败] epochs.csv 缺少 EMA/两份验证字段：{missing}")
    main_matrix = record.new_matrix()
    record.accumulate(main_matrix, [0, 1, 2, 0, 1], [0, 1, 2, 1, 1])
    raw_matrix = record.new_matrix()
    record.accumulate(raw_matrix, [0, 0, 2, 2, 1], [0, 1, 2, 1, 1])
    main_metrics = {"frames": 5, "loss": 1.0, **record.scores(main_matrix)}
    raw_metrics = {"frames": 5, "loss": 1.5, **record.scores(raw_matrix)}
    main_best = {"epoch": 7, "validation": {"miou_pct": 70.0}}
    raw_best = {"epoch": 5, "validation": {"miou_pct": 60.0}}
    ema_stats = {"updates": 100, "decay": ema_module.EMA_DECAY, "parameters": 2,
                 "elements": 12, "max_abs_diff": 0.25, "mean_abs_diff": 0.125}
    row = training.build_epoch_row(
        groups=groups_count, epoch=3, train_steps=10, updates=9, amp_skipped=1,
        loss_total=2.0, loss_main=1.5,
        lr_stats={"first": [0.002, 0.0002], "last": [0.0019, 0.00019],
                  "min": [0.0019, 0.00019], "max": [0.002, 0.0002]},
        main_metrics=main_metrics, raw_metrics=raw_metrics, main_best=main_best,
        raw_best=raw_best, ema_stats=ema_stats, train_seconds=100.0,
        main_seconds=30.0, raw_seconds=31.0, train_peak=1024 ** 3,
        main_peak=512 * 1024 ** 2, raw_peak=640 * 1024 ** 2,
        scene_confusion="scene_confusion.npz", scene_frames=5, scene_source="self-check")
    if list(row) != columns:
        raise SystemExit("[自检失败] epoch 行字段顺序与表头不一致")
    if abs(row["val_miou_main"] - main_metrics["miou_pct"]) > 1e-12:
        raise SystemExit("[自检失败] val_miou_main 不是主结果（EMA）的指标")
    if row["val_miou_ema"] != row["val_miou_main"]:
        raise SystemExit("[自检失败] val_miou_ema 与 val_miou_main 不一致")
    if abs(row["val_miou_raw"] - raw_metrics["miou_pct"]) > 1e-12:
        raise SystemExit("[自检失败] val_miou_raw 不是原参数的指标")
    if abs(row["iou_car"] - main_metrics["per_class"]["car"]["iou_pct"]) > 1e-12:
        raise SystemExit("[自检失败] 逐类字段不是主结果（EMA）的逐类指标")
    if abs(row["val_seconds"] - 61.0) > 1e-9:
        raise SystemExit("[自检失败] val_seconds 不是两份验证耗时之和")
    with tempfile.TemporaryDirectory() as directory:
        csv_path = Path(directory) / "epochs.csv"
        record.write_epoch_row(csv_path, row, columns)
        record.write_epoch_row(csv_path, row, columns)
        with csv_path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            written = list(reader)
            header = reader.fieldnames
        if header != columns or len(written) != 2:
            raise SystemExit("[自检失败] epochs.csv 表头或行数与预期不符")
        if len(written[0]) != len(columns):
            raise SystemExit("[自检失败] epochs.csv 行字段数与表头不一致")
    ok("epochs.csv 两份指标分列且行/表头对齐",
       f"{len(columns)} 列（val_miou_main == val_miou_ema，val_miou_raw 独立，逐类=主结果）")

    # ---------------------------------------------------------------- 11. 同一批验证样本
    pair_model = TinyLinear(seed=31)
    pair_ema = ema_module.ParameterEMA(pair_model, decay=ema_module.EMA_DECAY)
    with torch.no_grad():
        for param in pair_model.parameters():
            param.add_(0.2)
        pair_ema.update(pair_model)
    pair_dataset = list(range(7))
    calls = []

    def fake_evaluator(model, dataset, device, scenes=None):
        calls.append({
            "dataset": dataset, "scenes": scenes, "device": device,
            "frames": 7 if len(calls) < 2 else 7,
            "labelled_points": 70,
            "parameters": parameter_values(model),
        })
        return {"frames": 7, "labelled_points": 70, "loss": 1.0,
                "miou_pct": 50.0 + len(calls), "macc_pct": 60.0, "oa_pct": 70.0,
                "per_class": {}, "matrix": record.new_matrix()}

    before_pair = parameter_values(pair_model)
    result = training.validate_pair(pair_model, pair_dataset, torch.device("cpu"), pair_ema,
                                    fake_evaluator, scenes=("scene-a", "scene-b"))
    if len(calls) != 2 or calls[0]["dataset"] is not pair_dataset or calls[1]["dataset"] is not pair_dataset:
        raise SystemExit("[自检失败] 两次验证没有用同一个验证集对象")
    if calls[0]["scenes"] != calls[1]["scenes"]:
        raise SystemExit("[自检失败] 两次验证的场景映射不一致")
    if not same_parameters(calls[0]["parameters"], before_pair):
        raise SystemExit("[自检失败] 第一次验证不是原参数")
    if not same_parameters(calls[1]["parameters"], pair_ema.shadow):
        raise SystemExit("[自检失败] 第二次验证不是 EMA 影子参数")
    if not same_parameters(before_pair, parameter_values(pair_model)):
        raise SystemExit("[自检失败] 两份验证之后没有逐位还原原参数")
    if pair_model.training is not True:
        raise SystemExit("[自检失败] 两份验证之后没有回到训练模式")
    if (result["main"]["frames"], result["raw"]["frames"]) != (7, 7):
        raise SystemExit("[自检失败] validate_pair 返回值不完整")

    def mismatch_evaluator(model, dataset, device, scenes=None):
        calls.append({"dataset": dataset})
        frames = 7 if len(calls) % 2 else 6
        return {"frames": frames, "labelled_points": 70, "loss": 1.0, "miou_pct": 50.0,
                "macc_pct": 60.0, "oa_pct": 70.0, "per_class": {},
                "matrix": record.new_matrix()}

    calls.clear()
    try:
        training.validate_pair(pair_model, pair_dataset, torch.device("cpu"), pair_ema,
                               mismatch_evaluator)
    except RuntimeError:
        pass
    else:
        raise SystemExit("[自检失败] 两次验证样本数不同时未报错")
    ok("同一轮两份验证用同一批样本（同一 dataset/scenes，原参数在前、影子在后，退出还原）",
       "帧数/有效点数不一致直接报错；两次验证后参数逐位还原")

    # ---------------------------------------------------------------- 12. 终评入口的角色解析
    with tempfile.TemporaryDirectory() as directory:
        run = Path(directory) / "run"
        if evaluation_entry.weight_path(run, "main") != run / "model" / "model_best.pth":
            raise SystemExit("[自检失败] --weight main 没有指向 model/model_best.pth")
        if evaluation_entry.weight_path(run, "raw") != run / "model" / "model_best_raw.pth":
            raise SystemExit("[自检失败] --weight raw 没有指向 model/model_best_raw.pth")
        if evaluation_entry.default_output(run, "main", 1) != run / "eval_main":
            raise SystemExit("[自检失败] --weight main --tta 1 的默认输出目录不对")
        if evaluation_entry.default_output(run, "raw", 10) != run / "eval_raw_tta10":
            raise SystemExit("[自检失败] --weight raw --tta 10 的默认输出目录不对")
        role_model = TinyLinear(seed=41)
        role_ema = ema_module.ParameterEMA(role_model, decay=ema_module.EMA_DECAY)
        role_stats = role_ema.difference_stats(role_model)
        for role in ema_module.ROLES:
            path = evaluation_entry.weight_path(run, role)
            training.save_best(path, role_model, role=role, epoch=2,
                               validation={"miou_pct": 70.0}, ema_stats=role_stats,
                               treatment=ema_module.TREATMENT, protocol={},
                               decay=ema_module.EMA_DECAY)
        state = evaluation_entry.load_weight(run / "model" / "model_best.pth", "main")
        if state.get("role") != "main":
            raise SystemExit("[自检失败] 主结果权重的角色标记错误")
        try:
            evaluation_entry.load_weight(run / "model" / "model_best.pth", "raw")
        except SystemExit:
            pass
        else:
            raise SystemExit("[自检失败] 用 --weight raw 读主结果权重时未报错")
        foreign = Path(directory) / "foreign.pth"
        torch.save({"state_dict": role_model.state_dict(), "epoch": 1,
                    "lab": {"treatment": "other_experiment"}}, foreign)
        try:
            evaluation_entry.load_weight(foreign, "main")
        except SystemExit:
            pass
        else:
            raise SystemExit("[自检失败] 非本实验（treatment 不符）的权重未被拒绝")
    ok("终评入口 --weight main|raw 角色解析与权重校验",
       "main→model_best.pth / raw→model_best_raw.pth；默认输出 eval_<role>[_tta10]；"
       "角色或 treatment 不符直接报错")

    print(f"自检通过：{len(passed)} 项（只做结构与记录函数检查，不代替真实训练/评测）")


if __name__ == "__main__":
    main()
