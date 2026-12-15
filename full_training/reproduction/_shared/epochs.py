"""统一逐轮指标表：`EPOCH_COLUMNS` 是公共列，各论文再追加自己的专项列。

单位为各论文自己的定义（mIoU 等一律写百分数并在 README 注明），缺失留空，不填 0 冒充。
"""
from pathlib import Path
import csv

# 公共列：训练与验证分开记，TTA/多帧单独成列，避免混算。
EPOCH_COLUMNS = (
    "stage",            # 阶段名（论文自己的阶段标识，如 selftrain / lin / ft）
    "epoch",            # 轮次或步数区间标识
    "step",             # 该轮最后一步（全局优化步）
    "updates",          # 累计成功优化更新数
    "amp_skipped",      # 累计 AMP 跳步数
    "train_loss",       # 该轮平均训练损失
    "loss_parts",       # JSON 字符串：各损失分量均值（没有就留空）
    "lr",               # 该轮实际学习率（多组参数写 JSON）
    "train_seconds",    # 该轮训练耗时
    "val_loss",
    "val_miou",
    "val_macc",
    "val_oa",
    "val_seconds",
    "peak_memory_mib",
    "best_epoch",       # 截至本轮的最佳轮次
    "best_val_miou",
    "extra",            # JSON 字符串：专项量（token 数、碰撞率等）
    "source_log",       # 该行来自哪个原始日志/文件
)


class EpochCSV:
    """追加式逐轮表；表头 = 公共列 + 论文专项列。"""

    def __init__(self, path, extra_columns=()):
        self.path = Path(path)
        self.columns = EPOCH_COLUMNS + tuple(extra_columns)

    def append(self, **row):
        unknown = set(row) - set(self.columns)
        if unknown:
            raise ValueError(f"metrics.csv 未登记列：{sorted(unknown)}（加到 extra_columns）")
        new = not self.path.is_file()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.columns), extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow({name: row.get(name, "") for name in self.columns})
        return row

    def rows(self):
        if not self.path.is_file():
            return []
        with self.path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
