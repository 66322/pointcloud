"""跨论文共享的最小工具（来源记录 + 逐轮指标 CSV + 官方入口启动）。

只做三件与科研设定无关的工程事，避免每篇论文各写一遍：

- ``provenance``：记录官方仓库 commit、配置 SHA、权重 SHA、环境版本，写入实验目录；
- ``epochs``：把各论文自己解析出的逐轮指标按统一表头落 ``metrics.csv``；
- ``official``：在官方仓库目录里跑官方命令，日志同时写实验目录。

不属于任何论文的实现，不封装网络、不覆盖官方配置。
"""

from .epochs import EpochCSV
from .official import launch
from .provenance import collect_environment, git_head, record, require_pinned, sha256_file, write_json

__all__ = [
    "EpochCSV",
    "collect_environment",
    "git_head",
    "launch",
    "record",
    "require_pinned",
    "sha256_file",
    "write_json",
]
