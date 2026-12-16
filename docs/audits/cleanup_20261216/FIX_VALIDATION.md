# 集中修复验证记录（2026-12-16）

候选基准 `6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；修复在独立克隆进行。Windows、Python 3.13、PyTorch 2.7.1+cpu；未安装新依赖、未访问服务器、未启动真实 GPU 训练。以下测试均为本轮实际执行，测试里的 GPU/PID 日志来自 mock。

| 检查 | 实际结果 |
|---|---|
| `python -m unittest discover -s tests -p test_mock_eval_boundary.py` | 2 项通过，0 失败/错误/跳过；含 3 种 upstream 拒绝子例，以及区域模拟训练 1 步与模拟评测，输出 4 个来源字段 |
| 评测入口结构检查 | 20 个使用合成批次且带 backend 的入口均含明确拒绝和四项 mock 来源字段；真实 F0 评测不在此 20 项内 |
| `python -m unittest discover -s tests -p test_historical_plan_guard.py` | 1 项通过，含 17 个历史文件逐一拒绝子例，且断言未读取/调度计划；0 失败/错误/跳过 |
| `python -m unittest discover -s tests -p test_campaign.py` | 8 通过，0 失败/错误/跳过；调度日志使用 mock PID，不是真 GPU 运行 |
| `python -m unittest discover -s tests -p test_proposal.py` | 16 通过，0 失败/错误/跳过 |
| `python docs/literature/scripts/validate.py` 及 B01/B02/B03 | 4 次调用通过；B02/B03 的空查询 WARNING 保留，校验仅检查结构 |
| `python docs/literature/scripts/test_validate.py` | 15/15 用例符合预期（包含预期失败用例） |
| `PYTHONPATH=.`，`OMP_NUM_THREADS=1` 执行存档 `network_tests.py` | 56 函数通过、0 错误；13 个需 fixture 的函数未调用，不是 pytest 全套 |
| 同环境执行 `historical_behaviors.py` | 15 个局部旧新张量对照通过；不等于完整模型或 GPU 测试 |
| 95 行追溯表及 17 份配置链接 | 95 个键唯一、回执文件与 run/job 均匹配，17 个配置文件均存在；未重新连接服务器检查权重 |
| AST、JSON | `pointcloud_lab/`、`experiments/`、`tests/` 共 278 个 Python 文件语法解析通过；60 个 `configs/` JSON 与 6 个修改过的 GitHub API JSON 均解析通过 |
| 历史回执 | `git diff --name-only -- records/server_uploads` 空，原始回执未改 |
| 备份与标签 | 远端 22 个原始 head 和 22 个 archive 标签 SHA 逐项一致；独立网络镜像逐一验证标签并读取 8 个代表文件；bundle verify 通过，独立 bundle 克隆可读目标历史提交；备份只覆盖已抓取的远端 refs，不涵盖其他机器、服务器、未提交差异或 LFS 对象 |
| 隐私 | 当前文档/记录及文本代码对常见个人 Windows 用户路径、设备账户、部分邮箱/内部主机及常见令牌/私钥模式扫描，脱敏后 0 匹配；模式扫描不是无秘密的保证。源 Git 历史仍可访问，未重写 |

**未运行**：完整 pytest（当前环境未安装）、完整测试矩阵、真实作者权重/NATTEN/CARAFE、多库数据、真实模型前向、CUDA/AMP、真实训练/评测、服务器端备份与其他电脑工作区验证。上述空白不会由文档整理自动填补。网络来源复核 [VINO 论文](https://arxiv.org/html/2611.07176v1)与[作者代码](https://github.com/AdrianKruse/VINO)；DITR 层级对照使用本机固定 `f66d1da` 源码，未运行该模型。

补充核验：已修改/新增 Markdown 的 1,103 条本地链接中，自动检查只有 1 条命中代码文本中的 `deepcopy(sample`（解析器误报，并非 Markdown 链接）；无已确认新增断链。候选外独立镜像与 bundle 为本次新建；原先报告所述本机备份路径在本环境不可访问。对当前工作区浅层可发现的目标仓库逐个检查工作树状态，另一个外部 DiveUp 仓库有未提交修改，未改动；其他机器和服务器不在可核验范围。

另有四个本机独有分支 tip 已建立独立 bundle 并从中恢复四个 refs；bundle SHA 与内容对照见 [LOCAL_ONLY_ASSETS.md](LOCAL_ONLY_ASSETS.md)。其历史含个人提交元信息，未向公开远端推送，不包含在 22 个远端标签内。

本机独有版本的不同路径与 blob 已建立 [2026-12-17 差异索引](LOCAL_ONLY_DIFF_20261217.csv)。私人 bundle 已复制至另一物理磁盘，SHA-256 一致，且已从该副本逐项恢复四个 refs 与代表源码；不是异地备份。原始本机 Git 对象未向公开仓库推送。

2026-12-17 最终针对性复核：重新执行 `test_historical_plan_guard.py`（1 项通过，覆盖 17 个配置）、`test_mock_eval_boundary.py`（2 项通过）和 `docs/literature/scripts/validate.py`（结构检查通过）；95 行追溯表键唯一且对应文件存在。对原清理候选 `6ed4e3e` 检查 `records/server_uploads`，无修改；远端 22 个历史标签与归档清单逐项一致，原有分支未发生未预期变化（清理候选按既定修复推进）。新增历史方案的相对链接检查通过。
