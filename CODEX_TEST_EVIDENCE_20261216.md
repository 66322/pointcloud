# Codex 测试证据（2026-12-16）

候选 `6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`，隔离克隆；Windows，Python 3.13.3，PyTorch 2.7.1+cpu，CUDA 不可用；`numpy`、`yaml` 存在，`pytest` 不存在。无依赖安装、服务器连接或真实 GPU 训练。下面为本次执行，非 Antigravity 的测试结果。

| 命令/检查 | 实际结果 | 范围及限制 |
|---|---|---|
| `git ls-remote --heads --tags`；`git fetch origin '+refs/pull/*/head:refs/remotes/origin/pr/*'` | 成功；远端无 tag；PR #1–#4 heads 获取 | 只确认当时引用；未验证本机外备份 |
| `git merge-base --is-ancestor c0cdabe 9c08646` | 退出 0 | 不证明运行时 dirty 代码与任一提交相同 |
| Python `ast.parse` 遍历 `pointcloud_lab`, `experiments`, `full_training`, `reproduction`, `scripts`, `tests` 的 `*.py`；`json.loads` 解析 `configs/**/*.json` | 444 个 Python 文件、60 个 JSON 解析成功，0 语法错误 | 仅指定目录；不是 import、训练、行为验证；与另一审计的全仓 452 不同范围 |
| `python -m unittest discover -s tests -p test_proposal.py` | Ran 16；通过 16，失败 0，错误 0，跳过 0 | 部分测试使用模拟执行；输出中的 GPU/PID 为测试桩，不是 GPU 训练 |
| `python -m unittest discover -s tests -p test_metrics.py` | Ran 0；退出 1（NO TESTS RAN） | 无对应匹配文件，未计通过 |
| 不依赖 pytest，使用 `importlib.util.spec_from_file_location` 导入 `tests/test_primitives_layer.py` 并逐个调用六个 `test_*` 无参函数 | 6 通过，失败 0，错误 0，跳过 0 | CPU 模拟张量，未用 pytest 的收集/fixture/插件 |
| `from pointcloud_lab.training_protocol import PROPOSAL_METHODS` 并检查 `r03_metric_local.json` 的两个方法 | `p_offset_metric=True`，`p_offset_metric_local=False` | 仅检查注册表 |
| 读取同一配置 `protocol`，注入该文件 `seeds[0]` 为 seed，调用 `validate_protocol` | 按预期抛出 `ValueError: Proposal training requires its paired methods` | 当前 validator 拒绝该历史配置；未实跑服务器调度器 |
| `git diff`：候选与旧 main 的 `proposal_model.py`、`sampling.py`、`phase4_multimodal.py` 等；历史 `redesign.py` 与候选 F2 函数人工对照 | 局部比较完成 | 非系统的形状/梯度/损失/初始化对照，其他机制未完成 |

一次尝试使用 PowerShell 中带字面 `\\n` 的 Python `-c` 命令得到 SyntaxError（退出 1）；随后改为 here-string 执行并得到上表的预期 ValueError。没有把它记为项目源码错误。

未运行完整 `pytest`、全部 `unittest`、全 17 配置调度、完整模型前向、真实数据集与权重加载、GPU/CUDA/AMP、服务器恢复与归档标签的新克隆验证；也未逐项比较所有历史网络及实验。没有估算未运行测试数量；不将静态解析或样本通过等同模型复现。另一审计的结果见其原始附件，不合并为本机通过数。
