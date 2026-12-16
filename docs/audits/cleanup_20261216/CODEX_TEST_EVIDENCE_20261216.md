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

## 后续测试：95 训练、17 配置与机制（同一固定候选）

| 检查 | 结果与限制 |
|---|---|
| 遍历原始 `records/server_uploads/**/jobs/*.json`，抽取 completed train 并按 `(run_id,id)` 去重 | 106 份文件、95 个键，与总账选出的 95 个键集合完全相同；逐项比较 `id/kind/status/run_id/method` 共 475 个字段，0 不一致。不能排除服务器未上传的任务。 |
| `python CODEX_AUDIT_TOOLS_20261216/training_trace.py` | 读取 95 个训练原件，比较可用的 epoch/batch/seed/max_lr，0 差异；生成追溯 CSV。270 个完成评测按同批依赖 ID 关联；未把其余 18 条强行关联。 |
| `python CODEX_AUDIT_TOOLS_20261216/config_audit.py` | 17/17 JSON 可解析；16 项训练方案经候选离线 `schedule` 或 `expand` 均抛出 ValueError，1 项优先级数据不适用。错误分项见 CSV；这不是启动真实训练，也不证明旧版本无法执行。 |
| `python CODEX_AUDIT_TOOLS_20261216/network_tests.py`，仓库根目录设 `PYTHONPATH=.`，`OMP_NUM_THREADS=1` | 17 个测试文件中直接调用不需 fixture 的 56 个函数：56 通过、0 失败、0 错误；13 个需 fixture 的函数未调用。该脚本不是 pytest，不能算完整测试套件。 |
| `python CODEX_AUDIT_TOOLS_20261216/historical_behaviors.py`，同样设置 `PYTHONPATH=.`、`OMP_NUM_THREADS=1` | 15 个局部对照通过：槽 3（输出/正则/输入梯度）、子块 1（非零系数）、区域模块 4、F2 2、F0 解码器 5（输出/参数梯度）。历史函数通过 `git show` 与 AST 提取；与原装完整模型不同，F0 排除路由/点门/缺失 token。 |
| 区域融合 mock 一步训练，再指定 `evaluate.py --backend upstream --batches 1` | 命令成功并使用模拟输入，输出 87 标签点且 note 标注 mock。评测输出写在隔离目录；证明参数被忽略，不证明真实 upstream 能工作。 |

操作错误如实记录：初次从仓库外执行函数测试脚本未设置 `PYTHONPATH`，前 5 个模块导入错误，随后人工中断；修正后完整获得 56/56。历史对照脚本调试先后遇到 mock 对象的 `deepcopy` 兼容错误和零有效行无可反传张量错误；修改测试夹具后 15/15 通过，这两次不是候选源码失败。区域复现的训练和评测命令均退出 0；随后将输出目录误当文件读取而使组合 shell 返回 1，改读目录内 `metrics.json` 后确认结果。

仍未执行：真实 GPU/CUDA、上游模型与真实数据加载、训练全周期、作者算子/权重、服务器差异及其他机器备份验证。局部对照不覆盖全部关键网络的所有分支和梯度路径。

补充 `python CODEX_AUDIT_TOOLS_20261216/metric_behavior.py`：从固定 `b98446e` 导出历史 `pointcloud_lab` 至临时目录并加载实际类，分别实测 metric 两个纵向锚点偏移 ±1.7 vs ±3.4；`p_asym` 相同 state_dict 的随机 CPU 夹具最大输出绝对差 0.0063342（预期差异，非测试失败）；无真实数据、训练或权重。两项断言通过。

`metric_behavior.py` 另执行 1 项 FreqFusion 深度 guard 旧/新接口比较：旧版合成输入的形状与边界权重断言通过，候选对旧 `scale/suppress` 参数抛出预期 TypeError；这并非执行作者频率算子或真实训练。
