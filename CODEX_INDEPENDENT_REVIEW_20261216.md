# Codex 独立审计（阶段 A 原始记录）

审查基准：候选 `6ed4e3ef0b90ccc03c9713046a89c8d90bbd5fdb`；清理前 main `5e0092fdf52940ffcc8e6f259947505d29c5ddf2`。本记录先于阅读 Antigravity 报告写成；覆盖为抽样，不等同完成全部资产逐项审计。

## A1 P1：历史配置在现行目录中缺少可执行边界（阻断正式整合）
`configs/training/r03_metric_local.json` 的 `protocol.methods` 包含 `p_offset_metric_local`；Python 实查 `pointcloud_lab.training_protocol.PROPOSAL_METHODS`：`p_offset_metric` 为 True，`p_offset_metric_local` 为 False。`docs/archive/R03_REDESIGN_SOURCE_INDEX.md` §3 将 17 个定义称为历史，但配置文件本身及常规配置目录未形成明确的逐文件运行边界。源为 `b98446ea3ee096bb32d92601c8fea989f3adbb84`、演进实现保留在历史分支；候选没有对应方法。迁入配置由清理引入风险，方法未迁入不等于历史实现原有错误。影响是用户按现行入口尝试旧配置可能报错或误判可复现；不要删除配置，应逐文件标历史来源/匹配源码、禁止误调度并验证所有17个配置，保留历史恢复命令。具体入口运行后果需逐项验证。

## A2 P1：执行代码证据链尚有不可消除的歧义（阻断将清理成果认定为完整可追溯）
`records/server_uploads/redesign_simple_20261210_024032/20261213_140602_220858_UTC/jobs/CORE-REGION-FUSION__autonomy_region_affinity_aux_none.json` 中 provenance 同时载有 source_snapshot `9c08646c5c7102ab59e3ab9d1aca6c65ea59a636` clean 与 lab_git `c0cdabe220466301a8effdd7be0302807bae2983` dirty，上游亦 dirty。`c0cdabe` 是存在于 Git 历史的提交，且是 9c08646 的祖先；二者差异涉及大量源码。尚未证实 dirty 实际影响哪个执行目录、是否与 source snapshot 一致，不能把脏状态简单等同执行代码，也不能把干净快照断言为唯一确定的执行内容。`docs/archive/R03_REDESIGN_SOURCE_INDEX.md` 开头“历史执行 provenance 以 9c08646 为准”及恢复段的“执行代码以 impl 分支为准”表述过强，虽同段披露 dirty。问题源于历史取证缺口，清理保留不确定信息但措辞可误导；影响旧结果归因。建议逐 run/job 区分冻结源码、运行 cwd、lab 和上游 dirty 状态，授权后提取源码快照、diff、环境及完整日志；取不到标未核实，不以新代码解释旧结果。

## A3 P1：当前研究阶段和协作权限陈述与最新决定冲突（阻断）
候选 `docs/STATUS.md` §1 将下一阶段写为各支完整周期重跑待启动；`docs/PROJECT_CONTEXT.md` 第17、37行无条件“不 push”，与本次用户明确的先深入分析历史实验后重写方案以及授权正常协作推送相冲突。旧文档的旧时限制可归档并加时效；现行入口、AGENTS、子目录应统一为当前决定，单独保留合入 main、破坏性操作和服务器训练的授权边界。候选文件的过时陈述是清理/后续决定更新缺失，不等于允许开始训练。

## A4 P1：远端归档标签尚不存在（阻断删除历史分支，正式整合前须建立可核验恢复路径）
独立网络 `git ls-remote --heads --tags` 返回分支但没有标签；新克隆从旧分支 SHA 可读历史，尚不能从新克隆以归档标签恢复。候选 `docs/archive/BRANCH_ARCHIVE_INDEX.md` 声明的标签为本地备份中的规划，不能把远程恢复当完成。非历史资产已丢失的证据。正式删旧分支前推送并核验19个标签与指定 SHA、新独立克隆中恢复文件；核验 PR 独有资产、服务器脚本依赖并获得用户正式授权。无服务器或其他电脑访问，不对它们作备份验证。

## A5 P2：声明配对场景分析工具已回补，但未发现调用路径
候选 `pointcloud_lab/metrics.py:67,86,105` 定义配对 bootstrap、场景矩阵序列化和对齐；`rg` 只命中定义，未发现调用或测试。`docs/archive/R03_REDESIGN_SOURCE_INDEX.md` §1 称已回补；这仅证明代码定义存在，不足以证明评测中采集场景矩阵或自动产出配对区间。清理引入的完整性表述风险，旧版本是否接线另查。影响后续场景级研究可行性判断；建议查原回执并标注是否采集、接线状态和补证入口。

## 覆盖及验证边界
已 fetch 远端全部 heads 与 PR #1–#4 head，固定候选；PR #1/#2/#3 head 分别为 `bb47f391d0d59e12a7edb88500de66646e0b5a58`、`a08b953cd283a02583550ba5bb57b5c316db39ad`、`b98446ea3ee096bb32d92601c8fea989f3adbb84`。抽查候选与 main 的 proposal、采样、点邻域、融合原语、评测差异；未逐一验证19分支及全部网络，也未完成95训练逐项溯源。已见实跑回执含协议、时间、峰值显存、抽样 loss；缺逐轮验证/LR 等不能直接推断为清理丢失。PTv3、DITR、短训、权重复评与复用的全部原始证据未逐一复核。没有服务器、GPU、外部数据/权重或备份独立验证。暂不判定 P0；不代表已排除。运行记录详见测试附件。

## 阶段 B 后的补充（不改写上述独立发现）

- A1 与 Antigravity P1-5 一致；进一步把 `seed` 按配置的 `seeds[0]` 加入 protocol 后，候选 `validate_protocol` 实际抛出 `ValueError: Proposal training requires its paired methods`。这只证明此例，不能把 17 份均判不可运行。
- A2 与 P1-1 部分一致，但 Antigravity 同时把 9c08646 称为“实际执行提交”，须结合脏 lab/上游与快照机制保留不确定性。冻结快照是重要证据，不自动等同执行时每个被 import 的文件。详见交叉复核。
- A3 涉及 Antigravity P1-5、P2-2；本次按用户明确新阶段和协作要求判为合入前须修订。A4 对应 P1-1，删分支的标签硬门禁与合入是不同动作。A5 属新增补充，不排除存在间接或外部调用。
- 抽样代码对照：`9c08646:pointcloud_lab/redesign.py` 的 `residual_logits` 与候选 `experiments/residual_head_gradient_isolation/model.py:36` 同构：isolated 对 geometry detach，两个臂对可见点的 point_logits 均 detach，差异在 conditioning；这仅证明该函数的计算路径，不能推断完整网络、优化器、损失或历史结果等价。旧版和新入口均未作真实模型/GPU验证。
- 本报告是独立抽样审计，不是全部 19 分支、95 项训练逐条取证或全部机制的完成证明。Antigravity 的广覆盖是其自报证据，具体采纳边界见交叉报告。

## 总体结论

**存在重要阻断问题，暂不建议整合。** 先修复和复核明确的科研事实回退、历史定义与入口边界、实验追溯及当前规则；远端归档标签必须在删分支前验证。即使修完仓库文档，也不能自动补齐服务器上未归档或当时未采集的训练数据。是否合入由用户明确决定。

## 2026-12-16 后续逐项检查补充

详见 [补充独立审计](CODEX_FOLLOWUP_REVIEW_20261216.md)、[95 项追溯表](CODEX_TRAINING_TRACE_95_20261216.csv) 与 [17 配置表](CODEX_CONFIG_AUDIT_20261216.csv)。本次从原始 job JSON 重新去重并覆盖 95/95 训练，配置进行了 16 个离线入口检查；结论及不可取得的执行证据边界以补充报告为准。

新增 A6–A8 均为 P1、建议阻断正式整合：upstream 评测仍接模拟后端/数据；候选与历史同名 p_asym 和 p_offset_metric 行为不同；SPCD 原型取消旧版原有多层视觉注入。详证、源版本与修复建议见补充报告；CPU 模拟对照不能替代真实模型评测。

后续新增 A9：历史 FreqFusion 投影深度保护臂未进入候选现行入口，旧接口与候选接口不兼容；归档源码仍存在，且未发现该作者版实训回执。具体恢复和验证边界见补充审计。
