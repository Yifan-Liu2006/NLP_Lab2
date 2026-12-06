# A 端 P0 完成与交接

日期：2026-12-06。范围对应《实验二高分拓展任务清单》的 A1-A5、A9-A10。
本轮不包含 P1 信息增益筛选或 fastText 尺度实验，也未重新训练历史模型。

## 1. 完成状态

| 任务 | 状态 | 本轮交付 |
| --- | --- | --- |
| A1 测试隔离 | 完成代码与微型端到端验证 | 仅验证默认入口、保存完整模型、冻结摘要、独立测试与防覆盖 |
| A2 实际执行审计 | 完成 | 修订 README、协议、A 记录、章节稿和 Word 报告；区分历史与新流程 |
| A3 配对 Macro-F1 | 完成 | 4 组真实预测的 10,000 次配对 bootstrap 与预测交换检验 |
| A4 关键比较登记 | 完成当前 4 组 | 明确是事后探索性登记；尺度匹配比较待 B 提供，另建版本 |
| A5 统计与措辞 | 完成本轮修订 | Holm 主口径，区分 Accuracy 与 F1，不宣称等价或确定因果 |
| A9 多种子汇总 | 汇总与新增交接核验完成 | 36 份指标、24 组新增预测及 12 次训练日志核验；不含模型权重 |
| A10 五页报告 | A 端整合完成，待 B 交叉复核 | 三种子主表、词表示消融图、统计与局限修订；分页检查见 A10 验收记录 |

### A9 补充（2026-12-06）

B 的新增种子指标已从提交 `5d00ae8` 获取。运行 `python scripts/aggregate_a9.py`，
在独立目录 `results/a9_multiseed/` 生成 [A9 汇总](../results/a9_multiseed/A9_summary.md)、
全部配置总表、val/test 分表、逐种子指标、同种子差值和摘要清单。
完整总表为 98 份评测、74 个分组；六组网络为 18 次训练、36 份评测。
历史 `results/p0/summary.csv` 和本文件下述 P0 初始交接记录保留。
新汇总核验配置/数据/分词/词向量/评测器版本、混淆计数与每类指标。
24 项单元测试通过，覆盖 A9 汇总、版本隔离、预测/日志篡改拒绝、安全导入与同种子差值。
标准差使用 ddof=1；NB/DT/Qwen 单种子标准差留空。
新增交接包 `results/handoffs/B_multiseed_for_A.zip` 已归档。366 个清单文件摘要一致，
24 组原始/带标签预测的 179,064 条记录与公共数据对齐，指标复算一致。
12 次训练的配置、源码快照、逐轮记录、最早验证最大值、停止条件和记录中的权重摘要已核验。
三次冻结词向量训练达到 12 轮上限，不据此声称收敛；包中不含 best.pt，不能重跑前向推理。
详见 `results/a9_multiseed/handoff_audit.json` 与 `training_audit.csv`。
本次更新 A10 Word 主表及消融图，不扩展原 seed=42 的逐样本统计检验族。
Word 已重新分页为 4 页并逐页检查；36 个主表数值通过核对。
详见 [A10 整合与验收](A10整合与验收.md)。B 的最终交叉复核尚待确认。

## 2. 历史审计

- A 的 30 个正式配置各有验证和测试，另有 14 个搜索点、10 个扫描点：共 54 次配置训练、84 次集合评测，不是 84 次训练。
- 共享目录有 37 个配置、74 份评测（A 30 个+B 7 个），全部 seed=42。搜索/扫描不在这 74 份中。
- 历史消融等阶段调用过 `("val", "test")`。选模代码读验证指标，但不能由此证明人工未受测试信息影响。
- 不修改历史配置、指标、预测、日志或 `protocol.json`；新分析放 `results/p0/`。
- 当前本地有历史 seed=42 预测及新增种子预测；新增种子交接 ZIP 随仓库归档。普通 clone 仍不含原始数据、权重及外部向量。历史文档中缺预测的检查只代表当时的环境。
- 数据版本：`4441f960bbffa65d33a7f1c7ba315b704872a0a681da61d6e2a653f8293d1467`。
- 分词版本：`3bde9394469d1e11caffe3e8402d851d7bf7a4aa0a1f67fccf6559abf5568fe0`。

## 3. 修订后执行流程

```bash
python scripts/run_statistical_matrix.py --workspace artifacts/statistical_p0_v1 --stage all
python scripts/run_statistical_matrix.py --workspace artifacts/statistical_p0_v1 --stage freeze
python scripts/run_statistical_matrix.py --workspace artifacts/statistical_p0_v1 --stage test --confirm-test
python scripts/run_statistical_matrix.py --workspace artifacts/statistical_p0_v1 --stage collect
```

`all` 只含基线、搜索、消融、扩展、学习曲线和归档，不含 freeze/test。
训练只读取 train/val 样本；完整数据文件的摘要核对仍会读取 test 文件字节，不会读取其标签做训练或选模。
冻结清单保存正式配置、验证指标和模型摘要，声明按验证成绩选出的主模型；
测试使用同一批已训练模型，不重新拟合。保存模型含向量器、所选列与分类器。
冻结后禁止继续选择，拒绝覆盖训练产物和测试产物；重复测试阶段只核验并复用完成记录。
新实验目录必须在仓库内，不污染历史搜索日志、汇总、配置或预测。
pickle 只用于本机可信产物，摘要校验不代表可以加载不可信来源。

## 4. 配对 F1 结果

所有比较均为同一测试集的 9,952 篇、固定训练种子 42。
配对 bootstrap 与双侧逐样本预测交换检验均重复 10,000 次，重抽样种子 2026。
差值方向为 A-B，表中差值与区间单位为百分点。

| A-B | 差值 | 95% 点态区间 | 原始 p | Holm p |
| --- | ---: | --- | ---: | ---: |
| NB 全特征 - NB 卡方 20k | +0.0030 | [-0.2386, 0.2540] | 0.969703 | 1.000000 |
| NB 卡方 20k - TextCNN 随机 | -1.9528 | [-2.4257, -1.4890] | 0.000100 | 0.000400 |
| TextCNN 随机 - fastText 更新 | +1.2520 | [0.8601, 1.6561] | 0.000100 | 0.000400 |
| BiLSTM 随机 - fastText 更新 | -0.0657 | [-0.4340, 0.3079] | 0.739126 | 1.000000 |

Holm 仅校正这 4 个 p 值，区间不是同时区间；Monte Carlo 最小 p 不能写成 0。
NB 压缩和 BiLSTM 初始化差异未获支持，不等于证实等价。
不能把固定模型的测试样本不确定性解释成训练随机性。
本登记发生在查看旧结果之后，所有检验按探索性解读。

39 组 McNemar 以 Holm 为主：28 组显著，原始 p 判为显著的 31 组仅作对照。
翻转项为 DT 词频/卡方 K=2000、K=20000，以及 NB/TextCNN fastText 更新。
该检验只比较预测对错，不直接比较 Macro-F1，也不是上述 4 组 F1 检验的同一个比较族。

## 5. 复现与验收

```bash
python -m unittest discover -s tests -v
python scripts/analyze_paired_f1.py
python scripts/analyze_significance.py --reps 10000 --output-dir results/p0
python scripts/check_p0_readiness.py
python scripts/check_p0_readiness.py --require-complete
```

最后一条在 B 种子未到齐时应返回非零，不代表程序故障。
9 项单元测试覆盖自比为零、交换反号、Holm、输入 ID、仅验证限制、CLI 确认、
微型真实训练/冻结/加载测试/重复执行/篡改拒绝、单种子标准差和独立工作区。
本轮验证使用 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3、scikit-learn 1.6.1；
历史模型训练环境保持原记录，不冒充在此环境重训。
`check_statistical.check()` 在当前工作区通过，独立结果为 `results/p0/A_checks.json`。
修订后的 Word 报告经 Microsoft Word 重新分页为 3 页，并逐页渲染检查了表格、文本与分页。
这仅完成当前修订稿检查，不替代 B 补齐结果后的最终合稿验收。

主要产物：

| 文件 | 用途 |
| --- | --- |
| `configs/analysis/p0_comparisons.json` | 当前四组探索性比较登记 |
| `results/p0/A_paired_f1.csv` | F1 差值、区间、原始与校正 p |
| `results/p0/A_paired_f1_summary.json` | 预测、指标、计划与实现摘要 |
| `results/p0/A_mcnemar.csv` | 39 组 Accuracy 检验 |
| `results/p0/A_significance_summary.json` | Holm 翻转明细 |
| `results/p0/summary.csv` | 同配置同评测器分组的均值/样本标准差 |
| `results/p0/B_seed_readiness.csv` | 缺失种子明细 |
| `results/p0/readiness.json` | 机器可读完成状态 |

## 6. B 的后续交接

六组词级模型分别提供 seed=2026/3407 的 val/test 指标、逐样本预测、配置摘要、
数据与词表版本、最佳轮次、停止原因、失败记录和硬件环境，共新增 12 次训练。
每个种子仅按验证集选 checkpoint，保留低分结果；复用相同外部矩阵并注明其固定初始化种子。
A 收到后运行缺失检查，核对同配置与评测器版本，再汇总均值和样本标准差（ddof=1）。
不同种子结果不能当成“种子数乘文档数”的独立样本。Qwen 保留单种子限制。
最终由 B 复核神经网络措辞，A 合并报告并重新确认不超过五页。
