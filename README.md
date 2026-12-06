# 中文新闻文本分类：双人对比实验

**A 端尺度分析更新（2026-12-06）：** 已接收并核验 B 的三条件三种子交接，完成均值/样本标准差、逐种子差值、六项配对 F1 检验及 Holm 校正，并与 IG/成本结果整合进五页报告。详见 [A 端尺度分析](results/a_scale/A_scale_summary.md) 和 [完成与交接](docs/A尺度分析完成与交接.md)。所有结果为探索性，最终 B 交叉复核仍待完成。

**A 端 IG/成本更新（2026-12-06）：** 已完成 IG top-5000 的 NB/DT 两组训练、特征集合解释及 NB 压缩成本重复测量。详见 [A6-A8 完成与交接](docs/A6-A8完成与交接.md) 和 [结果汇总](results/a_p1/A6_A8_summary.md)。结果单独保存，不覆盖下述历史主实验或 A9 三种子表。

本项目在同一批中文新闻上比较朴素贝叶斯、决策树、TextCNN、BiLSTM 和预训练模型，分析特征选择、词表示与模型结构对分类效果的影响。两位成员在同一个仓库协作，使用统一的数据版本、标签、验证规则和评价脚本。

**P1-B 尺度实验已完成：** 固定 TextCNN 可更新 embedding，仅将已覆盖 fastText 向量统一缩放到随机初始化的平均范数，三个种子测试 Macro-F1 为 **96.1751±0.3225%**，原始 fastText 为 **95.4226±0.4385%**，随机初始化为 **96.4501±0.2015%**。完整控制、曲线及限制见 [P1-B 尺度结果](docs/P1_B尺度实验结果.md)，交接包为 `results/handoffs/B_P1_scale_for_A.zip`。本轮属于测试集查看后的机制拓展；B 的原记录保留，A 后续已整合为五页报告。

**历史 P0/A9 状态（2026-12-06）：** 新流程默认只验证，冻结配置和已训练模型后单独测试；历史流程曾提前生成测试成绩，不能追溯性称为严格测试隔离。四组配对 Macro-F1 分析、39 组 McNemar 及六组词级模型三种子汇总已完成，见 [A9 汇总](results/a9_multiseed/A9_summary.md)。新增种子的 24 组预测和 12 次训练日志已独立核验；旧交接包可从提交 `2ddca5f` 的 `results/handoffs/B_multiseed_for_A.zip` 获取，不含权重。B 已复核四页旧报告；当前五页整合版另待复核，不能沿用旧报告的通过状态。详见 [A 端 P0 完成与交接](docs/A_P0完成与交接.md)。

测试集 Macro-F1 概览（同一公共测试集，9,952 篇）：Qwen2.5-0.5B LoRA 97.8520% > BiLSTM 外部向量更新 96.3133% ≈ BiLSTM／TextCNN 随机向量 96.22%～96.25% > BiLSTM 外部向量冻结 95.2382% > TextCNN 外部向量更新 94.9688% > TextCNN 外部向量冻结 94.7071% > **A 端最优 NB（卡方 top-20k）94.2681%** > **A 端最优 DT（词频 top-5k）87.7318%**。完整对比见 `results/summary.csv`。

B 端运行方式见 [B 端训练使用说明](docs/B端训练使用说明.md)，实际成绩、曲线及运行索引见 [B 端首次验证结果](docs/B端首次验证结果.md)。配置在 `configs/neural/`，小体积公共评测结果在 `results/shared_runs/`，实验设置见 [实验日志](docs/实验日志.md)。

A 端运行方式、选模依据、消融表、显著性检验与效率对比见 **[A 端实验记录](docs/A端实验记录.md)**；分组报告草稿见 `report/`。A 的配置在 `configs/statistical/`，正式成绩见 `results/experiment_registry_A.csv`，图表见 `results/figures/A_*.png`。

跨家族检验使用已核验的逐样本预测，核验记录见 `results/A_b_prediction_checks.json`。39 组 McNemar 经 Holm 校正后，NB 与 TextCNN 外部向量冻结、更新两组均未检出 Accuracy 差异，不代表等价；DT 与七组神经网络的 Accuracy 差距为 6.6～9.8 个百分点。独立的 4 组 Macro-F1 配对分析见 `results/p0/A_paired_f1.md`，不能用 McNemar 的 p 值替代 F1 检验。错误重叠为描述性证据，不足以确定语义或长文本机制。

外部向量来源与覆盖率见 [外部资源](docs/外部资源.md)，六组验证对照与冻结／更新检查见 [词向量消融验证结果](docs/词向量消融验证结果.md)。七组正式测试对比和消融结论见 [B 端测试结果](docs/B端测试结果.md)，机器核验记录在 `results/B_test_checks.json`。

Qwen 三轮训练的最佳 checkpoint 来自第 1 轮，验证 Macro-F1 为 98.2750%。完整指标和错误分析见 [Qwen 首次验证结果](docs/Qwen首次验证结果.md)，测试命令见 [Qwen 实验说明](docs/Qwen实验说明.md)。

Qwen 测试 Macro-F1 为 97.8520%，Accuracy 为 97.8597%；核验记录与类别混淆见 [Qwen 测试结果](docs/Qwen测试结果.md)。

## 共同阅读顺序

| 顺序 | 文件 | 主要内容 |
| --- | --- | --- |
| 1 | [项目协作说明](docs/项目协作说明.md) | 分工、阶段安排、实验设计、最终目录和 GitHub 协作 |
| 2 | [实验协议与分工](docs/实验协议与分工.md) | 必须保持一致的实验条件、选模规则与指标定义 |
| 3 | [公共数据与评测使用说明](docs/公共数据与评测使用说明.md) | 数据接口、重建命令、预测格式及评测命令 |
| 4 | [数据审计报告](docs/数据审计报告.md) | 类别分布、去重、长度、OOV 和截断情况 |

`protocol.json` 是公共配置。修改公共条件时，同步修改协议文档、数据版本和受影响的实验记录。

## 两人负责什么

| 成员 | 模型与核心研究 | 协作职责 |
| --- | --- | --- |
| A | 多项式朴素贝叶斯、决策树；Count／TF-IDF、特征筛选与特征数量 | 汇总公共评测结果，完成统计方法和特征分析部分 |
| B | TextCNN、BiLSTM、一个预训练模型；随机／预训练词向量及冻结／更新 | 记录训练与输入截断，完成神经网络和词表示分析部分 |
| 共同 | 对比各方法，分析类别混淆、文本长度和错误样本 | 确认公共设置，交叉检查实现，完成报告与结论 |

新实验先验证、再冻结、最后测试。以验证集 Macro-F1 选模，主结果报告 Macro-P、Macro-R、Macro-F1，并补充 Accuracy、每类指标和混淆矩阵。此为修订后的执行要求，不是对历史执行顺序的描述。

### A 端修订后入口

```bash
python scripts/run_statistical_matrix.py --workspace artifacts/statistical_p0_v1 --stage all
python scripts/run_statistical_matrix.py --workspace artifacts/statistical_p0_v1 --stage freeze
python scripts/run_statistical_matrix.py --workspace artifacts/statistical_p0_v1 --stage test --confirm-test
python scripts/run_statistical_matrix.py --workspace artifacts/statistical_p0_v1 --stage collect
python scripts/analyze_paired_f1.py
python scripts/analyze_significance.py --reps 10000 --output-dir results/p0
python scripts/check_p0_readiness.py
python -m unittest discover -s tests -v
```

`all` 不含冻结或测试；相同工作区不覆盖已完成训练，冻结后不能继续选模。上面前三步是新实验复现命令，本次没有重训历史模型。重抽样脚本需要本地 `results/runs/*/scored_predictions.csv`，普通 Git clone 不包含这些文件。

## 已有的公共基础

- 数据归属沿用源语料的 train／val／test；清洗后分别为 49,638／4,970／9,952 篇，10 个类别。
- 统一标签、样本 ID、分词缓存、仅由训练集构建的神经网络词表，以及固定训练规模子集。
- 数据准备、分词、校验、评测和多种子结果汇总脚本已经可用。
- 已通过公共数据完整性、独立重建摘要一致性及验证集端到端评测检查；检查结果不是正式模型成绩。

## 从哪里开始

1. 阅读协作说明，确定 A／B 对应的实际成员，确认公共协议。
2. 获取相同原始语料，在各自 Python 环境重建公共数据并核对版本；已有缓存也须校验。
3. A 完成 NB／DT 基线及测试；B 已有七组验证和测试结果，下一步合并双方成绩，明确单种子方案的限制并完成报告。
4. 登记实际配置，输出带样本 ID 的预测，使用公共脚本评测并交接可复核结果。

公共数据准备命令如下，模型训练依赖由各自模块补充并固定版本：

```bash
python -m pip install -r requirements-tokenizer.txt
python scripts/prepare_data.py
python scripts/build_word_cache.py
python scripts/verify_data.py --word-dir data/word_cache
python scripts/check_pipeline.py
```

## GitHub 中的数据与结果

`cnews.train.txt` 约 124 MiB，超过 GitHub 普通 Git 单文件 100 MiB 上限。当前 `.gitignore` 已排除原始语料、生成的数据、分词缓存、权重、训练日志及预测文件。数据和大体积产物通过外部位置共享，具体分发位置仍需双方登记；若改用 Git LFS，须另行配置并核对数据摘要。详见协作说明。

源代码、配置、文档和正式的小体积结果进入 Git；数据缓存、词向量、模型权重和大体积预测文件按约定单独共享。Git 仓库初始化、LFS 配置和上传由成员自行完成。

## 最终交付目标

### P2 分词粒度补充

独立的 jieba 词级、字符级和 BPE 对照覆盖固定 token 预算与固定原文前缀两种条件。
运行入口、控制变量与结论边界见 [P2 实验说明](docs/P2分词粒度实验说明.md)；
结果位于 `results/p2_granularity/`，不覆盖 P0/P1 历史结果或五页主报告。

形成可复现的模型实现与配置、完整实验登记、统一性能对比表、特征与词表示消融图表、错误分析和最终实验报告。目标目录与每阶段完成条件见 [项目协作说明](docs/项目协作说明.md)。
