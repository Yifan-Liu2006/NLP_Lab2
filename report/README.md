# 实验报告目录

本目录存放最终报告的分章节草稿。章节编号对应 `docs/项目协作说明.md` 第 10 节建议的组织方式。

| 章节 | 文件 | 负责人 | 状态 |
| --- | --- | --- | --- |
| 1 目的与分工 | 待合并 | 共同 | 待建 |
| 2 数据与预处理 | [`02_数据与预处理.md`](02_数据与预处理.md) | A | 已完成草稿 |
| 3 统计方法与特征分析 | [`03_统计方法与特征分析.md`](03_统计方法与特征分析.md) | A | 已完成（含跨家族检验、错误重叠、长度分析） |
| 4 神经网络方法 | 待 B | B | 待建 |
| 5 设置与指标 | 待合并 | 共同 | 待建；数据已在 `results/summary.csv`、`protocol.json` |
| 6 总体结果 | 待合并 | 共同 | 待建；A/B 两侧成绩均已入总表，只差组装 |
| 7 消融（词表示部分） | 待 B | B | 待建；B 端结果已在 `docs/B端测试结果.md` |
| 8 进一步分析（错误、长度） | 待合并 | 共同 | 待建；分析产物已齐（见下） |
| 9 结论与局限 | 待合并 | 共同 | 待建；须注明 B 端单种子偏离 |
| 10 复现与参考 | 待合并 | 共同 | 待建 |

## 已就绪、可直接写入第 8 章的分析产物

| 分析 | 产物 | 说明 |
| --- | --- | --- |
| 三类错误抽样 | `results/A_error_overlap.csv`、`results/A_cross_family_error_samples.csv` | 9 个模型交集，含样本级逐条核对 |
| 长度分箱（A 端） | `results/A_length_bins.csv`、`results/figures/A_length_bins.svg` | 30 配置 × 4 箱 |
| 长度分箱（跨家族） | `results/A_length_bins_cross_family.csv`、`results/figures/A_length_bins_cross_family.svg` | 9 模型 × 4 箱，同一批测试样本 |
| 显著性 | `results/A_bootstrap_ci.csv`、`results/A_mcnemar.csv` | 10000 次重抽样；39 组配对检验。主口径为未校正原始 p 值（α=0.05），CSV 另含 Holm 校正列 `p_value_holm`／`significant_raw`／`significant_holm` |
| 效率 | `results/A_efficiency.csv` | 训练耗时、模型体积、推理耗时 |
| 混淆与可解释性 | `results/A_confusion_top_pairs.csv`、`results/A_top_features.csv` | 主要混淆对、NB/DT 高权重词 |

## A 端已完成的章节要点

1. **数据**：原始 65,000 篇 → 清洗去重后 64,560 篇（train 49,638 / val 4,970 / test 9,952），10 类近似均衡；
   双方独立重建的 `data_version` 与分词缓存版本完全一致。
2. **统计方法**：MultinomialNB 与 CART 决策树；Count／TF-IDF 两种表示；词频／卡方／ANOVA F／文档频率四种筛选；
   K ∈ {2 000, 5 000, 10 000, 20 000}；全部在训练集拟合、验证集选模、测试集一次性评价。
3. **关键结果**：最优 NB 测试 Macro-F1 94.2681%，最优 DT 87.7318%；NB 对表示与筛选方法敏感，
   DT 对两者都不敏感；Bootstrap 区间与 McNemar 检验给出「哪些差距是真实的」这一判断。

数字全部来自 `results/` 下的机器可读产物，逐项可追溯到 `configs/statistical/` 中的配置和
`results/statistical_runs/` 中的运行记录；方法与完整讨论见 [`../docs/A端实验记录.md`](../docs/A端实验记录.md)。