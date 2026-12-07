# 中文新闻文本分类：从基线比较到原因分析

在同一批 cnews 新闻上比较 NB、CART、TextCNN、BiLSTM 和 Qwen，研究**文本表示、模型与输入资源约束如何共同影响分类效果**。
训练/验证/测试为 49,638/4,970/9,952 篇；全部实验沿用公共样本、标签和数据版本。

## 先看什么

1. **提交报告**：[Word 正文](docs/文本分类实验报告.docx)，按 [指定样本](docs/templates/文本分类实验报告样本.docx) 排版；[Markdown 正文](docs/文本分类实验报告.md) 便于审阅。
2. **项目总导航**：[项目主线与复现导航](docs/项目主线与复现导航.md)，说明每组实验为什么存在、入口和证据在哪里。
3. **结果与证据**：[结果索引](results/README.md)，区分主结果、拓展结果和历史记录。
4. **运行源程序**：[脚本入口](scripts/README.md)；提交范围与大文件获取见 [交付说明](docs/提交与复现说明.md)。

## 研究主线

| 递进问题 | 实验与结论边界 | 权威结果 |
| --- | --- | --- |
| 1. 哪些方法有效，差异有多可靠？ | 五类模型；六组词级网络三种子，Qwen/NB/DT 为单种子；配对文档检验不替代训练方差 | [三种子主表](results/a9_multiseed/A9_summary.md)、[配对 F1](results/p0/A_paired_f1.md) |
| 2. 稀疏特征如何兼顾表现与成本？ | Count/TF-IDF、词频/χ²/IG、特征数；压缩主要减少模型体积，不能宣称全流程同倍加速 | [特征与成本](results/a_p1/A6_A8_summary.md) |
| 3. 外部词向量为什么未必提高效果？ | 从冻结/更新的基线现象出发，对已覆盖向量做全局尺度干预；支持部分解释，不排除领域/覆盖差异 | [尺度分析](results/a_scale/A_scale_summary.md) |
| 4. 粒度排序是否依赖输入预算？ | 词/字符/BPE，512 token 与同一原文前缀；单种子探索，不等同于分词准确率对照 | [粒度分析](results/p2_granularity/P2分词粒度实验.md) |

![研究框架](docs/figures/research_framework.png)

P0/P1/P2 是工作优先级，A/B 是分工，不是报告的研究章节。后续实验解释基线现象，没有据新测试成绩替换历史主配置。

## 目录职责

| 目录 | 职责 |
| --- | --- |
| `src/` | 统计模型、神经模型、预训练模型的实现 |
| `scripts/` | 数据、训练、测试、分析和验收入口 |
| `configs/` | 实际配置及冻结的分析方案 |
| `results/a9_multiseed/`、`a_p1/`、`a_scale/`、`p2_granularity/` | 四个研究问题的结果和证据 |
| `results/shared_runs/` | B 提交的公共评测记录 |
| `docs/` | 当前报告、导航、专题说明；[文档索引](docs/README.md)区分正文与历史记录 |
| `data/`、`artifacts/` | 本机缓存、权重和中间文件，通常不入 Git |

## 复核与重建

```powershell
# 科学计算环境：先按导航准备依赖及公共数据
python -m unittest discover -s tests -v
python scripts/recover_multiseed_archive.py
python scripts/recover_scale_archive.py
python scripts/audit_multiseed_handoff.py --archive artifacts/historical_handoffs/B_multiseed_for_A.zip --output-dir artifacts/recovered_multiseed_audit

# 报告环境：需 python-docx、pypdf；绘图另需 matplotlib
python scripts/plot_research_framework.py
python scripts/build_coherent_report.py
powershell -File scripts/export_coherent_report.ps1
python scripts/verify_coherent_report.py
```

这些命令不会重新训练，也不会用测试集选模型。重训与分析复现按 [分阶段导航](docs/项目主线与复现导航.md) 执行，不要在已有冻结目录直接覆盖运行。

## 当前边界

- 历史流程曾提前生成测试成绩；修订后才强制“验证、冻结、独立测试”。补种子和所有后续拓展均为探索性。
- 原始语料、外部词向量和大权重不随普通 clone 提供；B 交接包有预测/日志但没有实际权重/矩阵。版本摘要见 [外部资源](docs/外部资源.md)。
- 旧多种子 ZIP 可从 Git 历史恢复，不重复入库；浅克隆先 `git fetch --unshallow`。
- 尺度交接 ZIP 同样按需从历史恢复；本地草稿、训练日志、缓存、权重和交接目录不作为提交正文上传。已登记的小体积核验材料保留，具体范围见交付说明。
- **最新版报告仍待 B 独立交叉复核。** 旧四页报告签核不适用于新版；当前机器验收见 `results/report_review/verification.json`。
- 当前重建入口为 `build_coherent_report.py`；旧 `update_*_report.py` 不再用于修改提交稿。冻结证据和历史脚本保持不变。
