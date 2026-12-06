# 结果索引

先阅读报告，再按研究问题核对下表。CSV 指标一般以 [0,1] 保存；报告转为百分数，差值表的单位以各专题说明为准。不同划分、配置和评测器版本不混合汇总。

| 研究问题 | 当前结果入口 | 关键证据 |
| --- | --- | --- |
| 模型比较与训练波动 | [a9_multiseed/A9_summary.md](a9_multiseed/A9_summary.md) | `test_summary.csv`、`seed_metrics.csv`；六组网络三种子，Qwen/NB/DT 为单种子 |
| 固定模型的配对分析 | [p0/A_paired_f1.md](p0/A_paired_f1.md) | 配对 F1、McNemar/Holm；不替代训练方差 |
| 特征筛选与压缩成本 | [a_p1/A6_A8_summary.md](a_p1/A6_A8_summary.md) | IG、K、特征集合及重复计时 |
| 词向量尺度干预 | [a_scale/A_scale_summary.md](a_scale/A_scale_summary.md) | 三条件三种子、配对结果与同种子差值 |
| 输入粒度与预算 | [p2_granularity/P2分词粒度实验.md](p2_granularity/P2分词粒度实验.md) | 词/字符/BPE、两种预算、单种子探索 |
| 当前报告机器验收 | `report_review/verification.json` | 仅适用于其中登记的报告 SHA256，不代替 B 人工复核 |

## 目录与保留原则

- `shared_runs/`：版本化公共指标、逐类结果和混淆矩阵，供汇总与复核。
- `p1_B/`：B 的尺度资源控制和原始分析；`a_scale/` 是 A 汇总及配对推断，两者不应混作独立重复实验。
- `statistical_runs/`、根目录登记表、旧 `summary.csv` 和 `figures/`：历史运行/分析记录，保留用于追溯，不用旧单种子表替代 A9 主表。
- `embedding_resources/`、`pretrained_resources/`：外部资源摘要，不含原始大模型。
- 已归档的 P2 资源、特征分数和证据是复现输入，虽含生成文件，仍作为科学证据保留；不以“生成文件”为由删除冻结材料。
- `handoffs/*.zip`：本机交换材料，从当前 Git 跟踪中排除。需要重新审计时，运行 `scripts/recover_multiseed_archive.py`、`scripts/recover_scale_archive.py` 从固定历史提交恢复并核验摘要。
- `runs/`、`predictions/`、`smoke/` 和模型产物默认忽略，不随普通 clone 提供。复算完整历史配对分析所需的额外预测，按专题导航获取。
