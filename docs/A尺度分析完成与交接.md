# A 尺度分析完成与交接

日期：2026-12-06。本轮不重训模型，接收 B 已完成的三条件三种子实验，完成 A 端统计分析及五页报告整合。B 最终交叉复核尚未完成，不能由 A 代签。

## 已完成

| 工作 | 产物 |
| --- | --- |
| B 包独立审计：351 个文件、9 次训练、18 组预测、134,298 条记录 | `scripts/audit_scale_handoff.py`、`results/a_scale/handoff_audit.json` |
| 记录探索性方案与计算前冻结 | `configs/analysis/p1_scale_comparisons.json`、`results/a_scale/analysis_freeze.json` |
| 三条件验证/测试 P、R、F1、Accuracy、样本标准差 | `results/a_scale/summary.csv`、`seed_metrics.csv` |
| 同种子差值及其均值/样本标准差 | `seed_differences.csv`、`difference_summary.csv` |
| 六项配对 bootstrap、双侧预测交换检验及统一 Holm 校正 | `paired_f1.csv`、`analysis.json` |
| 与历史四项合并的十项 Holm 敏感性校正 | `cumulative_holm_sensitivity.csv` |
| 收敛/成本描述、三条件图、完整验证曲线 | `training_summary.csv`、`scale_comparison.png`、`validation_curves.png` |
| 分析独立重算与报告数值核验 | `scripts/verify_a_scale.py`、`scripts/verify_a10_report.py` |
| 报告第 5.4 节和整体框架更新 | `docs/文本分类实验报告.docx`、`docs/figures/experiment_framework.png` |

详见 [A 端结果汇总](../results/a_scale/A_scale_summary.md)。

## 重要结果

三种子测试 Macro-F1：随机 **96.4501±0.2015%**、原始 fastText **95.4226±0.4385%**、尺度匹配 **96.1751±0.3225%**。

尺度匹配减原始的均值为 **+0.7526 个百分点**，三个种子测试均改善；减随机为 **-0.2749 个百分点**。seed=42 的尺度匹配减原始为 +1.2851，点态 95% CI [0.8977, 1.6670]，六项 Holm p=0.000600；减随机为 +0.0330，CI [-0.2592, 0.3404]，Holm p=1。

敏感性检查中，尺度匹配减原始在 seed=2026 的 Holm p=0.148185，未检出差异；seed=3407 为 0.003200。尺度匹配减随机在 seed=2026 显著更低，另两个种子未检出差异。十项累计校正未改变上述检出判断。

只能说尺度是本配置中的影响因素之一，不能说全部种子均显著改善、已经证明与随机等价、或排除了领域与覆盖率影响。文档 bootstrap 不估计训练方差。

## 复现顺序

使用原公共数据准备流程重建同版本 `data/processed/` 后：

```powershell
python scripts/audit_scale_handoff.py results/handoffs/B_P1_scale_for_A.zip
python scripts/analyze_a_scale.py --stage freeze
python scripts/analyze_a_scale.py --stage analyze
python scripts/verify_a_scale.py
python -m unittest discover -s tests
```

已有冻结记录只允许原方案及源码摘要；修改分析代码时必须新建分析版本，不能改旧记录继续运行。当前审核基线会核对已存在的历史结果：新 checkout 若缺少先前多种子原始预测，应先按 `scripts/audit_multiseed_handoff.py --help` 导入原交接包。B 的最新提交移除了旧 ZIP，原包可从此前提交 `2ddca5f` 的 `results/handoffs/B_multiseed_for_A.zip` 恢复到本地，或向 B 获取同摘要文件；本轮保留 B 的移除操作，不改写旧审计。B 新包自身提供九组完整模型预测，不要求 A 持有权重。

报告更新使用包含 python-docx 的环境，按以下顺序执行：

```powershell
python scripts/plot_framework.py
python scripts/update_a10_report.py
python scripts/update_a_p1_report.py
python scripts/update_a_scale_report.py
pwsh -File scripts/export_a10_word.ps1
python scripts/verify_a10_report.py
```

图表/科学计算和 Word 处理可使用不同 Python 环境；本次分别使用本机 Anaconda 与应用内置文档环境。报告已经 Word 导出为五页并逐页检查，历史主表保留，新增尺度表与结论在第 5 页。

## B 下一步

1. 复核第 5.4 节的缩放定义、初始化控制、早停和结论边界。
2. 交叉核对 `summary.csv`、`paired_f1.csv` 与报告表 5-3，确认没有把文档检验解释为训练种子总体检验。
3. 核对神经网络、预训练模型及外部资源说明，确认整篇报告不超过五页。
4. 在独立复核记录中给出通过或修改意见；不需要为了追高分重新挑种子或调参。

无权重/矩阵、批次顺序为事后重建、旧随机 seed=42 缺初始化摘要等限制继续保留。可选覆盖率分箱不属于本轮完成条件。

B 新提交包含对四页旧报告的复核，绑定 SHA256 `cb083e5ff891c9b2c1a6a557abb4e1e6a28511b213a8a4a11af86a6c847c157a`。本轮保留该记录，并让核验器按报告摘要判断是否适用，不把旧通过状态直接转给新版。

合并后验证：41 项单元/回归测试通过；六项配对结果使用原参数独立重算一致；报告的历史主表 36 个、IG 表 24 个及尺度表 9 个数值单元格一致，Word 分页为 5 页。修复 B 提交中遗留在报告核验脚本与 JSON 中的冲突标记，不修改其历史复核记录。
