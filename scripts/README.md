# 程序入口

所有命令在仓库根目录执行。数据准备、训练、评测和分析使用各自登记的环境；不要将全部 requirements 无条件合并安装。详细顺序见 [复现导航](../docs/项目主线与复现导航.md)。

| 任务 | 入口 |
| --- | --- |
| 公共数据/分词缓存 | `prepare_data.py`、`build_word_cache.py`、`verify_data.py` |
| 统计模型 | `train_statistical.py`、`run_statistical_matrix.py` |
| 词级神经模型/多种子 | `train_neural.py`、`run_multiseed.py`、`test_neural.py` |
| Qwen | `prepare_qwen.py`、`train_pretrained.py`、`test_pretrained.py` |
| 特征筛选/成本 | `run_a_p1.py`、`summarize_a_p1.py`、`verify_a_p1.py` |
| 尺度匹配 | `prepare_scaled_embeddings.py`、`run_scale_experiment.py`、`verify_scale_controls.py` |
| 粒度/预算 | `prepare_p2_granularity.py`、`run_p2_granularity.py`、`analyze_p2_granularity.py` |
| 三种子汇总 | `aggregate_a9.py` |
| 配对分析 | `analyze_paired_f1.py`、`analyze_a_scale.py` |
| 恢复本机交接证据 | `recover_multiseed_archive.py`、`recover_scale_archive.py` |
| 当前报告 | `build_coherent_report.py`、`export_coherent_report.ps1`、`verify_coherent_report.py` |

旧 `update_*_report.py`、交接打包和阶段核验脚本作为历史复现入口保留；当前正式报告只使用 `build_coherent_report.py`，不要依次运行所有历史报告更新器。正式目录拒绝覆盖时应先查看其冻结规则，新实验使用独立编号。

训练与测试分别运行；测试成绩不用于选模。阅读结果不需要执行训练命令。部分核验脚本会写入结果目录，若仅审阅报告，请直接读取已归档的机器记录。
