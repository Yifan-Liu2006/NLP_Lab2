# B 端词级基线训练

当前实现 TextCNN 与 BiLSTM 的随机可训练词向量基线，以及外部向量冻结/更新消融，使用公共数据、分词和词表。环境信息见 `本机环境与数据准备.md`；实际训练依赖记录在 `requirements-neural.txt`。本机已经安装 CUDA 12.8 对应的 PyTorch wheel（`2.11.0+cu128`）；其他机器应按显卡和驱动选择合适的官方 PyTorch wheel。

## 运行命令

从仓库根目录执行以下 PowerShell 命令：

```powershell
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' scripts/check_neural.py

& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts/train_neural.py --config configs/neural/textcnn_random.json --seed 42 --run-id textcnn_random_d300_l512_s42

& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts/train_neural.py --config configs/neural/bilstm_random.json --seed 42 --run-id bilstm_random_d300_l512_s42
```

默认使用 CUDA。没有 GPU 时加 `--device cpu`。配置冻结后，将 seed 改为 2026、3407，并为每个 seed 使用独立 run ID。已有运行不会被覆盖。

仅作流程诊断时，加 `--smoke-steps 2` 并使用独立的 smoke run ID；该模式只训练两个 batch，验证仍覆盖完整验证集，实际配置会标记 `diagnostic_smoke_only`，结果保存在 `results/smoke/`，不会复制到正式共享结果中。

正式配置登记完成后可加 `--predict-test`，训练仅用 train、checkpoint 仍只按 val 选择，最后额外生成完整 test 预测和公共评测。当前验证阶段的命令不带该选项。

## 运行输出

| 位置 | 内容 |
| --- | --- |
| `artifacts/neural/<run_id>/config.json` | 实际配置副本 |
| `artifacts/neural/<run_id>/source/` | 运行时源码快照 |
| `artifacts/neural/<run_id>/training.json` | 状态、seed、数据版本、代码摘要、checkpoint 摘要、最佳轮次、运行时间、GPU 峰值显存 |
| `artifacts/neural/<run_id>/history.jsonl` | 每轮训练 loss、准确率、验证 loss、验证 Macro-F1、耗时 |
| `artifacts/neural/<run_id>/input_statistics.json` | 样本数、截断比例、词表 OOV 比例 |
| `artifacts/neural/<run_id>/best.pt` | 验证集最佳模型参数 |
| `results/predictions/<run_id>/val.csv` | 包含 sample_id 的完整验证预测 |
| `results/runs/<run_id>_val/` | 公共指标、每类指标、混淆矩阵、逐样本评分 |
| `results/shared_runs/<run_id>_val/` | 原样复制的三份小体积正式评测文件 |

标准输出可保存到 `artifacts/logs/`，以保留 CUDA 确定性警告和批次进度。源码与小体积结果提交 Git；权重、日志和预测已加入忽略规则。

本入口支持完整训练集，外部向量须通过已登记的 manifest 和矩阵摘要校验。训练规模实验需在对应子集重新拟合词表，不能直接修改 training_fraction 绕过限制。

## 外部词向量消融

首次准备官方资源、按公共词表对齐，并在训练前登记四份实际配置：

```powershell
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts/prepare_embeddings.py --download
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' scripts/register_embedding_ablation.py
```

原始文件下载约 861MB，支持断点续传。对齐输出和配置已有时不覆盖；从 Git 获取了四份配置的机器只需重建同一份对齐矩阵，训练入口会核对矩阵摘要与资源版本，不必再次登记配置。

用同一解释器按顺序执行四组 GPU smoke、四组完整验证实验：

```powershell
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' scripts/check_neural.py
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts/run_embedding_ablation.py --smoke
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts/run_embedding_ablation.py
```

批量入口顺序运行 TextCNN 冻结、TextCNN 更新、BiLSTM 冻结、BiLSTM 更新，seed 固定 42，标准输出和错误保存到 `artifacts/logs/`。已完成运行跳过，异常或中断运行要求先人工检查再重试，避免覆盖证据。

运行结束后，用本机已有 Matplotlib 的 base 环境绘图与复核：

```powershell
& 'C:\Anaconda3\python.exe' scripts/analyze_embedding_ablation.py
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' scripts/summarize_results.py --run-root results/shared_runs --output results/neural_validation_summary.csv
```

结果保存在 `docs/词向量消融验证结果.md`、`results/embedding_ablation_validation.csv`、`results/embedding_ablation_checks.json` 和 `results/figures/embedding_ablation_training.*`。冻结/更新两组必须从相同 embedding 与非 embedding 初始参数开始，冻结组变化量为 0、更新组变化量大于 0。详细源文件和矩阵摘要位于 `results/embedding_resources/`，大体积向量文件不提交 Git。

## B 端验证结果汇总

```powershell
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' scripts/summarize_results.py --run-root results/shared_runs --output results/neural_baselines_val_summary.csv
```

汇总按配置和数据/评测器版本分组；只有一次运行时样本标准差留空。由 A 维护的最终总表仍按项目协作约定统一生成。

## 核验运行与绘制曲线

本机 `base` 环境已有 Matplotlib 3.10.6，分析脚本只读取已完成的运行，不加载训练模型或使用 GPU：

```powershell
& 'C:\Anaconda3\python.exe' scripts/analyze_neural_baselines.py --run-ids textcnn_random_d300_l512_s42 bilstm_random_d300_l512_s42
```

其他机器可在分析环境安装 `requirements-analysis.txt`。该命令核验源码快照、配置、checkpoint 与预测摘要，生成 `docs/B端首次验证结果.md`、逐运行指标 CSV、PNG/SVG 训练曲线和带 sample_id 的验证分歧样本，并在 `results/artifact_index.csv` 登记本地产物摘要。当前产物位置标记为 `local_only`，对外交接前需补充实际共享位置。
