# P0：B 端多种子补充实验登记

登记日期：2026-12-06。本轮为测试集已经查看后的可靠性补充，不是首次使用测试集的全新验证。

## 范围与固定条件

研究问题：在原六组词级模型配置不变时，训练随机性对结果及冻结/更新差异的影响有多大？复用已有 seed=42，补充 2026、3407，共 12 次训练。Qwen 维持单种子，不开展 P1 尺度实验。

六组配置逐项核对与原 seed=42 运行配置完全一致。保留 `configs/neural/` 中原文件，以相同配置摘要参与 A9 分组；种子是命令行参数，不写入模型超参数配置。每次新增运行使用独立 `<model_id>_s2026` 或 `<model_id>_s3407`，不覆盖旧产物。完整运行计划在 `results/p0/B_multiseed_plan.json`，含配置、数据、评测器和源代码摘要。

固定数据版本、词表、300 维 embedding、512 词截断、结构、学习率、batch、优化器、梯度裁剪、最大 12 轮和 patience=3。每次按验证 Macro-F1 选择最佳权重，并列保留最早轮次。连续 3 轮未提升则早停；达到上限不等于收敛。训练种子控制网络初始化、dropout 和 DataLoader 打乱。

预先固定关键比较：同一模型下 fastText 更新减冻结、fastText 更新减随机，以及同种子 TextCNN 随机与 BiLSTM 随机。无论差值方向如何均保存，不选最高分种子代替均值。

## 外部矩阵随机性

四组 fastText 条件复用同一原始初始化矩阵，`embedding_version=454177910064c8aecd5beccf4e4e00f947ff1874f6ee9cf9e511f4b9009164e5`，矩阵文件 SHA256=`ba59ad8e19442cf0bee4ffe2a4811105f1930fabb9b626216c8aaece261971cd`。未覆盖词仍由原矩阵构建种子 42 初始化，PAD 为零。新增种子不重建矩阵，不重新采样 OOV。因此结果反映固定外部矩阵条件下的训练变动，不覆盖所有随机来源。

随机向量基线的历史模型源码与当前源码仅在外部向量初始化分支有差异；random 条件执行路径相同（embedding 构造后 uniform 一次），网络前向保持一致。新增运行保存实际源码快照。

## 执行与交接

在 `sql-agent-star` Conda 环境、RTX 4070 Laptop GPU 顺序运行。先完成全部新增训练和验证，再独立加载各自验证最佳权重生成测试预测，不据测试结果修改配置。

```powershell
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts\run_multiseed.py --stage train
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts\run_multiseed.py --stage test
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts\analyze_multiseed.py
```

也可用 `--stage all` 顺序执行训练和测试。运行器跳过已完成的阶段，拒绝覆盖失败/中断产物，技术失败保留现场后另行登记重跑原因与独立编号。每次 stdout/stderr 保存在 `artifacts/logs/<run_id>_p0_<stage>.log`。

汇总保存每种子的最佳/实际轮次、停止原因、最大轮数标志、训练与测试入口耗时、参数量、软件/硬件、峰值分配显存、初始矩阵摘要、权重/预测摘要和异常。均值与样本标准差按三个训练种子计算（ddof=1）；Qwen 标为 n=1，标准差留空。固定模型的样本重抽样与训练种子变动分开解释，不把 3×9952 当独立样本量。

交接包含全部种子的验证/测试 `metrics.json`、每类指标、混淆矩阵与完整 `scored_predictions.csv`，以及汇总、源码计划、状态表、日志和核验记录。A 负责 A9 全模型合并与 A10 最终报告；本轮不自动重写 A 端统计分析。
