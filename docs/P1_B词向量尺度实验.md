# P1-B：fastText 初始化尺度控制实验

登记日期：2026-12-06。在测试集已查看后开展的机制拓展；保留 P0 和全部历史产物，不改写四页 P0 报告。

## 预登记设计（B5–B7）

固定 TextCNN 与可更新 embedding，比较随机初始化、原始 fastText、尺度匹配 fastText 三条件。前两者复用 42/2026/3407 的既有结果；仅新增尺度匹配条件的三个种子，编号 `textcnn_fasttext_scaled_trainable_d300_l512_s<seed>`。独立配置在 `configs/p1/`，独立矩阵在 `artifacts/embeddings/fasttext_wiki_zh_300d_scaled_s42/`，分析产物在 `results/p1_B/`。

只缩放覆盖掩码为真的词向量，使用一个全局正系数：c = 随机参考向量在相同覆盖词集合上的平均 L2 范数 / 原始 fastText 在该集合上的平均 L2 范数。随机参考为通过现有 `set_seed(42)` 和 `build_model` 重建的随机 TextCNN 训练前 embedding，分布为 uniform(-0.05,0.05)，不训练、不读取任何验证/测试成绩。选取同一覆盖词集合避免集合差异。L2 统计以 float64 计算，缩放后保存 float32。系数固定一次，不按分类成绩搜索，也不逐词归一化；方向与相对尺度保留到浮点误差。

OOV、UNK 保留原矩阵每个元素，OOV 构建 seed=42，PAD 仍为零；覆盖掩码逐字节不变。数据、词表、512 词输入、网络结构、优化器、学习率、batch、dropout、梯度裁剪、可训练参数范围、12 轮上限、patience=3 均沿用 B03。每种子只按验证 Macro-F1 选择 checkpoint，同分取最早。先完成三个种子训练与验证，再加载各自最佳权重统一测试。达到最大轮数不等于收敛；不根据测试结果追加预算。

对相同种子重建原始/缩放模型：核对非 embedding 初始参数、CPU 随机状态、DataLoader 全训练集首轮排列；DataLoader 独立 seed 在各轮连续推进，长度/批大小与取 batch 次数一致时后续排列也一致。实际训练记录还核对初始非 embedding 摘要与历史 B03 一致、embedding 摘要与缩放矩阵一致。早停导致实际训练总轮数可不同，不能据此宣称相同总更新次数。

## 分析与交接（B8）

主指标为测试 Macro-F1 的三种子均值与样本标准差（ddof=1），同时汇报 Macro-P/R、Accuracy、每类指标与混淆矩阵、逐种子差值、验证收敛与最佳/实际轮次、停止原因、耗时与显存。主要比较固定为“缩放减原始 fastText”，其次“缩放减随机”；不挑最好种子。三条件图与训练曲线必须包含全部结果，即使没有改善也完整报告。

与 A 的配对检验交接提供原始和缩放的逐样本预测类别、真实类别、sample_id 及种子，同时提供三条件预测便于复核。不将种子数乘文档数当独立样本量。本轮 B 只做描述性三种子分析，不擅自扩大 A 的探索性检验族。

如果缩放改善，只能说明全局尺度在本配置中是影响因素之一，不能排除外部向量覆盖、领域、预训练来源或其他因素。按文档覆盖率分组是可选项，不作为完成核心实验的前提。

## 命令与产物

```powershell
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' scripts\prepare_scaled_embeddings.py
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts\run_scale_experiment.py
& 'C:\Anaconda3\python.exe' scripts\analyze_scale_experiment.py
```

准备入口登记资源、缩放报告、控制检查及运行计划；训练器和公共评测器保持原实现，不修改历史源码。日志保存在 `artifacts/logs/<run_id>_p1_<stage>.log`，中断或失败保留并停止，不覆盖重跑。结果报告另存 `docs/P1_B尺度实验结果.md`，交接 ZIP 在 `results/handoffs/`，不改写 A10 报告或 A 端分析。

首次资源准备在写配置前因新目录未创建而停止，未启动训练。部分矩阵和 manifest 保留于 `artifacts/embeddings/fasttext_wiki_zh_300d_scaled_prepare_failed_01/`；修正目录创建后重新准备，缩放规则未变。

## 完成记录

三个种子的训练与独立测试均已完成。资源全局系数 0.04950107506717763，覆盖词平均范数由 10.0954298856 变为 0.4997346326。控制与三条件九次运行/18 份评测核验通过；报告见 `P1_B尺度实验结果.md`。先后执行 `verify_scale_controls.py`、`analyze_scale_experiment.py`、`package_scale_handoff.py` 完成独立核验与交接。

B5–B8 核心任务完成；可选的文档覆盖率分箱未执行，不擅自扩展配对检验族。A 需另行合并 P1 统计结果与最终报告，P0 报告仍保持此前复核摘要。
