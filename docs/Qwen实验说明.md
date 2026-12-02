# B07：Qwen2.5-0.5B-Instruct 分类适配

## 预先登记的实验设置

本实验采用 `Qwen/Qwen2.5-0.5B-Instruct`，固定 revision 为 `7ae557604adf67be50417f59c2c2f167def9a775`，许可 Apache-2.0。官方权重含 494,032,768 个参数，原始 safetensors 文件为 988,097,824 字节。完整官方 Git/LFS 文件身份与实际 SHA256 记录在 `results/pretrained_resources/qwen2.5-0.5b-instruct/manifest.json`。

方法为判别式分类适配：加载 Qwen 原生 decoder 骨干，去掉语言模型输出用途，在最后一个有效 EOS token 的隐藏表示后接 dropout 和随机初始化的 10 类线性分类头。分类头输出固定标签 ID 的 logits，使用交叉熵训练，不涉及类别文本生成、提示模板搜索或无效生成输出解析。

| 项目 | 设置 |
| --- | --- |
| 输入 | 公共清洗文本，原生 tokenizer，不使用 jieba 词表 |
| 最大长度 | 512 个原生 token：最多 511 个文本前缀 token + 1 个 EOS |
| 特殊 token | `add_special_tokens=False` 编码文本，再显式追加原生 EOS；无 chat template/BOS |
| padding | 右侧，batch 最大长度向上取整到 8；按 attention_mask 取最后有效位置 |
| 基座 | BF16，全部冻结，无量化 |
| LoRA | Q/V 投影，rank=8，alpha=16，dropout=0.05，FP32 适配参数 |
| 分类头 | FP32，dropout=0.1 |
| 优化器 | AdamW，LoRA lr=2e-4，分类头 lr=1e-3，weight decay=0.01 |
| 学习率计划 | 总登记更新步数的 6% 线性 warmup，随后线性下降到 0 |
| batch | 训练 8，梯度累积 4，有效 batch 32；验证 16 |
| 显存设置 | BF16 autocast、SDPA、非重入 gradient checkpointing |
| 训练预算 | 最多 3 轮，耐心值 2；每轮验证完整 val |
| checkpoint | 验证 Macro-F1 最高轮次，同分保留最早 |
| 首次训练种子 | 42；正式阶段另完成 2026、3407 |
| 搜索范围 | 首次固定单一配置；仅在正式训练前用 smoke 检查资源与实现 |

具体字段以 `configs/pretrained/qwen05_lora.json` 为准。训练集为全部 49,638 条，验证集固定 4,970 条；不读取测试集开展选模。原生 tokenizer 的截断率由实际输入计算，不能直接与 jieba 的 512 词视作相同文本覆盖。

## PowerShell 命令

从项目根目录执行。使用此前选定的 Conda `sql-agent-star` 环境，完整依赖快照见 `requirements-pretrained.txt`。

```powershell
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts/prepare_qwen.py
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts/train_pretrained.py --run-id qwen05_lora_r8_l512_s42_smoke_v2 --smoke-updates 2
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts/train_pretrained.py --run-id qwen05_lora_r8_l512_s42
```

`prepare_qwen.py` 只下载固定 revision 的模型、tokenizer、许可和说明，支持部分文件断点下载，并验证官方 LFS SHA256 或 Git blob SHA1。训练入口只从本地加载，关闭远程自定义代码执行，不依赖训练期间联网。

smoke 只执行两个优化器更新，仍对完整验证集输出合法预测，结果标为 `diagnostic_smoke_only`，保存在 `results/smoke/`，不进入正式结果。若试跑因显存等资源问题需要修改 batch 等设置，应先更新实际配置和本说明，再开始完整训练；不能依据 smoke 分类分数选择参数。

### 本机预检记录

首次 smoke 在训练前被过严的 BF16 逐元素 padding 断言拦截，失败运行与源码快照保留在 `artifacts/smoke/qwen05_lora_r8_l512_s42_smoke/`。独立诊断显示相同权重 FP32 前向的 padding 最大差异仅约 2.77e-5；BF16 最大绝对差异为 0.28125，相对 L2 差异约 1.91%，来自形状相关的低精度计算。检查已区分为 FP32 结构不变性（atol/rtol=1e-4）和 BF16 相对漂移上限 5%，原生 mask 与最后有效 token 读取方式保持一致。

修正后的 `smoke_v2` 完成两个优化器更新、完整 val 预测和公共评测、最佳适配参数重载复现、冻结骨干全参数摘要检查。可训练参数实际为 549,642（总参数 494,582,410），峰值分配显存约 2,192 MiB。这个短诊断运行的分类分数不用于选参。

合成 512 token 资源 benchmark 还检查了关闭 gradient checkpointing：batch=8 的分配峰值约 8,829 MiB，超过本机物理显存，速度下降；batch=16 显存不足。开启检查点的 batch=16 可运行，但本机实测没有更快。完整训练保留初始 batch=8、累积 4 与 gradient checkpointing 设置。资源测试记录位于 `artifacts/pretrained/qwen_resource_benchmark.json`，未读取验证成绩作配置选择。

PyTorch 实际发出 Memory Efficient SDPA 反向非确定性警告。本轮使用确定性 warn-only 配置，警告随训练日志保存；固定 seed 不保证位级重现或跨硬件一致。

## 恢复与产物

运行目录为 `artifacts/pretrained_runs/<run_id>/`，smoke 为 `artifacts/smoke/<run_id>/`。每次运行保存：

- `config.json`、`resource_manifest.json`、`source/`：实际配置、资源版本、源代码快照和代码 SHA256。
- `input_statistics.json`：原生 token 长度分布、截断比例和样本数。
- `training.json`：实际参数量、可训练参数名称、冻结骨干摘要、padding 检查、GPU 峰值分配显存、状态与最佳轮次。
- `history.json`：各轮训练/验证 loss、准确率、Macro-F1、优化器更新数和耗时。
- `best.pt`：仅 LoRA 和分类头参数；重载需要固定 revision 的基座和实际配置。
- `resume.pt`：每 100 个优化器更新及每轮末尾保存的适配参数、优化器、scheduler、数据位置与随机状态；中断时最多回退 99 次已完成更新。

同一实现和配置中断后可运行：

```powershell
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts/train_pretrained.py --run-id qwen05_lora_r8_l512_s42 --resume
```

恢复时校验源代码、配置、数据与资源版本；每轮 DataLoader 使用 `seed+epoch` 独立随机生成器，跳过已保存 batch 后恢复训练。基座冻结参数训练前后进行完整字节摘要核验，适配参数必须实际变化；最佳权重重新载入后须重现所选验证 Macro-F1。

预测输出 `results/predictions/<run_id>/val.csv`；公共评测输出 `results/runs/<run_id>_val/`，三个小体积结果原样复制到 `results/shared_runs/<run_id>_val/`。训练入口仅支持验证阶段。

## 固定最佳权重的测试评测

三轮训练已完成，最佳为第 1 轮，验证 Macro-F1=98.2750%。当前采用 seed=42 单种子方案，保留实际训练配置和原三种子登记，不追改历史快照。只报告单次运行成绩，不估计跨种子标准差。

在项目根目录执行下列命令。测试入口直接加载 `best.pt`，不重新训练；核验数据版本、固定基座、训练源码和权重摘要后，对完整 9,952 条测试样本推理并调用公共评测器。

```powershell
Set-Location 'C:/Users/刘亿凡/Desktop/Learning/专业课和通识课/自然语言处理/NLP_Lab2'
& 'C:\Anaconda3\envs\sql-agent-star\python.exe' -u scripts\test_pretrained.py --run-id qwen05_lora_r8_l512_s42
```

预检可在同一命令末尾加 `--check-only`，只检查前置条件，不读取测试集。实际测试须由用户运行；整理验证报告期间未执行测试评测。

用户现已完成测试，产物核验通过，测试 Macro-F1=97.8520%、Accuracy=97.8597%。正式结果见 [Qwen 测试结果](Qwen测试结果.md)。同一测试输出已存在，入口会拒绝覆盖，无须重复执行。

测试预测写入 `results/predictions/qwen05_lora_r8_l512_s42/test.csv`；完整公共评测写入 `results/runs/qwen05_lora_r8_l512_s42_test/`，小体积指标复制到 `results/shared_runs/qwen05_lora_r8_l512_s42_test/`。推理追溯记录保存在训练目录的 `test_evaluation.json`。入口拒绝覆盖已存在的测试输出。测试结果用于最终报告，不再用于选择轮次或调整超参数。

## 解释边界

本实验反映“外部预训练和指令训练 + Qwen 骨干 + LoRA + 分类头”的完整方案。与 CNN/BiLSTM 的差异同时包含外部知识、模型规模、tokenizer、输入覆盖和训练策略，不能将全部差异归因于 Transformer 结构。
