"""Apply scoped P0 corrections to the existing report, retaining its formatting.

Requires python-docx. No model results or document tables are changed.
"""

import argparse
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[1]

REPLACEMENTS = {
    "本实验以中文新闻语料": (
        "本实验以中文新闻语料（cnews，10 类）为对象，在统一清洗、jieba 分词、固定 train/val/test "
        "划分和公共评测口径下，比较 NB、CART 决策树、TextCNN、BiLSTM 与 Qwen2.5-0.5B-Instruct "
        "LoRA 五类方法，共 37 个正式配置、74 次评测，表 5-1 报告其中 9 个代表配置。研究特征表示与筛选、"
        "词向量初始化和冻结/更新的影响。特征只在训练集拟合，按验证 Macro-F1 选模；历史 A 端曾在消融阶段"
        "同步生成测试成绩，不能称为严格留出。P0 已改为先验证、冻结配置及模型、再独立测试，旧结果不重写。"
    ),
    "系统分为数据层": (
        "系统分为数据、表示、模型、评测和分析层。数据层保存 data_version 与分词版本；表示层只在训练集"
        "拟合；模型按验证 Macro-F1 选 checkpoint；公共评测层从 sample_id 对齐的预测计算指标。分析层提供"
        "配对 Macro-F1 区间、预测交换检验、McNemar、长度分箱与错误重叠。A、B 独立重建的数据版本一致；"
        "结果按数据、集合、配置及评测器摘要分组。控制实验固定其余设置，横向比较使用验证集选出的配置。"
    ),
    "features.py 用": (
        "features.py 保持缓存分词不变，按“分数降序、词字符串升序”选择特征。train_statistical.py "
        "默认只验证并保存向量器、所选列和分类器；run_statistical_matrix.py 的 all 不含测试。"
        "freeze 锁定配置、验证成绩及模型摘要，test --confirm-test 只加载保存模型，不重新拟合，"
        "拒绝覆盖或使用变更后的产物。新工作区与历史结果隔离。"
    ),
    "表 5-1 给出": (
        "表 5-1 给出九组代表模型在公共测试集上的结果。Qwen 最高（97.85%）；BiLSTM 更新外部向量"
        "为 96.31%，随机初始化的 BiLSTM/TextCNN 为 96.22%～96.25%。外部向量冻结组均低于随机组，"
        "说明该设置下预训练词向量不保证提升，但尚不能据此确定覆盖率、数值尺度或领域差异的因果作用。"
        "NB 为 94.27%，DT 为 87.73%；均为固定 seed=42 的结果。"
    ),
    "统计模型内部": (
        "统计模型内部，默认参数下 NB 的 Count 优于 TF-IDF（93.01% vs 88.27%）；这些配置的 "
        "McNemar 只检验 Accuracy，不直接检验 F1。NB 卡方 top-20000 将特征从 180,934 降至 "
        "20,000（约减少 89%），测试 F1 与全特征接近；配对结果未支持差异，但不能宣称等价。"
        "DT 的结论仅适用于本数据和已登记搜索范围。"
    ),
    "对 39 组配对比较": (
        "对 39 组 McNemar 以 Holm 校正为主，28 组通过 α=0.05；NB 与 TextCNN 外部向量冻结、更新"
        "两组均未检出 Accuracy 差异，不代表等价。另对 4 组预定方向作探索性配对 Macro-F1 分析："
        "同一批 9,952 篇共同重抽样 10,000 次，重抽样种子 2026。NB 全特征减卡方的差值为 "
        "+0.0030 个百分点，95% 区间 [-0.2386,0.2540]；NB 卡方减 TextCNN 随机为 "
        "-1.9528，区间 [-2.4257,-1.4890]；TextCNN 随机减 fastText 更新为 +1.2520，"
        "区间 [0.8601,1.6561]；BiLSTM 随机减更新为 -0.0657，区间 [-0.4340,0.3079]。"
        "四组预测交换检验的 Holm p 依次为 1、0.000400、0.000400、1。区间是点态区间，"
        "不是同时区间；该分析在查看历史测试结果后登记，不能替代训练多种子验证。"
    ),
    "跨家族错误重叠显示": (
        "跨家族错误重叠显示：9 个模型全对 7,992 篇（80.31%），全错 37 篇（0.37%）；"
        "“NB 错而七组神经网络全对”179 篇（1.80%），其中家居 65、房产 40、教育 22，"
        "四个长度箱均有分布。这是描述性证据，不能证明语义机制或排除截断影响。"
        "Bootstrap 仅反映固定模型的测试样本不确定性，不估计训练方差。"
    ),
    "本实验在统一数据与评测口径下": (
        "本实验在统一数据与评测口径下发现：Qwen 完整预训练方案最优，但其优势混合了预训练知识、"
        "模型规模、tokenizer 与训练策略，不能单独归因于 LoRA；NB 是有效的低成本基线，卡方压缩"
        "保留了接近的单次测试成绩；DT 在当前数据和搜索范围内落后，不能推广为树模型普遍不适合文本。"
        "TextCNN 随机初始化优于原始 fastText 更新的差异获本轮配对分析支持；BiLSTM 更新相对随机"
        "仅高 0.0657 个百分点，尚无稳定优势证据。"
    ),
    "本实验的主要不足": (
        "本实验的主要不足是六组词级神经网络仅完成 seed=42，A9 多种子汇总仍待 B 提交 2026/3407，"
        "Qwen 也仅单种子；测试集已被查看，P0 修订不能恢复独立确认性。权重与大体积预测不随普通 Git "
        "分发，本地预测已用于复核，外部资源共享位置仍需补全。耗时跨硬件且口径不同，不报告公平速度倍数。"
        "本稿为 P0 修订稿，最终版待多种子结果与 B 复核。"
    ),
}


def update(path):
    document = Document(path)
    for prefix, text in REPLACEMENTS.items():
        matches = [p for p in document.paragraphs if p.text.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"Expected one paragraph: {prefix}")
        paragraph = matches[0]
        # Retain run and paragraph properties from the original document.
        paragraph.runs[0].text = text
        for run in paragraph.runs[1:]:
            run.text = ""
    document.save(path)
    print(f"Updated {len(REPLACEMENTS)} report paragraphs: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/文本分类实验报告.docx")
    update(parser.parse_args().report)
