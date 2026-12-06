"""Update the existing report using audited A9 data, preserving its template."""

import csv
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

from common import ROOT


REPLACEMENTS = {
    "本实验以中文新闻语料": (
        "本实验以中文新闻语料（cnews，10 类）为对象，在统一清洗、jieba 分词和固定 train/val/test "
        "划分下比较 NB、CART、TextCNN、BiLSTM 与 Qwen2.5-0.5B-Instruct LoRA。37 个正式配置共 "
        "98 次集合评测，六组词级网络补齐 42、2026、3407 三种子，表 5-1 展示九组代表配置。"
        "特征仅在训练集拟合，配置及 checkpoint 按验证 Macro-F1 选择。历史 A 端消融曾同步生成测试成绩，"
        "不能称为严格留出；修订后默认仅验证，冻结配置和模型后独立测试，旧结果不重写。"
    ),
    "prepare_data.py 负责": (
        "prepare_data.py 与 build_word_cache.py 完成清洗、分词和版本化，evaluate.py 按 sample_id "
        "对齐后统一计算指标。aggregate_a9.py 分开汇总验证/测试结果；audit_multiseed_handoff.py "
        "核验交接文件、逐样本预测和训练记录，完整复现说明随源程序提供。"
    ),
    "def classification_metrics": (
        "核心口径：对每类分别计算 P、R、F1，再对十类取算术平均；对各训练种子的宏平均指标分别"
        "计算均值和样本标准差（ddof=1）。不以平均 P/R 的调和均值代替平均 F1。"
    ),
    "表 5-1 给出": (
        "表 5-1 的词级网络报告三种子均值±样本标准差；NB、DT、Qwen 为单次结果。"
        "Qwen 的单次 Macro-F1 为 97.8520%，不能与三种子网络作同等强度的稳定性结论。"
        "六组网络中，随机 TextCNN 为 96.4501±0.2015%，均值最高；随机 BiLSTM 为 "
        "96.1421±0.4182%，fastText 更新为 96.1543±0.3849%。表格按固定模型组排列，"
        "不据测试成绩重新选模。"
    ),
    "表5-1": "表5-1  代表配置的测试结果：均值±样本标准差（均值为%，标准差为百分点）",
    "注：*": (
        "注：n 为训练种子数；n=1 的标准差不估计。* 为 A 按验证集选定的配置。"
        "三种子共用同一测试集 9,952 篇，不能视为 29,856 篇独立文档。"
    ),
    "跨家族错误重叠显示": (
        "图 5-1 显示词表示消融。三个种子中 TextCNN 随机均高于原始 fastText 更新；"
        "同种子差值平均为 +1.0275 个百分点。BiLSTM 更新相对随机仅高 +0.0123 个百分点，"
        "且不同种子方向不完全一致，不能宣称稳定优势。fastText 复用同一矩阵，OOV 初始化种子固定为 42，"
        "该标准差仅反映其条件下的训练变动，不涵盖外部矩阵变化。"
        "三次冻结词向量训练达到 12 轮上限，不等于已收敛；不据此追加测试驱动调参。"
    ),
    "本实验在统一数据与评测口径下": (
        "统一数据下，Qwen 完整预训练方案的单次结果最高，但模型规模、tokenizer、预训练知识与训练策略"
        "同时不同，不能单独归因于 LoRA。NB 是低成本基线，卡方压缩约 89% 特征后保留接近的测试成绩，"
        "尚不等于证明等价；DT 的结论限定于已登记搜索范围。三种子支持重新审视单种子排名："
        "随机 TextCNN 的平均成绩最高，BiLSTM 更新的微小优势不稳定。fastText 尺度、领域或覆盖率"
        "仍只是解释假设，需要独立控制实验。"
    ),
    "本实验的主要不足": (
        "局限：测试集已在历史分析中查看，补种子属于事后稳健性分析；每组仅三个训练种子，"
        "Qwen、NB、DT 仍单种子。配对 bootstrap 只反映固定模型的测试样本不确定性，"
        "不代表训练方差。交接新增 12 次训练的 24 组预测与日志已复核，但未提供 best.pt，"
        "无法独立重跑推理；deterministic_algorithms 为 warn_only，跨硬件不保证逐位一致。"
        "耗时口径和硬件不同，不报告公平速度倍数；外部词向量与预训练模型并非仅使用课程语料。"
    ),
}


def replace(paragraph, text):
    if not paragraph.runs:
        paragraph.add_run(text)
    else:
        paragraph.runs[0].text = text
        for run in paragraph.runs[1:]:
            run.text = ""


def insert_framework(document):
    # Rebuild only our figure and caption so repeated report updates stay idempotent.
    for paragraph in list(document.paragraphs):
        if paragraph.text.startswith("图3-1"):
            previous = paragraph._p.getprevious()
            if previous is not None and previous.xpath(".//w:drawing"):
                previous.getparent().remove(previous)
            paragraph._p.getparent().remove(paragraph._p)
    anchor = next(p for p in document.paragraphs
                  if p.text.startswith(("系统分为数据", "整体流程如图3-1所示")))
    replace(anchor,
            "整体流程如图3-1所示。A、B 独立重建的数据版本一致；表示层仅在训练集拟合，"
            "结果按数据、集合、配置及评测器摘要分组。控制实验固定其余设置，"
            "横向比较使用验证集选出的配置。")
    add_framework_after(document, anchor)


def add_framework_after(document, anchor):
    element = OxmlElement("w:p")
    anchor._p.addnext(element)
    picture = Paragraph(element, anchor._parent)
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.keep_with_next = True
    picture.paragraph_format.space_before = Pt(3)
    picture.paragraph_format.space_after = Pt(0)
    picture.add_run().add_picture(
        str(ROOT / "docs/figures/experiment_framework.png"), width=Cm(15.5))
    properties = picture.runs[0]._r.xpath(".//wp:docPr")[0]
    properties.set("descr", "中文新闻分类框架：共享数据清洗与划分，统计模型、词级网络和"
                   "Qwen 三路建模，经验证集选择与模型冻结后统一测试、评测和分析。")
    caption_element = OxmlElement("w:p")
    element.addnext(caption_element)
    caption = Paragraph(caption_element, anchor._parent)
    caption.add_run("图3-1  中文新闻文本分类实验整体框架（修订流程）")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.keep_together = True
    caption.paragraph_format.space_after = Pt(4)
    caption.runs[0].font.size = Pt(9)


def update():
    path = ROOT / "docs/文本分类实验报告.docx"
    document = Document(path)
    aliases = {"def classification_metrics": "核心口径：",
               "跨家族错误重叠显示": "图 5-1 显示"}
    for prefix, text in REPLACEMENTS.items():
        matches = [p for p in document.paragraphs if p.text.startswith(prefix)]
        if not matches and prefix in aliases:
            matches = [p for p in document.paragraphs if p.text.startswith(aliases[prefix])]
        if not matches:
            matches = [p for p in document.paragraphs if p.text == text]
        if len(matches) != 1:
            raise ValueError(f"Expected one report paragraph: {prefix}")
        replace(matches[0], text)
        if prefix == "def classification_metrics":
            normal = next(p for p in document.paragraphs
                          if p.text.startswith("prepare_data.py 与"))
            old_properties = matches[0]._p.pPr
            if old_properties is not None:
                matches[0]._p.remove(old_properties)
            if normal._p.pPr is not None:
                matches[0]._p.insert(0, deepcopy(normal._p.pPr))
            for run in matches[0].runs:
                if run._r.rPr is not None:
                    run._r.remove(run._r.rPr)
                if normal.runs[0]._r.rPr is not None:
                    run._r.insert(0, deepcopy(normal.runs[0]._r.rPr))
    statistics_paragraph = next(p for p in document.paragraphs if p.text.startswith(
        ("对 39 组 McNemar", "以下检验只使用 seed=42")))
    replace(statistics_paragraph,
            "以下检验只使用 seed=42，不与三种子均值混为一谈。39 组 McNemar 以 Holm 为主，"
            "28 组检出预测对错差异，不直接检验 F1。四组事后登记的配对 F1 分析共用 9,952 篇，"
            "bootstrap 与预测交换均 10,000 次，重抽样种子 2026。A-B 的差值及点态 95% 区间（百分点）："
            "NB 全特征-卡方 +0.0030 [-0.2386,0.2540]；NB 卡方-TextCNN 随机 "
            "-1.9528 [-2.4257,-1.4890]；TextCNN 随机-fastText 更新 +1.2520 [0.8601,1.6561]；"
            "BiLSTM 随机-更新 -0.0657 [-0.4340,0.3079]。四项交换检验 Holm p 依次为 "
            "1、0.000400、0.000400、1。区间非同时区间，不显著不代表等价。")
    with (ROOT / "results/a9_multiseed/test_summary.csv").open(encoding="utf-8-sig") as source:
        summary = {r["model_id"]: r for r in csv.DictReader(source)}
    order = [
        "qwen25_05b_instruct_lora_r8_l512", "textcnn_random_d300_l512",
        "textcnn_fasttext_frozen_d300_l512", "textcnn_fasttext_trainable_d300_l512",
        "bilstm_random_d300_l512", "bilstm_fasttext_frozen_d300_l512",
        "bilstm_fasttext_trainable_d300_l512", "nb_count_chi2_k20000", "dt_count_frequency_k5000",
    ]
    labels = ["Qwen2.5-0.5B LoRA", "TextCNN 随机", "TextCNN fastText 冻结",
              "TextCNN fastText 更新", "BiLSTM 随机", "BiLSTM fastText 冻结",
              "BiLSTM fastText 更新", "NB 卡方 top-20k *", "DT 词频 top-5k *"]
    table = document.tables[1]
    for cell, text in zip(table.rows[0].cells, ("模型（n）", "Macro-P", "Macro-R", "Macro-F1", "Accuracy")):
        replace(cell.paragraphs[0], text)
    for table_row, model, label in zip(table.rows[1:], order, labels):
        result = summary[model]
        values = [f"{label} ({result['runs']})"]
        for metric in ("macro_precision", "macro_recall", "macro_f1", "accuracy"):
            text = f"{float(result[metric + '_mean']) * 100:.4f}"
            if result[metric + "_std"]:
                text += f"±{float(result[metric + '_std']) * 100:.4f}"
            values.append(text)
        for cell, text in zip(table_row.cells, values):
            replace(cell.paragraphs[0], text)
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(9)
    caption_style = deepcopy(next(
        p for p in document.paragraphs if p.text.startswith("表5-1"))._p.pPr)
    for paragraph in document.paragraphs:
        if paragraph.text.startswith("图5-1"):
            paragraph._p.getparent().remove(paragraph._p)
    anchor = next(p for p in document.paragraphs if p.text.startswith("图 5-1 显示"))
    sibling = anchor._p.getnext()
    if sibling is not None and sibling.xpath(".//w:drawing"):
        sibling.getparent().remove(sibling)
    element = OxmlElement("w:p")
    anchor._p.addnext(element)
    picture = Paragraph(element, anchor._parent)
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.keep_with_next = True
    picture.add_run().add_picture(str(ROOT / "results/a9_multiseed/embedding_ablation.png"), width=Cm(15.5))
    caption_element = OxmlElement("w:p")
    element.addnext(caption_element)
    caption = Paragraph(caption_element, anchor._parent)
    if caption_style is not None:
        caption._p.insert(0, deepcopy(caption_style))
    caption.add_run("图5-1  测试词表示消融：柱为均值、误差线为样本标准差、点为三个训练种子")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.keep_together = True
    for run in caption.runs:
        run.font.size = Pt(9)
    insert_framework(document)
    document.save(path)
    print(path)


if __name__ == "__main__":
    update()
