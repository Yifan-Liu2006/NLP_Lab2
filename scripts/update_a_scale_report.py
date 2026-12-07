"""Integrate scale findings into the existing five-page report."""

import csv
from copy import deepcopy

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from common import ROOT
from update_a10_report import replace


TITLE = "5.4 词向量尺度控制与配对分析"


def rows(name):
    with (ROOT / "results/a_scale" / name).open(encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def update():
    path = ROOT / "docs/文本分类实验报告.docx"
    document = Document(path)
    conclusion = next(p for p in document.paragraphs if p.text == "六、总结")
    next(p for p in document.paragraphs if p.text == "五、实验结果").paragraph_format.page_break_before = True
    for p in document.paragraphs:
        if p.text == TITLE:
            node = p._p
            while node is not conclusion._p:
                following = node.getnext()
                node.getparent().remove(node)
                node = following
            break
    conclusion.paragraph_format.page_break_before = False
    heading = next(p for p in document.paragraphs if p.text.startswith("5.3 "))
    body = next(p for p in document.paragraphs if p.text.startswith("A6"))

    def paragraph(text, is_heading=False):
        p = conclusion.insert_paragraph_before()
        template = heading if is_heading else body
        if template._p.pPr is not None:
            p._p.insert(0, deepcopy(template._p.pPr))
        r = p.add_run(text)
        if template.runs and template.runs[0]._r.rPr is not None:
            r._r.insert(0, deepcopy(template.runs[0]._r.rPr))
        p.paragraph_format.keep_with_next = is_heading
        return p

    p = paragraph(TITLE, True)
    p.paragraph_format.page_break_before = True
    paragraph(
        "固定 TextCNN 可更新词向量，仅将 22,804 个覆盖词向量统一乘 0.049501075067，"
        "平均 L2 范数由 10.095430 调至 0.499735；目标来自 seed=42 随机初始化，未按分类成绩搜索。"
        "复用原始/随机三种子，各新增一次缩放训练。配置、非 embedding 初始摘要一致；"
        "OOV/PAD 与方向不变由 B 的资源核验记录支持，A 未持有矩阵，不能独立数值复核。")
    caption = paragraph("表5-3  尺度对照的测试宏平均（3 种子；均值±样本标准差，%）")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.keep_with_next = True
    for r in caption.runs:
        r.font.size = Pt(9)
    table = document.add_table(rows=1, cols=4)
    table.style = document.tables[1].style
    table.autofit = False
    for cell, label in zip(table.rows[0].cells, ("条件", "Macro-P", "Macro-R", "Macro-F1")):
        cell.text = label
    names = {"random": "随机", "original": "原始 fastText", "scaled": "尺度匹配 fastText"}
    summary = {r["condition"]: r for r in rows("summary.csv") if r["split"] == "test"}
    for condition in ("random", "original", "scaled"):
        row = summary[condition]
        values = [names[condition], *[
            f"{float(row[m + '_mean']) * 100:.4f}±{float(row[m + '_std']) * 100:.4f}"
            for m in ("macro_precision", "macro_recall", "macro_f1")]]
        for cell, value in zip(table.add_row().cells, values):
            cell.text = value
    for row in table.rows:
        for cell in row.cells:
            cell.width = Cm(3.8)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                for r in p.runs:
                    r.font.size = Pt(9)
    caption._p.addnext(table._tbl)
    paired = {(r["id"], int(r["training_seed"])): r for r in rows("paired_f1.csv")}
    a = paired["scaled_minus_original", 42]
    b = paired["scaled_minus_random", 42]
    paragraph(
        "缩放相对原始的测试平均变化为 +0.7526±0.4767 个百分点，三种子均提高；"
        "相对随机为 -0.2749±0.4401。验证 seed=2026 相对原始略降，不能称处处改善。"
        "缩放最佳轮次为 3/4/2，原始为 7/5/5，九次均早停；历史耗时负载不同，不比较稳定速度倍数。")
    paragraph(
        "本轮已看测试汇总后固定两比较×三种子的探索方案。每项按 9,952 篇配对，"
        "bootstrap/双侧预测交换各 10,000 次，种子 2026；六项统一 Holm。"
        f"seed=42 缩放−原始为 +{float(a['delta_macro_f1']) * 100:.4f} 个百分点，"
        f"点态 95% CI [{float(a['ci_low']) * 100:.4f},{float(a['ci_high']) * 100:.4f}]，"
        f"校正 p={float(a['p_value_holm']):.6f}；缩放−随机为 "
        f"+{float(b['delta_macro_f1']) * 100:.4f}，"
        f"CI [{float(b['ci_low']) * 100:.4f},{float(b['ci_high']) * 100:.4f}]，p=1。")
    paragraph(
        "另两种子中，缩放−原始的 Holm p 为 0.148185/0.003200；缩放−随机为 "
        "0.000600/1，seed=2026 缩放更低。合并历史四项的十项敏感性校正不改变检出判断。"
        "这些是固定模型的文档不确定性，不是训练种子总体检验；未检出差异不证明等价。")
    for p in document.paragraphs:
        if p.text.startswith("统一数据下"):
            replace(p,
                    "统一数据下，Qwen 完整预训练方案的单次结果最高，不能单独归因于 LoRA。"
                    "NB 保持低成本优势，压缩减少模型体积，但整体推理收益有限。"
                    "IG 补充了特征选择对照，跨版本单种子比较不构成稳定优势。"
                    "尺度控制支持初始范数是本 TextCNN 配置中的影响因素，但不能排除领域、覆盖率或"
                    "预训练语义，也不能外推到 BiLSTM；尺度匹配尚无追平随机初始化的证据。")
        elif p.text.startswith("局限："):
            replace(p,
                    "局限：历史测试已查看，补种子、IG 和尺度实验均属探索；每组仅三个训练种子，"
                    "Qwen、NB、DT 仍为单种子。配对 bootstrap 不估计训练方差。"
                    "交接预测与训练记录已核验，但无权重及词向量矩阵，不能独立重跑推理；"
                    "批次顺序为事后重建，旧随机 seed=42 未存初始化摘要。"
                    "warn_only 不保证跨硬件逐位复现。外部预训练资源并非仅使用课程语料，"
                    "最终仍需 B 交叉复核。")
        elif p.text.startswith("本实验以中文新闻语料"):
            replace(p, p.text + "另增 IG/成本 4 次及尺度控制 3 次训练，分别独立汇总，不混入历史配置计数。"
                    if "另增 IG/成本" not in p.text else p.text)
    document.save(path)
    print(path)


if __name__ == "__main__":
    update()
