"""Insert compact audited A6-A8 findings without replacing the historical main table."""

import csv
from copy import deepcopy

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from common import ROOT
from update_a10_report import replace

TITLE = "5.3 特征筛选与成本拓展"


def update():
    path = ROOT / "docs/文本分类实验报告.docx"
    document = Document(path)
    end = next(p for p in document.paragraphs if p.text == "六、总结")
    end.paragraph_format.page_break_before = True
    starts = [p for p in document.paragraphs if p.text == TITLE]
    if starts:
        element = starts[0]._p
        while element is not end._p:
            following = element.getnext()
            element.getparent().remove(element)
            element = following
    heading_style = next(p for p in document.paragraphs if p.text.startswith("5.2 "))._p.pPr
    body = next(p for p in document.paragraphs if p.text.startswith("以下检验只使用"))
    with (ROOT / "results/a_p1/performance.csv").open(encoding="utf-8-sig") as source:
        results = {(r["model_id"], r["split"]): r for r in csv.DictReader(source)}
    with (ROOT / "results/a_p1/cost_summary.csv").open(encoding="utf-8-sig") as source:
        full, small = list(csv.DictReader(source))

    def paragraph(text, heading=False):
        p = end.insert_paragraph_before()
        if heading and heading_style is not None:
            p._p.insert(0, deepcopy(heading_style))
        elif body._p.pPr is not None:
            p._p.insert(0, deepcopy(body._p.pPr))
        r = p.add_run(text)
        if not heading and body.runs and body.runs[0]._r.rPr is not None:
            r._r.insert(0, deepcopy(body.runs[0]._r.rPr))
        p.paragraph_format.keep_with_next = heading
        return p

    paragraph(TITLE, heading=True)
    paragraph(
        "A6—A8 新增 4 次训练、8 次评测。IG 按训练集词是否出现计算 H(Y)−H(Y|I词)，"
        "单位 bit，零概率项记零；固定 Count、min_df=2、K=5000 与原超参数，"
        "分数同分按词字符串排序。先验证、冻结后测试，仍属历史测试已查看后的探索。")
    caption = paragraph("表5-2  K=5000 筛选对照（P/R/F1 为测试宏平均，单位 %）")
    caption.paragraph_format.keep_with_next = True
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in caption.runs:
        r.font.size = Pt(9)
    table = document.add_table(rows=1, cols=5)
    table.style = document.tables[1].style
    table.autofit = False
    for cell, value in zip(table.rows[0].cells, ("模型/筛选", "验证 F1", "测试 P", "测试 R", "测试 F1")):
        cell.text = value
    names = [("nb_count_frequency_k5000", "NB 词频"),
             ("nb_count_chi2_k5000", "NB 卡方"),
             ("nb_count_ig_k5000", "NB IG"),
             ("dt_count_frequency_k5000", "DT 词频"),
             ("dt_count_chi2_k5000", "DT 卡方"),
             ("dt_count_ig_k5000", "DT IG")]
    for model, name in names:
        val, test = results[(model, "val")], results[(model, "test")]
        values = [name, f"{100 * float(val['macro_f1']):.4f}",
                  *[f"{100 * float(test[k]):.4f}" for k in (
                      "macro_precision", "macro_recall", "macro_f1")]]
        for cell, value in zip(table.add_row().cells, values):
            cell.text = value
    for row in table.rows:
        for col, cell in enumerate(row.cells):
            cell.width = Cm(4 if col == 0 else 2.875)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                for r in p.runs:
                    r.font.size = Pt(9)
    caption._p.addnext(table._tbl)
    paragraph(
        "注：词频、卡方 5k 复用历史结果（sklearn 1.5.1），IG 为本次单种子结果（1.6.1），"
        "仅描述性比较。DT 的 IG 测试略高但验证较低，不据测试重选主模型，不声称稳定优势。")
    paragraph(
        "集合 Jaccard：词频/卡方 0.4415、词频/IG 0.5743、卡方/IG 0.6570。"
        "文档频率中位数为 713、568.5、361（词频、IG、卡方）；卡方更偏向类别集中词。"
        "IG 前列有“评论、我要、体育讯”，提示可能利用来源/模板线索，尚未经去模板消融验证。")
    paragraph(
        f"NB 全特征与卡方 20k 复现的混淆矩阵与历史一致。分类器由 "
        f"{int(full['classifier_bytes']) / 2**20:.2f} 降至 {int(small['classifier_bytes']) / 2**20:.2f} MiB，"
        f"含完整词表的模型包由 {int(full['bundle_bytes']) / 2**20:.2f} 降至 "
        f"{int(small['bundle_bytes']) / 2**20:.2f} MiB。单线程预热后交替测 5 次，"
        f"分类器拟合为 {float(full['fit_seconds_mean']):.4f}±{float(full['fit_seconds_std']):.4f} 与 "
        f"{float(small['fit_seconds_mean']):.4f}±{float(small['fit_seconds_std']):.4f} s；"
        f"4,970 篇验证文本的向量化+筛列+预测为 {float(full['inference_seconds_mean']):.4f}±"
        f"{float(full['inference_seconds_std']):.4f} 与 {float(small['inference_seconds_mean']):.4f}±"
        f"{float(small['inference_seconds_std']):.4f} s。排除分词、IO 和评测；拟合不含特征选择，"
        "卡方筛选另需约 1.10 s（单次）。仅支持压缩与分类器阶段收益，不代表全流程显著提速。")
    document.save(path)
    print(path)


if __name__ == "__main__":
    update()
