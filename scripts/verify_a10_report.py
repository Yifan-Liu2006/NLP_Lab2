"""Verify report table values and Word-exported pagination against A9 outputs."""

import csv
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from common import ROOT, file_sha256, read_json, write_json


def verify():
    path = ROOT / "docs/文本分类实验报告.docx"
    pdf = ROOT / "artifacts/a10_report_render/a10_report.pdf"
    document = Document(path)
    with (ROOT / "results/a9_multiseed/test_summary.csv").open(encoding="utf-8-sig") as source:
        summary = {r["model_id"]: r for r in csv.DictReader(source)}
    order = [
        "qwen25_05b_instruct_lora_r8_l512", "textcnn_random_d300_l512",
        "textcnn_fasttext_frozen_d300_l512", "textcnn_fasttext_trainable_d300_l512",
        "bilstm_random_d300_l512", "bilstm_fasttext_frozen_d300_l512",
        "bilstm_fasttext_trainable_d300_l512", "nb_count_chi2_k20000", "dt_count_frequency_k5000",
    ]
    for table_row, model in zip(document.tables[1].rows[1:], order):
        row = summary[model]
        assert f"({row['runs']})" in table_row.cells[0].text
        for cell, metric in zip(table_row.cells[1:], (
                "macro_precision", "macro_recall", "macro_f1", "accuracy")):
            text = f"{100 * float(row[metric + '_mean']):.4f}"
            if row[metric + "_std"]:
                text += f"±{100 * float(row[metric + '_std']):.4f}"
            assert cell.text == text, (model, metric, cell.text, text)
    assert len(document.inline_shapes) == 2
    assert len([p for p in document.paragraphs if p.text.startswith("图5-1")]) == 1
    framework = [p for p in document.paragraphs if p.text.startswith("图3-1")]
    assert len(framework) == 1
    assert framework[0]._p.getprevious().xpath(".//w:drawing")
    paragraphs = [p.text for p in document.paragraphs]
    assert (paragraphs.index("三、整体框架") < paragraphs.index(framework[0].text)
            < paragraphs.index("四、主要程序模块"))
    text = "\n".join(p.text for p in document.paragraphs)
    assert "仅完成 seed=42" not in text and "A9 多种子汇总仍待" not in text
    reader = PdfReader(pdf)
    assert 1 <= len(reader.pages) <= 5
    pdf_text = "\n".join(page.extract_text() for page in reader.pages)
    assert "96.4501" in pdf_text and "0.2015" in pdf_text and "六、总结" in pdf_text
    assert "图3-1" in "".join(pdf_text.split())
    cross_review = ROOT / "results/a9_multiseed/B_cross_review.json"
    review = read_json(cross_review) if cross_review.exists() else {}
    reviewed = (review.get("status") == "passed"
                and review.get("report_sha256") == file_sha256(path))
    p1_cells_checked = 0
    scale_cells_checked = 0
    if "5.3 特征筛选与成本拓展" in text:
        with (ROOT / "results/a_p1/performance.csv").open(encoding="utf-8-sig") as source:
            p1 = {(r["model_id"], r["split"]): r for r in csv.DictReader(source)}
        p1_models = [
            "nb_count_frequency_k5000", "nb_count_chi2_k5000", "nb_count_ig_k5000",
            "dt_count_frequency_k5000", "dt_count_chi2_k5000", "dt_count_ig_k5000"]
        assert len(document.tables[2].rows) == 7
        for table_row, model in zip(document.tables[2].rows[1:], p1_models):
            expected = [p1[(model, "val")]["macro_f1"],
                        *[p1[(model, "test")][k] for k in (
                            "macro_precision", "macro_recall", "macro_f1")]]
            assert [c.text for c in table_row.cells[1:]] == [
                f"{100 * float(v):.4f}" for v in expected]
            p1_cells_checked += 4
        assert "92.7627" in pdf_text and "87.7884" in pdf_text
    if "5.4 词向量尺度控制与配对分析" in text:
        with (ROOT / "results/a_scale/summary.csv").open(encoding="utf-8-sig") as source:
            scale = {r["condition"]: r for r in csv.DictReader(source) if r["split"] == "test"}
        scale_table = next(t for t in document.tables if t.rows[0].cells[0].text == "条件")
        assert len(scale_table.rows) == 4
        for row, condition in zip(scale_table.rows[1:], ("random", "original", "scaled")):
            expected = [
                f"{float(scale[condition][m + '_mean']) * 100:.4f}±"
                f"{float(scale[condition][m + '_std']) * 100:.4f}"
                for m in ("macro_precision", "macro_recall", "macro_f1")]
            assert [c.text for c in row.cells[1:]] == expected
            scale_cells_checked += 3
        assert "96.1751" in pdf_text and "0.3225" in pdf_text and "0.148185" in pdf_text
        assert "需要独立控制实验" not in text
    result = {
        "status": "passed", "word_exported_pages": len(reader.pages),
        "report_sha256": file_sha256(path), "render_pdf_sha256": file_sha256(pdf),
        "report_table_rows_checked": len(order), "table_numeric_cells_checked": 36,
        "p1_numeric_cells_checked": p1_cells_checked,
        "scale_numeric_cells_checked": scale_cells_checked,
        "figure_count": 2, "caption_count": 2,
        "checks": ["report table matches A9 test summary", "single-seed std omitted",
                   "Word pagination within five pages", "no old missing-seed statement",
                   "rendered values and conclusion present",
                   "framework figure and caption inside section three"],
        "cross_review_by_B": "passed" if reviewed else "pending",
        "historical_cross_review_record": "results/a9_multiseed/B_cross_review.json",
        "historical_review_matches_current_report": reviewed,
        "scope": ("A9, A6-A8 and three-seed scale analysis integrated; B cross-review pending"
                  if scale_cells_checked else
                  "A9 aggregation, A10 integration and A6-A8 follow-up; B scale study/P2 pending"
                  if "5.3 特征筛选与成本拓展" in text else
                  "A9 aggregation, new-seed prediction/log audit and A10 integration; no P1/P2 experiments"),
    }
    write_json(ROOT / "results/a9_multiseed/A10_checks.json", result)
    print(result)


if __name__ == "__main__":
    verify()
