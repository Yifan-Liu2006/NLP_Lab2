"""Independently verify report tables, retained styles, pagination and evidence."""

import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.oxml.ns import qn
from lxml import etree
from pypdf import PdfReader

from common import ROOT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def percent(value):
    return f"{float(value) * 100:.4f}"


def summary_cells(row):
    return [percent(row[m + "_mean"]) +
            ("±" + percent(row[m + "_std"]) if row[m + "_std"] else "")
            for m in ("macro_precision", "macro_recall", "macro_f1")]


def structural(element, ignore=()):
    if element is None:
        return None
    element = deepcopy(element)
    for child in list(element):
        if etree.QName(child).localname in ignore:
            element.remove(child)
    return (element.tag, tuple(sorted(element.attrib.items())),
            tuple(structural(child) for child in element))


def verify():
    report = ROOT / "docs/文本分类实验报告.docx"
    reference = ROOT / "docs/templates/文本分类实验报告样本.docx"
    output = ROOT / "results/report_review"
    manifest = json.loads((output / "build_manifest.json").read_text(encoding="utf-8"))
    assert sha(report) == manifest["report_sha256"]
    assert sha(reference) == manifest["reference_sha256"]
    for path, digest in manifest["source_sha256"].items():
        assert sha(ROOT / path) == digest
    d, ref = Document(report), Document(reference)
    assert len(d.sections) == len(ref.sections) == 1
    assert structural(d.sections[0]._sectPr) == structural(ref.sections[0]._sectPr)
    expected_tables = []
    main = {r["model_id"]: r for r in csv_rows("results/a9_multiseed/test_summary.csv")}
    order = ["nb_count_chi2_k20000", "dt_count_frequency_k5000",
             "textcnn_random_d300_l512", "textcnn_fasttext_frozen_d300_l512",
             "textcnn_fasttext_trainable_d300_l512", "bilstm_random_d300_l512",
             "bilstm_fasttext_frozen_d300_l512", "bilstm_fasttext_trainable_d300_l512",
             "qwen25_05b_instruct_lora_r8_l512"]
    expected_tables.append([summary_cells(main[k]) for k in order])
    features = {(r["model_id"], r["split"]): r for r in csv_rows("results/a_p1/performance.csv")}
    feature_order = [f"{model}_count_{selector}_k5000"
                     for model in ("nb", "dt") for selector in ("frequency", "chi2", "ig")]
    expected_tables.append([[percent(features[(k, "val")]["macro_f1"]),
                            *[percent(features[(k, "test")][m]) for m in
                              ("macro_precision", "macro_recall", "macro_f1")]] for k in feature_order])
    costs = {r["model_id"]: r for r in csv_rows("results/a_p1/cost_summary.csv")}
    expected_tables.append([
        [percent(features[(k, "test")]["macro_f1"]), f"{int(costs[k]['bundle_bytes']) / 2**20:.3f}",
         f"{float(costs[k]['fit_seconds_mean']):.4f}±{float(costs[k]['fit_seconds_std']):.4f}",
         f"{float(costs[k]['inference_seconds_mean']):.4f}±{float(costs[k]['inference_seconds_std']):.4f}"]
        for k in ("nb_count_full_cost", "nb_count_chi2_k20000_cost")])
    scale = {r["condition"]: r for r in csv_rows("results/a_scale/summary.csv") if r["split"] == "test"}
    expected_tables.append([summary_cells(scale[k]) for k in ("random", "original", "scaled")])
    p2 = [r for r in csv_rows("results/p2_granularity/metrics.csv") if r["split"] == "test"]
    expected_tables.append([[r["condition"], {"word": "词", "char": "字符", "bpe": "BPE"}[r["granularity"]],
                             *[percent(r[m]) for m in ("macro_precision", "macro_recall", "macro_f1")]]
                            for r in p2])
    assert len(d.tables) == len(expected_tables) == 5
    for index, (table, expected) in enumerate(zip(d.tables, expected_tables)):
        actual = [[c.text for c in r.cells] for r in table.rows[1:]]
        assert actual == [r if index == 4 else [a[0], *r] for a, r in zip(actual, expected)]
        assert len(actual) == len(expected)
        assert actual == manifest["tables"][index]["rows"]
        assert [c.text for c in table.rows[0].cells] == manifest["tables"][index]["headers"]

    role_indices = {"Title": 0, "Heading 1": 3, "Heading 2": 6}
    body_text = "\n".join(p.text for p in d.paragraphs)
    paragraphs_checked = 0
    for p in d.paragraphs:
        if p._p.xpath(".//w:drawing"):
            continue
        if p.text in (ref.paragraphs[1].text, ref.paragraphs[2].text):
            source = ref.paragraphs[1 if p.text == ref.paragraphs[1].text else 2]
        elif p.style.name in role_indices:
            source = ref.paragraphs[role_indices[p.style.name]]
        elif p.text.startswith("图3-1") or any(p.text == t["caption"] for t in manifest["tables"]):
            source = ref.paragraphs[11]
        elif p.text.startswith("冻结/更新均指"):
            source = ref.paragraphs[27]
        else:
            source = ref.paragraphs[4]
        assert structural(p._p.pPr, ("pageBreakBefore",)) == structural(source._p.pPr), (
            p.text[:60], p.style.name, source.text[:60])
        for run in p.runs:
            assert structural(run._r.rPr) == structural(source.runs[0]._r.rPr)
        paragraphs_checked += 1
    cells_checked = 0
    for table in d.tables:
        for i, row in enumerate(table.rows):
            for j, cell in enumerate(row.cells):
                template = ref.tables[1].rows[0 if i == 0 else 1].cells[0 if j == 0 else 1].paragraphs[0]
                for p in cell.paragraphs:
                    assert structural(p._p.pPr) == structural(template._p.pPr)
                    for run in p.runs:
                        assert structural(run._r.rPr) == structural(template.runs[0]._r.rPr)
                cells_checked += 1
    preserved = []
    allowed = {"word/document.xml", "word/_rels/document.xml.rels", "[Content_Types].xml"}
    with ZipFile(reference) as source, ZipFile(report) as final:
        for name in source.namelist():
            if name not in allowed:
                assert source.read(name) == final.read(name), name
                preserved.append(name)
        assert len(final.namelist()) == len(source.namelist()) + 1
    pdf = ROOT / "artifacts/report_restructure/final.pdf"
    pages = PdfReader(pdf).pages
    assert len(pages) == 5
    anchors = ["三、整体框架", "5.1统一基线", "5.2特征选择", "5.3词表示", "5.4分词粒度"]
    for page, anchor in zip(pages, anchors):
        text = "".join(page.extract_text().split())
        assert anchor in text, (anchor, text[:100])
    assert "六、总结" in "".join(pages[-1].extract_text().split())
    assert len(d.inline_shapes) == 1
    for phrase in ["单种子", "跨版本", "不能证明等价", "不能替代训练方差",
                   "未获得 B 的权重", "探索性", "交叉复核"]:
        assert phrase in body_text
    narrative_values = []
    for row in csv_rows("results/p0/A_paired_f1.csv"):
        if row["id"] == "nb_vs_textcnn_random":
            narrative_values.extend([f"{abs(float(row['delta_macro_f1'])) * 100:.4f}",
                                     f"{abs(float(row['ci_low'])) * 100:.4f}",
                                     f"{abs(float(row['ci_high'])) * 100:.4f}",
                                     f"{float(row['p_value_holm']):.6f}"])
    for row in csv_rows("results/p2_granularity/paired_f1.csv"):
        narrative_values.append(f"{abs(float(row['delta_macro_f1'])) * 100:.4f}")
        if row["condition"] == "prefix512":
            narrative_values.extend(f"{abs(float(row[key])) * 100:.4f}" for key in ("ci_low", "ci_high"))
        else:
            narrative_values.append(f"{float(row['p_value_holm']):.6f}")
    for value in narrative_values:
        assert value in body_text, value
    old_review = ROOT / "results/a9_multiseed/B_cross_review.json"
    old = json.loads(old_review.read_text(encoding="utf-8"))
    assert old.get("report_sha256") != sha(report)
    result = {
        "status": "passed", "report_sha256": sha(report), "reference_sha256": sha(reference),
        "word_exported_pages": len(pages), "render_pdf_sha256": sha(pdf),
        "independent_numeric_cells_checked": 86, "tables_checked": 5,
        "narrative_paired_values_checked": len(narrative_values),
        "paragraph_formats_checked": paragraphs_checked, "table_cell_formats_checked": cells_checked,
        "unchanged_package_parts": preserved, "section_geometry_matches_reference": True,
        "page_anchors_checked": anchors, "cross_review_by_B": "pending",
        "scope": "New question-driven report including A9, IG/cost, scale and P2; historical evidence unchanged.",
    }
    (output / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    verify()
