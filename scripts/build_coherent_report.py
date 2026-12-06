"""Build the question-driven report from retained template paragraph patterns."""

import argparse
import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Twips, Cm
from lxml import etree

from common import ROOT


TEMPLATE_HASH = "a155bf3e2de2f830539e216018d6d0d89982000f97d70f830a4f2c2b2dbad151"
DEFAULT_TEMPLATE = ROOT / "docs/templates/文本分类实验报告样本.docx"
OUTPUT = ROOT / "docs/文本分类实验报告.docx"
MAIN = [
    ("nb_count_chi2_k20000", "NB χ²-20k (1)"),
    ("dt_count_frequency_k5000", "DT 词频-5k (1)"),
    ("textcnn_random_d300_l512", "TextCNN 随机 (3)"),
    ("textcnn_fasttext_frozen_d300_l512", "TextCNN 冻结 (3)"),
    ("textcnn_fasttext_trainable_d300_l512", "TextCNN 更新 (3)"),
    ("bilstm_random_d300_l512", "BiLSTM 随机 (3)"),
    ("bilstm_fasttext_frozen_d300_l512", "BiLSTM 冻结 (3)"),
    ("bilstm_fasttext_trainable_d300_l512", "BiLSTM 更新 (3)"),
    ("qwen25_05b_instruct_lora_r8_l512", "Qwen0.5B LoRA (1)"),
]
METRICS = ("macro_precision", "macro_recall", "macro_f1")


def load_csv(relative):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def percent(value):
    return f"{float(value) * 100:.4f}"


def averaged(row, metric):
    value = percent(row[metric + "_mean"])
    return value + ("±" + percent(row[metric + "_std"]) if row[metric + "_std"] else "")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(template=DEFAULT_TEMPLATE):
    template = Path(template)
    if sha(template) != TEMPLATE_HASH:
        raise ValueError("The retained reference has changed; inspect it before rebuilding.")
    reference = Document(template)
    document = Document(template)
    patterns = {key: deepcopy(reference.paragraphs[index]._p) for key, index in
                {"title": 0, "identity1": 1, "identity2": 2, "h1": 3,
                 "h2": 6, "body": 4, "caption": 11, "note": 27}.items()}
    table_pattern = deepcopy(reference.tables[1]._tbl)
    body = document._element.body
    section = body.sectPr
    for child in list(body):
        if child is not section:
            body.remove(child)
    markdown, tables = [], []

    def paragraph(text, role="body", page=False):
        node = deepcopy(patterns[role])
        first = node.find(qn("w:r"))
        for child in list(node):
            if child.tag != qn("w:pPr") and child is not first:
                node.remove(child)
        for child in list(first):
            if child.tag != qn("w:rPr"):
                first.remove(child)
        t = OxmlElement("w:t")
        t.text = text
        first.append(t)
        if page:
            flag = OxmlElement("w:pageBreakBefore")
            node.find(qn("w:pPr")).append(flag)
        section.addprevious(node)
        prefix = "# " if role == "title" else "## " if role == "h1" else "### " if role == "h2" else ""
        markdown.append(prefix + text + "\n")
        return node

    def table(caption, headers, rows, widths, sources):
        paragraph(caption, "caption")
        node = deepcopy(table_pattern)
        for row in list(node.findall(qn("w:tr"))):
            node.remove(row)
        grid = node.find(qn("w:tblGrid"))
        for col in list(grid):
            grid.remove(col)
        for width in widths:
            col = OxmlElement("w:gridCol")
            col.set(qn("w:w"), str(width))
            grid.append(col)
        original_rows = table_pattern.findall(qn("w:tr"))
        for i, values in enumerate([headers, *rows]):
            row = deepcopy(original_rows[0 if i == 0 else 1])
            template_cells = original_rows[0 if i == 0 else 1].findall(qn("w:tc"))
            for cell in list(row.findall(qn("w:tc"))):
                row.remove(cell)
            for j, value in enumerate(values):
                cell = deepcopy(template_cells[0 if j == 0 else 1])
                cell.find(qn("w:tcPr")).find(qn("w:tcW")).set(qn("w:w"), str(widths[j]))
                p = cell.find(qn("w:p"))
                r = p.find(qn("w:r"))
                for other in list(p):
                    if other.tag != qn("w:pPr") and other is not r:
                        p.remove(other)
                for other in list(r):
                    if other.tag != qn("w:rPr"):
                        r.remove(other)
                text = OxmlElement("w:t")
                text.text = str(value)
                r.append(text)
                row.append(cell)
            node.append(row)
        section.addprevious(node)
        markdown.extend(["| " + " | ".join(headers) + " |",
                         "| " + " | ".join("---" for _ in headers) + " |"])
        markdown.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        markdown.append("")
        tables.append({"caption": caption, "headers": headers, "rows": rows, "sources": sources})

    paragraph(reference.paragraphs[0].text, "title")
    paragraph(reference.paragraphs[1].text, "identity1")
    paragraph(reference.paragraphs[2].text, "identity2")
    paragraph("一、实验内容", "h1")
    paragraph("本实验围绕“中文新闻分类的性能差异来自哪里”展开：先在同一语料上比较贝叶斯、决策树和神经网络，"
              "再由基线结果追问特征压缩能否降低成本、外部词向量为何未必有效，以及分词粒度的结论是否依赖输入预算。"
              "多种子与配对分析用于检查结论的可靠性，不作为独立增加模型的实验。")
    paragraph("二、实验原理与统一设置", "h1")
    paragraph("数据为 cnews 十类新闻。原始 65,000 篇经 NFKC、空白清洗、精确及近重复处理后保留 64,560 篇，"
              "沿用源划分：训练 49,638、验证 4,970、测试 9,952；冲突标签隔离，跨集合重复优先保留测试、其次验证。"
              "所有词表、IDF 与特征筛选只在训练集拟合，公共 sample_id 与 data_version 保证比较同一批文本。")
    paragraph("NB 用词项条件独立假设累加类别对数后验；CART 按基尼不纯度划分。Count/TF-IDF 表示与"
              "词频、χ²、信息增益（IG）筛选对应课程的文本表示与信息论内容，其中 IG(t)=H(Y)−H(Y|I_t)，"
              "I_t 表示词是否出现。TextCNN 提取局部模式，BiLSTM 建模双向序列；Qwen 使用外部预训练表示。")
    paragraph("主指标为十类 Macro-F1，同时报告 Macro-P、Macro-R；宏 F1 是各类 F1 的平均，并非宏 P/R 的调和平均。"
              "三种子采用 42/2026/3407，报告均值±样本标准差（ddof=1）；单种子不填标准差。"
              "配对 bootstrap 与预测交换各 10,000 次，固定重抽样种子 2026；区间描述固定模型的文档不确定性，不能替代训练方差。")
    paragraph("三、整体框架", "h1")
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Twips(0)
    p.paragraph_format.space_after = Twips(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(ROOT / "docs/figures/research_framework.png"), width=Cm(17.6))
    section.addprevious(p._p)
    markdown.append("![整体研究框架](figures/research_framework.png)\n")
    paragraph("图3-1  从统一基线到解释性对照的研究框架", "caption")
    paragraph("四、主要程序模块", "h1")
    paragraph("公共层完成清洗、分词与统一评测；统计层实现稀疏特征、NB/DT 与筛选；神经层实现"
              "TextCNN/BiLSTM、词向量和 Qwen 适配。分析层分别保存三种子、特征/成本、尺度与粒度结果，"
              "配置、预测、日志和摘要相互关联，运行入口与结果文件的对应关系见项目导航。")
    paragraph("五、实验结果与分析", "h1", page=True)
    paragraph("5.1 统一基线：性能差异是否稳定", "h2")
    paragraph("NB/DT 的表示、筛选和超参数依据验证集选定。两种词级网络共用 jieba 精确分词、50,002 行词表、"
              "300 维向量和 512 词上限；TextCNN 为 3/4/5 核各 128 通道，BiLSTM 单层双向各 128 维，"
              "均用 AdamW、学习率 0.001、batch 64、dropout 0.5，最多 12 轮、patience=3。"
              "每次取最早达到最佳验证 F1 的 checkpoint。")
    main = {r["model_id"]: r for r in load_csv("results/a9_multiseed/test_summary.csv")}
    table("表5-1  公共测试集结果（%；括号为训练种子数）",
          ["模型/词表示 (n)", "Macro-P", "Macro-R", "Macro-F1"],
          [[label, *[averaged(main[key], m) for m in METRICS]] for key, label in MAIN],
          [2700, 2440, 2440, 2456], ["results/a9_multiseed/test_summary.csv"])
    paragraph("冻结/更新均指 Wikipedia 中文 fastText 静态词向量；Qwen 为 0.5B-Instruct，冻结骨干，"
              "仅在 Q/V 层加入 rank=8、α=16 的 LoRA 并训练分类头，最多 3 轮、学习率 0.0002。"
              "Qwen 用 511 个原生文本 token 加 EOS，并非与词级模型读取等量原文。", "note")
    paragraph("从表5-1看，Qwen 单次测试 F1 最高，为 97.8520%；词级网络中 TextCNN 随机向量的三种子均值最高。"
              "BiLSTM 更新相对随机仅高 0.0123 个百分点，不能称为稳定优势。"
              "Qwen 的优势混合了预训练语料、参数规模、tokenizer 与训练策略，未设置无 LoRA 对照，不能归因于 LoRA 本身。")
    paragraph("固定 seed=42 时，NB χ²-20k 相对 TextCNN 随机的 F1 差值为 −1.9528 个百分点，"
              "95% 配对区间 [−2.4257, −1.4890]，四项检验族内 Holm p=0.000400。"
              "三种子均值用于衡量训练波动，不能直接套用该单次模型的区间或 p 值。"
              "原 39 项 McNemar 只针对 Accuracy，作为补充材料，不混作 F1 的显著性。")
    paragraph("错误分析用于定位而非证明机制：seed=42 的 NB 将 135 篇家居误分为房产；"
              "九个代表模型全错 37 篇，其中家居 18、教育 11，提示相近主题和困难文本值得检查。"
              "长度分箱与错误重叠保留在源码结果中，不据此断言网络已学到特定语义或排除了截断影响。")
    paragraph("5.2 特征选择：分类表现与压缩成本如何取舍", "h2", page=True)
    paragraph("基线显示稀疏 NB 已取得较强结果，因此进一步比较“选什么词”和“保留多少词”。"
              "默认参数、无筛选时 Count 的 NB 测试 F1 为 93.0146%，TF-IDF 为 88.2719%；"
              "这只说明当前模型与默认配置的匹配情况，不能推广为 Count 普遍优于 TF-IDF。"
              "筛选比较固定 Count、min_df=2；以下先固定 K=5,000，再检查压缩到 20,000 维的成本。")
    feature = {(r["model_id"], r["split"]): r for r in load_csv("results/a_p1/performance.csv")}
    feature_order = [
        ("nb_count_frequency_k5000", "NB 词频"),
        ("nb_count_chi2_k5000", "NB χ²"),
        ("nb_count_ig_k5000", "NB IG"),
        ("dt_count_frequency_k5000", "DT 词频"),
        ("dt_count_chi2_k5000", "DT χ²"),
        ("dt_count_ig_k5000", "DT IG"),
    ]
    table("表5-2  同为 5,000 特征的筛选对照（单种子，%）",
          ["模型/筛选", "验证 F1", "测试 P", "测试 R", "测试 F1"],
          [[label, percent(feature[(key, "val")]["macro_f1"]),
            *[percent(feature[(key, "test")][m]) for m in METRICS]] for key, label in feature_order],
          [2436, 1900, 1900, 1900, 1900], ["results/a_p1/performance.csv"])
    paragraph("NB 的 IG 结果介于词频与 χ² 之间。DT 的 IG 测试点估计略高，但验证 F1 更低，因此不重选主模型。"
              "IG 补充运行使用 scikit-learn 1.6.1，历史对照为 1.5.1；该表属于跨版本描述，"
              "微小变化不能全部归因于筛选公式。χ² 使用词频计数，IG 使用文档出现/未出现，两者统计对象也不同。")
    paragraph("特征分析帮助解释表5-2：词频、χ²、IG 所选词的优势类别占比中位数分别为 32.56%、70.87%、54.72%，"
              "χ² 更偏向类别集中的词。χ²/IG 的集合 Jaccard 为 0.6570，并非同一组词。"
              "高排名中出现“评论、我要、体育讯”等模板词，提示潜在线索；未做去模板消融，尚不能证明捷径学习。")
    costs = {r["model_id"]: r for r in load_csv("results/a_p1/cost_summary.csv")}
    cost_rows = []
    for key, label in [("nb_count_full_cost", "全特征 180,934"), ("nb_count_chi2_k20000_cost", "χ² 20,000")]:
        r = costs[key]
        cost_rows.append([label, percent(feature[(key, "test")]["macro_f1"]),
                          f"{int(r['bundle_bytes']) / 2**20:.3f}",
                          f"{float(r['fit_seconds_mean']):.4f}±{float(r['fit_seconds_std']):.4f}",
                          f"{float(r['inference_seconds_mean']):.4f}±{float(r['inference_seconds_std']):.4f}"])
    table("表5-3  NB 压缩及同机成本对照",
          ["特征", "测试 F1/%", "模型包/MiB", "拟合/s", "输入至预测/s"], cost_rows,
          [2436, 1600, 1700, 2200, 2100], ["results/a_p1/cost_summary.csv", "results/a_p1/performance.csv"])
    paragraph("特征减少 88.95%，模型包由 31.509 降至 5.724 MiB，而测试 F1 仅相差 0.0030 个百分点；"
              "固定模型配对区间 [−0.2386, 0.2540]，未检出差异不等于证明等价。"
              "时间为单线程、预热后 5 次交替测量的均值±样本标准差；输入至预测覆盖 4,970 篇已分词验证文本，"
              "不含分词/IO；拟合不含筛选，χ² 筛选另需约 1.10 秒。压缩主要降低存储和分类器成本，整体流程没有相同比例加速。")
    paragraph("5.3 词表示：由反常结果追问初始化尺度", "h2", page=True)
    paragraph("表5-1中，TextCNN 的原始 fastText 更新均值低于随机初始化 1.0275 个百分点，"
              "冻结又低于更新。这使“预训练必然提升效果”不成立，但还不能确定是领域、覆盖率还是优化尺度造成。"
              "因此追加尺度控制，而非继续引入新网络。")
    paragraph("外部词向量精确覆盖 22,804/50,000 个普通词，测试 token 覆盖约 79.94%；"
              "使用 .vec 静态表，不为 OOV 合成子词向量。对已覆盖向量统一乘 0.049501075067，"
              "使平均 L2 范数由 10.095430 降至随机初始化参考的 0.499735；不逐向量归一化，"
              "不按分类成绩搜索系数。保留方向、相对长度、OOV/PAD、TextCNN 配置及同种子非 embedding 初始参数，"
              "只改变已覆盖向量的全局尺度，embedding 均可更新。")
    scale = {r["condition"]: r for r in load_csv("results/a_scale/summary.csv") if r["split"] == "test"}
    table("表5-4  TextCNN 尺度控制（3 种子，均值±样本标准差，%）",
          ["初始化条件", "Macro-P", "Macro-R", "Macro-F1"],
          [[label, *[averaged(scale[key], m) for m in METRICS]]
           for key, label in [("random", "随机"), ("original", "原始 fastText"), ("scaled", "尺度匹配 fastText")]],
          [2700, 2440, 2440, 2456], ["results/a_scale/summary.csv"])
    paragraph("尺度匹配相对原始的测试 F1 平均变化为 +0.7526±0.4767 个百分点，三个训练种子均提高；"
              "相对随机仍为 −0.2749±0.4401 个百分点。原始最佳轮次为 7/5/5，匹配后为 3/4/2，"
              "提示优化过程发生变化；历史机器负载不同，不从训练耗时推断稳定加速。")
    paragraph("每个种子分别作配对分析，两种比较×三个种子构成六项 Holm 检验族。"
              "匹配减原始在 seed=42 的差值为 +1.2851 个百分点，点态 95% 区间 [0.8977, 1.6670]，"
              "校正 p=0.000600；seed=2026/3407 的校正 p 分别为 0.148185/0.003200，"
              "因此不能称“三个种子均显著改善”。匹配减随机在 2026 显著更低，另两个种子未检出差异，不能称已追平。"
              "与历史四项合并为十项的敏感性校正未改变检出判断。")
    paragraph("这组证据支持“初始化尺度是本配置的影响因素之一”，而非“预训练语义无用”或"
              "“领域不匹配已被排除”。覆盖率、外部语料和向量语义在这次干预中仍同时存在，结论也不外推到 BiLSTM。"
              "每组只有三个训练种子；固定 OOV 初始矩阵意味着标准差不涵盖重新生成外部矩阵的波动。")
    paragraph("可复核边界：A 已核对交接包的预测、训练日志、早停与摘要，未获得 B 的权重和词向量矩阵，"
              "不能独立重跑前向推理或直接检验矩阵数值；批次顺序为事后重建，旧随机 seed=42 缺少初始化摘要。"
              "这些限制不改变已给预测的算术复算结果，但限制了对实际运行控制的验证强度。")
    paragraph("5.4 分词粒度：先统一预算，再解释排序", "h2", page=True)
    paragraph("承接实验一与第三章词元/子词内容，在相同 TextCNN 下比较 jieba 词级、字符级、BPE。"
              "三者都分配 50,002 行、300 维随机可更新 embedding，参数量同为 15,465,634，"
              "非 embedding 初始参数一致；BPE 仅用训练集学习 30,000 词表，字符词表为 5,744。"
              "六组在同机以 seed=42 重训，全部验证结束并冻结 checkpoint 后统一测试，不复用历史基线。")
    paragraph("设置两类输入：token512 为完整文本切分后取前 512 token；prefix512 为先取规范化原文前 512 个"
              "Unicode 字符（含空白），再切分。后者三种粒度均无额外 token 截断，用于判断表面排序是否依赖可读原文范围。")
    p2 = [r for r in load_csv("results/p2_granularity/metrics.csv") if r["split"] == "test"]
    table("表5-5  粒度与输入预算对照（单种子，%）",
          ["输入条件", "粒度", "Macro-P", "Macro-R", "Macro-F1"],
          [[r["condition"], {"word": "词", "char": "字符", "bpe": "BPE"}[r["granularity"]],
            *[percent(r[m]) for m in METRICS]] for r in p2],
          [2436, 1300, 2100, 2100, 2100], ["results/p2_granularity/metrics.csv"])
    paragraph("固定 512 token 时，词/字符/BPE 的截断比例分别为 38.82%/67.67%/34.55%，"
              "平均保留原文末端为 645.0/448.7/673.5 字符，实际信息预算不同。字符、BPE 相对词级的 F1 "
              "分别低 0.7668、1.1386 个百分点，四项 P2 检验族内 Holm p 为 0.000900、0.000400。"
              "统一原文前缀后，平均范围均为 446.7 字符，相对词级变为 +0.0679、−0.2403 个百分点，"
              "区间分别为 [−0.3148, 0.4505]、[−0.6017, 0.1267]，未检出差异，但不能证明等价。")
    paragraph("实验一研究词界识别，本实验研究文档分类，目标不同；新闻没有人工词界金标准，"
              "不能得出“分词 F1 越高则分类越好”。本次 BPE 在未分词新闻上训练，"
              "也不等同于实验一基于已分词人民日报、2,000 次合并的实现。"
              "即使统一前缀，相同卷积核仍对应不同原文感受野，活动词表也不同，故不能把变化全部归因于截断。")
    paragraph("六、总结", "h1")
    paragraph("统一基线回答模型差异，特征实验说明 NB 能以较小存储保留接近的观测成绩，尺度干预解释"
              "外部词向量退步的一个来源，粒度实验进一步表明输入预算会影响比较。"
              "这些实验围绕“表示、模型与资源约束共同决定分类效果”展开，而不是以实验数量作为结论。")
    paragraph("局限与复现：历史测试已提前查看，补种子和 P1/P2 均属探索性；Qwen、NB/DT 与 P2 仍为单种子，"
              "跨硬件确定性不保证。语料和大权重未入 Git，需按版本摘要另行准备，最新版仍待 B 独立交叉复核。"
              "源码、配置、逐样本证据和详细限制见仓库项目导航；课程依据为第四章贝叶斯、第五章信息论、"
              "第六章文本表示及第三章子词切分。")

    temporary = ROOT / "artifacts/report_restructure/generated.docx"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    document.save(temporary)
    # Only patch body/image parts; retain the template's styles and page furniture byte-for-byte.
    with ZipFile(template) as src, ZipFile(temporary) as generated, ZipFile(OUTPUT, "w") as dest:
        rel_path = "word/_rels/document.xml.rels"
        rels = etree.fromstring(src.read(rel_path))
        old_ids = {r.get("Id") for r in rels}
        added = []
        for rel in etree.fromstring(generated.read(rel_path)):
            if rel.get("Id") not in old_ids:
                if not rel.get("Type", "").endswith("/image"):
                    raise ValueError("Unexpected non-image relationship")
                rels.append(deepcopy(rel))
                added.append("word/" + rel.get("Target"))
        types = etree.fromstring(src.read("[Content_Types].xml"))
        for entry in etree.fromstring(generated.read("[Content_Types].xml")):
            if not any(etree.tostring(entry) == etree.tostring(x) for x in types):
                if entry.get("Extension") == "png" and not any(x.get("Extension") == "png" for x in types):
                    types.append(deepcopy(entry))
        replacements = {
            "word/document.xml": generated.read("word/document.xml"),
            rel_path: etree.tostring(rels, xml_declaration=True, encoding="UTF-8", standalone=True),
            "[Content_Types].xml": etree.tostring(types, xml_declaration=True, encoding="UTF-8", standalone=True),
        }
        for info in src.infolist():
            dest.writestr(info, replacements.get(info.filename, src.read(info.filename)))
        for name in added:
            dest.writestr(name, generated.read(name))
    (ROOT / "docs/文本分类实验报告.md").write_text("\n".join(markdown), encoding="utf-8")
    sources = sorted({s for t in tables for s in t["sources"]})
    manifest = {
        "version": "coherent-report-v1",
        "reference_sha256": TEMPLATE_HASH,
        "reference_path": "docs/templates/文本分类实验报告样本.docx",
        "report_sha256": sha(OUTPUT),
        "tables": tables,
        "source_sha256": {s: sha(ROOT / s) for s in sources},
        "cross_review_by_B": "pending",
        "notes": "New report supersedes historical A10 layout checks; evidence results unchanged.",
    }
    target = ROOT / "results/report_review/build_manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    build(parser.parse_args().template)
