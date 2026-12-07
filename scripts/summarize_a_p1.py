"""Build the A6-A8 handoff from audited machine-readable results."""

import csv

from common import ROOT, read_json

OUT = ROOT / "results/a_p1"


def load(name):
    with (OUT / name).open(encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def summary():
    rows = load("performance.csv")
    cost = load("cost_summary.csv")
    profiles = load("feature_profiles.csv")
    checks = read_json(OUT / "checks.json")
    full, compressed = cost
    reduction = 100 * (1 - int(compressed["features"]) / int(full["features"]))
    text = [
        "# A6-A8：IG 筛选、特征解释与压缩成本",
        "",
        "日期：2026-12-06。A6、A7、A8 已完成；不包含 B 的尺度匹配训练或 P2。",
        "实验在训练前登记于 `configs/analysis/a_p1_plan.json`。新增四次训练：",
        "NB/DT 的 IG top-5000，以及用于同环境成本测量的 NB 全特征/卡方 top-20000。",
        "旧结果、旧配置和 A9 主表保持不变。四组先验证，再冻结模型，最后独立测试。",
        "历史测试集已查看，因此本次仍属于后续探索，不称为全新盲测。",
        "",
        "## A6：分类效果",
        "",
        "IG 使用训练集二元词出现变量：`IG(t)=H(Y)-H(Y|I_t)=I(Y;I_t)`，以 bit 计。",
        "出现与未出现都进入联合分布；零概率项记零。仅稠密化 10×180934 类别统计，",
        "不稠密化完整文档矩阵。按分数降序、词字符串升序取前 K 项。",
        "向量器固定 Count、min_df=2；超参数、数据/词表版本和原配置相同，种子 42。",
        "",
        "| 模型 / 筛选 | 来源 | 验证 Macro-F1 (%) | 测试 Macro-P (%) | Macro-R (%) | Macro-F1 (%) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    names = [("nb_count_frequency_k5000", "NB 词频 5k"), ("nb_count_chi2_k5000", "NB 卡方 5k"),
             ("nb_count_ig_k5000", "NB IG 5k"), ("dt_count_frequency_k5000", "DT 词频 5k"),
             ("dt_count_chi2_k5000", "DT 卡方 5k"), ("dt_count_ig_k5000", "DT IG 5k")]
    for model, name in names:
        val = next(r for r in rows if r["model_id"] == model and r["split"] == "val")
        test = next(r for r in rows if r["model_id"] == model and r["split"] == "test")
        values = [100 * float(val["macro_f1"]),
                  *[100 * float(test[k]) for k in ("macro_precision", "macro_recall", "macro_f1")]]
        text.append(f"| {name} | {'本次' if test['source'] != 'historical' else '历史'} | "
                    + " | ".join(f"{v:.4f}" for v in values) + " |")
    text.extend([
        "",
        "NB 的 IG 测试结果介于词频与卡方之间；DT 的 IG 测试点估计略高于两种历史筛选，",
        "但验证集低于词频和卡方，因此不据测试重选主模型。历史对照 scikit-learn 1.5.1，",
        "本次为 1.6.1，跨版本比较只能作描述性证据，尤其不能将 DT 的微小差异归因于 IG。",
        "没有追加新显著性检验；均为单训练种子，不声称稳定优势。",
        "",
        "## A7：选中的特征",
        "",
        "| 方法 | 训练文档频率中位数 | 优势类别占比中位数 |",
        "| --- | ---: | ---: |",
    ])
    for row in profiles:
        text.append(f"| {row['method']} | {float(row['document_frequency_median']):.1f} | "
                    f"{100 * float(row['median_dominant_class_share']):.2f}% |")
    text.extend([
        "",
        "优势类别占比指包含该词的训练文档中，数量最多的类别所占比例，不是分类准确率。",
        "词频保留较常见的泛词；卡方在当前样本中更偏向低频且类别集中的词；IG 居中。",
        "卡方使用 Count 次数，IG 只使用是否出现，因此这里比较的是已登记的两种实际准则，",
        "不是把同一二元统计仅更换公式后的对照。",
        "",
        "| 集合对（均为 K=5000） | 交集数量 | Jaccard |",
        "| --- | ---: | ---: |",
    ])
    for row in load("feature_overlap.csv"):
        text.append(f"| {row['method_a']} / {row['method_b']} | {row['intersection']} | "
                    f"{float(row['jaccard']):.4f} |")
    text.extend([
        "",
        "示例：词频前列有“的、在”等常见词；卡方独有词包括“关云长、对撞机、北京队”；",
        "IG 独有词包括“活泼、开赛、回调”。IG 前列的“评论、我要、体育讯”提示模型可能",
        "同时利用新闻来源或页面模板线索，而不仅是主题语义。该观察尚未做去模板消融验证，",
        "不能据少量词例声称已证明捷径学习或因果机制。",
        "全词分数/排名见 `feature_scores.csv.gz`；代表词及类别占比见 `representative_terms.csv`。",
        "",
        "## A8：效果与成本",
        "",
        f"特征数由 180,934 降至 20,000，减少 {reduction:.2f}%。",
        "复现测试 Macro-F1 为全特征 94.2711%、卡方 94.2681%，两组混淆矩阵与历史结果一致。",
        "这不是两个独立重复实验，也不构成等价性证明。",
        "",
        "| 项目 | NB 全特征 | NB 卡方 20k |",
        "| --- | ---: | ---: |",
        f"| 纯分类器 (MiB) | {int(full['classifier_bytes']) / 2**20:.3f} | "
        f"{int(compressed['classifier_bytes']) / 2**20:.3f} |",
        f"| 完整模型包 (MiB) | {int(full['bundle_bytes']) / 2**20:.3f} | "
        f"{int(compressed['bundle_bytes']) / 2**20:.3f} |",
    ])
    for key, label in (("fit_seconds", "分类器拟合 (s)"),
                       ("inference_seconds", "验证向量化+筛列+预测 (s)"),
                       ("predict_only_seconds", "仅分类器预测 (s)")):
        text.append(f"| {label} | {float(full[key + '_mean']):.5f} ± "
                    f"{float(full[key + '_std']):.5f} | {float(compressed[key + '_mean']):.5f} ± "
                    f"{float(compressed[key + '_std']):.5f} |")
    text.extend([
        "",
        "时间为同一主机单线程、一次预热后 5 次交替测量的均值±样本标准差。",
        "推理输入是已分词的 4,970 篇验证文档，不含分词、磁盘 IO 或评测；",
        "拟合仅测 classifier.fit，排除向量器拟合与特征选择。两包均保留原始完整词表，",
        "完整模型包包含向量器、所选列索引、分类器和摘要。可明显压缩模型且加快分类器阶段，",
        "但向量化占比较高，整体已分词推理耗时仅小幅变化；不声称端到端显著提速。",
        "卡方选择本身还需约 1.10 秒（单次训练记录），未计入上述重复拟合，",
        "不能把分类器拟合的节约直接当成训练全流程的节约。",
        "",
        "首次测量发现一个 OpenMP 池仍为 24 线程，已保留于 `benchmark_initial_thread_audit/`，",
        "不进入上表；设置 OMP/MKL/OPENBLAS/NUMEXPR 线程环境为 1 后重测，",
        "最终所有线程池均核验为 1。仅测量阶段重跑，没有重选模型或更改预测。",
        "",
        "## 验收与复现",
        "",
        f"- {checks['prediction_groups']} 组预测、{checks['prediction_rows']:,} 条记录与公共标签对齐，复算 P/R/F1/Accuracy 和混淆矩阵一致。",
        "- 验证记录不含测试预测；冻结配置、验证成绩和模型摘要均校验；压缩预测和指标已归档。",
        "- 6 项 IG 单元测试及已有 24 项测试通过；校验入口 `python scripts/verify_a_p1.py`。",
        "- 小体积证据在 `results/a_p1/evidence/`，大模型留在 `artifacts/a_p1_v1/models/`，未上传权重。",
        "- 所有结果以本目录 CSV/JSON 为准，不覆盖 `results/shared_runs/`、旧配置或 A9 汇总。",
        "",
        "```powershell",
        "# 新工作区按顺序运行；已有登记/产物会拒绝覆盖",
        "python scripts/run_a_p1.py --stage prepare",
        "python scripts/run_a_p1.py --stage train",
        "python scripts/run_a_p1.py --stage freeze",
        "python scripts/run_a_p1.py --stage test --confirm-test",
        "$env:OMP_NUM_THREADS='1'",
        "$env:MKL_NUM_THREADS='1'",
        "$env:OPENBLAS_NUM_THREADS='1'",
        "$env:NUMEXPR_NUM_THREADS='1'",
        "python scripts/run_a_p1.py --stage analyze",
        "python scripts/verify_a_p1.py",
        "```",
        "",
        "原始登记包含实现摘要，修改实现后不得继续冒充同一运行；新设计需另立版本。",
        "仓库已含登记时跳过 prepare，从 train 开始；已有本地模型时不重复训练。",
        "普通 clone 的已完成证据可读取；重训前仍需按公共说明准备原始数据和词缓存。",
        "",
        "## 下一步交接",
        "",
        "B 完成尺度匹配的三个种子与控制变量核验后，A 再更新比较登记和合稿。",
        "B 的神经网络/词向量复核仍待确认，不由 A 代签；P2 暂不启动。",
        "",
    ])
    path = OUT / "A6_A8_summary.md"
    path.write_text("\n".join(text), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    summary()
