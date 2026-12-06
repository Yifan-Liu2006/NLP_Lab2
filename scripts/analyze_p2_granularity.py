"""Summarize the six registered P2 runs without selecting on test results."""

import argparse
import csv
import shutil

from analyze_paired_f1 import holm, load_predictions, paired_statistics
from common import ROOT, file_sha256, read_json, read_rows, write_json
from prepare_p2_granularity import RESULTS
from run_p2_granularity import check_freeze


def write_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def analyze():
    freeze, index = check_freeze()
    if (RESULTS / "analysis.json").exists():
        raise FileExistsError("P2 analysis exists; do not replace registered outputs")
    plan = freeze["plan"]
    public = read_json(ROOT / "data/processed/manifest.json")
    evidence = RESULTS / "evidence"
    evidence.mkdir()
    rows = []
    predictions = {}
    expected = {r["sample_id"]: r["label_id"] for r in read_rows(ROOT / "data/processed/test.jsonl")}
    label_count = len(public["protocol"]["labels"])
    init_hashes = set()
    for entry in index["caches"]:
        run_id = f"{read_json(ROOT / entry['config'])['model_id']}_s{plan['seed']}"
        artifact = ROOT / "artifacts/neural" / run_id
        metadata = read_json(artifact / "training.json")
        init_hashes.add(metadata["initial_non_embedding_sha256"])
        for split in ("val", "test"):
            source = ROOT / "results/runs" / f"{run_id}_{split}"
            output = evidence / f"{run_id}_{split}"
            output.mkdir()
            for name in ("metrics.json", "per_class.csv", "confusion_matrix.csv", "scored_predictions.csv"):
                shutil.copy2(source / name, output / name)
            metrics = read_json(source / "metrics.json")["metrics"]
            stats = entry["statistics"][split]
            row = {
                "condition": entry["condition"], "granularity": entry["granularity"],
                "run_id": run_id, "seed": plan["seed"], "split": split,
                "macro_precision": metrics["macro_precision"], "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
                "sample_count": metrics["sample_count"],
                "active_vocabulary_size": entry["active_vocabulary_size"],
                "allocated_vocabulary_size": entry["allocated_vocabulary_size"],
                "parameter_count": metadata["parameter_count"],
                "unk_ratio_before_truncation": stats["unk_ratio_before_truncation"],
                "unk_ratio_after_truncation": stats["unk_ratio_after_truncation"],
                "mean_token_length": stats["token_lengths_before_truncation"]["mean"],
                "truncated_sample_ratio": stats["truncated_sample_ratio"],
                "mean_retained_character_endpoint": stats["retained_character_endpoint"]["mean"],
                "mean_retained_original_character_ratio": stats["mean_retained_original_character_ratio"],
                "best_epoch": metadata["best_epoch"], "epochs_completed": metadata["epochs_completed"],
                "stop_reason": "early_stopping" if metadata["epochs_completed"] < 12 else "maximum_epochs",
                "training_total_seconds": metadata["total_seconds"],
                "test_total_seconds": read_json(artifact / "test_evaluation.json")["total_seconds"],
                "peak_gpu_memory_bytes": metadata.get("peak_gpu_memory_bytes"),
            }
            rows.append(row)
            if split == "test":
                predictions[(entry["condition"], entry["granularity"])], _ = load_predictions(
                    f"{run_id}_test", ROOT / "results/runs", ROOT / "results/shared_runs",
                    expected, public["data_version"], label_count,
                )
        output = evidence / run_id
        output.mkdir()
        for name in ("config.json", "training.json", "history.jsonl", "input_statistics.json", "test_evaluation.json"):
            shutil.copy2(artifact / name, output / name)
        shutil.copy2(ROOT / entry["path"] / "manifest.json", output / "cache_manifest.json")
        shutil.copy2(ROOT / entry["path"] / "input_report.json", output / "cache_input_report.json")
    if len(init_hashes) != 1 or len({r["parameter_count"] for r in rows}) != 1:
        raise ValueError("Equal-parameter and non-embedding initialization controls failed")
    comparisons = []
    settings = plan["paired_analysis"]
    for condition in plan["conditions"]:
        for alternative in settings["alternatives"]:
            result = paired_statistics(
                [expected[key] for key in sorted(expected)], predictions[(condition, alternative)],
                predictions[(condition, settings["reference"])], label_count,
                settings["repetitions"], settings["resampling_seed"], settings["alpha"],
            )
            comparisons.append({"condition": condition, "model_a": alternative,
                                "model_b": settings["reference"], **result})
    holm(comparisons, settings["alpha"])
    write_csv(RESULTS / "metrics.csv", rows)
    write_csv(RESULTS / "paired_f1.csv", comparisons)
    write_json(RESULTS / "analysis.json", {
        "data_version": public["data_version"], "design_freeze_sha256": file_sha256(RESULTS / "design_freeze.json"),
        "test_freeze_sha256": file_sha256(RESULTS / "test_freeze.json"),
        "rows": rows, "comparisons": comparisons, "controls": {
            "equal_parameter_count": rows[0]["parameter_count"],
            "shared_initial_non_embedding_sha256": next(iter(init_hashes)),
            "same_seed": plan["seed"], "prefix_no_additional_truncation": all(
                r["truncated_sample_ratio"] == 0 for r in rows if r["condition"] == "prefix512"),
        },
        "cost_scope": "training_total includes input loading, training, validation and final val evaluation; test_total includes startup inside test runner, loading, inference and metric/file output; not pure inference latency; tokenizer preparation is separate",
        "paired_scope": "four new comparisons only; pointwise percentile intervals, Holm on two-sided paired-swap p-values; fixed models, single training seed",
        "limitations": plan["limitations"],
    })
    make_plot(rows)
    make_report(rows, comparisons, index)
    files = sorted(path for path in RESULTS.rglob("*") if path.is_file() and path.name != "manifest.json")
    write_json(RESULTS / "manifest.json", {
        "files_sha256": {p.relative_to(RESULTS).as_posix(): file_sha256(p) for p in files},
    })
    print("P2 metrics, paired comparisons, evidence and report generated", flush=True)


def make_plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tests = [r for r in rows if r["split"] == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True, sharey=True)
    palette = ["#286e9b", "#ca6841", "#45845c"]
    for ax, condition in zip(axes, ("token512", "prefix512")):
        subset = [r for r in tests if r["condition"] == condition]
        ax.bar([r["granularity"] for r in subset], [r["macro_f1"] * 100 for r in subset], color=palette)
        for i, row in enumerate(subset):
            ax.text(i, row["macro_f1"] * 100 + .2, f"{row['macro_f1'] * 100:.2f}", ha="center", fontsize=10)
        ax.set_title("512-token budget" if condition == "token512" else "Same 512-character prefix")
        ax.set_ylim(0, 102)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Test Macro-F1 (%)")
    fig.suptitle("TextCNN granularity study | seed 42 | exploratory")
    fig.savefig(RESULTS / "granularity.png", dpi=180)
    plt.close(fig)


def make_report(rows, comparisons, index):
    tests = [r for r in rows if r["split"] == "test"]
    by_key = {(r["condition"], r["granularity"]): r for r in tests}
    lines = [
        "# P2 分词粒度实验", "",
        "## 实验问题与边界", "",
        "在同一新闻分类任务中，jieba 词级切分是否一定优于字符级或 BPE 子词级？"
        "本实验是已有测试集被查看后的探索性补充，不是确认性检验。"
        "仅使用 seed=42，不估计训练种子方差，也不将分类效果解释为分词准确率。",
        "", "## 控制设置", "",
        "- 沿用公共 train/val/test 和 sample_id，全量训练，不重新划分、去重或筛选样本。",
        "- 固定 TextCNN：300 维随机可训练向量、128 通道、卷积核 3/4/5、dropout=0.5、AdamW、学习率 0.001。"
        "batch=64、最大 12 轮、patience=3，按验证 Macro-F1 选择最早最佳轮次。",
        "- 三种粒度统一分配 50,002 行 embedding；未使用的保留行不会被编码器输出。"
        "参数总量及非 embedding 初始参数摘要均逐模型核验一致。活动词表规模仍不同，不能认为表示容量完全等价。",
        "- 字符词表、BPE 合并规则仅从完整训练文本学习；jieba 词表复用训练集构建的公共词表。"
        "BPE 使用 tokenizers 0.22.2、WhitespaceSplit、目标词表 30,000、最低频次 2；没有使用验证或测试文本训练词表。",
        "- token512：对完整文本切分后保留前 512 token；prefix512：先取规范化原文前 512 个 Unicode 字符"
        "（含空白），再切分，token 上限仍为 512，检查所有切分均无额外截断。",
        "- 六组均在本机重新训练，先全部完成验证，再锁定六份 checkpoint 摘要，最后统一测试；不复用异机历史成绩。",
        "", "## 分类效果", "",
        "| 输入条件 | 粒度 | Macro-P/% | Macro-R/% | Macro-F1/% | 最佳轮/实际轮 |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in tests:
        lines.append(f"| {row['condition']} | {row['granularity']} | {100*row['macro_precision']:.4f} | "
                     f"{100*row['macro_recall']:.4f} | {100*row['macro_f1']:.4f} | "
                     f"{row['best_epoch']}/{row['epochs_completed']} |")
    lines += ["", "## 输入与成本", "",
              "| 条件 | 粒度 | 活动词表(含特殊符) | 输入 UNK/% | 切分后平均 token | 额外截断样本/% | 平均保留原文字符末端 | 训练/s | 测试流程/s |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in tests:
        lines.append(f"| {row['condition']} | {row['granularity']} | {row['active_vocabulary_size']} | "
                     f"{100*row['unk_ratio_after_truncation']:.4f} | {row['mean_token_length']:.1f} | "
                     f"{100*row['truncated_sample_ratio']:.2f} | {row['mean_retained_character_endpoint']:.1f} | "
                     f"{row['training_total_seconds']:.2f} | {row['test_total_seconds']:.2f} |")
    lines += ["", "训练耗时包含输入加载、训练、验证和最终验证评测；测试流程耗时包含加载、前向计算、评测及输出，"
              "不是纯推理延迟。二者均为单次墙钟时间，不宣称稳定加速。分词与缓存构建耗时另计："
              f"{index['preparation_seconds']:.2f}s。全部模型参数量为 {tests[0]['parameter_count']:,}。",
              "", "## 配对差值", "",
              "差值为候选粒度减词级，单位为百分点。95% 区间是逐比较的测试样本配对 bootstrap 区间；"
              "交换检验的 p 值在四项 P2 比较内进行 Holm 校正，不代表训练随机性或多重比较同时置信区间。",
              "", "| 条件 | 比较 | F1 差值/pp | 95% CI/pp | Holm p |",
              "| --- | --- | ---: | --- | ---: |"]
    for row in comparisons:
        lines.append(f"| {row['condition']} | {row['model_a']}-word | {row['delta_macro_f1']*100:+.4f} | "
                     f"[{row['ci_low']*100:+.4f}, {row['ci_high']*100:+.4f}] | {row['p_value_holm']:.6f} |")
    lines += ["", "## 结论及与实验一的联系", ""]
    for condition in ("token512", "prefix512"):
        word = by_key[(condition, "word")]
        char = by_key[(condition, "char")]
        bpe = by_key[(condition, "bpe")]
        lines.append(
            f"- {condition}：词级 F1={word['macro_f1']*100:.4f}%，字符级相对词级"
            f"{(char['macro_f1']-word['macro_f1'])*100:+.4f}pp，BPE 相对词级"
            f"{(bpe['macro_f1']-word['macro_f1'])*100:+.4f}pp。仅描述当前固定配置和种子的观测。")
    lines += [
        "- 固定 token 预算时，三种粒度读到的原文范围不同；必须结合保留字符末端和截断率解释分类差异，"
        "不能把该条件下的差异全归因于词界。",
        "- 固定原文前缀时控制了输入文本范围，但相同卷积核宽度仍对应不同的原文感受野，"
        "活动词表和切分序列结构也不同，因此不是只改变人工词界质量的纯控制。",
        "- 实验一若评测词界识别，其目标与实验二的文档分类不同。新闻语料没有人工词界标注，"
        "jieba 不充当金标准；本实验不能建立“分词 F1 越高，分类 F1 必然越高”的关系，也未评测实验一 HMM。",
        "- 单种子没有跨种子均值、标准差；差异不显著不等于效果相同。要检验排序稳定性，应按冻结配置补齐 2026、3407。",
        "", "## 可复现产物", "",
        "- `configs/analysis/p2_granularity.json`：冻结问题、预算和统计比较。",
        "- `configs/p2/`：六组完整配置；`design_freeze.json`、`test_freeze.json`：双阶段摘要。",
        "- `cache_index.json`：分词版本、三个划分的 UNK、序列长度与截断统计。",
        "- `metrics.csv`、`paired_f1.csv`、`analysis.json`：验证/测试指标与配对分析。",
        "- `evidence/`：逐样本预测、指标、混淆矩阵、训练日志、早停与选模元数据。",
        "- `granularity.png`：实验图；`verification.json`：独立复核。",
        "- `data/p2_granularity/`、`artifacts/neural/p2_*` 为本地重建缓存与 checkpoint，不纳入 Git。",
        "", "本补充报告与原五页报告分开保存，尚未挤入五页正文；最终提交需要重新排版并交叉复核。", "",
    ]
    (RESULTS / "P2分词粒度实验.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    analyze()
