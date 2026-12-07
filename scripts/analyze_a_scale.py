"""Freeze and execute exploratory A-side scale analyses without retraining."""

import argparse
import csv
import json
import shutil
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analyze_paired_f1 import holm, load_predictions, paired_statistics
from audit_scale_handoff import audit, unpack
from common import ROOT, file_sha256, read_json, read_rows, write_json


PLAN = ROOT / "configs/analysis/p1_scale_comparisons.json"
OUTPUT = ROOT / "results/a_scale"
CONDITIONS = {
    "random": "textcnn_random_d300_l512",
    "original": "textcnn_fasttext_trainable_d300_l512",
    "scaled": "textcnn_fasttext_scaled_trainable_d300_l512",
}
NAMES = {"random": "随机初始化", "original": "原始 fastText", "scaled": "尺度匹配 fastText"}
METRICS = ("macro_precision", "macro_recall", "macro_f1", "accuracy", "weighted_f1")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def implementation_hashes():
    names = ("scripts/analyze_a_scale.py", "scripts/analyze_paired_f1.py",
             "scripts/audit_scale_handoff.py", "scripts/audit_multiseed_handoff.py",
             "scripts/aggregate_a9.py", "scripts/common.py")
    return {name: file_sha256(ROOT / name) for name in names}


def freeze():
    plan = read_json(PLAN)
    archive = ROOT / plan["source_archive"]
    if file_sha256(archive) != plan["source_archive_sha256"]:
        raise ValueError("Archive differs from plan")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "analysis_freeze.json"
    identity = {
        "plan_sha256": file_sha256(PLAN), "archive_sha256": file_sha256(archive),
        "implementation_sha256": implementation_hashes(),
        "historical_results_sha256": file_sha256(ROOT / plan["historical_results"]),
        "design_status": plan["design_status"],
    }
    if path.exists():
        existing = read_json(path)
        if any(existing[key] != value for key, value in identity.items()):
            raise ValueError("Frozen inputs changed; require a new explicit analysis version")
        print("Existing analysis freeze verified")
        return
    if (OUTPUT / "paired_f1.csv").exists():
        raise ValueError("Cannot freeze after new inferential results exist")
    write_json(path, {**identity, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                      "known_before_freeze": "All B test summaries and descriptive seed differences were already inspected."})
    print(path)


def cumulative_holm(previous, current, alpha):
    combined = [{"stage": "historical_A_P0", "id": row["id"], "training_seed": row["training_seed"],
                 "p_value": row["p_value"]} for row in previous]
    combined.extend({"stage": "A_P1_scale", "id": row["id"], "training_seed": row["training_seed"],
                     "p_value": row["p_value"]} for row in current)
    return holm(combined, alpha)


def summary_rows(seed_metrics):
    summary = []
    for split in ("val", "test"):
        for condition in CONDITIONS:
            group = [row for row in seed_metrics if row["condition"] == condition and row["split"] == split]
            if {r["seed"] for r in group} != {42, 2026, 3407} or len(group) != 3:
                raise ValueError("Missing or duplicated seed")
            row = {"condition": condition, "split": split, "n": len(group)}
            for metric in METRICS:
                row[metric + "_mean"] = statistics.mean(r[metric] for r in group)
                row[metric + "_std"] = statistics.stdev(r[metric] for r in group)
            summary.append(row)
    return summary


def analyze():
    if not (OUTPUT / "analysis_freeze.json").exists():
        raise ValueError("Run --stage freeze before computing new p-values")
    freeze()
    plan = read_json(PLAN)
    archive = ROOT / plan["source_archive"]
    checked = audit(archive, ROOT / "data/processed")
    write_json(OUTPUT / "handoff_audit.json", checked)
    manifest = read_json(ROOT / "data/processed/manifest.json")
    samples = list(read_rows(ROOT / "data/processed/test.jsonl"))
    expected = {r["sample_id"]: r["label_id"] for r in samples}
    truth = [expected[key] for key in sorted(expected)]
    seed_metrics, training_rows, differences, pairs, sources = [], [], [], [], {}
    with tempfile.TemporaryDirectory(prefix="a-scale-analysis-") as temporary:
        source, _ = unpack(archive, Path(temporary))
        for condition, model in CONDITIONS.items():
            for seed in plan["training_seeds"]:
                run_id = f"{model}_s{seed}"
                training = read_json(source / f"artifacts/neural/{run_id}/training.json")
                test = read_json(source / f"artifacts/neural/{run_id}/test_evaluation.json")
                history = list(read_rows(source / f"artifacts/neural/{run_id}/history.jsonl"))
                training_rows.append({
                    "condition": condition, "seed": seed, "best_epoch": training["best_epoch"],
                    "epochs_completed": len(history), "stop_reason": "early_stopping" if len(history) < 12 else "maximum_epochs",
                    "training_seconds": training["total_seconds"], "test_seconds": test["total_seconds"],
                    "peak_gpu_memory_bytes": training["peak_gpu_memory_bytes"],
                })
                for split in ("val", "test"):
                    evaluation = read_json(source / f"results/runs/{run_id}_{split}/metrics.json")
                    seed_metrics.append({
                        "condition": condition, "seed": seed, "split": split,
                        **{k: evaluation["metrics"][k] for k in METRICS},
                    })
        for split in ("val", "test"):
            for comparison in plan["comparisons"]:
                for seed in plan["training_seeds"]:
                    selected = {row["condition"]: row for row in seed_metrics
                                if row["split"] == split and row["seed"] == seed}
                    baseline = comparison["id"].removeprefix("scaled_minus_")
                    differences.append({
                        "id": comparison["id"], "split": split, "seed": seed,
                        "delta_macro_f1_pp": 100 * (selected["scaled"]["macro_f1"] - selected[baseline]["macro_f1"]),
                    })
        cache = {}
        for comparison in plan["comparisons"]:
            for seed in plan["training_seeds"]:
                for model in (comparison["model_a"], comparison["model_b"]):
                    run_id = f"{model}_s{seed}_test"
                    if run_id not in cache:
                        cache[run_id], sources[run_id] = load_predictions(
                            run_id, source / "results/runs", source / "results/shared_runs",
                            expected, manifest["data_version"], 10)
                print(f"Paired inference: {comparison['id']} seed={seed}", flush=True)
                result = paired_statistics(
                    truth, cache[f"{comparison['model_a']}_s{seed}_test"],
                    cache[f"{comparison['model_b']}_s{seed}_test"], 10,
                    repetitions=plan["repetitions"], seed=plan["resampling_seed"], alpha=plan["alpha"])
                pairs.append({**comparison, "training_seed": seed,
                              "role": "reference" if seed == plan["reference_training_seed"] else "sensitivity",
                              **result})
        holm(pairs, plan["alpha"])
        previous = read_json(ROOT / plan["historical_results"])["comparisons"]
        cumulative = cumulative_holm(previous, pairs, plan["alpha"])
        summary = summary_rows(seed_metrics)
        delta_summary = []
        for split in ("val", "test"):
            for comparison in plan["comparisons"]:
                values = [row["delta_macro_f1_pp"] for row in differences
                          if row["split"] == split and row["id"] == comparison["id"]]
                delta_summary.append({"id": comparison["id"], "split": split, "n": len(values),
                                      "mean_delta_pp": statistics.mean(values),
                                      "sample_std_delta_pp": statistics.stdev(values)})
        for name, rows in (("summary", summary), ("seed_metrics", seed_metrics),
                           ("seed_differences", differences), ("difference_summary", delta_summary),
                           ("training_summary", training_rows), ("paired_f1", pairs),
                           ("cumulative_holm_sensitivity", cumulative)):
            write_csv(OUTPUT / f"{name}.csv", rows)
        plot_results(summary, seed_metrics, source)
    write_json(OUTPUT / "analysis.json", {
        "analysis_id": plan["analysis_id"], "design_status": plan["design_status"],
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": file_sha256(PLAN), "freeze_sha256": file_sha256(OUTPUT / "analysis_freeze.json"),
        "data_version": manifest["data_version"], "sources": sources, "comparisons": pairs,
        "multiplicity": plan["multiplicity"], "interval": plan["interval"],
        "cumulative_sensitivity": cumulative, "limitations": checked["limitations"],
    })
    render_summary(summary, differences, delta_summary, pairs, cumulative, training_rows)
    files = sorted(path for path in OUTPUT.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(OUTPUT / "manifest.json", {
        "analysis_id": plan["analysis_id"], "archive_sha256": file_sha256(archive),
        "files": {path.name: file_sha256(path) for path in files},
        "note": "Report integration checks are separate because the DOCX is rendered after analysis.",
    })
    print(OUTPUT / "A_scale_summary.md")


def plot_results(summary, seed_metrics, source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"random": "#276d94", "original": "#ac6644", "scaled": "#3d865b"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.05), layout="constrained",
                             gridspec_kw={"width_ratios": [1.15, 1]})
    for i, condition in enumerate(CONDITIONS):
        row = next(r for r in summary if r["condition"] == condition and r["split"] == "test")
        mean, sd = row["macro_f1_mean"] * 100, row["macro_f1_std"] * 100
        values = [r["macro_f1"] * 100 for r in seed_metrics if r["condition"] == condition and r["split"] == "test"]
        axes[0].bar(i, mean, yerr=sd, color=colors[condition], capsize=4, width=.58)
        axes[0].scatter(i + np.array([-.13, 0, .13]), values, color="white", edgecolor="black", s=25, zorder=3)
        axes[0].text(i, 94.4, f"{mean:.3f}\n+/-{sd:.3f}", ha="center", fontsize=8)
        for seed, marker in zip((42, 2026, 3407), ("o", "s", "^")):
            history = list(read_rows(source / f"artifacts/neural/{CONDITIONS[condition]}_s{seed}/history.jsonl"))
            best = max(history, key=lambda r: r["val_macro_f1"])
            axes[1].scatter(best["epoch"], best["val_macro_f1"] * 100,
                            color=colors[condition], marker=marker, s=44,
                            label=condition if seed == 42 else None)
    axes[0].set(xticks=range(3), xticklabels=["Random", "Original", "Scale-matched"],
                ylabel="Test Macro-F1 (%)", ylim=(94.2, 97.1), title="Mean +/- sample SD (3 seeds)")
    axes[1].set(xlabel="Validation-selected epoch", ylabel="Validation Macro-F1 (%)",
                xticks=range(2, 8), title="All seeds: o=42, s=2026, ^=3407")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    for suffix in ("png", "svg"):
        fig.savefig(OUTPUT / f"scale_comparison.{suffix}", dpi=200)
    plt.close(fig)
    shutil.copy2(source / "results/p1_B/validation_curves.png", OUTPUT / "validation_curves.png")


def render_summary(summary, differences, delta_summary, pairs, cumulative, training_rows):
    lines = ["# A 端尺度实验汇总与配对分析", "",
             "本轮在已看到 B 的测试汇总后固定方案，再计算新配对区间与 p 值，属于探索性分析。",
             "不追加训练、不挑选种子；三种子变异与固定模型的文档抽样不确定性分开报告。", "",
             "## 1. 三条件结果", "",
             "均值与样本标准差按三个训练种子计算（ddof=1）；下表均以百分数表示。", "",
             "| 集合 | 条件 | Macro-P | Macro-R | Macro-F1 | Accuracy |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary:
        values = [f"{row[k + '_mean'] * 100:.4f} ± {row[k + '_std'] * 100:.4f}" for k in METRICS[:4]]
        lines.append(f"| {row['split']} | {NAMES[row['condition']]} | " + " | ".join(values) + " |")
    lines.extend(["", "![三条件比较](scale_comparison.png)", "", "## 2. 同种子差值", "",
                  "差值为尺度匹配减对照，单位为百分点。", "",
                  "| 集合 | 比较 | 42 | 2026 | 3407 | 均值 ± 样本标准差 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for row in delta_summary:
        values = [r["delta_macro_f1_pp"] for r in differences if r["id"] == row["id"] and r["split"] == row["split"]]
        lines.append(f"| {row['split']} | {row['id']} | " + " | ".join(f"{v:+.4f}" for v in values)
                     + f" | {row['mean_delta_pp']:+.4f} ± {row['sample_std_delta_pp']:.4f} |")
    lines.extend(["", "## 3. 固定模型的配对推断", "",
                  "每项使用同一测试集的 9,952 篇文档，以 sample_id 对齐类别预测。",
                  "配对文档 bootstrap 与双侧预测交换检验各 10,000 次，重抽样种子 2026。",
                  "六项 p 值统一做 Holm 校正；42 为历史参照，2026/3407 为敏感性检查。",
                  "95% 区间为点态百分位区间，不是同时置信区间。", "",
                  "| 比较 | 训练种子 | 差值（百分点） | 点态 95% 区间 | 原始 p | Holm p（六项） |",
                  "| --- | ---: | ---: | --- | ---: | ---: |"])
    for row in pairs:
        lines.append(f"| {row['id']} | {row['training_seed']} | {100 * row['delta_macro_f1']:+.4f} | "
                     f"[{100 * row['ci_low']:.4f}, {100 * row['ci_high']:.4f}] | "
                     f"{row['p_value']:.6f} | {row['p_value_holm']:.6f} |")
    lines.extend(["", "另以历史 A-P0 四项加本轮六项组成十项累计敏感性校正，保存在 "
                  "`cumulative_holm_sensitivity.csv`；历史 P0 文件未改写。",
                  "Monte Carlo p=(极端次数+1)/(重复次数+1)，最小可分辨值不是零。",
                  "即使某一固定种子的差异显著，也不能推断任意训练种子上的稳定优势。",
                  "未检出差异不代表等价，尤其不能凭 seed=42 宣称缩放已追平随机初始化。", "",
                  "## 4. 收敛与成本", "",
                  "| 条件 | 种子 | 最佳/实际轮次 | 停止原因 | 训练入口时间（秒） |",
                  "| --- | ---: | ---: | --- | ---: |"])
    for row in training_rows:
        lines.append(f"| {NAMES[row['condition']]} | {row['seed']} | {row['best_epoch']}/{row['epochs_completed']} | "
                     f"{row['stop_reason']} | {row['training_seconds']:.2f} |")
    lines.extend(["", "![完整验证曲线](validation_curves.png)", "",
                  "记录显示所有九次训练均早停，尺度匹配的最佳轮次为 3/4/2，原始为 7/5/5。"
                  "这支持本预算内较早达到验证峰值的描述，不证明全局收敛。",
                  "训练耗时复用不同时间的运行日志，硬件负载未同步控制，不报告稳定加速倍数。", "",
                  "## 5. 结论与边界", "",
                  "固定正系数 0.04950107506717763 将覆盖词平均 L2 范数由 10.095430 调至 0.499735。"
                  "三种子测试相对原始条件均提高，平均 +0.7526 个百分点；验证 seed=2026 略降。"
                  "尺度匹配平均仍低于随机初始化 0.2749 个百分点，不构成等价证据。",
                  "结果支持初始化尺度是本 TextCNN 配置中值得控制的因素，"
                  "不能排除领域、覆盖、预训练来源，也不能外推到 BiLSTM。",
                  "全局缩放同时影响初始输出、优化轨迹和早停，不据本实验分离这些机制。",
                  "仅三个训练种子，测试集已被历史及当前汇总查看；不作确认性或种子总体显著性声明。",
                  "交接包不含权重/矩阵；A 验证预测与记录，但不能独立重新推理或验证实际矩阵。"
                  "批次顺序是生产方事后重建，旧随机 seed=42 无初始参数哈希。", "",
                  "## 6. 复现", "", "```powershell",
                  "python scripts/analyze_a_scale.py --stage freeze",
                  "python scripts/analyze_a_scale.py --stage analyze",
                  "python scripts/verify_a_scale.py", "```", "",
                  "需先按公共流程重建同版本语料；固定交接 ZIP 随仓库保存。"
                  "方案、冻结记录、代码摘要、预测摘要及输出清单共同记录分析来源。", ""])
    (OUTPUT / "A_scale_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "analyze"), required=True)
    args = parser.parse_args()
    freeze() if args.stage == "freeze" else analyze()
