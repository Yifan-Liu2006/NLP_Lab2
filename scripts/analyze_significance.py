"""A 端显著性分析：Macro-F1 的 Bootstrap 置信区间 + 配对 McNemar 检验。

两个方法估计固定模型的测试样本不确定性，不解决训练种子方差：

1. Bootstrap 置信区间（全组 12 组配置都能算）。
   给定混淆矩阵 C，任何由 C 决定的指标都可以用“按单元格计数做多项式重抽样”精确复现
   非参数 bootstrap：即把 n 篇文档看作从观测到的 100 个（真实类, 预测类）单元格分布中
   抽样。这里对每个运行独立重抽样 10000 次，取 Macro-F1 的 2.5%／97.5% 分位数。
   优点：只需已发布的 confusion_matrix.csv，不需要逐样本预测；对 A、B 双方的结果一视同仁。

2. 配对 McNemar 检验（需要逐样本预测）。
   在同一批测试样本上比较两个模型，统计 discordant 对 b（A 对 B 错）与 c（A 错 B 对），
   用精确二项检验（p=0.5）判断差异显著性。只有 results/runs/<run_id>/scored_predictions.csv
   存在时才能计算；B 端已交接七组测试集逐样本预测（由 scripts/import_b_predictions.py
   核验后放入 results/runs/），因此 39 组配对（A 端内部 25 组 + 跨家族 14 组）全部可计算。

显著性判定口径（须与 docs/A端实验记录.md §10.2、report/03 §3.9 保持一致）：
  * 主口径 = 39 组比较的 Holm 校正双侧 p 值，alpha = 0.05。
  * CSV 保留原始 p_value 便于核对。检验对象是预测对错，不是 Macro-F1。
  * 默认输出 results/p0，保留旧结果作为历史快照。

输出：
  results/A_bootstrap_ci.csv
  results/A_mcnemar.csv（含 p_value / p_value_holm / significant_raw / significant_holm）
  results/A_significance_summary.json
  results/figures/A_bootstrap_ci_test.png / .svg
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from common import ROOT, classification_metrics, read_json, write_json

sys.path.insert(0, str(ROOT))

SHARED_ROOT = ROOT / "results" / "shared_runs"
RUN_ROOT = ROOT / "results" / "runs"
FIGURE_DIR = ROOT / "results" / "figures"
METRICS = ("macro_f1", "macro_precision", "macro_recall", "accuracy")
ALPHA = 0.05


def add_multiple_testing_columns(rows, alpha=ALPHA):
    """保留原始 p 值，并计算作为主口径的 Holm–Bonferroni 校正结果。

    Holm 逐步法：把 m 个 p 值升序排列，第 k 个（k 从 0 起）乘以 (m-k)，
    与前面已得到的结果取累积最大值，最后截断到 1 以保证单调不减。
    这只是对已有检验结果的后处理，不改变 p_value，也不需要重训任何模型。
    """
    indexed = [(index, row) for index, row in enumerate(rows) if row.get("status") == "ok"]
    order = sorted(indexed, key=lambda item: float(item[1]["p_value"]))
    adjusted = {}
    running = 0.0
    for rank, (index, row) in enumerate(order):
        running = max(running, (len(indexed) - rank) * float(row["p_value"]))
        adjusted[index] = min(1.0, running)
    for index, row in enumerate(rows):
        if index not in adjusted:
            row["p_value_holm"] = ""
            row["significant_raw"] = ""
            row["significant_holm"] = ""
            continue
        p_holm = adjusted[index]
        row["p_value_holm"] = p_holm
        row["significant_raw"] = float(row["p_value"]) < alpha
        row["significant_holm"] = p_holm < alpha
    return rows


def read_confusion(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        for row in reader:
            rows.append([int(value) for value in row[1:]])
    return np.asarray(rows, dtype=np.int64)


def macro_f1_from_confusion(confusion):
    """向量化 Macro-F1；输入可以是 (10,10) 或 (reps,10,10)。"""
    confusion = np.asarray(confusion, dtype=np.float64)
    diagonal = np.diagonal(confusion, axis1=-2, axis2=-1)
    support = confusion.sum(axis=-1)
    predicted = confusion.sum(axis=-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, diagonal / predicted, 0.0)
        recall = np.where(support > 0, diagonal / support, 0.0)
        denominator = precision + recall
        f1 = np.where(denominator > 0, 2 * precision * recall / denominator, 0.0)
    return f1.mean(axis=-1)


def bootstrap_interval(confusion, metric, reps, seed):
    samples, total = bootstrap_samples(confusion, reps, seed)
    return interval_from_samples(samples, metric, total)


def bootstrap_samples(confusion, reps, seed):
    """一次性抽出 reps 个混淆矩阵，供多个指标复用。"""
    counts = confusion.astype(np.float64).ravel()
    total = int(counts.sum())
    probabilities = counts / total
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(total, probabilities, size=reps)
    return draws.reshape(reps, *confusion.shape), total


def interval_from_samples(samples, metric, total):
    if metric == "macro_f1":
        values = macro_f1_from_confusion(samples)
    else:
        diagonal = np.diagonal(samples, axis1=-2, axis2=-1)
        support = samples.sum(axis=-1)
        predicted = samples.sum(axis=-2)
        with np.errstate(divide="ignore", invalid="ignore"):
            precision = np.where(predicted > 0, diagonal / predicted, 0.0)
            recall = np.where(support > 0, diagonal / support, 0.0)
            denominator = precision + recall
            f1 = np.where(denominator > 0, 2 * precision * recall / denominator, 0.0)
            if metric == "macro_precision":
                values = precision.mean(axis=-1)
            elif metric == "macro_recall":
                values = recall.mean(axis=-1)
            elif metric == "accuracy":
                values = diagonal.sum(axis=-1) / total
            else:
                raise ValueError(f"未知指标: {metric}")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def load_shared_runs():
    runs = []
    for directory in sorted(SHARED_ROOT.glob("*/")):
        metrics_path = directory / "metrics.json"
        confusion_path = directory / "confusion_matrix.csv"
        if not metrics_path.exists() or not confusion_path.exists():
            continue
        result = read_json(metrics_path)
        confusion = read_confusion(confusion_path)
        recomputed = float(macro_f1_from_confusion(confusion))
        reported = float(result["metrics"]["macro_f1"])
        if abs(recomputed - reported) > 1e-9:
            raise ValueError(f"{directory.name} 混淆矩阵重算 Macro-F1 与 metrics.json 不一致: "
                             f"{recomputed} vs {reported}")
        runs.append({"run_id": result["metadata"]["run_id"],
                     "model_id": result["metadata"]["model_id"],
                     "split": result["metadata"]["split"],
                     "seed": result["metadata"]["seed"],
                     "confusion": confusion,
                     "metrics": result["metrics"]})
    return runs


def bootstrap_all(runs, reps, seed):
    rows = []
    for run in runs:
        samples, total = bootstrap_samples(run["confusion"], reps, seed)
        for metric in METRICS:
            mean, low, high = interval_from_samples(samples, metric, total)
            rows.append({"split": run["split"], "run_id": run["run_id"],
                         "model_id": run["model_id"], "metric": metric,
                         "point_estimate": run["metrics"][metric],
                         "bootstrap_mean": mean, "ci_low": low, "ci_high": high,
                         "ci_width": high - low, "reps": reps})
        print(f"{run['split']:>4} {run['model_id']:<46} macro_f1="
              f"{run['metrics']['macro_f1']:.6f}", flush=True)
    return rows


def load_scored_predictions(run_id):
    path = RUN_ROOT / run_id / "scored_predictions.csv"
    if not path.exists():
        return None
    correct = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            correct[row["sample_id"]] = row["correct"] == "1"
    return correct


def mcnemar(correct_a, correct_b):
    from scipy.stats import binomtest
    shared = set(correct_a) & set(correct_b)
    if len(shared) != len(correct_a) or len(shared) != len(correct_b):
        raise ValueError("两个运行覆盖的样本集合不同")
    b = sum(1 for sample_id in shared if correct_a[sample_id] and not correct_b[sample_id])
    c = sum(1 for sample_id in shared if not correct_a[sample_id] and correct_b[sample_id])
    n = b + c
    if n == 0:
        return {"n_discordant": 0, "a_correct_b_wrong": 0, "a_wrong_b_correct": 0,
                "statistic": 0.0, "p_value": 1.0, "method": "exact_binomial",
                "delta_accuracy": 0.0}
    test = binomtest(b, n, 0.5, alternative="two-sided")
    statistic = (abs(b - c) - 1) ** 2 / n if n > 0 else 0.0
    return {"n_discordant": n, "a_correct_b_wrong": b, "a_wrong_b_correct": c,
            "statistic": float(statistic), "p_value": float(test.pvalue),
            "method": "exact_binomial", "delta_accuracy": (b - c) / len(shared)}


def build_pairs(run_ids):
    """按“只改变一个因素”的原则构造有意义的配对比较。"""
    available = set(run_ids)
    pairs = []

    def add(a, b, label):
        if a in available and b in available:
            pairs.append((a, b, label))

    models = ("nb", "dt")
    representations = ("count", "tfidf")
    ks = (2000, 5000, 10000, 20000)
    # 1) 表示层：同一模型、同一集合，Count vs TF-IDF（仅基线）
    for model in models:
        add(f"{model}_count_full_default", f"{model}_tfidf_full_default", "count_vs_tfidf")
    # 2) 同一模型内：无筛选 vs 筛选（K=5000）
    for model in models:
        for representation in representations:
            base = f"{model}_{representation}_full"
            add(base, f"{model}_{representation}_frequency_k5000", "none_vs_frequency_k5000")
            add(base, f"{model}_{representation}_chi2_k5000", "none_vs_chi2_k5000")
    # 3) 同一模型、同一 K：词频筛选 vs 卡方筛选
    for model in models:
        for representation in representations:
            for k in ks:
                add(f"{model}_{representation}_frequency_k{k}",
                    f"{model}_{representation}_chi2_k{k}", f"frequency_vs_chi2_k{k}")
    # 4) 拓扑对照：同一筛选方法与表示，NB vs DT
    for representation in representations:
        add(f"nb_{representation}_full", f"dt_{representation}_full", "nb_vs_dt_none")
        for selection in ("frequency", "chi2"):
            add(f"nb_{representation}_{selection}_k5000",
                f"dt_{representation}_{selection}_k5000", f"nb_vs_dt_{selection}_k5000")
    # 5) 扩展筛选方法：同一 K=5000，卡方 vs ANOVA F／文档频率
    for model in models:
        for representation in representations:
            for alternative in ("f_classif", "doc_freq"):
                add(f"{model}_{representation}_chi2_k5000",
                    f"{model}_{representation}_{alternative}_k5000",
                    f"chi2_vs_{alternative}_k5000")
    # 6) 学习曲线：全量 vs 10%／30% 子集
    for model, base in (("nb", "nb_count_chi2_k20000"), ("dt", "dt_count_frequency_k5000")):
        for suffix in ("train10", "train30"):
            add(base, f"{base}_{suffix}", f"full_vs_{suffix}")
    # 7) 跨家族：A 端各模型在验证集上的最优 vs B 端七组（需 B 端逐样本预测）
    cross_family_bases = {"nb": "nb_count_chi2_k20000", "dt": "dt_count_frequency_k5000"}
    b_models = sorted(model for model in available
                      if model.startswith(("textcnn_", "bilstm_", "qwen")))
    for family, base in cross_family_bases.items():
        for b_model in b_models:
            add(base, b_model, f"cross_family_{family}_best")
    return pairs


def mcnemar_all(runs, split):
    selected = [run for run in runs if run["split"] == split]
    model_to_run = {run["model_id"]: run["run_id"] for run in selected}
    run_to_model = {run["run_id"]: run["model_id"] for run in selected}
    cache = {run_id: load_scored_predictions(run_id) for run_id in model_to_run.values()}
    missing = [run_id for run_id, value in cache.items() if value is None]
    pairs = build_pairs(set(model_to_run))
    rows = []
    for model_a, model_b, label in pairs:
        run_a = model_to_run[model_a]
        run_b = model_to_run[model_b]
        if cache.get(run_a) is None or cache.get(run_b) is None:
            rows.append({"split": split, "model_a": model_a, "model_b": model_b,
                         "comparison": label, "status": "no_per_sample_predictions"})
            continue
        result = mcnemar(cache[run_a], cache[run_b])
        rows.append({"split": split, "model_a": model_a, "model_b": model_b,
                     "comparison": label, "status": "ok", **result})
    return rows, len(missing)


def plot_intervals(rows, split, path_png, path_svg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # 中文字体：优先用系统里存在的 Microsoft YaHei / SimHei，找不到就退回默认字体。
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"):
        if any(name.lower() in font.name.lower() for font in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False

    selected = [row for row in rows if row["split"] == split and row["metric"] == "macro_f1"]
    selected.sort(key=lambda row: row["point_estimate"])
    labels = [row["model_id"] for row in selected]
    values = np.array([row["point_estimate"] for row in selected]) * 100
    low = (values - np.array([row["ci_low"] for row in selected]) * 100)
    high = (np.array([row["ci_high"] for row in selected]) * 100 - values)

    fig, ax = plt.subplots(figsize=(8.6, 0.3 * len(selected) + 1.8))
    positions = np.arange(len(selected))
    ax.errorbar(values, positions, xerr=[low, high], fmt="o", color="#1f4e79",
                ecolor="#1f4e79", elinewidth=1.2, capsize=2.5, markersize=4)
    for index, (value, row) in enumerate(zip(values, selected)):
        ax.text(value, index - 0.32, f"{value:.2f}", fontsize=6, ha="center", va="bottom")
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel("Macro-F1 (%)，误差棒为 Bootstrap 95% 置信区间")
    ax.set_title(f"{split} 集合 Macro-F1 点估计与置信区间（{selected[0]['reps'] if selected else 0} 次重抽样）",
                 fontsize=10)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    figure_dir = Path(path_png).parent
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_png, dpi=200)
    fig.savefig(path_svg)
    plt.close(fig)


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Bootstrap 置信区间与 McNemar 配对检验")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="test")
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "p0")
    arguments = parser.parse_args()

    runs = [run for run in load_shared_runs() if run["seed"] == arguments.training_seed]
    if not runs:
        raise SystemExit("results/shared_runs 中没有可用的 metrics.json")
    print(f"载入 {len(runs)} 次正式运行", flush=True)

    output = arguments.output_dir
    output.mkdir(parents=True, exist_ok=True)
    bootstrap_rows = bootstrap_all(runs, arguments.reps, arguments.seed)
    write_csv(output / "A_bootstrap_ci.csv", bootstrap_rows)

    mcnemar_rows, missing = mcnemar_all(runs, arguments.split)
    mcnemar_rows = add_multiple_testing_columns(mcnemar_rows, ALPHA)
    write_csv(output / "A_mcnemar.csv", mcnemar_rows)
    print(f"McNemar：{len(mcnemar_rows)} 个配对，其中 {missing} 个运行缺少逐样本预测", flush=True)

    try:
        plot_intervals(bootstrap_rows, arguments.split,
                       output / "A_bootstrap_ci_test.png",
                       output / "A_bootstrap_ci_test.svg")
        print("已输出置信区间图", flush=True)
    except Exception as error:  # 绘图失败不影响数值结果
        print(f"绘图失败: {error}", flush=True)

    flipped = [
        {"comparison": row["comparison"], "model_a": row["model_a"],
         "model_b": row["model_b"], "p_value": float(row["p_value"]),
         "p_value_holm": row["p_value_holm"]}
        for row in mcnemar_rows
        if row.get("significant_raw") is True and row.get("significant_holm") is False
    ]
    summary = {
        "runs": len(runs),
        "bootstrap_reps": arguments.reps,
        "bootstrap_seed": arguments.seed,
        "split_for_interval_plot": arguments.split,
        "runs_without_per_sample_predictions": missing,
        "mcnemar_pairs": len(mcnemar_rows),
        "mcnemar_pairs_computed": sum(1 for row in mcnemar_rows if row.get("status") == "ok"),
        "cross_family_pairs": sum(1 for row in mcnemar_rows
                                  if str(row.get("comparison", "")).startswith("cross_family")),
        "alpha": ALPHA,
        "training_seed": arguments.training_seed,
        "p_value_convention": "holm_corrected_two_sided_primary",
        "multiple_testing_correction": "holm_bonferroni_step_down_primary",
        "significant_raw": sum(1 for row in mcnemar_rows if row.get("significant_raw") is True),
        "significant_holm": sum(1 for row in mcnemar_rows if row.get("significant_holm") is True),
        "flipped_by_holm": flipped,
        "note": ("主口径为 39 组检验的 Holm 校正双侧 p 值，alpha=0.05。"
                 "保留原始 p_value，flipped_by_holm 列出校正后不再显著的项。"
                 "跨家族配对检验使用 B 端交接的测试集 scored_predictions.csv（已由 "
                 "scripts/import_b_predictions.py 核对 SHA256、样本覆盖与重算指标）。"
                 "McNemar 检验的是逐样本对错差异，不直接检验 Macro-F1，也不能评估训练种子方差。"),
    }
    write_json(output / "A_significance_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
