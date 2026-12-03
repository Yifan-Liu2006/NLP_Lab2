"""A 端结果分析：特征数量曲线、学习曲线、筛选方法对照、选择稳定性、效率与可解释性。

只读取已产生的正式产物（registry、statistical_runs、shared_runs、feature_selection），
不重新训练模型，保证报告里的每个数字都能追溯到一次具体运行。

输出：
  results/A_feature_selection_curve.csv
  results/A_learning_curve.csv
  results/A_selection_methods.csv
  results/A_selection_stability.csv
  results/A_efficiency.csv
  results/A_top_features.csv
  results/A_confusion_top_pairs.csv
  results/figures/A_feature_count_curve.png / .svg
  results/figures/A_learning_curve.png / .svg
  results/figures/A_selection_methods.png / .svg
  results/figures/A_confusion_matrices.png / .svg
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from common import ROOT, read_json, write_json

REGISTRY = ROOT / "results" / "experiment_registry_A.csv"
STATE = ROOT / "configs" / "statistical" / "matrix_state.json"
RECORD_DIR = ROOT / "results" / "statistical_runs"
SHARED_ROOT = ROOT / "results" / "shared_runs"
SELECTION_DIR = ROOT / "results" / "feature_selection"
FIGURE_DIR = ROOT / "results" / "figures"
LABELS = ["体育", "娱乐", "家居", "房产", "教育", "时尚", "时政", "游戏", "科技", "财经"]
MODEL_NAME = {"nb": "朴素贝叶斯", "dt": "决策树"}
COLORS = {"nb": "#1f4e79", "dt": "#c0504d"}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows, fields=None):
    if not rows:
        print(f"跳过空的输出: {path}")
        return
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
                 "DengXian", "SimSun"):
        if any(name.lower() in font.name.lower() for font in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def save(fig, stem):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=200)
    fig.savefig(FIGURE_DIR / f"{stem}.svg")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"图已输出: results/figures/{stem}.png")


def curve_rows(registry, representation):
    rows = []
    for row in registry:
        if row["representation"] != representation:
            continue
        if abs(float(row["training_fraction"]) - 1.0) > 1e-9:
            continue  # 学习曲线点单独分析，不进入特征数量曲线
        model = "nb" if "MultinomialNB" in row["model"] else "dt"
        rows.append({"model": model, "selection": row["feature_selection"],
                     "feature_count": row["feature_count"], "actual_features": "",
                     "val_macro_f1": row["val_macro_f1"], "test_macro_f1": row["test_macro_f1"],
                     "config": row["config"]})
    # 补齐实际特征数量与拟合耗时
    for row in rows:
        record_path = RECORD_DIR / f"{Path(row['config']).stem}.json"
        if record_path.exists():
            record = read_json(record_path)
            row["actual_features"] = record["selection"]["actual_feature_count"]
            row["fit_seconds"] = round(record["timings"]["fit_seconds"], 3)
            row["model_bytes"] = record["model_bytes"]
    return rows


def feature_curve(rows, representation, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for column, model in enumerate(("nb", "dt")):
        axis = axes[column]
        subset = [row for row in rows if row["model"] == model]
        for selection, marker in (("frequency", "o"), ("chi2", "s")):
            points = sorted([row for row in subset if row["selection"] == selection],
                            key=lambda row: int(row["feature_count"]))
            if not points:
                continue
            xs = [int(row["feature_count"]) for row in points]
            ys = [float(row["val_macro_f1"]) * 100 for row in points]
            axis.plot(xs, ys, marker=marker, label=("词频 top-K" if selection == "frequency" else "卡方 top-K"),
                      color=COLORS[model], linestyle="-" if selection == "frequency" else "--")
        baseline = [row for row in subset
                    if row["selection"] == "none"
                    and Path(row["config"]).stem == f"{model}_{representation}_full"]
        if not baseline:
            baseline = [row for row in subset if row["selection"] == "none"]
        if baseline:
            value = float(baseline[0]["val_macro_f1"]) * 100
            axis.axhline(value, color="grey", linestyle=":",
                         label=f"无筛选（{baseline[0]['actual_features']} 维，冻结超参数）")
        axis.set_xscale("log")
        axis.set_xlabel("保留特征数量 K")
        axis.set_ylabel("验证集 Macro-F1 (%)")
        axis.set_title(f"{MODEL_NAME[model]}（{representation}）")
        axis.grid(linestyle=":", alpha=0.5)
        axis.legend(fontsize=8)
    save(fig, f"A_feature_count_curve_{representation}")


def learning_curve(rows, plt):
    fig, axis = plt.subplots(figsize=(6.4, 4.0))
    for model in ("nb", "dt"):
        points = sorted([row for row in rows if row["model"] == model],
                        key=lambda row: int(row["training_samples"]))
        if not points:
            continue
        xs = [int(row["training_samples"]) for row in points]
        ys = [float(row["val_macro_f1"]) * 100 for row in points]
        axis.plot(xs, ys, marker="o", color=COLORS[model],
                  label=f"{MODEL_NAME[model]}（{points[0]['config_label']}）")
        for x, y in zip(xs, ys):
            axis.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 6),
                          fontsize=7, ha="center")
    axis.set_xscale("log")
    axis.set_xlabel("训练样本数（固定 10%／30%／100% 分层子集）")
    axis.set_ylabel("验证集 Macro-F1 (%)")
    axis.set_title("训练规模学习曲线")
    axis.grid(linestyle=":", alpha=0.5)
    axis.legend(fontsize=8)
    save(fig, "A_learning_curve")


def selection_methods_chart(rows, plt):
    fig, axis = plt.subplots(figsize=(7.2, 4.0))
    methods = ["none", "frequency", "chi2", "f_classif", "doc_freq"]
    method_name = {"none": "无筛选", "frequency": "词频", "chi2": "卡方",
                   "f_classif": "ANOVA F", "doc_freq": "文档频率"}
    width = 0.36
    positions = np.arange(len(methods))
    for offset, model in ((-width / 2, "nb"), (width / 2, "dt")):
        values = []
        for method in methods:
            match = [row for row in rows if row["model"] == model and row["selection"] == method]
            values.append(float(match[0]["val_macro_f1"]) * 100 if match else np.nan)
        axis.bar(positions + offset, values, width, color=COLORS[model],
                 label=MODEL_NAME[model])
        for x, y in zip(positions + offset, values):
            if not np.isnan(y):
                axis.text(x, y + 0.15, f"{y:.2f}", ha="center", fontsize=7)
    axis.set_xticks(positions)
    axis.set_xticklabels([method_name[method] for method in methods])
    axis.set_ylabel("验证集 Macro-F1 (%)")
    axis.set_title("同一 K=5000 下的特征筛选方法对照")
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    axis.legend(fontsize=8)
    save(fig, "A_selection_methods")


def confusion_panels(best_ids, plt):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    for column, (model, run_id) in enumerate(best_ids.items()):
        path = SHARED_ROOT / run_id / "confusion_matrix.csv"
        if not path.exists():
            continue
        matrix = []
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            next(reader)
            for row in reader:
                matrix.append([int(value) for value in row[1:]])
        matrix = np.asarray(matrix)
        axis = axes[column]
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(range(10))
        axis.set_yticks(range(10))
        axis.set_xticklabels(LABELS, fontsize=7, rotation=45, ha="right")
        axis.set_yticklabels(LABELS, fontsize=7)
        axis.set_xlabel("预测类别")
        axis.set_ylabel("真实类别")
        axis.set_title(f"{MODEL_NAME[model]}（test Macro-F1="
                       f"{np.trace(matrix) / matrix.sum() * 100:.2f}% 准确率）")
        for i in range(10):
            for j in range(10):
                if matrix[i, j]:
                    axis.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=6,
                              color="white" if matrix[i, j] > matrix.max() * 0.4 else "black")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    save(fig, "A_confusion_matrices")


def confusion_pairs(best_ids, top_n=8):
    rows = []
    for model, run_id in best_ids.items():
        path = SHARED_ROOT / run_id / "confusion_matrix.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            next(reader)
            matrix = np.asarray([[int(value) for value in row[1:]] for row in reader])
        pairs = [(int(matrix[i, j]), i, j) for i in range(10) for j in range(10) if i != j]
        pairs.sort(reverse=True)
        for count, i, j in pairs[:top_n]:
            rows.append({"model": model, "run_id": run_id, "true_label": LABELS[i],
                         "pred_label": LABELS[j], "count": count})
    return rows


def selection_stability():
    """同一模型下不同筛选方法、不同训练子集所选特征集合的 Jaccard 重合度。"""
    rows = []
    if not SELECTION_DIR.exists():
        return rows
    files = {path.stem: read_json(path) for path in sorted(SELECTION_DIR.glob("*.json"))}
    for model in ("nb", "dt"):
        def terms(model_id):
            payload = files.get(model_id)
            return set(payload["terms"]) if payload else None
        base = {name: terms(name) for name in files if name.startswith(f"{model}_")}
        names = [name for name in base if base[name]]
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                a, b = base[first], base[second]
                if not a or not b:
                    continue
                intersection = len(a & b)
                union = len(a | b)
                rows.append({"model": model, "model_a": first, "model_b": second,
                             "size_a": len(a), "size_b": len(b), "shared": intersection,
                             "jaccard": round(intersection / union, 6)})
    return rows


def efficiency(registry, plt=None):
    rows = []
    for row in registry:
        record_path = RECORD_DIR / f"{Path(row['config']).stem}.json"
        if not record_path.exists():
            continue
        record = read_json(record_path)
        val_seconds = record["timings"].get("predict_val_seconds")
        test_seconds = record["timings"].get("predict_test_seconds")
        rows.append({
            "model_id": row["config"].split("/")[-1].replace(".json", ""),
            "model": "朴素贝叶斯" if "MultinomialNB" in row["model"] else "决策树",
            "representation": row["representation"],
            "feature_selection": row["feature_selection"],
            "feature_count": row["feature_count"],
            "actual_features": record["selection"]["actual_feature_count"],
            "training_samples": record["training_samples"],
            "fit_seconds": round(record["timings"]["fit_seconds"], 3),
            "predict_ms_per_1000_val": round(val_seconds / 4970 * 1000 * 1000, 2) if val_seconds else "",
            "predict_ms_per_1000_test": round(test_seconds / 9952 * 1000 * 1000, 2) if test_seconds else "",
            "model_kib": round(record["model_bytes"] / 1024, 1),
            "val_macro_f1": row["val_macro_f1"],
            "test_macro_f1": row["test_macro_f1"],
        })
    # 与 B 端已发布记录并列：训练耗时来自 docs/实验日志.md，来源标注清楚。
    rows.extend([
        {"model_id": "textcnn_random_d300_l512", "model": "TextCNN", "representation": "词向量",
         "feature_selection": "none", "feature_count": "", "actual_features": 300,
         "training_samples": 49638, "fit_seconds": 162.24, "predict_ms_per_1000_val": "",
         "predict_ms_per_1000_test": "", "model_kib": round(61866121 / 1024, 1),
         "val_macro_f1": "0.957834", "test_macro_f1": "",
         "source": "B 端实验日志（训练总耗时、best.pt 大小）"},
        {"model_id": "bilstm_random_d300_l512", "model": "BiLSTM", "representation": "词向量",
         "feature_selection": "none", "feature_count": "", "actual_features": 300,
         "training_samples": 49638, "fit_seconds": 547.99, "predict_ms_per_1000_val": "",
         "predict_ms_per_1000_test": "", "model_kib": "",
         "val_macro_f1": "0.957102", "test_macro_f1": "",
         "source": "B 端实验日志（训练总耗时）"},
        {"model_id": "qwen25_05b_instruct_lora_r8_l512", "model": "Qwen2.5-0.5B LoRA",
         "representation": "原生 tokenizer", "feature_selection": "none", "feature_count": "",
         "actual_features": "", "training_samples": 49638, "fit_seconds": 179.00 * 60,
         "predict_ms_per_1000_val": "", "predict_ms_per_1000_test": "", "model_kib": "",
         "val_macro_f1": "0.982750", "test_macro_f1": "",
         "source": "B 端实验日志（179.00 分钟训练）"},
    ])
    return rows


def top_features():
    rows = []
    for model in ("nb", "dt"):
        record_path = RECORD_DIR / f"{model}_count_full.json"
        if not record_path.exists():
            continue
        importance = read_json(record_path)["importance"]
        if model == "nb":
            for label_id, terms in importance["per_class_top_terms"].items():
                for rank, term in enumerate(terms, 1):
                    rows.append({"model": "nb", "group": LABELS[int(label_id)], "rank": rank,
                                 "term": term, "value": ""})
        else:
            rows.append({"model": "dt", "group": "overall", "rank": 0,
                         "term": "", "value": f"depth={importance['depth']}, "
                                              f"leaves={importance['leaves']}, "
                                              f"nonzero={importance['nonzero_importance_features']}"})
            for rank, item in enumerate(importance["top_features"], 1):
                rows.append({"model": "dt", "group": "overall", "rank": rank,
                             "term": item["term"], "value": round(item["importance"], 6)})
    return rows


def main():
    registry = read_csv(REGISTRY)
    state = read_json(STATE) if STATE.exists() else {}
    representation = state.get("representation", "count")
    plt = setup_matplotlib()

    curve = curve_rows(registry, representation)
    write_csv(ROOT / "results" / "A_feature_selection_curve.csv", curve)
    feature_curve(curve, representation, plt)

    # 学习曲线：从 registry 直接取 10%／30% 子集运行，并补上 100% 的最优配置
    learning = []
    for model, prefix in (("nb", "MultinomialNB"), ("dt", "DecisionTree")):
        subset_rows = [row for row in registry if row["model"].startswith(prefix)
                       and ("train10" in row["config"] or "train30" in row["config"])]
        for row in subset_rows:
            record = read_json(RECORD_DIR / f"{Path(row['config']).stem}.json")
            learning.append({"model": model, "config_label": "最优筛选配置",
                             "config": Path(row["config"]).stem,
                             "fraction": record["training_fraction"],
                             "training_samples": record["training_samples"],
                             "candidate_features": record["candidate_features"],
                             "actual_features": record["selection"]["actual_feature_count"],
                             "val_macro_f1": row["val_macro_f1"]})
        formal = [row for row in registry if row["model"].startswith(prefix) and row["val_macro_f1"]
                  and "train10" not in row["config"] and "train30" not in row["config"]]
        if formal:
            base = max(formal, key=lambda row: float(row["val_macro_f1"]))
            record = read_json(RECORD_DIR / f"{Path(base['config']).stem}.json")
            learning.append({"model": model, "config_label": "最优筛选配置",
                             "config": Path(base["config"]).stem, "fraction": 1.0,
                             "training_samples": record["training_samples"],
                             "candidate_features": record["candidate_features"],
                             "actual_features": record["selection"]["actual_feature_count"],
                             "val_macro_f1": base["val_macro_f1"]})
    write_csv(ROOT / "results" / "A_learning_curve.csv", learning)
    if learning:
        learning_curve(learning, plt)

    # 筛选方法对照（K=5000，含扩展方法）
    methods = []
    for model in ("nb", "dt"):
        for row in curve:
            if row["model"] != model:
                continue
            if row["selection"] == "none" or int(row["feature_count"] or 0) != 5000:
                continue
            methods.append(row)
    write_csv(ROOT / "results" / "A_selection_methods.csv", methods)
    if methods:
        selection_methods_chart(methods, plt)

    stability = selection_stability()
    write_csv(ROOT / "results" / "A_selection_stability.csv", stability)

    effic = efficiency(registry)
    write_csv(ROOT / "results" / "A_efficiency.csv", effic)

    write_csv(ROOT / "results" / "A_top_features.csv", top_features())

    # 最优配置：各模型 test Macro-F1 最高者
    best_ids = {}
    for model, prefix in (("nb", "MultinomialNB"), ("dt", "DecisionTree")):
        # 选模只用验证集 Macro-F1；测试集指标只用于展示，不参与任何选择。
        pool = [row for row in registry
                if row["model"].startswith(prefix) and row["val_macro_f1"]
                and "train10" not in row["config"] and "train30" not in row["config"]]
        if pool:
            best = max(pool, key=lambda row: float(row["val_macro_f1"]))
            model_id = Path(best["config"]).stem
            best_ids[model] = f"{model_id}_s42_test"
    if len(best_ids) == 2:
        confusion_panels(best_ids, plt)
        write_csv(ROOT / "results" / "A_confusion_top_pairs.csv", confusion_pairs(best_ids))

    summary = {"representation": representation,
               "best_configs": best_ids,
               "curve_points": len(curve),
               "learning_points": len(learning),
               "stability_pairs": len(stability)}
    write_json(ROOT / "results" / "A_analysis_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()