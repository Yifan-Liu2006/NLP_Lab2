import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

from aggregate_a9 import validate_evaluation
from common import ROOT, canonical_sha256, classification_metrics, file_sha256, read_json, read_rows, write_json


OUTPUT = ROOT / "results/p1_B"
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


def verify_run(condition, model_id, seed, truth, expected_identity):
    run_id = f"{model_id}_s{seed}"
    output = ROOT / "artifacts/neural" / run_id
    training = read_json(output / "training.json")
    test = read_json(output / "test_evaluation.json")
    config = read_json(output / "config.json")
    if training["status"] != "completed" or test["status"] != "completed":
        raise ValueError(f"Incomplete run: {run_id}")
    if training["seed"] != seed or test["seed"] != seed or config["model_id"] != model_id:
        raise ValueError(f"Run identity mismatch: {run_id}")
    for key in ("checkpoint_sha256", "config_sha256", "data_version", "best_epoch"):
        if test[key] != training[key]:
            raise ValueError(f"Training/test mismatch: {run_id}: {key}")
    if canonical_sha256(config) != training["config_sha256"] or file_sha256(output / "best.pt") != training["checkpoint_sha256"]:
        raise ValueError(f"Configuration/checkpoint checksum mismatch: {run_id}")
    for relative, digest in training["source_sha256"].items():
        if file_sha256(output / "source" / relative) != digest:
            raise ValueError(f"Source snapshot mismatch: {run_id}: {relative}")
    if file_sha256(ROOT / "scripts/test_neural.py") != test["inference_script_sha256"]:
        raise ValueError(f"Inference implementation changed: {run_id}")
    history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines() if line.strip()]
    selected = max(history, key=lambda row: row["val_macro_f1"])
    if selected["epoch"] != training["best_epoch"] or selected["val_macro_f1"] != training["best_validation_macro_f1"] or len(history) != training["epochs_completed"]:
        raise ValueError(f"Validation checkpoint selection mismatch: {run_id}")
    if len(history) < config["hyperparameters"]["max_epochs"] and len(history) - selected["epoch"] != config["hyperparameters"]["patience"]:
        raise ValueError(f"Early stopping mismatch: {run_id}")
    rows = []
    for split in ("val", "test"):
        result_root = ROOT / "results/runs" / f"{run_id}_{split}"
        result_path = result_root / "metrics.json"
        evaluation = read_json(result_path)
        validate_evaluation(result_path, evaluation)
        metadata, metrics = evaluation["metadata"], evaluation["metrics"]
        if (metadata["seed"], metadata["split"], metadata["model_id"], metadata["config_sha256"], metadata["data_version"], metadata["evaluator_sha256"]) != (
            seed, split, model_id, training["config_sha256"], expected_identity["data_version"], expected_identity["evaluator_sha256"]
        ):
            raise ValueError(f"Public evaluation identity mismatch: {run_id}/{split}")
        for name in ("metrics.json", "per_class.csv", "confusion_matrix.csv"):
            if file_sha256(result_root / name) != file_sha256(ROOT / "results/shared_runs" / f"{run_id}_{split}" / name):
                raise ValueError(f"Shared copy differs: {run_id}/{split}/{name}")
        prediction = ROOT / "results/predictions" / run_id / f"{split}.csv"
        if file_sha256(prediction) != metadata["prediction_sha256"]:
            raise ValueError(f"Prediction checksum mismatch: {run_id}/{split}")
        if split == "test" and test["prediction_sha256"] != metadata["prediction_sha256"]:
            raise ValueError("Test record prediction mismatch")
        if split == "val" and not math.isclose(metrics["macro_f1"], selected["val_macro_f1"], abs_tol=1e-12):
            raise ValueError("Reloaded best validation does not match selected epoch")
        with prediction.open(encoding="utf-8-sig", newline="") as source:
            guesses = list(csv.DictReader(source))
        with (result_root / "scored_predictions.csv").open(encoding="utf-8-sig", newline="") as source:
            scored = list(csv.DictReader(source))
        guess_map = {row["sample_id"]: int(row["pred_label_id"]) for row in guesses}
        scored_map = {row["sample_id"]: row for row in scored}
        samples = truth[split]
        if len(guesses) != len(samples) or len(scored) != len(samples) or set(guess_map) != set(samples) or set(scored_map) != set(samples):
            raise ValueError(f"Missing or duplicated sample IDs: {run_id}/{split}")
        for sample_id, row in samples.items():
            expected = (row["label_id"], guess_map[sample_id], int(row["label_id"] == guess_map[sample_id]), row["char_length"])
            if tuple(int(scored_map[sample_id][key]) for key in ("true_label_id", "pred_label_id", "correct", "char_length")) != expected:
                raise ValueError(f"Scored labels differ: {run_id}/{split}/{sample_id}")
        computed = classification_metrics([row["label_id"] for row in samples.values()], [guess_map[sample_id] for sample_id in samples], 10)
        for name in (*METRICS, "confusion_matrix"):
            matches = computed[name] == metrics[name] if name == "confusion_matrix" else math.isclose(computed[name], metrics[name], rel_tol=0, abs_tol=1e-12)
            if not matches:
                raise ValueError(f"Recomputed metric mismatch: {run_id}/{split}/{name}")
        rows.append({"condition": condition, "model_id": model_id, "run_id": run_id, "seed": seed,
                     "split": split, **{name: metrics[name] for name in METRICS},
                     "best_epoch": selected["epoch"], "epochs_completed": len(history),
                     "prediction_sha256": metadata["prediction_sha256"], "scored_prediction_sha256": file_sha256(result_root / "scored_predictions.csv")})
    audit = {"condition": condition, "run_id": run_id, "seed": seed, "best_epoch": selected["epoch"],
             "epochs_completed": len(history), "stop_reason": "maximum_epochs" if len(history) == config["hyperparameters"]["max_epochs"] else "early_stopping",
             "training_seconds": training["total_seconds"], "test_seconds": test["total_seconds"],
             "parameter_count": training["parameter_count"], "peak_gpu_memory_bytes": training.get("peak_gpu_memory_bytes"),
             "gpu_name": training.get("gpu_name"), "torch_version": training["torch_version"],
             "checkpoint_sha256": training["checkpoint_sha256"], "status": "passed"}
    return rows, audit, history


def plot_results(summary, rows, histories):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plot

    colors = {"random": "#327a9b", "original": "#b57959", "scaled": "#50835b"}
    figure, axis = plot.subplots(figsize=(8, 4.5), layout="constrained")
    for index, condition in enumerate(CONDITIONS):
        group = next(row for row in summary if row["condition"] == condition and row["split"] == "test")
        mean, std = group["macro_f1_mean"] * 100, group["macro_f1_std"] * 100
        axis.bar(index, mean, yerr=std, color=colors[condition], width=.6, capsize=4, alpha=.8)
        points = [row["macro_f1"] * 100 for row in rows if row["condition"] == condition and row["split"] == "test"]
        axis.scatter(index + np.array([-.12, 0, .12]), points, facecolors="white", edgecolors="black", s=36, zorder=4)
        axis.text(index, 93.6, f"{mean:.3f} +/- {std:.3f}", ha="center", fontsize=10)
    axis.set(xticks=range(3), xticklabels=["Random", "Original fastText", "Scale-matched fastText"],
             ylabel="Test Macro-F1 (%)", ylim=(93.3, 97.5), title="TextCNN, trainable embeddings: mean and sample SD (n=3)")
    axis.grid(axis="y", alpha=.2)
    for suffix in ("png", "svg"):
        figure.savefig(OUTPUT / f"three_condition_comparison.{suffix}", dpi=180)
    plot.close(figure)
    figure, axes = plot.subplots(2, 3, figsize=(13, 7), layout="constrained", sharex="col")
    for column, seed in enumerate((42, 2026, 3407)):
        for condition in CONDITIONS:
            history = histories[(condition, seed)]
            epochs = [row["epoch"] for row in history]
            axes[0, column].plot(epochs, [row["val_macro_f1"] * 100 for row in history], marker="o", markersize=3, color=colors[condition], label=condition)
            axes[1, column].plot(epochs, [row["val_loss"] for row in history], marker="o", markersize=3, color=colors[condition])
            best = max(history, key=lambda row: row["val_macro_f1"])
            axes[0, column].scatter(best["epoch"], best["val_macro_f1"] * 100, marker="*", s=120, color=colors[condition], zorder=5)
        axes[0, column].set(title=f"Seed {seed}", ylabel="Validation Macro-F1 (%)")
        axes[1, column].set(xlabel="Epoch", ylabel="Validation cross-entropy")
        axes[0, column].legend(fontsize=8)
        for axis in axes[:, column]:
            axis.grid(alpha=.2)
    for suffix in ("png", "svg"):
        figure.savefig(OUTPUT / f"validation_curves.{suffix}", dpi=180)
    plot.close(figure)


def analyze():
    plan = read_json(OUTPUT / "plan.json")
    controls = read_json(OUTPUT / "final_controls.json")
    if controls["status"] != "passed":
        raise ValueError("Final control verification is required")
    manifest = read_json(ROOT / "data/processed/manifest.json")
    truth = {}
    for split in ("val", "test"):
        path = ROOT / "data/processed" / f"{split}.jsonl"
        if file_sha256(path) != manifest["artifacts_sha256"][f"{split}.jsonl"]:
            raise ValueError("Public data changed")
        truth[split] = {row["sample_id"]: row for row in read_rows(path)}
    evaluator = read_json(ROOT / "results/shared_runs" / f"{plan['runs'][0]}_val/metrics.json")["metadata"]["evaluator_sha256"]
    for name, digest in evaluator.items():
        if file_sha256(ROOT / "scripts" / name) != digest:
            raise ValueError("Public evaluator changed")
    rows, audits, histories = [], [], {}
    for condition, model in CONDITIONS.items():
        for seed in plan["seeds"]:
            values, audit, history = verify_run(condition, model, seed, truth, {"data_version": plan["data_version"], "evaluator_sha256": evaluator})
            rows.extend(values)
            audits.append(audit)
            histories[condition, seed] = history
    summary, differences = [], []
    for split in ("val", "test"):
        for condition in CONDITIONS:
            selected = [row for row in rows if row["split"] == split and row["condition"] == condition]
            group = {"condition": condition, "split": split, "n": len(selected), "seeds": "42;2026;3407"}
            for metric in METRICS:
                group[metric + "_mean"] = statistics.mean(row[metric] for row in selected)
                group[metric + "_std"] = statistics.stdev(row[metric] for row in selected)
            summary.append(group)
        for baseline in ("original", "random"):
            for seed in plan["seeds"]:
                selected = {row["condition"]: row for row in rows if row["split"] == split and row["seed"] == seed}
                differences.append({"comparison": f"scaled_minus_{baseline}", "split": split, "seed": seed,
                                    "delta_macro_f1_pp": (selected["scaled"]["macro_f1"] - selected[baseline]["macro_f1"]) * 100})
    difference_summary = []
    for split in ("val", "test"):
        for baseline in ("original", "random"):
            values = [row["delta_macro_f1_pp"] for row in differences if row["split"] == split and row["comparison"] == f"scaled_minus_{baseline}"]
            difference_summary.append({"comparison": f"scaled_minus_{baseline}", "split": split, "n": 3,
                                       "mean_delta_pp": statistics.mean(values), "sample_std_delta_pp": statistics.stdev(values)})
    write_csv(OUTPUT / "seed_metrics.csv", rows)
    write_csv(OUTPUT / "summary.csv", summary)
    write_csv(OUTPUT / "seed_differences.csv", differences)
    write_csv(OUTPUT / "difference_summary.csv", difference_summary)
    write_csv(OUTPUT / "training_audit.csv", audits)
    plot_results(summary, rows, histories)
    render_report(summary, differences, difference_summary, audits)
    write_json(OUTPUT / "checks.json", {
        "status": "passed", "runs_checked": 9, "evaluations_checked": 18,
        "raw_and_scored_prediction_pairs_checked": 18, "validation_samples_per_run": 4970, "test_samples_per_run": 9952,
        "data_version": plan["data_version"], "evaluator_sha256": evaluator, "sample_std_ddof": 1,
        "controls_sha256": file_sha256(OUTPUT / "final_controls.json"),
        "analysis_sha256": file_sha256(Path(__file__)), "plan_sha256": file_sha256(OUTPUT / "plan.json"),
        "new_training_status": "3 completed", "new_test_status": "3 completed", "inference_rerun": False,
    })
    print(json.dumps({"status": "passed", "test_summary": [row for row in summary if row["split"] == "test"],
                      "test_differences": [row for row in difference_summary if row["split"] == "test"]}, ensure_ascii=True, indent=2))


def render_report(summary, differences, difference_summary, audits):
    scaling = read_json(OUTPUT / "scale_controls.json")["scaling"]
    lines = ["# P1-B：TextCNN 词向量初始化尺度实验结果", "",
             "本轮完成 B5–B8 的核心任务：复用随机/原始 fastText 的三种子结果，新增尺度匹配 fastText 三次训练与独立测试。固定原 P0 配置，不改变四页 P0 报告。测试集已在历史分析中查看，本轮为后续机制拓展。", "",
             "## 一、缩放与控制", "",
             f"对训练词表中已覆盖的 {scaling['covered_rows']:,} 行统一乘以正系数 **{scaling['factor']:.12f}**，"
             f"平均 L2 范数从 **{scaling['covered_mean_norm_before']:.6f}** 变为 **{scaling['covered_mean_norm_after']:.6f}**。"
             "目标取 seed=42 随机 TextCNN 训练前 embedding 在相同覆盖词集合上的平均范数，不读取验证/测试成绩选择系数。", "",
             "覆盖词集合不变；OOV/UNK 原始元素保持不变、PAD 为零；不是逐词归一化。三个种子原始/缩放条件的非 embedding 初始摘要与可训练参数量一致；原始与缩放矩阵方向保留至浮点误差。输入、结构、超参数、早停规则保持一致。", "",
             "已从相同种子和未改变的 DataLoader 代码重建全部 12 个预算轮次的排列并核对一致；这属于确定性重建，历史训练未逐轮保存实际排列。实际训练轮数可能因早停不同而不同。", "",
             "## 二、三条件结果", "", "均值和样本标准差均在三个训练种子上计算（ddof=1）。均值单位为 %，标准差为百分点；每次验证 4,970 条、测试 9,952 条。", "",
             "| 集合 | 条件 | Macro-P | Macro-R | Macro-F1 | Accuracy |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary:
        values = [f"{row[key + '_mean'] * 100:.4f} ± {row[key + '_std'] * 100:.4f}" for key in METRICS[:4]]
        lines.append(f"| {row['split']} | {NAMES[row['condition']]} | " + " | ".join(values) + " |")
    lines.extend(["", "![三条件测试结果](../results/p1_B/three_condition_comparison.png)", "",
                  "## 三、逐种子差值", "", "差值固定为尺度匹配减对照，单位为百分点；不报告显著性或等价结论。", "",
                  "| 集合 | 比较 | seed=42 | seed=2026 | seed=3407 | 均值 | 样本标准差 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in difference_summary:
        selected = [item["delta_macro_f1_pp"] for item in differences if item["split"] == row["split"] and item["comparison"] == row["comparison"]]
        lines.append(f"| {row['split']} | {row['comparison']} | " + " | ".join(f"{value:+.4f}" for value in selected)
                     + f" | {row['mean_delta_pp']:+.4f} | {row['sample_std_delta_pp']:.4f} |")
    lines.extend(["", "## 四、收敛与成本", "", "| 条件 | 种子 | 最佳/实际轮次 | 停止原因 | 训练入口耗时(s) | 峰值分配显存(MiB) |",
                  "| --- | ---: | ---: | --- | ---: | ---: |"])
    for row in audits:
        lines.append(f"| {NAMES[row['condition']]} | {row['seed']} | {row['best_epoch']}/{row['epochs_completed']} | "
                     f"{row['stop_reason']} | {row['training_seconds']:.2f} | {row['peak_gpu_memory_bytes'] / 1024 ** 2:.1f} |")
    lines.extend(["", "![各种子验证曲线](../results/p1_B/validation_curves.png)", "",
                  "训练入口时间包含本入口数据加载、训练、验证和公共评测，不含预先完成的分词/外部资源准备；历史运行的硬件负载不同，不据单次时间宣称稳定速度倍数。均在 RTX 4070 Laptop GPU 上运行，详细环境与测试入口耗时在 training_audit.csv 和各训练记录。", "",
                  "## 五、结论与边界", ""])
    test = {row["comparison"]: row for row in difference_summary if row["split"] == "test"}
    lines.extend([f"尺度匹配相对原始 fastText 的测试 F1 平均变化为 **{test['scaled_minus_original']['mean_delta_pp']:+.4f} 个百分点**，"
                  f"相对随机初始化为 **{test['scaled_minus_random']['mean_delta_pp']:+.4f} 个百分点**。逐种子方向和验证表现均如表保留，不挑最高分种子。", "",
                  "三个种子的测试结果均优于原始 fastText，但验证集 seed=2026 下降约 0.0736 个百分点，不是所有集合与种子都一致改善。相对随机初始化，尺度匹配只在 seed=42 略高，另外两个种子较低。", "",
                  "在本次固定 TextCNN、可更新 embedding 和既定预算下，缩放相对原始条件的改善支持全局初始尺度是影响分类结果的因素之一；不能据此宣称排除领域差异、词覆盖率、预训练语义或其他因素。缩放同时改变初始 logits、优化轨迹及早停位置，本实验不进一步区分这些中介过程。", "",
                  "仅三个训练种子，未训练 BiLSTM 尺度条件；不外推所有结构。固定外部矩阵/OOV 不涵盖所有随机来源，warn_only 不保证跨硬件逐位复现。保留全部结果；已有 A 端 seed=42 的四组检验不自动扩展，本轮配对推断交 A 另行登记。按文档覆盖率分组的可选分析未执行。", "",
                  "## 六、核验与交接", "",
                  "九次运行、18 份评测逐项核验数据/配置/种子/评测器、最佳权重与源码摘要、验证选模、早停、完整预测和 scored_predictions 的 ID/真实标签/类别/对错/长度，重算五项主指标与公共评测一致（绝对误差至多 1e-12），混淆计数完全一致，指标副本和 per_class/confusion sidecar 一致。未重新运行前向推理。", "",
                  "交接包 `results/handoffs/B_P1_scale_for_A.zip` 包含三条件三种子的完整验证/测试逐样本预测、指标、配置、逐轮曲线数据、源码快照、日志和 SHA256 清单；不含大体积权重或原始模型矩阵。B 本机保留最佳权重及原始资源。A 可按同一训练种子、同一 sample_id 比较类别预测，不将 3×9,952 当独立文档。", "",
                  "复现：先 `python scripts/verify_scale_controls.py`，再 `python scripts/analyze_scale_experiment.py`；"
                  "打包运行 `python scripts/package_scale_handoff.py`。缩放准备和训练命令见 `P1_B词向量尺度实验.md`。", ""])
    (ROOT / "docs/P1_B尺度实验结果.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    analyze()
