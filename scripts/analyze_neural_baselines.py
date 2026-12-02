import argparse
import csv
import json
import math
from pathlib import Path

from common import ROOT, file_sha256, read_json


def export_artifact_index(runs):
    index_path = ROOT / "results" / "artifact_index.csv"
    fields = ["run_id", "location", "sha256", "bytes", "purpose", "sharing_status"]
    previous = []
    if index_path.exists():
        with index_path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != fields:
                raise ValueError("Existing artifact index uses different fields; preserve it and reconcile before appending")
            previous = list(reader)
    rows = {(row["run_id"], row["location"]): row for row in previous}
    for run in runs:
        files = [(run["directory"] / name, name) for name in (
            "best.pt", "config.json", "history.jsonl", "training.json", "input_statistics.json", "embedding_manifest.json"
        )]
        files.extend([
            (ROOT / "results" / "predictions" / run["id"] / "val.csv", "validation_predictions"),
            (ROOT / "results" / "runs" / f"{run['id']}_val" / "scored_predictions.csv", "validation_scored_predictions"),
            (ROOT / "artifacts" / "logs" / f"{run['id']}.log", "stdout_stderr_log"),
        ])
        for path, purpose in files:
            if path.exists():
                location = path.relative_to(ROOT).as_posix()
                rows[run["id"], location] = {"run_id": run["id"], "location": location,
                                              "sha256": file_sha256(path), "bytes": path.stat().st_size,
                                              "purpose": purpose, "sharing_status": "local_only"}
    with index_path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows.values())


def export_error_cases(runs):
    by_family = {run["config"]["model_family"]: run for run in runs}
    if len(runs) != 2 or set(by_family) != {"TextCNN", "BiLSTM"}:
        return []
    predictions = {}
    for family, run in by_family.items():
        path = ROOT / "results" / "runs" / f"{run['id']}_val" / "scored_predictions.csv"
        with path.open(encoding="utf-8-sig", newline="") as source:
            predictions[family] = {row["sample_id"]: row for row in csv.DictReader(source)}
    if predictions["TextCNN"].keys() != predictions["BiLSTM"].keys():
        raise ValueError("The two models' validation IDs do not match")
    categories = {name: [] for name in (
        "both_wrong", "cnn_correct_lstm_wrong", "lstm_correct_cnn_wrong", "both_correct"
    )}
    for sample_id in sorted(predictions["TextCNN"]):
        cnn = predictions["TextCNN"][sample_id]
        lstm = predictions["BiLSTM"][sample_id]
        if cnn["true_label_id"] != lstm["true_label_id"]:
            raise ValueError("True labels differ between model predictions")
        cnn_correct, lstm_correct = cnn["correct"] == "1", lstm["correct"] == "1"
        if cnn_correct and lstm_correct:
            category = "both_correct"
        elif cnn_correct:
            category = "cnn_correct_lstm_wrong"
        elif lstm_correct:
            category = "lstm_correct_cnn_wrong"
        else:
            category = "both_wrong"
        categories[category].append(sample_id)
    labels = read_json(ROOT / "data" / "processed" / "label_mapping.json")["id_to_label"]
    selected = {}
    for category, sample_ids in categories.items():
        seen_labels = set()
        for sample_id in sample_ids:
            label = predictions["TextCNN"][sample_id]["true_label_id"]
            if label not in seen_labels:
                selected[sample_id] = category
                seen_labels.add(label)
    excerpts = {}
    with (ROOT / "data" / "processed" / "val.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["sample_id"] in selected:
                excerpts[row["sample_id"]] = row["text"][:240]
    path = ROOT / "results" / "neural_validation_error_cases.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["category", "sample_id", "true_label", "cnn_prediction", "lstm_prediction", "char_length", "text_prefix_240"])
        for sample_id, category in selected.items():
            cnn, lstm = predictions["TextCNN"][sample_id], predictions["BiLSTM"][sample_id]
            writer.writerow([category, sample_id, labels[cnn["true_label_id"]], labels[cnn["pred_label_id"]],
                             labels[lstm["pred_label_id"]], cnn["char_length"], excerpts[sample_id]])
    lines = ["", "## 验证集分歧与错误样本", "", "| 情况 | 样本数 |", "| --- | ---: |"]
    lines.extend(f"| {category} | {len(sample_ids)} |" for category, sample_ids in categories.items())
    lines.extend(["", "`results/neural_validation_error_cases.csv` 保存代表样本及原文前 240 字。",
                  "抽样规则：四种情况中，按真实类别分组，各取 sample_id 最小的一条；有样本的类别均保留。",
                  "这些样本来自验证集，用于后续人工分析；分歧数量本身不能解释模型犯错的原因。"])
    return lines


def analyze(run_ids):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plot

    runs = []
    for run_id in run_ids:
        directory = ROOT / "artifacts" / "neural" / run_id
        training = read_json(directory / "training.json")
        if training["status"] != "completed":
            raise ValueError(f"Run is not completed: {run_id}")
        with (directory / "history.jsonl").open(encoding="utf-8") as source:
            history = [json.loads(line) for line in source]
        result = read_json(ROOT / "results" / "shared_runs" / f"{run_id}_val" / "metrics.json")
        config = read_json(directory / "config.json")
        if "purpose" in config or result["metadata"]["split"] != "val":
            raise ValueError("Only complete baseline validation runs are supported")
        if result["metadata"]["config_sha256"] != training["config_sha256"]:
            raise ValueError(f"Training/evaluation configuration mismatch: {run_id}")
        if (result["metadata"]["data_version"], result["metadata"]["seed"]) != (training["data_version"], training["seed"]):
            raise ValueError(f"Training/evaluation data version or seed mismatch: {run_id}")
        selected = max(history, key=lambda record: record["val_macro_f1"])
        if selected["epoch"] != training["best_epoch"]:
            raise ValueError(f"Checkpoint selection does not follow the registered rule: {run_id}")
        if not math.isclose(selected["val_macro_f1"], result["metrics"]["macro_f1"], abs_tol=1e-12):
            raise ValueError(f"Public evaluation differs from checkpoint selection: {run_id}")
        for name, expected in result["metadata"]["evaluator_sha256"].items():
            if training["source_sha256"][f"scripts/{name}"] != expected:
                raise ValueError(f"Evaluated code differs from source snapshot: {run_id}, {name}")
        for relative, expected in training["source_sha256"].items():
            if file_sha256(directory / "source" / relative) != expected:
                raise ValueError(f"Source snapshot mismatch: {run_id}, {relative}")
        predictions = ROOT / "results" / "predictions" / run_id / "val.csv"
        if file_sha256(predictions) != result["metadata"]["prediction_sha256"]:
            raise ValueError(f"Prediction checksum mismatch: {run_id}")
        if file_sha256(directory / "best.pt") != training["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {run_id}")
        runs.append({"id": run_id, "directory": directory, "training": training, "history": history,
                     "result": result, "config": config})
    versions = {(run["training"]["data_version"], run["training"]["word_cache_version"]) for run in runs}
    if len(versions) != 1:
        raise ValueError("Cannot compare runs from different public data versions")
    figure_root = ROOT / "results" / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    figure, axes = plot.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    colors = ["#226b8f", "#bd643b", "#5a7d3a", "#785ba4"]
    for index, run in enumerate(runs):
        name = f"{run['config']['model_family']} (seed {run['training']['seed']})"
        history = run["history"]
        epochs = [record["epoch"] for record in history]
        color = colors[index % len(colors)]
        axes[0].plot(epochs, [record["train_loss"] for record in history], color=color, label=f"{name}, train")
        axes[0].plot(epochs, [record["val_loss"] for record in history], color=color, linestyle="--", label=f"{name}, val")
        axes[1].plot(epochs, [record["val_macro_f1"] * 100 for record in history], color=color, marker="o", label=name)
        axes[1].scatter([run["training"]["best_epoch"]], [run["training"]["best_validation_macro_f1"] * 100],
                        color=color, marker="*", s=170, zorder=5)
    axes[0].set(ylabel="Cross-entropy loss", title="Training and validation loss")
    axes[1].set(ylabel="Validation Macro-F1 (%)", title="Checkpoint selection (stars = selected epoch)")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(figure_root / "neural_baselines_training.png", dpi=180)
    figure.savefig(figure_root / "neural_baselines_training.svg")
    plot.close(figure)
    fields = ["run_id", "model", "seed", "best_epoch", "epochs_completed", "macro_precision", "macro_recall",
              "macro_f1", "accuracy", "weighted_f1", "training_seconds", "peak_gpu_memory_mib"]
    with (ROOT / "results" / "neural_baselines_validation.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            training = run["training"]
            row = {"run_id": run["id"], "model": run["config"]["model_family"], "seed": training["seed"],
                   "best_epoch": training["best_epoch"], "epochs_completed": training["epochs_completed"],
                   "training_seconds": training["total_seconds"],
                   "peak_gpu_memory_mib": training.get("peak_gpu_memory_bytes", 0) / 1024 ** 2}
            row.update({key: run["result"]["metrics"][key] for key in fields[5:10]})
            writer.writerow(row)
    report = ["# B 端随机词向量基线：首次验证结果", "",
              "以下为完整公共验证集上的单次运行结果。指标由公共评测器生成，模型仅由验证集 Macro-F1 选 checkpoint。",
              "每个模型目前只运行一个训练种子，不能估计跨种子标准差，也不能据此断言结构差异显著。", "",
              "| 模型 | seed | 最佳轮次 / 实际轮次 | Macro-P | Macro-R | Macro-F1 | Accuracy |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in runs:
        metrics = run["result"]["metrics"]
        training = run["training"]
        report.append(f"| {run['config']['model_family']} | {training['seed']} | "
                      f"{training['best_epoch']} / {training['epochs_completed']} | "
                      f"{metrics['macro_precision']:.2%} | {metrics['macro_recall']:.2%} | "
                      f"{metrics['macro_f1']:.2%} | {metrics['accuracy']:.2%} |")
    report.extend(["", "两种模型均使用同一训练集词表、300 维随机可训练词向量和 512 词前缀输入。",
                   "训练集截断比例为 37.36%，验证集为 30.64%；词表 OOV token 比例分别为 3.91% 和 6.18%。", "",
                   "![训练曲线](../results/figures/neural_baselines_training.png)", "",
                   "## 每类验证 F1", "", "| 类别 | support | " + " | ".join(run["config"]["model_family"] for run in runs) + " |",
                   "| --- | ---: | " + " | ".join("---:" for _ in runs) + " |"])
    for index, item in enumerate(runs[0]["result"]["metrics"]["per_class"]):
        scores = " | ".join(f"{run['result']['metrics']['per_class'][index]['f1']:.2%}" for run in runs)
        report.append(f"| {item['label']} | {item['support']} | {scores} |")
    report.extend(["", "## 长度分组验证 Macro-F1", "",
                   "长度单位为清洗后的字符数，每个分箱固定对全部 10 类求宏平均。", "",
                   "| 字符长度 | support | " + " | ".join(run["config"]["model_family"] for run in runs) + " |",
                   "| --- | ---: | " + " | ".join("---:" for _ in runs) + " |"])
    for index, group in enumerate(runs[0]["result"]["length_bins"]):
        lower = group["min_exclusive"] + 1
        upper = group["max_inclusive"]
        name = f"{lower}–{upper}" if upper is not None else f"{lower}+"
        scores = " | ".join(f"{run['result']['length_bins'][index]['macro_f1']:.2%}" for run in runs)
        report.append(f"| {name} | {group['sample_count']} | {scores} |")
    report.extend(export_error_cases(runs))
    report.extend(["", "## 运行记录", ""])
    for run in runs:
        training = run["training"]
        report.append(f"- `{run['id']}`：总耗时 {training['total_seconds'] / 60:.2f} 分钟，"
                      f"PyTorch 峰值分配显存 {training.get('peak_gpu_memory_bytes', 0) / 1024 ** 2:.0f} MiB。"
                      f"训练日志和权重位于 `artifacts/neural/{run['id']}/`，"
                      f"公共评测位于 `results/shared_runs/{run['id']}_val/`。")
    report.extend(["", "总耗时包含数据加载、训练、验证、模型保存与公共评测；两次运行顺序执行，时间不是严格的吞吐量基准。",
                   "PNG/SVG 训练曲线由 Matplotlib 生成；源数据是各运行的 history.jsonl。", "",
                   "下一阶段：登记外部 300 维词向量并进行冻结/更新消融；登记预训练分类模型；固定配置后完成三个种子与统一测试。", ""])
    (ROOT / "docs" / "B端首次验证结果.md").write_text("\n".join(report), encoding="utf-8")
    export_artifact_index(runs)
    print(json.dumps({"status": "passed", "verified_runs": run_ids, "report": "docs/B端首次验证结果.md"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify saved baseline artifacts and create validation tables and curves")
    parser.add_argument("--run-ids", nargs="+", required=True)
    analyze(parser.parse_args().run_ids)
