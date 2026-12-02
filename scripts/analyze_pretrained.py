import argparse
import csv
import json
import math

from common import ROOT, canonical_sha256, file_sha256, read_json, write_json


def export_disagreements(run_id):
    baseline_id = "textcnn_random_d300_l512_s42"
    predictions = {}
    for name, identifier in (("qwen", run_id), ("textcnn", baseline_id)):
        path = ROOT / "results" / "runs" / f"{identifier}_val" / "scored_predictions.csv"
        with path.open(encoding="utf-8-sig", newline="") as source:
            predictions[name] = {row["sample_id"]: row for row in csv.DictReader(source)}
    if predictions["qwen"].keys() != predictions["textcnn"].keys():
        raise ValueError("Qwen/TextCNN validation IDs differ")
    groups = {name: [] for name in ("both_wrong", "qwen_correct_textcnn_wrong", "textcnn_correct_qwen_wrong", "both_correct")}
    for sample_id in sorted(predictions["qwen"]):
        qwen, cnn = predictions["qwen"][sample_id], predictions["textcnn"][sample_id]
        if qwen["true_label_id"] != cnn["true_label_id"]:
            raise ValueError("Qwen/TextCNN true labels differ")
        correct = (qwen["correct"] == "1", cnn["correct"] == "1")
        group = {(True, True): "both_correct", (False, False): "both_wrong",
                 (True, False): "qwen_correct_textcnn_wrong", (False, True): "textcnn_correct_qwen_wrong"}[correct]
        groups[group].append(sample_id)
    selected = {}
    for group, sample_ids in groups.items():
        seen_labels = set()
        for sample_id in sample_ids:
            label = predictions["qwen"][sample_id]["true_label_id"]
            if label not in seen_labels:
                selected[sample_id] = group
                seen_labels.add(label)
    texts = {}
    with (ROOT / "data" / "processed" / "val.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["sample_id"] in selected:
                texts[row["sample_id"]] = row["text"][:240]
    labels = read_json(ROOT / "data" / "processed" / "label_mapping.json")["id_to_label"]
    with (ROOT / "results" / "qwen05_validation_error_cases.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["category", "sample_id", "true_label", "qwen_prediction", "textcnn_prediction", "char_length", "text_prefix_240"])
        for sample_id, group in selected.items():
            qwen, cnn = predictions["qwen"][sample_id], predictions["textcnn"][sample_id]
            writer.writerow([group, sample_id, labels[qwen["true_label_id"]], labels[qwen["pred_label_id"]],
                             labels[cnn["pred_label_id"]], qwen["char_length"], texts[sample_id]])
    lines = ["", "## 与 TextCNN 随机基线的验证分歧", "",
             "| 情况 | 样本数 |", "| --- | ---: |"]
    lines.extend(f"| {name} | {len(sample_ids)} |" for name, sample_ids in groups.items())
    lines.extend(["", "代表样本在 `results/qwen05_validation_error_cases.csv`：每种情况按真实类别各取 sample_id 最小的一条，附原文前 240 字。",
                  "抽样覆盖成功和失败情况；这是验证集分析，不对测试输入或标签进行调整。分歧计数本身不能证明错误原因。"])
    return lines


def analyze(run_id):
    output = ROOT / "artifacts" / "pretrained_runs" / run_id
    metadata = read_json(output / "training.json")
    config = read_json(output / "config.json")
    history = read_json(output / "history.json")
    resource = read_json(output / "resource_manifest.json")
    statistics = read_json(output / "input_statistics.json")
    evaluation = read_json(ROOT / "results" / "shared_runs" / f"{run_id}_val" / "metrics.json")
    if metadata["status"] != "completed" or "purpose" in config:
        raise ValueError("Only completed full validation runs can enter this report")
    if canonical_sha256(config) != metadata["config_sha256"] or evaluation["metadata"]["config_sha256"] != metadata["config_sha256"]:
        raise ValueError("Training/evaluation configuration mismatch")
    selected = max(history, key=lambda row: row["val_macro_f1"])
    if selected["epoch"] != metadata["best_epoch"] or not math.isclose(selected["val_macro_f1"], evaluation["metrics"]["macro_f1"], abs_tol=1e-12):
        raise ValueError("Checkpoint selection/public evaluation mismatch")
    if evaluation["metadata"]["data_version"] != metadata["data_version"] or evaluation["metadata"]["seed"] != metadata["seed"]:
        raise ValueError("Public data version or seed mismatch")
    if evaluation["metadata"]["split"] != "val":
        raise ValueError("Only validation results belong to this report")
    if not metadata["frozen_backbone_unchanged"] or metadata["initial_trainable_sha256"] == metadata["selected_trainable_sha256"]:
        raise ValueError("Frozen backbone or adapter update check failed")
    if metadata["padding_check"]["status"] != "passed":
        raise ValueError("Padding check did not pass")
    identity = {key: value for key, value in resource.items() if key != "resource_version"}
    if canonical_sha256(identity) != metadata["resource_version"]:
        raise ValueError("Pinned model resource identity mismatch")
    for name, expected in resource["files_sha256"].items():
        if file_sha256(ROOT / resource["local_path"] / name) != expected:
            raise ValueError(f"Pinned model file changed: {name}")
    for relative, expected in metadata["source_sha256"].items():
        if file_sha256(output / "source" / relative) != expected:
            raise ValueError(f"Source snapshot changed: {relative}")
    for name, expected in evaluation["metadata"]["evaluator_sha256"].items():
        if metadata["source_sha256"][f"scripts/{name}"] != expected:
            raise ValueError("Public evaluator differs from snapshot")
    prediction_path = ROOT / "results" / "predictions" / run_id / "val.csv"
    if file_sha256(prediction_path) != metadata["prediction_sha256"] or metadata["prediction_sha256"] != evaluation["metadata"]["prediction_sha256"]:
        raise ValueError("Prediction checksum mismatch")
    if file_sha256(output / "best.pt") != metadata["checkpoint_sha256"]:
        raise ValueError("Best adapter checkpoint checksum mismatch")
    comparison = []
    for path in sorted((ROOT / "results" / "shared_runs").glob("*/metrics.json")):
        item = read_json(path)
        item_metadata = item["metadata"]
        if (item_metadata["data_version"], item_metadata["seed"], item_metadata["split"], item_metadata["evaluator_sha256"]) != (
            metadata["data_version"], metadata["seed"], "val", evaluation["metadata"]["evaluator_sha256"]
        ):
            continue
        comparison.append({"run_id": item_metadata["run_id"], "model_id": item_metadata["model_id"],
                           **{name: item["metrics"][name] for name in ("macro_precision", "macro_recall", "macro_f1", "accuracy", "weighted_f1")}})
    comparison.sort(key=lambda row: -row["macro_f1"])
    with (ROOT / "results" / "B_validation_comparison.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plot

    figure_root = ROOT / "results" / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    figure, axes = plot.subplots(1, 2, figsize=(10, 4), layout="constrained")
    epochs = [item["epoch"] for item in history]
    axes[0].plot(epochs, [item["train_loss"] for item in history], marker="o", color="#286b8c", label="Train")
    axes[0].plot(epochs, [item["val_loss"] for item in history], marker="o", color="#be693a", label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="Qwen 0.5B LoRA classification loss")
    axes[0].legend()
    axes[1].plot(epochs, [item["val_macro_f1"] * 100 for item in history], marker="o", color="#286b8c")
    axes[1].scatter(metadata["best_epoch"], evaluation["metrics"]["macro_f1"] * 100, color="#be693a", marker="*", s=180, zorder=4)
    axes[1].set(xlabel="Epoch", ylabel="Validation Macro-F1 (%)", title="Checkpoint selected by validation")
    for axis in axes:
        axis.set_xticks(epochs)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.2)
    figure.savefig(figure_root / "qwen05_training.png", dpi=180)
    figure.savefig(figure_root / "qwen05_training.svg")
    plot.close(figure)
    metrics = evaluation["metrics"]
    lines = ["# B07 Qwen2.5-0.5B-Instruct：首次验证实验", "",
             "本结果来自完整 train/val、训练 seed=42 的 LoRA 判别式分类适配。模型只按验证 Macro-F1 选 checkpoint，没有测试集评测。", "",
             "## 模型与设置", "",
             f"模型：`{resource['model_id']}`；revision：`{resource['revision']}`；Apache-2.0。",
             "BF16 冻结骨干，Q/V LoRA rank 8，最后有效 EOS 隐藏表示接 FP32 10 类分类头；不使用生成式类别输出。",
             "输入为公共清洗文本，原生 tokenizer 前 511 个 token + EOS；右 padding。完整设置与恢复命令见 `Qwen实验说明.md`。", "",
             f"模型总参数 {metadata['total_parameters']:,}，可训练参数 {metadata['trainable_parameters']:,}"
             f"（{metadata['trainable_parameters'] / metadata['total_parameters']:.3%}）。", "",
             "## 公共验证指标", "", "| Macro-P | Macro-R | Macro-F1 | Accuracy | Weighted-F1 | 最佳/实际轮次 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |",
             f"| {metrics['macro_precision']:.2%} | {metrics['macro_recall']:.2%} | {metrics['macro_f1']:.2%} | "
             f"{metrics['accuracy']:.2%} | {metrics['weighted_f1']:.2%} | {metadata['best_epoch']}/{metadata['epochs_completed']} |", "",
             "## 各轮验证与选模", "",
             "| 轮次 | 验证 Macro-F1 | 验证 Accuracy | 验证损失 | 是否选中 |",
             "| ---: | ---: | ---: | ---: | --- |"]
    for item in history:
        lines.append(f"| {item['epoch']} | {item['val_macro_f1']:.4%} | {item['val_accuracy']:.4%} | "
                     f"{item['val_loss']:.6f} | {'是' if item['epoch'] == metadata['best_epoch'] else '否'} |")
    lines.extend(["", "第 3 轮验证成绩较第 2 轮恢复，但未超过第 1 轮，因此最终采用第 1 轮权重。", "",
             "![训练曲线](../results/figures/qwen05_training.png)", "",
             "## 输入与计算开销", "", "| 集合 | 样本数 | 原生 token 长度 P50（含 EOS） | 超出 512 的样本比例 |",
             "| --- | ---: | ---: | ---: |"])
    for split, item in statistics.items():
        lines.append(f"| {split} | {item['samples']:,} | {item['native_length_including_eos_p50']:.1f} | {item['truncated_sample_ratio']:.2%} |")
    lines.extend(["", f"总运行耗时 {metadata['total_seconds'] / 60:.2f} 分钟，PyTorch 峰值分配显存 {metadata['peak_gpu_memory_bytes'] / 1024 ** 2:.0f} MiB。",
                  "耗时包含数据编码、模型加载、训练、每轮验证、摘要校验与最终公共评测；不等同于纯训练吞吐量。", "",
                  "原生 token 与 jieba 词的信息量不同，因此同为 512 长度也不能视作相同文本覆盖。", "",
                  "## 与已有 B 端实验对比", "", "| 配置 | Macro-P | Macro-R | Macro-F1 | Accuracy |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for item in comparison:
        lines.append(f"| {item['model_id']} | {item['macro_precision']:.2%} | {item['macro_recall']:.2%} | {item['macro_f1']:.2%} | {item['accuracy']:.2%} |")
    lines.extend(["", "以上各组均为相同公共数据和评测器的单一种子验证结果。Qwen 的差异同时包含外部预训练、指令训练、模型规模、tokenizer、截断比例及优化策略，不能把全部差异归因于网络结构。", "",
                  "## 每类结果", "", "| 类别 | support | Precision | Recall | F1 |", "| --- | ---: | ---: | ---: | ---: |"])
    for item in metrics["per_class"]:
        lines.append(f"| {item['label']} | {item['support']} | {item['precision']:.2%} | {item['recall']:.2%} | {item['f1']:.2%} |")
    lines.extend(export_disagreements(run_id))
    lines.extend(["", "## 核验与产物", "",
                  "官方资源 Git/LFS 身份和 SHA256 已核验；源码、配置、最佳适配参数与预测摘要已核验；重新载入最佳适配参数重现验证 Macro-F1。",
                  "冻结骨干全部参数训练前后字节摘要一致，可训练参数确实变化。FP32 padding 结构检查通过，BF16 形状相关数值波动单独记录。",
                  f"运行目录：`artifacts/pretrained_runs/{run_id}/`；完整预测：`results/predictions/{run_id}/val.csv`；"
                  f"小体积指标：`results/shared_runs/{run_id}_val/`。", "",
                  "`best.pt` 仅含 LoRA/分类头，复现推理需固定 revision 基座；`resume.pt` 还包含优化器、scheduler 和随机状态。",
                  "本轮仅 seed=42，跨种子标准差留空。当前按单种子方案准备固定配置后的测试评测；无法据此估计训练随机性带来的波动。", ""])
    (ROOT / "docs" / "Qwen首次验证结果.md").write_text("\n".join(lines), encoding="utf-8")
    check = {"status": "passed", "run_id": run_id, "resource_version": metadata["resource_version"],
             "frozen_backbone_unchanged": True, "trainable_parameters_changed": True,
             "padding_check": metadata["padding_check"], "public_evaluation_matches_checkpoint_selection": True,
             "source_checkpoint_prediction_checksums": "passed", "test_evaluation_performed": False}
    write_json(ROOT / "results" / "qwen05_checks.json", check)
    index_path = ROOT / "results" / "artifact_index.csv"
    fields = ["run_id", "location", "sha256", "bytes", "purpose", "sharing_status"]
    rows = {}
    if index_path.exists():
        with index_path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != fields:
                raise ValueError("Existing artifact index uses different fields")
            rows = {(row["run_id"], row["location"]): row for row in reader}
    files = [(output / name, run_id, name) for name in (
        "best.pt", "resume.pt", "config.json", "resource_manifest.json", "training.json", "history.json", "input_statistics.json"
    )]
    files.extend([(prediction_path, run_id, "validation_predictions"),
                  (ROOT / "results" / "runs" / f"{run_id}_val" / "scored_predictions.csv", run_id, "validation_scored_predictions"),
                  (ROOT / "artifacts" / "logs" / f"{run_id}.log", run_id, "stdout_stderr_log")])
    files.extend((ROOT / resource["local_path"] / name, resource["model_id"], "pinned_external_model_file") for name in resource["files_sha256"])
    for path, owner, purpose in files:
        if path.exists():
            location = path.relative_to(ROOT).as_posix()
            rows[owner, location] = {"run_id": owner, "location": location, "sha256": file_sha256(path),
                                     "bytes": path.stat().st_size, "purpose": purpose, "sharing_status": "local_only"}
    with index_path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows.values())
    print(json.dumps({"status": "passed", "metrics": {key: metrics[key] for key in ("macro_precision", "macro_recall", "macro_f1", "accuracy")},
                      "report": "docs/Qwen首次验证结果.md"}, ensure_ascii=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify pinned Qwen LoRA validation run and compare B's results")
    parser.add_argument("--run-id", default="qwen05_lora_r8_l512_s42")
    analyze(parser.parse_args().run_id)
