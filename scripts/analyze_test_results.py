import csv
import json
import math

from common import ROOT, canonical_sha256, classification_metrics, file_sha256, read_json, read_rows, write_json


def analyze():
    data_dir = ROOT / "data" / "processed"
    manifest = read_json(data_dir / "manifest.json")
    if file_sha256(data_dir / "test.jsonl") != manifest["artifacts_sha256"]["test.jsonl"]:
        raise ValueError("Public test split checksum mismatch")
    truth = list(read_rows(data_dir / "test.jsonl"))
    with (ROOT / "results" / "experiment_registry_B.csv").open(encoding="utf-8-sig", newline="") as source:
        registry = list(csv.DictReader(source))
    rows = []
    checks = []
    evaluator = None
    for experiment in registry:
        run_id = experiment["completed_run_ids"]
        family = "pretrained_runs" if experiment["experiment_id"] == "B07" else "neural"
        output = ROOT / "artifacts" / family / run_id
        training = read_json(output / "training.json")
        record = read_json(output / "test_evaluation.json")
        result_root = ROOT / "results" / "runs" / f"{run_id}_test"
        result = read_json(result_root / "metrics.json")
        metadata, metrics = result["metadata"], result["metrics"]
        if training["status"] != "completed" or record["status"] != "completed":
            raise ValueError(f"Incomplete run: {run_id}")
        for key in ("data_version", "checkpoint_sha256", "config_sha256", "best_epoch", "seed"):
            if record[key] != training[key]:
                raise ValueError(f"Training/test record mismatch: {run_id}: {key}")
        if metadata["split"] != "test" or metadata["seed"] != 42 or record["seed"] != 42:
            raise ValueError(f"Unexpected split or seed: {run_id}")
        if metadata["data_version"] != record["data_version"] or record["data_version"] != manifest["data_version"]:
            raise ValueError(f"Data version mismatch: {run_id}")
        if canonical_sha256(metadata["run_config"]) != training["config_sha256"] or metadata["config_sha256"] != training["config_sha256"]:
            raise ValueError(f"Configuration mismatch: {run_id}")
        if file_sha256(output / "best.pt") != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint mismatch: {run_id}")
        history_path = output / ("history.json" if family == "pretrained_runs" else "history.jsonl")
        history = read_json(history_path) if family == "pretrained_runs" else [json.loads(line) for line in history_path.read_text().splitlines() if line.strip()]
        selected = max(history, key=lambda item: item["val_macro_f1"])
        if selected["epoch"] != record["best_epoch"] or selected["val_macro_f1"] != training["best_validation_macro_f1"]:
            raise ValueError(f"Validation selection mismatch: {run_id}")
        script = "test_pretrained.py" if family == "pretrained_runs" else "test_neural.py"
        if file_sha256(ROOT / "scripts" / script) != record["inference_script_sha256"]:
            raise ValueError(f"Inference script changed: {run_id}")
        for name, digest in metadata["evaluator_sha256"].items():
            if digest != file_sha256(ROOT / "scripts" / name) or digest != training["source_sha256"][f"scripts/{name}"]:
                raise ValueError(f"Evaluator mismatch: {run_id}")
        if evaluator is not None and metadata["evaluator_sha256"] != evaluator:
            raise ValueError("Test runs use different evaluators")
        evaluator = metadata["evaluator_sha256"]
        for name in ("metrics.json", "per_class.csv", "confusion_matrix.csv"):
            if file_sha256(result_root / name) != file_sha256(ROOT / "results/shared_runs" / f"{run_id}_test" / name):
                raise ValueError(f"Shared output mismatch: {run_id}")
        prediction_path = ROOT / "results/predictions" / run_id / "test.csv"
        if file_sha256(prediction_path) != record["prediction_sha256"] or record["prediction_sha256"] != metadata["prediction_sha256"]:
            raise ValueError(f"Prediction checksum mismatch: {run_id}")
        with prediction_path.open(encoding="utf-8", newline="") as source:
            predictions = list(csv.DictReader(source))
        guesses = {item["sample_id"]: int(item["pred_label_id"]) for item in predictions}
        if len(guesses) != len(predictions) or set(guesses) != {item["sample_id"] for item in truth}:
            raise ValueError(f"Prediction coverage mismatch: {run_id}")
        computed = classification_metrics([item["label_id"] for item in truth], [guesses[item["sample_id"]] for item in truth], len(manifest["protocol"]["labels"]))
        metric_names = ("macro_precision", "macro_recall", "macro_f1", "accuracy", "weighted_f1")
        for name in metric_names:
            if not math.isclose(computed[name], metrics[name], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Recomputed metric mismatch: {run_id}: {name}")
        if computed["confusion_matrix"] != metrics["confusion_matrix"]:
            raise ValueError(f"Recomputed confusion matrix mismatch: {run_id}")
        correct = sum(computed["confusion_matrix"][index][index] for index in range(10))
        rows.append({"experiment_id": experiment["experiment_id"], "model": experiment["model"],
                     "embedding_mode": experiment["embedding_mode"], "run_id": run_id, "seed": 42,
                     "best_epoch": record["best_epoch"], "samples": len(truth), "correct": correct,
                     "errors": len(truth) - correct, **{name: metrics[name] for name in metric_names},
                     "validation_macro_f1": training["best_validation_macro_f1"]})
        checks.append({"run_id": run_id, "status": "passed", "samples": len(truth),
                       "prediction_sha256": record["prediction_sha256"], "checkpoint_sha256": record["checkpoint_sha256"]})
    rows.sort(key=lambda item: -item["macro_f1"])
    with (ROOT / "results/B_test_comparison.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(ROOT / "results/B_test_checks.json", {"status": "passed", "data_version": manifest["data_version"],
               "seed": 42, "evaluator_sha256": evaluator, "runs": checks})
    lines = ["# B 端七组模型：单种子测试对比", "",
             "全部结果来自相同的 9,952 条公共测试样本、相同标签和公共评测器。每组使用 seed=42 训练，并按验证集 Macro-F1 选择最佳 checkpoint（并列取最早轮次），测试时不重新训练。", "",
             "## 正式测试指标", "",
             "| 实验 | 模型 | 词表示/适配 | Macro-P | Macro-R | Macro-F1 | Accuracy | 错误数 | 最佳轮次 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    modes = {"random_trainable": "随机向量更新", "pretrained_frozen": "fastText 冻结",
             "pretrained_trainable": "fastText 更新", "lora_qv_r8_classification": "LoRA + 分类头"}
    for item in rows:
        lines.append(f"| {item['experiment_id']} | {item['model']} | {modes[item['embedding_mode']]} | "
                     f"{item['macro_precision']:.4%} | {item['macro_recall']:.4%} | {item['macro_f1']:.4%} | "
                     f"{item['accuracy']:.4%} | {item['errors']} | {item['best_epoch']} |")
    by_id = {item["experiment_id"]: item for item in rows}
    lines.extend(["", "## 词向量消融", "", "以下差值均为测试 Macro-F1 的百分点差；每组 checkpoint 在测试前由验证集选定。", ""])
    for model, random_id, frozen_id, updated_id in (("TextCNN", "B01", "B02", "B03"), ("BiLSTM", "B04", "B05", "B06")):
        lines.append(f"- {model}：更新相对冻结 {(by_id[updated_id]['macro_f1'] - by_id[frozen_id]['macro_f1']) * 100:+.4f} 个百分点；"
                     f"外部向量更新相对随机向量 {(by_id[updated_id]['macro_f1'] - by_id[random_id]['macro_f1']) * 100:+.4f} 个百分点。")
    best_word = max((item for item in rows if item["experiment_id"] != "B07"), key=lambda item: item["macro_f1"])
    lines.extend(["", f"Qwen 相对本次测试成绩最高的词级配置（{best_word['experiment_id']}）高 "
                  f"{(by_id['B07']['macro_f1'] - best_word['macro_f1']) * 100:.4f} 个百分点。该比较是对已固定配置的描述，不用于测试后选参。", "",
                  "## 解释范围与核验", "",
                  "本轮仅一个训练种子，不计算跨种子标准差，不据小幅差异推断稳定优势。Qwen 的差异同时包含外部预训练、指令训练、参数规模、tokenizer、输入覆盖及训练策略；不能全部归因于网络结构。", "",
                  "核验通过：训练/测试状态、数据版本、配置、验证选模、权重及预测摘要、推理脚本、公共评测器、共享副本、样本 ID 唯一性与覆盖范围；逐组重算五项主指标和混淆矩阵与公共结果一致。", "",
                  "数值表：`results/B_test_comparison.csv`；机器核验记录：`results/B_test_checks.json`；"
                  "逐类指标与混淆矩阵：`results/shared_runs/<run_id>_test/`。", "",
                  "B 端七组模型测试已完成；下一步与 A 端统一测试结果合并，完成跨模型比较、错误分析及最终报告。", ""])
    (ROOT / "docs/B端测试结果.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": "passed", "runs": rows}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    analyze()
