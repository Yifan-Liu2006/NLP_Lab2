import argparse
import csv
import importlib.metadata
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from common import ROOT, canonical_sha256, classification_metrics, file_sha256, read_json, read_rows, write_json


def load_predictions(path, expected_ids, label_count):
    predictions = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["sample_id", "pred_label_id"]:
            raise ValueError("预测 CSV 表头必须为 sample_id,pred_label_id")
        for line_number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"预测文件第 {line_number} 行列数不正确")
            sample_id = row["sample_id"]
            if sample_id not in expected_ids:
                raise ValueError(f"预测文件第 {line_number} 行出现未知样本 ID: {sample_id}")
            if sample_id in predictions:
                raise ValueError(f"重复预测 ID: {sample_id}")
            label_id = int(row["pred_label_id"])
            if not 0 <= label_id < label_count:
                raise ValueError(f"预测标签越界: {label_id}")
            predictions[sample_id] = label_id
    missing = expected_ids - predictions.keys()
    if missing:
        raise ValueError(f"缺少 {len(missing)} 条预测，例如 {min(missing)}")
    return predictions


def evaluate(arguments):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", arguments.run_id):
        raise ValueError("run-id 只能使用字母、数字、下划线、点和连字符，且以字母或数字开头")
    manifest = read_json(arguments.data_dir / "manifest.json")
    identity = {key: manifest[key] for key in ("protocol", "source_sha256", "implementation_sha256", "artifacts_sha256")}
    if canonical_sha256(identity) != manifest["data_version"]:
        raise ValueError("manifest 内容与 data_version 不符")
    for name in (f"{arguments.split}.jsonl", "label_mapping.json"):
        if file_sha256(arguments.data_dir / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"公共数据文件已改变: {name}")
    labels = manifest["protocol"]["labels"]
    rows = list(read_rows(arguments.data_dir / f"{arguments.split}.jsonl"))
    predictions = load_predictions(arguments.predictions, {row["sample_id"] for row in rows}, len(labels))
    truth = [row["label_id"] for row in rows]
    guessed = [predictions[row["sample_id"]] for row in rows]
    metrics = classification_metrics(truth, guessed, len(labels))
    for row in metrics["per_class"]:
        row["label"] = labels[row["label_id"]]
    bins = []
    lower = 0
    for upper in [*manifest["protocol"]["length_bin_upper_bounds"], None]:
        selected = [index for index, row in enumerate(rows)
                    if row["char_length"] > lower and (upper is None or row["char_length"] <= upper)]
        group = {"min_exclusive": lower, "max_inclusive": upper, "sample_count": len(selected)}
        if selected:
            group.update(classification_metrics([truth[index] for index in selected],
                                                [guessed[index] for index in selected], len(labels)))
        bins.append(group)
        if upper is not None:
            lower = upper
    run_config = read_json(arguments.run_config)
    if not isinstance(run_config, dict):
        raise ValueError("运行配置必须是 JSON 对象")
    metadata = {
        "run_id": arguments.run_id, "model_id": arguments.model_id, "seed": arguments.seed,
        "split": arguments.split, "data_version": manifest["data_version"],
        "run_config": run_config, "config_sha256": canonical_sha256(run_config),
        "prediction_sha256": file_sha256(arguments.predictions),
        "evaluator_sha256": {name: file_sha256(ROOT / "scripts" / name) for name in ("evaluate.py", "common.py")},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(), "platform": platform.platform(),
        "command": sys.argv, "package_versions": {},
    }
    for package in ("numpy", "scipy", "scikit-learn", "jieba", "torch", "transformers", "peft"):
        try:
            metadata["package_versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    output = arguments.output_root / arguments.run_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "metrics.json", {"metadata": metadata, "metrics": metrics, "length_bins": bins})
    with (output / "per_class.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=["label_id", "label", "precision", "recall", "f1", "support", "predicted_count"])
        writer.writeheader()
        writer.writerows(metrics["per_class"])
    with (output / "confusion_matrix.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["true_label / predicted_label", *labels])
        for label, counts in zip(labels, metrics["confusion_matrix"]):
            writer.writerow([label, *counts])
    with (output / "scored_predictions.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["sample_id", "true_label_id", "pred_label_id", "correct", "char_length"])
        for row, guess in zip(rows, guessed):
            writer.writerow([row["sample_id"], row["label_id"], guess, int(row["label_id"] == guess), row["char_length"]])
    print(json.dumps({key: value for key, value in metrics.items() if key not in ("per_class", "confusion_matrix")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按样本 ID 对齐预测，生成双方统一的分类指标")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "runs")
    evaluate(parser.parse_args())
