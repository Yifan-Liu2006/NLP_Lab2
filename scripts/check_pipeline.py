import argparse
import csv
import math
import tempfile
from collections import Counter
from pathlib import Path

from common import ROOT, classification_metrics, read_json, read_rows, write_json
from evaluate import evaluate, load_predictions
from summarize_results import summarize


def expect_invalid(path, ids, label_count):
    try:
        load_predictions(path, ids, label_count)
    except (ValueError, TypeError):
        return
    raise AssertionError("错误预测文件没有被拒绝")


def check():
    metrics = classification_metrics([0, 0, 1, 2], [0, 1, 1, 1], 3)
    expected = {"accuracy": 0.5, "macro_precision": 4 / 9, "macro_recall": 0.5,
                "macro_f1": 7 / 18, "weighted_f1": 11 / 24}
    for key, value in expected.items():
        if not math.isclose(metrics[key], value):
            raise AssertionError(f"手算指标校验失败: {key}")
    data_dir = ROOT / "data" / "processed"
    labels = read_json(data_dir / "manifest.json")["protocol"]["labels"]
    smoke_root = ROOT / "results" / "smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=smoke_root) as temporary:
        invalid = Path(temporary) / "invalid.csv"
        for content in ("sample_id,pred_label_id\na,0\na,1\n",
                        "sample_id,pred_label_id\na,3\n",
                        "sample_id,pred_label_id\nb,0\n",
                        "sample_id,pred_label_id\n",
                        "sample_id,label\na,0\n"):
            invalid.write_text(content, encoding="utf-8")
            expect_invalid(invalid, {"a"}, 3)
        valid = Path(temporary) / "valid.csv"
        valid.write_text("sample_id,pred_label_id\nb,1\na,0\n", encoding="utf-8")
        if load_predictions(valid, {"a", "b"}, 3) != {"a": 0, "b": 1}:
            raise AssertionError("预测按 ID 对齐失败")
    train_counts = Counter(row["label_id"] for row in read_rows(data_dir / "train.jsonl"))
    majority = min(train_counts, key=lambda label_id: (-train_counts[label_id], label_id))
    validation = list(read_rows(data_dir / "val.jsonl"))
    prediction_path = smoke_root / "majority_val_predictions.csv"
    with prediction_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["sample_id", "pred_label_id"])
        for row in reversed(validation):
            writer.writerow([row["sample_id"], majority])
    config_path = smoke_root / "majority_config.json"
    write_json(config_path, {"purpose": "pipeline_smoke_only", "method": "training_majority",
                             "tie_break": "smallest_label_id", "majority_label_id": majority})
    run_root = Path(tempfile.mkdtemp(prefix="check-", dir=smoke_root))
    arguments = argparse.Namespace(data_dir=data_dir, split="val", predictions=prediction_path,
                                   run_id="smoke_majority_val", model_id="SMOKE_ONLY_majority", seed=42,
                                   run_config=config_path, output_root=run_root)
    evaluate(arguments)
    actual = read_json(run_root / arguments.run_id / "metrics.json")["metrics"]
    support = sum(row["label_id"] == majority for row in validation)
    if not math.isclose(actual["accuracy"], support / len(validation)):
        raise AssertionError("多数类验证集准确率不符合预期")
    expected_f1 = 2 * support / (len(validation) + support) / len(labels)
    if not math.isclose(actual["macro_f1"], expected_f1):
        raise AssertionError("多数类验证集 Macro-F1 不符合预期")
    summarize(run_root, run_root / "summary.csv")
    report = {"status": "passed", "checks": ["hand_calculated_metrics", "zero_division",
              "reject_duplicate_unknown_missing_out_of_range_ids", "reject_invalid_header",
              "id_alignment_with_reversed_order", "validation_majority_end_to_end", "result_aggregation"],
              "validation_smoke_only": True, "test_predictions_generated": False,
              "output_dir": str(run_root), "accuracy": actual["accuracy"], "macro_f1": actual["macro_f1"]}
    write_json(smoke_root / "check_report.json", report)
    print(report)


if __name__ == "__main__":
    check()
