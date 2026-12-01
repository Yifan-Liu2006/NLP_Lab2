import hashlib
import json
import math
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def write_json(path, value):
    with Path(path).open("w", encoding="utf-8", newline="\n") as target:
        json.dump(value, target, ensure_ascii=False, indent=2, allow_nan=False)
        target.write("\n")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_text(text):
    normalized = unicodedata.normalize("NFKC", text).replace("\u200b", "").replace("\ufeff", "")
    return " ".join(normalized.split())


def compact_text(text):
    return "".join(text.split())


def read_rows(path):
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def classification_metrics(truth, predicted, label_count):
    if len(truth) != len(predicted) or not truth:
        raise ValueError("真实标签和预测标签必须等长且非空")
    confusion = [[0] * label_count for _ in range(label_count)]
    for actual, guess in zip(truth, predicted):
        if not 0 <= actual < label_count or not 0 <= guess < label_count:
            raise ValueError("标签 ID 超出范围")
        confusion[actual][guess] += 1
    per_class = []
    for label_id in range(label_count):
        correct = confusion[label_id][label_id]
        support = sum(confusion[label_id])
        predicted_count = sum(row[label_id] for row in confusion)
        precision = correct / predicted_count if predicted_count else 0.0
        recall = correct / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"label_id": label_id, "precision": precision, "recall": recall,
                          "f1": f1, "support": support, "predicted_count": predicted_count})
    total = len(truth)
    accuracy = sum(confusion[label_id][label_id] for label_id in range(label_count)) / total
    return {
        "sample_count": total,
        "accuracy": accuracy,
        "macro_precision": sum(row["precision"] for row in per_class) / label_count,
        "macro_recall": sum(row["recall"] for row in per_class) / label_count,
        "macro_f1": sum(row["f1"] for row in per_class) / label_count,
        "weighted_f1": sum(row["f1"] * row["support"] for row in per_class) / total,
        "micro_f1": accuracy,
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def length_statistics(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0}
    result = {"count": len(ordered), "min": ordered[0], "max": ordered[-1],
              "mean": sum(ordered) / len(ordered)}
    for percentile in (25, 50, 75, 95, 99):
        result[f"p{percentile}"] = ordered[max(0, math.ceil(len(ordered) * percentile / 100) - 1)]
    return result
