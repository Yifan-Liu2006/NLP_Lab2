"""Paired Macro-F1 bootstrap and label-swap randomization on registered runs.

Joint (truth, prediction A, prediction B) counts preserve document pairing.
Multinomial draws are exactly document bootstrap aggregated by identical triples.
Randomization swaps the two predictions independently within each document.
Both procedures condition on fitted models; neither estimates training variance.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import ROOT, canonical_sha256, classification_metrics, file_sha256, read_json, read_rows, write_json


def macro_f1(confusion):
    confusion = np.asarray(confusion, dtype=np.float64)
    diagonal = np.diagonal(confusion, axis1=-2, axis2=-1)
    denominator = confusion.sum(axis=-1) + confusion.sum(axis=-2)
    scores = np.divide(2 * diagonal, denominator, out=np.zeros_like(diagonal),
                       where=denominator != 0)
    return scores.mean(axis=-1)


def paired_statistics(truth, predicted_a, predicted_b, label_count, repetitions=10000,
                      seed=2026, alpha=0.05):
    arrays = [np.asarray(value) for value in (truth, predicted_a, predicted_b)]
    if repetitions < 1 or not 0 < alpha < 1 or label_count < 1:
        raise ValueError("Invalid resampling parameters")
    if any(value.ndim != 1 or value.size == 0 for value in arrays):
        raise ValueError("Labels must be nonempty one-dimensional arrays")
    if len({value.size for value in arrays}) != 1:
        raise ValueError("Unaligned labels")
    if any(not np.issubdtype(value.dtype, np.integer) or
           np.any((value < 0) | (value >= label_count)) for value in arrays):
        raise ValueError("Labels must be integer class IDs")
    truth, predicted_a, predicted_b = [value.astype(np.int64) for value in arrays]
    # Canonical orientation ensures swapping A/B negates the exact same draws.
    sign = 1
    if predicted_a.tobytes() > predicted_b.tobytes():
        predicted_a, predicted_b = predicted_b, predicted_a
        sign = -1
    triples, counts = np.unique(np.column_stack((truth, predicted_a, predicted_b)),
                               axis=0, return_counts=True)
    cells = label_count * label_count
    map_a = np.eye(cells, dtype=np.int64)[triples[:, 0] * label_count + triples[:, 1]]
    map_b = np.eye(cells, dtype=np.int64)[triples[:, 0] * label_count + triples[:, 2]]

    def difference(weights):
        cm_a = (weights @ map_a).reshape(-1, label_count, label_count)
        cm_b = (weights @ map_b).reshape(-1, label_count, label_count)
        return (macro_f1(cm_a) - macro_f1(cm_b)) * sign

    observed = float(difference(counts[None, :])[0])
    rng = np.random.default_rng(seed)
    bootstrap = []
    extreme = 0
    for start in range(0, repetitions, 128):
        size = min(128, repetitions - start)
        weights = rng.multinomial(int(counts.sum()), counts / counts.sum(), size=size)
        bootstrap.extend(difference(weights).tolist())
        swapped = rng.binomial(counts, 0.5, size=(size, len(counts)))
        cm_a = ((counts - swapped) @ map_a + swapped @ map_b).reshape(-1, label_count, label_count)
        cm_b = ((counts - swapped) @ map_b + swapped @ map_a).reshape(-1, label_count, label_count)
        null = (macro_f1(cm_a) - macro_f1(cm_b)) * sign
        extreme += int(np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12))
    low, high = np.quantile(bootstrap, [alpha / 2, 1 - alpha / 2])
    return {"delta_macro_f1": observed, "ci_low": float(low), "ci_high": float(high),
            "bootstrap_mean": float(np.mean(bootstrap)),
            "p_value": (extreme + 1) / (repetitions + 1),
            "sample_count": int(counts.sum()), "repetitions": repetitions,
            "resampling_seed": seed}


def holm(rows, alpha):
    running = 0.0
    for rank, index in enumerate(sorted(range(len(rows)), key=lambda i: rows[i]["p_value"])):
        running = max(running, (len(rows) - rank) * rows[index]["p_value"])
        rows[index]["p_value_holm"] = min(1.0, running)
        rows[index]["significant_holm"] = rows[index]["p_value_holm"] < alpha
    return rows


def load_predictions(run_id, run_root, shared_root, expected, data_version, label_count):
    path = run_root / run_id / "scored_predictions.csv"
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"sample_id", "true_label_id", "pred_label_id", "correct"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Invalid prediction header: {path}")
        for row in reader:
            sample_id = row["sample_id"]
            if sample_id in values or sample_id not in expected:
                raise ValueError(f"Duplicate or unknown sample ID: {sample_id}")
            truth, guess = int(row["true_label_id"]), int(row["pred_label_id"])
            if truth != expected[sample_id] or not 0 <= guess < label_count:
                raise ValueError(f"Invalid truth/prediction: {sample_id}")
            if row["correct"] != str(int(truth == guess)):
                raise ValueError(f"Invalid correctness flag: {sample_id}")
            values[sample_id] = guess
    if set(values) != set(expected):
        raise ValueError(f"Incomplete sample coverage: {run_id}")
    ids = sorted(expected)
    truth = [expected[key] for key in ids]
    predicted = [values[key] for key in ids]
    metrics_path = shared_root / run_id / "metrics.json"
    result = read_json(metrics_path)
    if result["metadata"]["data_version"] != data_version or result["metadata"]["run_id"] != run_id:
        raise ValueError(f"Run metadata mismatch: {run_id}")
    recalculated = classification_metrics(truth, predicted, label_count)
    for metric in ("macro_precision", "macro_recall", "macro_f1", "accuracy", "weighted_f1"):
        if abs(recalculated[metric] - result["metrics"][metric]) > 1e-10:
            raise ValueError(f"Prediction/metric mismatch: {run_id} {metric}")
    return np.asarray(predicted), {"run_id": run_id, "prediction_sha256": file_sha256(path),
                                  "metrics_sha256": file_sha256(metrics_path),
                                  "macro_f1": recalculated["macro_f1"]}


def analyze(plan_path, output_dir, run_root, shared_root, data_dir):
    plan = read_json(plan_path)
    manifest = read_json(data_dir / "manifest.json")
    split = plan["split"]
    if file_sha256(data_dir / f"{split}.jsonl") != manifest["artifacts_sha256"][f"{split}.jsonl"]:
        raise ValueError("Public split checksum mismatch")
    records = list(read_rows(data_dir / f"{split}.jsonl"))
    expected = {row["sample_id"]: row["label_id"] for row in records}
    if len(expected) != len(records):
        raise ValueError("Duplicate public IDs")
    labels = len(manifest["protocol"]["labels"])
    cache, sources, rows = {}, {}, []
    for pair in plan["comparisons"]:
        for model in (pair["model_a"], pair["model_b"]):
            if model not in cache:
                run_id = f"{model}_s{plan['training_seed']}_{split}"
                cache[model], sources[model] = load_predictions(
                    run_id, run_root, shared_root, expected, manifest["data_version"], labels)
        result = paired_statistics(
            [expected[key] for key in sorted(expected)], cache[pair["model_a"]],
            cache[pair["model_b"]], labels, plan["repetitions"],
            plan["resampling_seed"], plan["alpha"])
        rows.append({**pair, "split": split, "training_seed": plan["training_seed"], **result})
    holm(rows, plan["alpha"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "A_paired_f1.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "analysis_id": plan["analysis_id"], "design_status": plan["design_status"],
        "plan_sha256": file_sha256(plan_path), "implementation_sha256": file_sha256(Path(__file__)),
        "data_version": manifest["data_version"], "sources": sources, "comparisons": rows,
        "pending_comparisons": plan["pending_comparisons"],
        "method": "paired joint-triple multinomial bootstrap; two-sided paired prediction-swap Monte Carlo test",
        "interval": "pointwise percentile 95%; not simultaneous family-wise intervals",
        "multiplicity": "Holm-corrected randomization p-values over these four comparisons only",
        "limitations": "Exploratory, fixed fitted models on an already inspected test set; no training-seed variance estimate.",
    }
    write_json(output_dir / "A_paired_f1_summary.json", summary)
    lines = ["# 配对 Macro-F1 分析", "", "差值方向为 A - B；单位为百分点。",
             "这是查看既有测试结果后的探索性分析，不是事前注册的确认性检验。",
             "95% 区间为逐比较区间；Holm 校正作用于配对交换检验的 p 值，不作用于区间。",
             "所有分析固定 seed=42 的已训练模型，不能估计训练方差。", "",
             "| 比较 | 差值 | 95% 区间 | 交换检验 p | Holm p |",
             "| --- | ---: | --- | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {row['id']} | {row['delta_macro_f1'] * 100:.4f} | "
                     f"[{row['ci_low'] * 100:.4f}, {row['ci_high'] * 100:.4f}] | "
                     f"{row['p_value']:.6f} | {row['p_value_holm']:.6f} |")
    lines.extend(["", "Monte Carlo p 值使用 (极端次数+1)/(重复次数+1)，不得将最小可分辨 p 值写成零。",
                  "尺度匹配比较等待 B 提供新运行，不能用当前结果代填。", ""])
    (output_dir / "A_paired_f1.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "configs/analysis/p0_comparisons.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/p0")
    parser.add_argument("--run-root", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--shared-root", type=Path, default=ROOT / "results/shared_runs")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    analyze(args.plan, args.output_dir, args.run_root, args.shared_root, args.data_dir)
