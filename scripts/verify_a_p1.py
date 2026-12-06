"""Check published A6-A8 evidence against data, frozen artifacts and calculations."""

import csv
import gzip
import hashlib
from datetime import datetime

import numpy as np

from common import ROOT, canonical_sha256, classification_metrics, file_sha256, read_json, read_rows, write_json
from run_a_p1 import MODELS, OUTPUT, PLAN, WORKSPACE, verify_plan


def verify():
    plan = verify_plan()
    manifest = read_json(OUTPUT / "manifest.json")
    assert manifest["plan_sha256"] == plan["plan_sha256"]
    for name, digest in manifest["files"].items():
        assert file_sha256(OUTPUT / name) == digest, name
    freeze = read_json(OUTPUT / "evidence/test_freeze.json")
    assert canonical_sha256({k: v for k, v in freeze.items() if k != "freeze_sha256"}) == freeze["freeze_sha256"]
    assert {entry["model_id"] for entry in freeze["entries"]} == set(MODELS)
    truth = {split: {row["sample_id"]: row["label_id"] for row in read_rows(
        ROOT / f"data/processed/{split}.jsonl")} for split in ("val", "test")}
    checked = 0
    for entry in freeze["entries"]:
        model_id = entry["model_id"]
        record = read_json(OUTPUT / f"evidence/{model_id}_record.json")
        assert record["config_sha256"] == entry["config_sha256"]
        assert record["data_version"] == plan["data_version"]
        assert record["split_samples"] == {"train": 49638, "val": 4970}
        assert record["candidate_features"] == 180934
        assert set(record["predictions"]) == {"val"}
        assert file_sha256(ROOT / entry["artifact"]) == entry["artifact_sha256"]
        assert file_sha256(ROOT / entry["validation"]) == entry["validation_sha256"]
        for split in ("val", "test"):
            folder = OUTPUT / f"evidence/{model_id}_s42_{split}"
            metrics = read_json(folder / "metrics.json")
            assert metrics["metadata"]["config_sha256"] == entry["config_sha256"]
            assert metrics["metadata"]["data_version"] == plan["data_version"]
            created = datetime.fromisoformat(metrics["metadata"]["created_at_utc"])
            frozen = datetime.fromisoformat(freeze["created_at_utc"])
            assert (created < frozen) if split == "val" else (created > frozen)
            with gzip.open(folder / "scored_predictions.csv.gz", "rt", encoding="utf-8-sig",
                           newline="") as source:
                rows = list(csv.DictReader(source))
            assert len(rows) == len(truth[split])
            assert len({row["sample_id"] for row in rows}) == len(rows)
            assert {row["sample_id"] for row in rows} == set(truth[split])
            actual = [truth[split][row["sample_id"]] for row in rows]
            guessed = [int(row["pred_label_id"]) for row in rows]
            assert [int(row["true_label_id"]) for row in rows] == actual
            assert [int(row["correct"]) for row in rows] == [int(a == b) for a, b in zip(actual, guessed)]
            computed = classification_metrics(actual, guessed, 10)
            for key in ("macro_precision", "macro_recall", "macro_f1", "accuracy", "weighted_f1"):
                assert abs(computed[key] - metrics["metrics"][key]) < 1e-12
            assert computed["confusion_matrix"] == metrics["metrics"]["confusion_matrix"]
            if split == "test":
                receipt = read_json(folder / "freeze_receipt.json")
                assert receipt["freeze_sha256"] == freeze["freeze_sha256"]
                assert receipt["metrics_sha256"] == file_sha256(folder / "metrics.json")
                with gzip.open(folder / "scored_predictions.csv.gz", "rb") as source:
                    assert hashlib.sha256(source.read()).hexdigest() == receipt["predictions_sha256"]
            checked += len(rows)
    with (OUTPUT / "benchmark_samples.csv").open(encoding="utf-8-sig") as source:
        measurements = list(csv.DictReader(source))
    with (OUTPUT / "cost_summary.csv").open(encoding="utf-8-sig") as source:
        costs = list(csv.DictReader(source))
    for cost in costs:
        samples = [row for row in measurements if row["model_id"] == cost["model_id"]]
        assert len(samples) == 5 and {int(row["repeat"]) for row in samples} == set(range(1, 6))
        for key in ("fit_seconds", "inference_seconds", "predict_only_seconds"):
            values = [float(row[key]) for row in samples]
            for suffix, expected in (("mean", np.mean(values)), ("std", np.std(values, ddof=1)),
                                     ("median", np.median(values))):
                assert abs(float(cost[f"{key}_{suffix}"]) - expected) < 1e-12
    threads = read_json(OUTPUT / "benchmark_protocol.json")["threadpools"]
    assert all(pool["num_threads"] == 1 for pool in threads), threads
    with (OUTPUT / "feature_profiles.csv").open(encoding="utf-8-sig") as source:
        profiles = {row["method"]: row for row in csv.DictReader(source)}
    for method in ("frequency", "chi2"):
        for family in ("nb", "dt"):
            record = read_json(ROOT / f"results/statistical_runs/{family}_count_{method}_k5000.json")
            assert profiles[method]["selected_terms_sha256"] == record["selected_terms_sha256"]
    # Historical NB results are a reproduction check, not a second independent trial.
    for current, historical in zip(MODELS[2:], ("nb_count_full", "nb_count_chi2_k20000")):
        for split in ("val", "test"):
            a = read_json(OUTPUT / f"evidence/{current}_s42_{split}/metrics.json")
            b = read_json(ROOT / f"results/shared_runs/{historical}_s42_{split}/metrics.json")
            assert a["metrics"]["confusion_matrix"] == b["metrics"]["confusion_matrix"]
            assert a["metadata"]["data_version"] == b["metadata"]["data_version"]
            assert a["metadata"]["evaluator_sha256"] == b["metadata"]["evaluator_sha256"]
    result = {"status": "passed", "prediction_groups": 8, "prediction_rows": checked,
              "benchmark_repeats_per_model": 5, "all_threadpools_single_thread": True,
              "nb_reproduction_confusion_matrices_match": True,
              "archive_files_checked": len(manifest["files"]),
              "plan_sha256": plan["plan_sha256"],
              "limitations": ["historical selector baselines use older sklearn",
                              "one training seed; no new significance tests",
                              "B cross-review and B scale experiment remain pending"]}
    write_json(OUTPUT / "checks.json", result)
    print(result)


if __name__ == "__main__":
    verify()
