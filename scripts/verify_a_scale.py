"""Recompute all six paired tests and verify frozen A-scale evidence."""

import csv
import math
import tempfile
from datetime import datetime
from pathlib import Path

from analyze_a_scale import CONDITIONS, METRICS, OUTPUT, PLAN, cumulative_holm, summary_rows
from analyze_paired_f1 import holm, load_predictions, paired_statistics
from audit_scale_handoff import unpack
from common import ROOT, file_sha256, read_json, read_rows, write_json


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def close(actual, expected):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Numeric mismatch: {actual} != {expected}")


def verify():
    manifest = read_json(OUTPUT / "manifest.json")
    for name, digest in manifest["files"].items():
        if file_sha256(OUTPUT / name) != digest:
            raise ValueError(f"Output checksum mismatch: {name}")
    frozen = read_json(OUTPUT / "analysis_freeze.json")
    plan = read_json(PLAN)
    if file_sha256(PLAN) != frozen["plan_sha256"]:
        raise ValueError("Plan changed after freeze")
    for name, digest in frozen["implementation_sha256"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError(f"Frozen implementation changed: {name}")
    archive = ROOT / plan["source_archive"]
    if file_sha256(archive) != frozen["archive_sha256"]:
        raise ValueError("Archive changed")
    analysis = read_json(OUTPUT / "analysis.json")
    if analysis["plan_sha256"] != file_sha256(PLAN) or analysis["freeze_sha256"] != file_sha256(
            OUTPUT / "analysis_freeze.json"):
        raise ValueError("Analysis references changed plan or freeze")
    if datetime.fromisoformat(frozen["frozen_at_utc"]) >= datetime.fromisoformat(analysis["completed_at_utc"]):
        raise ValueError("Analysis completion does not follow freeze")
    old_path = ROOT / plan["historical_results"]
    if file_sha256(old_path) != frozen["historical_results_sha256"]:
        raise ValueError("Historical analysis changed")
    data_manifest = read_json(ROOT / "data/processed/manifest.json")
    test = ROOT / "data/processed/test.jsonl"
    if file_sha256(test) != data_manifest["artifacts_sha256"]["test.jsonl"]:
        raise ValueError("Test data changed")
    expected = {r["sample_id"]: r["label_id"] for r in read_rows(test)}
    truth = [expected[key] for key in sorted(expected)]
    scores, recomputed = [], []
    with tempfile.TemporaryDirectory(prefix="verify-a-scale-") as temporary:
        source, _ = unpack(archive, Path(temporary))
        for condition, model in CONDITIONS.items():
            for seed in plan["training_seeds"]:
                for split in ("val", "test"):
                    value = read_json(source / f"results/runs/{model}_s{seed}_{split}/metrics.json")
                    scores.append({"condition": condition, "seed": seed, "split": split,
                                   **{k: value["metrics"][k] for k in METRICS}})
        cached = {}
        for pair in plan["comparisons"]:
            for seed in plan["training_seeds"]:
                for model in (pair["model_a"], pair["model_b"]):
                    run_id = f"{model}_s{seed}_test"
                    if run_id not in cached:
                        prediction, metadata = load_predictions(
                            run_id, source / "results/runs", source / "results/shared_runs",
                            expected, data_manifest["data_version"], 10)
                        if metadata != analysis["sources"][run_id]:
                            raise ValueError("Prediction provenance mismatch")
                        cached[run_id] = prediction
                result = paired_statistics(
                    truth, cached[f"{pair['model_a']}_s{seed}_test"],
                    cached[f"{pair['model_b']}_s{seed}_test"], 10,
                    plan["repetitions"], plan["resampling_seed"], plan["alpha"])
                recomputed.append({**pair, "training_seed": seed, **result})
    holm(recomputed, plan["alpha"])
    for actual, stored in zip(recomputed, read_csv(OUTPUT / "paired_f1.csv")):
        for key in ("delta_macro_f1", "ci_low", "ci_high", "bootstrap_mean",
                    "p_value", "p_value_holm", "sample_count", "repetitions", "resampling_seed"):
            close(actual[key], stored[key])
        if stored["id"] != actual["id"] or int(stored["training_seed"]) != actual["training_seed"]:
            raise ValueError("Pair order or seed differs")
    if len(recomputed) != 6 or len(read_csv(OUTPUT / "paired_f1.csv")) != 6:
        raise ValueError("Expected exactly six tests")
    cumulative = cumulative_holm(read_json(old_path)["comparisons"], recomputed, plan["alpha"])
    stored_cumulative = read_csv(OUTPUT / "cumulative_holm_sensitivity.csv")
    if len(stored_cumulative) != len(cumulative):
        raise ValueError("Cumulative family size mismatch")
    for actual, stored in zip(cumulative, stored_cumulative):
        close(actual["p_value_holm"], stored["p_value_holm"])
    stored_summary = read_csv(OUTPUT / "summary.csv")
    if len(stored_summary) != 6:
        raise ValueError("Summary group count mismatch")
    for actual, stored in zip(summary_rows(scores), stored_summary):
        if actual["condition"] != stored["condition"] or actual["split"] != stored["split"]:
            raise ValueError("Summary group identity mismatch")
        for metric in METRICS:
            for suffix in ("mean", "std"):
                close(actual[f"{metric}_{suffix}"], stored[f"{metric}_{suffix}"])
    result = {"status": "passed", "paired_tests_recomputed": len(recomputed),
              "repetitions_per_procedure": plan["repetitions"], "holm_family_size": 6,
              "cumulative_holm_family_size": len(cumulative), "summary_groups_checked": 6,
              "public_test_samples": len(expected), "frozen_provenance_verified": True,
              "historical_analysis_unchanged": True}
    write_json(ROOT / "results/p1_scale_handoff_audit/A_analysis_checks.json", result)
    print(result)


if __name__ == "__main__":
    verify()
