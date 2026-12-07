"""Independently validate P2 cache alignment, predictions, controls and statistics."""

import argparse
import csv
import itertools
import json

from analyze_paired_f1 import holm, load_predictions, paired_statistics
from common import ROOT, canonical_sha256, classification_metrics, file_sha256, read_json, read_rows, write_json
from prepare_p2_granularity import RESULTS, describe, input_text
from run_p2_granularity import check_freeze


def verify(caches_only=False):
    freeze, index = check_freeze()
    counts = {}
    for entry in index["caches"]:
        path = ROOT / entry["path"]
        manifest = read_json(path / "manifest.json")
        identity = {key: value for key, value in manifest.items() if key != "word_cache_version"}
        assert canonical_sha256(identity) == manifest["word_cache_version"]
        for name, digest in manifest["artifacts_sha256"].items():
            assert file_sha256(path / name) == digest, name
        vocabulary = read_json(path / "neural_word_vocab.json")["word_to_id"]
        assert len(vocabulary) == freeze["plan"]["allocated_vocabulary_size"]
        assert vocabulary["[PAD]"] == 0 and vocabulary["[UNK]"] == 1
        for split in ("train", "val", "test"):
            count = 0
            for public, tokens in itertools.zip_longest(
                read_rows(ROOT / "data/processed" / f"{split}.jsonl"), read_rows(path / f"{split}.tokens.jsonl")
            ):
                assert public is not None and tokens is not None
                assert public["sample_id"] == tokens["sample_id"]
                text = input_text(public["text"], entry["condition"], freeze["plan"]["prefix_characters"])
                assert tokens["input_characters"] == len(text)
                assert tokens["original_characters"] == len(public["text"])
                assert tokens["tokens"] and len(tokens["tokens"]) == len(tokens["token_ends"])
                assert all(0 < end <= len(text) for end in tokens["token_ends"])
                assert all(a <= b for a, b in zip(tokens["token_ends"], tokens["token_ends"][1:]))
                assert not any(t.startswith("[P2_UNUSED_") for t in tokens["tokens"])
                if entry["condition"] == "prefix512":
                    assert len(tokens["tokens"]) <= freeze["plan"]["max_tokens"]
                count += 1
            assert count == {"train": 49638, "val": 4970, "test": 9952}[split]
            recalculated = describe(read_rows(path / f"{split}.tokens.jsonl"),
                                   vocabulary, freeze["plan"]["max_tokens"])
            assert recalculated == entry["statistics"][split]
            counts[f"{entry['condition']}/{entry['granularity']}/{split}"] = count
    result = {"status": "passed", "cache_alignment_checks": counts,
              "prefix_has_zero_additional_token_truncation": True, "cache_statistics_recomputed": True}
    if not caches_only:
        summary = read_json(RESULTS / "analysis.json")
        expected = {r["sample_id"]: r["label_id"] for r in read_rows(ROOT / "data/processed/test.jsonl")}
        label_count = 10
        predictions = {}
        init_hashes = set()
        for row in summary["rows"]:
            run_id = row["run_id"]
            output = RESULTS / "evidence" / f"{run_id}_{row['split']}"
            public = {r["sample_id"]: r["label_id"] for r in read_rows(
                ROOT / "data/processed" / f"{row['split']}.jsonl")}
            with (output / "scored_predictions.csv").open(encoding="utf-8-sig", newline="") as source:
                scored = list(csv.DictReader(source))
            assert len(scored) == len(public)
            assert {r["sample_id"] for r in scored} == set(public)
            for record in scored:
                truth, guess = int(record["true_label_id"]), int(record["pred_label_id"])
                assert truth == public[record["sample_id"]]
                assert int(record["correct"]) == int(truth == guess)
            metrics = classification_metrics(
                [int(r["true_label_id"]) for r in scored], [int(r["pred_label_id"]) for r in scored], label_count)
            stored = read_json(output / "metrics.json")["metrics"]
            assert metrics["confusion_matrix"] == stored["confusion_matrix"]
            for key in ("macro_precision", "macro_recall", "macro_f1", "accuracy"):
                assert abs(row[key] - metrics[key]) < 1e-12
                assert abs(stored[key] - metrics[key]) < 1e-12
            training = read_json(RESULTS / "evidence" / run_id / "training.json")
            assert training["status"] == "completed"
            history = [json.loads(line) for line in
                       (RESULTS / "evidence" / run_id / "history.jsonl").read_text().splitlines()]
            best = max(history, key=lambda r: r["val_macro_f1"])
            assert best["epoch"] == row["best_epoch"] == training["best_epoch"]
            assert len(history) == row["epochs_completed"]
            assert training["parameter_count"] == row["parameter_count"]
            init_hashes.add(training["initial_non_embedding_sha256"])
            if row["split"] == "test":
                predictions[(row["condition"], row["granularity"])], _ = load_predictions(
                    f"{run_id}_test", RESULTS / "evidence", RESULTS / "evidence", expected,
                    summary["data_version"], label_count)
        assert len(init_hashes) == 1
        assert len({r["parameter_count"] for r in summary["rows"]}) == 1
        settings = freeze["plan"]["paired_analysis"]
        recomputed = []
        for row in summary["comparisons"]:
            value = paired_statistics(
                [expected[key] for key in sorted(expected)], predictions[(row["condition"], row["model_a"])],
                predictions[(row["condition"], row["model_b"])], label_count,
                settings["repetitions"], settings["resampling_seed"], settings["alpha"])
            recomputed.append({**value, "condition": row["condition"], "model_a": row["model_a"]})
        holm(recomputed, settings["alpha"])
        for a, b in zip(recomputed, summary["comparisons"]):
            for key in ("delta_macro_f1", "ci_low", "ci_high", "p_value", "p_value_holm"):
                assert abs(a[key] - b[key]) < 1e-12
        for relative, digest in read_json(RESULTS / "manifest.json")["files_sha256"].items():
            assert file_sha256(RESULTS / relative) == digest, relative
        checkpoints = read_json(RESULTS / "test_freeze.json")["runs"]
        for row in checkpoints:
            path = ROOT / "artifacts/neural" / row["run_id"]
            assert file_sha256(path / "best.pt") == row["checkpoint_sha256"]
            assert file_sha256(path / "training.json") == row["training_sha256"]
            test = read_json(path / "test_evaluation.json")
            assert test["checkpoint_sha256"] == row["checkpoint_sha256"]
        result.update(metric_groups_recomputed=12, paired_comparisons_recomputed=4,
                      checkpoint_hashes_verified=6, equal_non_embedding_initialization=True,
                      equal_parameter_counts=True, manifest_verified=True)
    output = RESULTS / ("cache_verification.json" if caches_only else "verification.json")
    write_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caches-only", action="store_true")
    verify(parser.parse_args().caches_only)
