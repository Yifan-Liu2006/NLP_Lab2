"""Independently audit B's scale handoff without importing or executing its code."""

import argparse
import ast
import csv
import io
import json
import math
import statistics
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from audit_multiseed_handoff import public_rows, verify_predictions
from common import ROOT, canonical_sha256, file_sha256, read_json, read_rows, write_json


CONDITIONS = {
    "random": "textcnn_random_d300_l512",
    "original": "textcnn_fasttext_trainable_d300_l512",
    "scaled": "textcnn_fasttext_scaled_trainable_d300_l512",
}
SEEDS = (42, 2026, 3407)
METRICS = ("macro_precision", "macro_recall", "macro_f1", "accuracy", "weighted_f1")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message):
    require(math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12), message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def unpack(archive, target):
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        require(len(names) == len({name.casefold() for name in names}), "Duplicate ZIP paths")
        for entry in bundle.infolist():
            name = entry.filename
            path = PurePosixPath(name)
            require(not path.is_absolute() and ".." not in path.parts
                    and "\\" not in name and ":" not in name
                    and path.parts[0] == "B_P1_scale_for_A", f"Unsafe ZIP path: {name}")
            require((entry.external_attr >> 16) & 0o170000 != 0o120000, "ZIP symlink")
        rows = list(csv.DictReader(io.StringIO(
            bundle.read("B_P1_scale_for_A/SHA256SUMS.csv").decode("utf-8-sig"))))
        seen = set()
        for row in rows:
            path = PurePosixPath(row["path"])
            require(not path.is_absolute() and ".." not in path.parts
                    and "\\" not in row["path"] and ":" not in row["path"], "Unsafe manifest")
            require(row["path"] not in seen, "Duplicate manifest entry")
            seen.add(row["path"])
        files = {name.removeprefix("B_P1_scale_for_A/") for name in names if not name.endswith("/")}
        require(files == seen | {"README.md", "SHA256SUMS.csv", "handoff_checks.json"},
                "Missing or unlisted ZIP files")
        bundle.extractall(target)
    source = target / "B_P1_scale_for_A"
    for row in rows:
        path = source / row["path"]
        require(path.stat().st_size == int(row["bytes"])
                and file_sha256(path) == row["sha256"], f"Manifest mismatch: {row['path']}")
    return source, len(rows)


def function_ast(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    return ast.dump(next(node for node in tree.body
                         if isinstance(node, ast.FunctionDef) and node.name == name))


def verify_training(source, run_id, seed, evaluations, plan):
    directory = source / "artifacts/neural" / run_id
    training = read_json(directory / "training.json")
    test = read_json(directory / "test_evaluation.json")
    config = read_json(directory / "config.json")
    history = list(read_rows(directory / "history.jsonl"))
    require(training["status"] == test["status"] == "completed", f"Incomplete: {run_id}")
    require(training["run_id"] == test["training_run_id"] == run_id, "Run ID mismatch")
    require(training["seed"] == test["seed"] == seed, "Seed mismatch")
    require(canonical_sha256(config) == canonical_sha256(read_json(directory / "original_config.json"))
            == training["config_sha256"], "Configuration checksum mismatch")
    for key in ("data_version", "word_cache_version", "config_sha256", "checkpoint_sha256", "best_epoch"):
        require(training[key] == test[key], f"Training/test identity mismatch: {key}")
    require(training["data_version"] == plan["data_version"]
            and training["word_cache_version"] == plan["word_cache_version"], "Data version mismatch")
    require(training["training_samples"] == 49638 and training["validation_samples"] == 4970,
            "Training sample count mismatch")
    require(set(training["evaluations"]) == {"val"}, "Non-validation training evaluation")
    for split, evaluation in evaluations.items():
        meta = evaluation["metadata"]
        require(meta["run_config"] == config and meta["seed"] == seed, "Evaluation identity mismatch")
        record = training["evaluations"]["val"] if split == "val" else test
        require(record["prediction_sha256"] == meta["prediction_sha256"], "Prediction record mismatch")
    require([row["epoch"] for row in history] == list(range(1, len(history) + 1)),
            "Incomplete epoch sequence")
    require(len(history) == training["epochs_completed"] == training["last_epoch"], "Epoch count mismatch")
    best = max(history, key=lambda row: row["val_macro_f1"])
    require(best["epoch"] == training["best_epoch"], "Not earliest validation maximum")
    close(best["val_macro_f1"], training["best_validation_macro_f1"], "Best validation mismatch")
    close(best["val_macro_f1"], evaluations["val"]["metrics"]["macro_f1"], "Restored validation mismatch")
    best_score, stale, stop = -math.inf, 0, None
    parameters = config["hyperparameters"]
    for row in history:
        require(row["train_samples_seen"] == 49638, "Partial training epoch")
        for field in ("train_loss", "train_accuracy", "val_loss", "val_macro_f1", "val_accuracy", "epoch_seconds"):
            require(math.isfinite(row[field]) and row[field] >= 0, "Invalid epoch value")
        if row["val_macro_f1"] > best_score:
            best_score, stale = row["val_macro_f1"], 0
        else:
            stale += 1
        if stale >= parameters["patience"]:
            stop = row["epoch"]
            break
    require(len(history) <= parameters["max_epochs"]
            and (stop == len(history) if stop else len(history) == parameters["max_epochs"]),
            "Incorrect stopping rule")
    for relative, digest in training["source_sha256"].items():
        require(file_sha256(directory / "source" / relative) == digest, "Source snapshot mismatch")
    require(test["inference_script_sha256"] == plan["source_sha256"]["scripts/test_neural.py"],
            "Test inference source mismatch")
    start = datetime.fromisoformat(training["started_at_utc"])
    end = datetime.fromisoformat(training["completed_at_utc"])
    test_time = datetime.fromisoformat(evaluations["test"]["metadata"]["created_at_utc"])
    require(start < end < test_time, "Invalid recorded stage order")
    if "scaled" in run_id:
        require(datetime.fromisoformat(plan["registered_at_utc"]) < start, "Plan recorded after training")
        require(training["config_sha256"] == plan["config_sha256"], "Scaled plan config mismatch")
        for name, digest in training["source_sha256"].items():
            if name in plan["source_sha256"]:
                require(digest == plan["source_sha256"][name], "Scaled plan source mismatch")
    determinism = training["determinism"]
    require(determinism["python_numpy_torch_cuda_seeds"] == seed
            and determinism["dataloader_generator_seed"] == seed, "RNG seed mismatch")
    log_prefix = "_p1" if "scaled" in run_id else "_p0"
    log_path = source / "artifacts/logs" / f"{run_id}{log_prefix}_train.log"
    if not log_path.exists():
        log_path = source / "artifacts/logs" / f"{run_id}.log"
    text = log_path.read_text(encoding="utf-8-sig")
    records = []
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            records.append(record)
    require([row for row in records if "val_macro_f1" in row] == history, "Log/history mismatch")
    require(any(row.get("status") == "completed" and row.get("run_id") == run_id for row in records),
            "Missing training completion log")
    require("Traceback (most recent call last)" not in text, "Training traceback")
    test_log = source / "artifacts/logs" / f"{run_id}{log_prefix}_test.log"
    if test_log.exists():
        require("Traceback (most recent call last)" not in test_log.read_text(encoding="utf-8-sig"),
                "Test traceback")
    else:
        require(seed == 42 and "scaled" not in run_id, "Missing new test log")
    return training, test_time, config


def audit(archive, data_dir):
    with tempfile.TemporaryDirectory(prefix="scale-audit-") as temporary:
        source, count = unpack(archive, Path(temporary))
        plan = read_json(source / "results/p1_B/plan.json")
        manifest, truth = public_rows(data_dir)
        require(manifest["data_version"] == plan["data_version"], "Public data differs")
        controls = read_json(source / "results/p1_B/scale_controls.json")
        resource = read_json(source / "results/p1_B/scale_resource_manifest.json")
        require(canonical_sha256({k: v for k, v in resource.items() if k != "embedding_version"})
                == resource["embedding_version"], "Resource identity mismatch")
        require(resource == read_json(source / "artifacts/embeddings/fasttext_wiki_zh_300d_scaled_s42/manifest.json"),
                "Resource manifest copies differ")
        require(controls["scaling"] == resource["scale_transformation"], "Scaling metadata differs")
        scaling = controls["scaling"]
        close(scaling["factor"], scaling["target_mean_norm"] / scaling["covered_mean_norm_before"],
              "Scale factor arithmetic")
        require(math.isclose(scaling["target_mean_norm"], scaling["covered_mean_norm_after"],
                             rel_tol=1e-6, abs_tol=0), "Scale target mismatch")
        require(scaling["factor"] > 0 and scaling["covered_rows"] == 22804, "Invalid scale definition")
        require(controls["covered_file_unchanged"] and scaling["uncovered_unchanged"]
                and scaling["pad_zero"], "Recorded scale controls failed")
        for name in ("scripts/prepare_scaled_embeddings.py", "scripts/scale_embedding_utils.py"):
            require(file_sha256(source / name) == plan["source_sha256"][name], "Preparation source mismatch")
        configs, trainings, scores, test_times = {}, {}, {}, {}
        existing_predictions, existing_metrics = 0, 0
        for condition, model in CONDITIONS.items():
            for seed in SEEDS:
                run_id = f"{model}_s{seed}"
                evaluations = {}
                for split in ("val", "test"):
                    evaluation = verify_predictions(
                        source, run_id, split, truth[split], source / "results/shared_runs", plan["data_version"])
                    evaluations[split] = evaluation
                    require(evaluation["metadata"]["evaluator_sha256"] == {
                        name: plan["source_sha256"][f"scripts/{name}"] for name in ("evaluate.py", "common.py")
                    }, "Evaluator version mismatch")
                    scores[condition, seed, split] = evaluation["metrics"]
                    if condition != "scaled":
                        historical = ROOT / f"results/shared_runs/{run_id}_{split}/metrics.json"
                        require(historical.exists() and read_json(historical) == evaluation,
                                "Historical evaluation changed")
                        existing_metrics += 1
                        for relative in (f"results/predictions/{run_id}/{split}.csv",
                                         f"results/runs/{run_id}_{split}/scored_predictions.csv"):
                            local = ROOT / relative
                            if not local.exists() and seed == 42:
                                continue
                            require(local.exists() and file_sha256(local) == file_sha256(source / relative),
                                    f"Historical baseline differs: {relative}")
                            existing_predictions += 1
                training, test_time, config = verify_training(source, run_id, seed, evaluations, plan)
                trainings[condition, seed], test_times[condition, seed] = training, test_time
                configs[condition, seed] = config
        latest_train = max(datetime.fromisoformat(trainings["scaled", seed]["completed_at_utc"]) for seed in SEEDS)
        require(all(test_times["scaled", seed] > latest_train for seed in SEEDS),
                "Scaled test precedes completion of all three training runs")
        for seed, control in zip(SEEDS, controls["controls"]):
            original, scaled = trainings["original", seed], trainings["scaled", seed]
            require(original["initial_non_embedding_sha256"] == scaled["initial_non_embedding_sha256"]
                    == control["non_embedding_sha256"], "Non-embedding initialization mismatch")
            require(scaled["initial_embedding_sha256"] == controls["scaled_initial_embedding_sha256"],
                    "Scaled initialization record mismatch")
            require(original["trainable_parameter_count"] == scaled["trainable_parameter_count"],
                    "Trainable parameter mismatch")
            base, changed = configs["original", seed], configs["scaled", seed]
            exempt = {"experiment_id", "model_id", "description", "search_space", "embedding_source"}
            require({k: v for k, v in base.items() if k not in exempt}
                    == {k: v for k, v in changed.items() if k not in exempt}, "Control config changed")
            for condition in ("random", "original"):
                for key in ("hyperparameters", "max_tokens", "embedding_dimension", "embedding_trainable",
                            "word_cache_version", "selection_metric", "selected_checkpoint_rule"):
                    require(configs[condition, seed][key] == changed[key], f"Baseline control differs: {key}")
            for name in ("src/neural/models.py", "src/neural/data.py"):
                require(original["source_sha256"][name] == scaled["source_sha256"][name],
                        "Original/scaled model or data source mismatch")
            paths = [source / f"artifacts/neural/{CONDITIONS[c]}_s{seed}/source/scripts/train_neural.py"
                     for c in ("original", "scaled")]
            for name in ("make_loader", "set_seed", "run_validation"):
                require(function_ast(paths[0], name) == function_ast(paths[1], name), "Training helper changed")
        summary = read_csv(source / "results/p1_B/summary.csv")
        require(len(summary) == 6 and len({(r["condition"], r["split"]) for r in summary}) == 6,
                "Summary groups mismatch")
        verified_summary = []
        for row in summary:
            require(int(row["n"]) == 3 and row["seeds"] == "42;2026;3407", "Summary seeds mismatch")
            result = {"condition": row["condition"], "split": row["split"]}
            for metric in METRICS:
                values = [scores[row["condition"], seed, row["split"]][metric] for seed in SEEDS]
                for suffix, value in (("mean", statistics.mean(values)), ("std", statistics.stdev(values))):
                    close(row[f"{metric}_{suffix}"], value, "Summary calculation mismatch")
                    result[f"{metric}_{suffix}"] = value
            verified_summary.append(result)
        differences = read_csv(source / "results/p1_B/seed_differences.csv")
        require(len(differences) == 12, "Difference count mismatch")
        for row in differences:
            baseline = row["comparison"].removeprefix("scaled_minus_")
            seed, split = int(row["seed"]), row["split"]
            expected = 100 * (scores["scaled", seed, split]["macro_f1"] - scores[baseline, seed, split]["macro_f1"])
            close(row["delta_macro_f1_pp"], expected, "Seed difference mismatch")
        for row in read_csv(source / "results/p1_B/difference_summary.csv"):
            values = [float(r["delta_macro_f1_pp"]) for r in differences
                      if r["comparison"] == row["comparison"] and r["split"] == row["split"]]
            close(row["mean_delta_pp"], statistics.mean(values), "Mean difference mismatch")
            close(row["sample_std_delta_pp"], statistics.stdev(values), "Difference SD mismatch")
        return {
            "status": "ready_with_limitations",
            "archive_sha256": file_sha256(archive), "manifest_files_verified": count,
            "training_runs_verified": 9, "prediction_groups_verified": 18,
            "prediction_rows_verified": sum(len(rows) for rows in truth.values()) * 9,
            "historical_prediction_files_byte_identical": existing_predictions,
            "historical_evaluations_identical": existing_metrics,
            "summary": verified_summary,
            "limitations": [
                "No weights or embedding matrices: no independent forward inference or numerical matrix verification.",
                "Control hashes and timestamps are producer records, not independent execution attestation.",
                "DataLoader permutations were reconstructed, not logged during historical training.",
                "Random seed 42 lacks initial parameter hashes and a standalone test stdout log; source is retained.",
                "Historical random seed 42 source differs; embedding initialization RNG path is unchanged for random inputs.",
                "Three seeds and previously inspected test data: exploratory conclusions only.",
            ],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output", type=Path, default=ROOT / "results/p1_scale_handoff_audit/audit.json")
    args = parser.parse_args()
    report = audit(args.archive, args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(f"{report['status']}: {report['training_runs_verified']} runs, "
          f"{report['prediction_groups_verified']} groups, {report['prediction_rows_verified']} rows")
    print(args.output)


if __name__ == "__main__":
    main()
