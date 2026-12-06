"""Verify and optionally import B's immutable multi-seed prediction/log archive."""

import argparse
import csv
import json
import math
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from aggregate_a9 import close, read_csv, validate_evaluation, write_csv
from common import ROOT, canonical_sha256, classification_metrics, file_sha256, read_json, read_rows, write_json


def extract_checked(archive, target):
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive members")
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                raise ValueError(f"Unsafe archive path: {name}")
            if not path.parts or path.parts[0] != "B_multiseed_for_A":
                raise ValueError(f"Unexpected archive root: {name}")
        bundle.extractall(target)
    source = target / "B_multiseed_for_A"
    manifest = read_csv(source / "SHA256SUMS.csv")
    seen = set()
    for row in manifest:
        relative = PurePosixPath(row["path"])
        if relative.is_absolute() or ".." in relative.parts or "\\" in row["path"] or ":" in row["path"]:
            raise ValueError("Unsafe manifest path")
        if row["path"] in seen:
            raise ValueError("Duplicate manifest path")
        seen.add(row["path"])
        path = source.joinpath(*relative.parts)
        if path.stat().st_size != int(row["bytes"]) or file_sha256(path) != row["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {row['path']}")
    files = {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}
    if files != seen | {"README.md", "checks.json", "SHA256SUMS.csv"}:
        raise ValueError("Archive contains missing or unlisted files")
    return source, len(manifest)


def public_rows(data_dir):
    manifest = read_json(data_dir / "manifest.json")
    result = {}
    for split in ("val", "test"):
        path = data_dir / f"{split}.jsonl"
        if file_sha256(path) != manifest["artifacts_sha256"][path.name]:
            raise ValueError(f"Public split hash mismatch: {split}")
        rows = list(read_rows(path))
        result[split] = {r["sample_id"]: r for r in rows}
        if len(result[split]) != len(rows):
            raise ValueError("Duplicate public IDs")
    return manifest, result


def verify_predictions(source, run_id, split, expected, shared_root, data_version):
    directory = source / "results/runs" / f"{run_id}_{split}"
    result = read_json(directory / "metrics.json")
    shared = shared_root / directory.name / "metrics.json"
    if result != read_json(shared):
        raise ValueError(f"Handoff/shared metrics mismatch: {run_id}/{split}")
    if result["metadata"]["data_version"] != data_version:
        raise ValueError("Prediction data version mismatch")
    validate_evaluation(directory / "metrics.json", result)
    raw_path = source / "results/predictions" / run_id / f"{split}.csv"
    if file_sha256(raw_path) != result["metadata"]["prediction_sha256"]:
        raise ValueError("Raw prediction checksum mismatch")
    raw = {}
    for row in read_csv(raw_path):
        key = row["sample_id"]
        if key in raw or key not in expected:
            raise ValueError("Duplicate or unknown raw prediction ID")
        raw[key] = int(row["pred_label_id"])
    scored, truth, guesses = {}, [], []
    for row in read_csv(directory / "scored_predictions.csv"):
        key = row["sample_id"]
        if key in scored or key not in expected:
            raise ValueError("Duplicate or unknown scored prediction ID")
        actual, guess = int(row["true_label_id"]), int(row["pred_label_id"])
        if (actual != expected[key]["label_id"] or guess != raw.get(key)
                or int(row["char_length"]) != expected[key]["char_length"]
                or row["correct"] != str(int(actual == guess))):
            raise ValueError(f"Prediction/public-row mismatch: {key}")
        scored[key] = guess
        truth.append(actual)
        guesses.append(guess)
    if set(raw) != set(expected) or set(scored) != set(expected):
        raise ValueError("Incomplete prediction IDs")
    calculated = classification_metrics(truth, guesses, 10)
    if calculated["confusion_matrix"] != result["metrics"]["confusion_matrix"]:
        raise ValueError("Raw prediction confusion mismatch")
    for field in ("macro_precision", "macro_recall", "macro_f1", "accuracy", "weighted_f1"):
        close(calculated[field], result["metrics"][field], field)
    return result


def verify_training(source, item, evaluations, plan):
    run_id = item["run_id"]
    directory = source / "artifacts/neural" / run_id
    training = read_json(directory / "training.json")
    config = read_json(directory / "config.json")
    test = read_json(directory / "test_evaluation.json")
    history = list(read_rows(directory / "history.jsonl"))
    if training["status"] != "completed" or test["status"] != "completed":
        raise ValueError(f"Incomplete training/test: {run_id}")
    for field in ("seed", "data_version", "word_cache_version", "config_sha256"):
        if training[field] != item[field] or test[field] != item[field]:
            raise ValueError(f"Training identity mismatch: {field}")
    if training["run_id"] != run_id or test["training_run_id"] != run_id:
        raise ValueError("Training run ID mismatch")
    if canonical_sha256(config) != item["config_sha256"]:
        raise ValueError("Training config hash mismatch")
    if canonical_sha256(read_json(directory / "original_config.json")) != item["config_sha256"]:
        raise ValueError("Original training config mismatch")
    for result in evaluations.values():
        if result["metadata"]["run_config"] != config:
            raise ValueError("Training/evaluation config mismatch")
    if set(training["evaluations"]) != {"val"}:
        raise ValueError("Training included non-validation evaluation")
    if training["evaluations"]["val"]["prediction_sha256"] != evaluations["val"]["metadata"]["prediction_sha256"]:
        raise ValueError("Training validation prediction mismatch")
    if test["prediction_sha256"] != evaluations["test"]["metadata"]["prediction_sha256"]:
        raise ValueError("Test prediction mismatch")
    if training["checkpoint_sha256"] != test["checkpoint_sha256"]:
        raise ValueError("Test checkpoint differs from recorded training checkpoint")
    if training["training_samples"] != 49638 or training["validation_samples"] != 4970:
        raise ValueError("Training sample count mismatch")
    parameters = config["hyperparameters"]
    if not history or [h["epoch"] for h in history] != list(range(1, len(history) + 1)):
        raise ValueError("Incomplete or unordered history")
    if len(history) != training["epochs_completed"] or len(history) != training["last_epoch"]:
        raise ValueError("Recorded epoch count mismatch")
    best = max(history, key=lambda row: row["val_macro_f1"])
    if best["epoch"] != training["best_epoch"] or best["epoch"] != test["best_epoch"]:
        raise ValueError("Checkpoint is not earliest validation maximum")
    close(best["val_macro_f1"], training["best_validation_macro_f1"], "best validation")
    close(best["val_macro_f1"], evaluations["val"]["metrics"]["macro_f1"], "restored validation")
    stale, best_score, stop_epoch = 0, -math.inf, None
    for row in history:
        if row["train_samples_seen"] != 49638:
            raise ValueError("Incomplete training epoch")
        for field in ("train_loss", "train_accuracy", "val_loss", "val_macro_f1", "val_accuracy", "epoch_seconds"):
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"Invalid history value: {field}")
        if row["val_macro_f1"] > best_score:
            best_score, stale = row["val_macro_f1"], 0
        else:
            stale += 1
        if stale >= parameters["patience"]:
            stop_epoch = row["epoch"]
            break
    if stop_epoch is not None and stop_epoch != len(history):
        raise ValueError("Training continued past early stopping")
    if len(history) > parameters["max_epochs"] or (
            stop_epoch is None and len(history) != parameters["max_epochs"]):
        raise ValueError("Training stopped before registered condition")
    stop_reason = "early_stopping" if stop_epoch is not None else "maximum_epochs"
    for name, digest in training["source_sha256"].items():
        snapshot = directory / "source" / name
        if file_sha256(snapshot) != digest:
            raise ValueError(f"Training source snapshot mismatch: {name}")
        if name in plan["source_sha256"] and digest != plan["source_sha256"][name]:
            raise ValueError(f"Training source differs from registered plan: {name}")
    if test["inference_script_sha256"] != plan["source_sha256"]["scripts/test_neural.py"]:
        raise ValueError("Test inference source differs from registered plan")
    if datetime.fromisoformat(training["completed_at_utc"]) <= datetime.fromisoformat(training["started_at_utc"]):
        raise ValueError("Invalid training timestamps")
    if datetime.fromisoformat(evaluations["test"]["metadata"]["created_at_utc"]) <= datetime.fromisoformat(training["completed_at_utc"]):
        raise ValueError("Test evaluation precedes training completion")
    if item["embedding_version"]:
        embedding = read_json(directory / "embedding_manifest.json")
        if embedding["embedding_version"] != item["embedding_version"]:
            raise ValueError("External embedding version mismatch")
        if config["embedding_oov_seed"] != 42:
            raise ValueError("External OOV seed is not fixed")
        if not config["embedding_trainable"] and training["embedding_delta_l2"] != 0:
            raise ValueError("Frozen embedding changed")
    determinism = training["determinism"]
    if (determinism["python_numpy_torch_cuda_seeds"] != item["seed"]
            or determinism["dataloader_generator_seed"] != item["seed"]):
        raise ValueError("Training RNG seed mismatch")
    train_log = (source / "artifacts/logs" / f"{run_id}_p0_train.log").read_text(encoding="utf-8")
    test_log = (source / "artifacts/logs" / f"{run_id}_p0_test.log").read_text(encoding="utf-8")
    records = []
    for line in train_log.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    if [r for r in records if "val_macro_f1" in r] != history:
        raise ValueError("Training stdout/history mismatch")
    if not any(r.get("status") == "completed" and r.get("run_id") == run_id for r in records):
        raise ValueError("No training completion record in stdout")
    if "Traceback (most recent call last)" in train_log + test_log:
        raise ValueError("Unresolved traceback in stage log")
    if not any(line.startswith("{") for line in test_log.splitlines()):
        raise ValueError("Missing test stage record")
    return {
        "run_id": run_id, "seed": item["seed"], "best_epoch": best["epoch"],
        "epochs_completed": len(history), "stop_reason": stop_reason,
        "reached_max_epochs": len(history) == parameters["max_epochs"],
        "best_validation_macro_f1": best["val_macro_f1"],
        "test_macro_f1": evaluations["test"]["metrics"]["macro_f1"],
        "training_seconds": training["total_seconds"], "test_seconds": test["total_seconds"],
        "peak_gpu_memory_bytes": training["peak_gpu_memory_bytes"],
        "parameter_count": training["parameter_count"],
        "trainable_parameter_count": training["trainable_parameter_count"],
        "gpu_name": training["gpu_name"], "torch_version": training["torch_version"],
        "deterministic_algorithms": determinism["deterministic_algorithms"],
        "checkpoint_sha256": training["checkpoint_sha256"],
        "checkpoint_present": (directory / "best.pt").exists(),
        "training_sha256": file_sha256(directory / "training.json"),
        "history_sha256": file_sha256(directory / "history.jsonl"),
        "train_log_sha256": file_sha256(source / "artifacts/logs" / f"{run_id}_p0_train.log"),
        "test_log_sha256": file_sha256(source / "artifacts/logs" / f"{run_id}_p0_test.log"),
    }


def import_files(source):
    pairs = [(path, ROOT / path.relative_to(source)) for folder in (
        "results/runs", "results/predictions", "artifacts")
        for path in (source / folder).rglob("*") if path.is_file()]
    for incoming, target in pairs:
        if target.exists() and file_sha256(incoming) != file_sha256(target):
            raise ValueError(f"Refusing to overwrite different local file: {target}")
    for incoming, target in pairs:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(incoming, target)
    return len(pairs)


def audit(archive, data_dir, shared_root, output_dir, do_import=False):
    plan = read_json(ROOT / "results/p0/B_multiseed_plan.json")
    public_manifest, expected = public_rows(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        source, files_checked = extract_checked(archive, Path(temporary))
        if read_json(source / "results/p0/B_multiseed_plan.json") != plan:
            raise ValueError("Handoff registration plan mismatch")
        rows = []
        for item in plan["runs"]:
            evaluations = {
                split: verify_predictions(source, item["run_id"], split, expected[split],
                                          shared_root, public_manifest["data_version"])
                for split in ("val", "test")}
            rows.append(verify_training(source, item, evaluations, plan))
        provided = read_json(source / "checks.json")
        claimed = {row["run_id"]: row for row in provided["runs"]}
        if provided["status"] != "passed" or set(claimed) != {row["run_id"] for row in rows}:
            raise ValueError("Provided checks do not cover registered runs")
        for row in rows:
            for field in ("seed", "best_epoch", "epochs_completed", "stop_reason", "training_seconds", "test_seconds"):
                if row[field] != claimed[row["run_id"]][field]:
                    raise ValueError(f"Provided check disagrees: {field}")
        copied = import_files(source) if do_import else 0
        write_csv(output_dir / "training_audit.csv", rows)
        result = {
            "status": "passed", "archive_sha256": file_sha256(archive),
            "manifest_files_verified": files_checked, "training_runs_verified": len(rows),
            "raw_and_scored_prediction_pairs_verified": len(rows) * 2,
            "predicted_rows_verified": sum(len(v) for v in expected.values()) * len(rows),
            "data_version": public_manifest["data_version"],
            "checks": ["archive hashes", "public split hashes", "ID/truth/length/correctness alignment",
                       "raw prediction hashes", "shared metric equality", "confusion and P/R/F1 recomputation",
                       "registered configs/seeds/source snapshots", "validation-only checkpoint selection",
                       "earliest maximum and stopping rule", "train stdout/history consistency",
                       "recorded train/test checkpoint hash equality"],
            "runs_reaching_max_epochs": [r["run_id"] for r in rows if r["reached_max_epochs"]],
            "local_files_imported_or_reused": copied,
            "implementation_sha256": file_sha256(Path(__file__)),
            "limitations": [
                "No best.pt in handoff: cannot hash actual weights or rerun forward inference.",
                "Logs and metadata support the recorded procedure; they do not independently prove execution.",
                "deterministic_algorithms=warn_only; cross-hardware bitwise equality is not guaranteed.",
                "Reaching maximum epochs is not evidence of convergence.",
            ],
        }
        write_json(output_dir / "handoff_audit.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "results/handoffs/B_multiseed_for_A.zip")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--shared-root", type=Path, default=ROOT / "results/shared_runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/a9_multiseed")
    parser.add_argument("--import-files", action="store_true")
    args = parser.parse_args()
    audit(args.archive, args.data_dir, args.shared_root, args.output_dir, args.import_files)
