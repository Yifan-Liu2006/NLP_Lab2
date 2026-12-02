import argparse
import csv
import re
import shutil
import time
from pathlib import Path

from train_pretrained import (
    ROOT, QwenClassifier, QwenNewsDataset, canonical_sha256, evaluate,
    file_sha256, load_tokenizer, make_loader, parameter_digest, read_json,
    read_rows, seed_all, torch, validate, validate_resources, write_json,
)


def run(arguments):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", arguments.run_id):
        raise ValueError("Invalid training run ID")
    started = time.perf_counter()
    output = ROOT / "artifacts" / "pretrained_runs" / arguments.run_id
    metadata = read_json(output / "training.json")
    config = read_json(output / "config.json")
    if metadata["status"] != "completed" or "purpose" in config:
        raise ValueError("Test evaluation requires completed full validation training")
    manifest, resource = validate_resources(config, arguments.data_dir)
    if (manifest["data_version"], resource["resource_version"], canonical_sha256(config)) != (
        metadata["data_version"], metadata["resource_version"], metadata["config_sha256"]
    ):
        raise ValueError("Training data, model resource or configuration changed")
    for relative, expected in metadata["source_sha256"].items():
        if file_sha256(ROOT / relative) != expected:
            raise ValueError(f"Training implementation changed: {relative}")
    if file_sha256(output / "best.pt") != metadata["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed")
    history = read_json(output / "history.json")
    selected = max(history, key=lambda item: item["val_macro_f1"])
    if (selected["epoch"], selected["val_macro_f1"]) != (
        metadata["best_epoch"], metadata["best_validation_macro_f1"]
    ):
        raise ValueError("Checkpoint was not selected by validation Macro-F1")
    evaluation_id = f"{arguments.run_id}_test"
    evaluation_root = ROOT / "results" / "runs"
    shared = ROOT / "results" / "shared_runs" / evaluation_id
    prediction_path = ROOT / "results" / "predictions" / arguments.run_id / "test.csv"
    record_path = output / "test_evaluation.json"
    for path in (evaluation_root / evaluation_id, shared, prediction_path, record_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite test output: {path}")
    if arguments.check_only:
        print(f"Prerequisites passed; selected epoch={metadata['best_epoch']}; no test data read")
        return
    if file_sha256(arguments.data_dir / "test.jsonl") != manifest["artifacts_sha256"]["test.jsonl"]:
        raise ValueError("Public test split checksum mismatch")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required")
    seed_all(metadata["seed"])
    torch.set_num_threads(config["hyperparameters"]["cpu_threads"])
    tokenizer = load_tokenizer(ROOT / resource["local_path"])
    dataset = QwenNewsDataset(list(read_rows(arguments.data_dir / "test.jsonl")), tokenizer, config["max_tokens"])
    labels = read_json(arguments.data_dir / "label_mapping.json")["label_to_id"]
    model = QwenClassifier(ROOT / resource["local_path"], config, len(labels)).cuda()
    model.load_trainable_state(torch.load(output / "best.pt", map_location="cpu", weights_only=True))
    if parameter_digest(model, True) != metadata["selected_trainable_sha256"]:
        raise ValueError("Loaded adapter/classifier does not match selected weights")
    if parameter_digest(model, False) != metadata["frozen_backbone_sha256"]:
        raise ValueError("Loaded backbone does not match training")
    print(f"Evaluating {len(dataset)} test samples using epoch {metadata['best_epoch']}", flush=True)
    loader = make_loader(dataset, config["hyperparameters"]["evaluation_batch_size"], False, metadata["seed"])
    _, _, predictions = validate(model, loader, len(labels))
    with prediction_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["sample_id", "pred_label_id"])
        writer.writerows(zip(dataset.sample_ids, predictions.tolist()))
    evaluate(argparse.Namespace(data_dir=arguments.data_dir, split="test", predictions=prediction_path,
                                run_id=evaluation_id, model_id=config["model_id"], seed=metadata["seed"],
                                run_config=output / "config.json", output_root=evaluation_root))
    shared.mkdir(parents=True, exist_ok=False)
    for name in ("metrics.json", "per_class.csv", "confusion_matrix.csv"):
        shutil.copy2(evaluation_root / evaluation_id / name, shared / name)
    write_json(record_path, {
        "status": "completed", "training_run_id": arguments.run_id, "evaluation_run_id": evaluation_id,
        "seed": metadata["seed"], "best_epoch": metadata["best_epoch"],
        "data_version": manifest["data_version"], "resource_version": resource["resource_version"],
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "config_sha256": metadata["config_sha256"],
        "prediction_sha256": file_sha256(prediction_path),
        "inference_script_sha256": file_sha256(Path(__file__)),
        "input_statistics": dataset.statistics, "total_seconds": time.perf_counter() - started,
    })
    print(f"Completed: results/shared_runs/{evaluation_id}/", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate validation-selected Qwen weights on the fixed public test split")
    parser.add_argument("--run-id", required=True, help="Completed validation training run ID")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--check-only", action="store_true", help="Verify prerequisites without reading the test split")
    run(parser.parse_args())
