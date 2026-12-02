import argparse
import ast
import csv
import importlib.util
import json
import re
import shutil
import time
from pathlib import Path

from train_neural import (
    ROOT, NewsDataset, canonical_sha256, evaluate, file_sha256,
    make_loader, read_json, run_validation, set_seed, torch, validate_inputs, write_json,
)


def run(arguments):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", arguments.run_id):
        raise ValueError("Invalid training run ID")
    started = time.perf_counter()
    output = ROOT / "artifacts" / "neural" / arguments.run_id
    metadata = read_json(output / "training.json")
    config = read_json(output / "config.json")
    if metadata["status"] != "completed" or "purpose" in config:
        raise ValueError("A completed full validation run is required")
    manifest = validate_inputs(config, arguments.data_dir, arguments.word_dir)
    if metadata["data_version"] != manifest["data_version"] or canonical_sha256(config) != metadata["config_sha256"]:
        raise ValueError("Training data or configuration changed")
    for relative, digest in metadata["source_sha256"].items():
        if file_sha256(output / "source" / relative) != digest:
            raise ValueError(f"Training source snapshot changed: {relative}")
    for relative in ("scripts/common.py", "scripts/evaluate.py", "src/neural/data.py"):
        if file_sha256(ROOT / relative) != metadata["source_sha256"][relative]:
            raise ValueError(f"Training implementation changed: {relative}")
    helper_trees = [ast.parse(path.read_text(encoding="utf-8-sig")) for path in (
        output / "source/scripts/train_neural.py", ROOT / "scripts/train_neural.py"
    )]
    for name in ("make_loader", "run_validation", "set_seed"):
        definitions = [next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
                       for tree in helper_trees]
        if ast.dump(definitions[0]) != ast.dump(definitions[1]):
            raise ValueError(f"Inference helper changed: {name}")
    if file_sha256(output / "best.pt") != metadata["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed")
    with (output / "history.jsonl").open(encoding="utf-8") as source:
        history = [json.loads(line) for line in source if line.strip()]
    selected = max(history, key=lambda item: item["val_macro_f1"])
    if (selected["epoch"], selected["val_macro_f1"]) != (metadata["best_epoch"], metadata["best_validation_macro_f1"]):
        raise ValueError("Checkpoint selection does not match validation history")
    evaluation_id = f"{arguments.run_id}_test"
    evaluation_root = ROOT / "results" / "runs"
    shared = ROOT / "results" / "shared_runs" / evaluation_id
    prediction_path = ROOT / "results" / "predictions" / arguments.run_id / "test.csv"
    record_path = output / "test_evaluation.json"
    for path in (evaluation_root / evaluation_id, shared, prediction_path, record_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite test output: {path}")
    if arguments.check_only:
        print(f"Prerequisites passed: {arguments.run_id}; selected epoch={metadata['best_epoch']}")
        return
    device = torch.device(arguments.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    parameters = config["hyperparameters"]
    torch.set_num_threads(parameters["cpu_threads"])
    set_seed(metadata["seed"])
    vocabulary_size = len(read_json(arguments.word_dir / "neural_word_vocab.json")["word_to_id"])
    label_count = len(manifest["protocol"]["labels"])
    specification = importlib.util.spec_from_file_location("training_models", output / "source/src/neural/models.py")
    training_models = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(training_models)
    model = training_models.build_model(config, vocabulary_size, label_count).to(device)
    model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
    dataset = NewsDataset(arguments.data_dir, arguments.word_dir, "test", config["max_tokens"])
    loader = make_loader(dataset, parameters["evaluation_batch_size"], False, metadata["seed"], parameters["num_workers"])
    print(f"Evaluating {arguments.run_id}: {len(dataset)} test samples, epoch {metadata['best_epoch']}", flush=True)
    _, _, predictions = run_validation(model, loader, device, label_count)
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
        "seed": metadata["seed"], "best_epoch": metadata["best_epoch"], "data_version": metadata["data_version"],
        "word_cache_version": config["word_cache_version"], "checkpoint_sha256": metadata["checkpoint_sha256"],
        "config_sha256": metadata["config_sha256"], "prediction_sha256": file_sha256(prediction_path),
        "inference_script_sha256": file_sha256(Path(__file__)), "input_statistics": dataset.statistics,
        "total_seconds": time.perf_counter() - started,
    })
    print(f"Completed: results/shared_runs/{evaluation_id}/", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test validation-selected word-level neural checkpoints without retraining")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--word-dir", type=Path, default=ROOT / "data" / "word_cache")
    parser.add_argument("--check-only", action="store_true")
    run(parser.parse_args())
