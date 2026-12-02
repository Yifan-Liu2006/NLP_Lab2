import argparse
import csv
import importlib.metadata
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from common import ROOT, canonical_sha256, classification_metrics, file_sha256, read_json, write_json
from evaluate import evaluate

sys.path.insert(0, str(ROOT))

from src.neural.data import NewsDataset, collate_news
from src.neural.embeddings import load_external_embeddings, tensor_sha256
from src.neural.models import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def validate_inputs(config, data_dir, word_dir):
    manifest = read_json(data_dir / "manifest.json")
    word_manifest = read_json(word_dir / "manifest.json")
    data_identity = {key: manifest[key] for key in (
        "protocol", "source_sha256", "implementation_sha256", "artifacts_sha256"
    )}
    if canonical_sha256(data_identity) != manifest["data_version"]:
        raise ValueError("Invalid public data manifest")
    word_identity = {key: value for key, value in word_manifest.items() if key != "word_cache_version"}
    if canonical_sha256(word_identity) != word_manifest["word_cache_version"]:
        raise ValueError("Invalid word cache manifest")
    if word_manifest["source_data_version"] != manifest["data_version"]:
        raise ValueError("Word cache and public data versions differ")
    if config["word_cache_version"] != word_manifest["word_cache_version"]:
        raise ValueError("Configuration does not match the public word cache")
    for name, digest in word_manifest["artifacts_sha256"].items():
        if file_sha256(word_dir / name) != digest:
            raise ValueError(f"Word cache checksum mismatch: {name}")
    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "label_mapping.json"):
        if file_sha256(data_dir / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"Public data checksum mismatch: {name}")
    if config["training_fraction"] != 1.0:
        raise ValueError("This baseline entry point supports only the complete public training set")
    if config["embedding_source"] is None and not config["embedding_trainable"]:
        raise ValueError("Random frozen embeddings are not a registered experiment")
    if config["max_tokens"] <= 0 or config["embedding_dimension"] <= 0:
        raise ValueError("Input length and embedding dimension must be positive")
    return manifest


def make_loader(dataset, batch_size, shuffle, seed, workers):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      collate_fn=collate_news, generator=generator, pin_memory=torch.cuda.is_available())


def run_validation(model, loader, device, label_count):
    model.eval()
    predictions = np.full(len(loader.dataset), -1, dtype=np.int64)
    total_loss = 0.0
    with torch.inference_mode():
        for input_ids, lengths, labels, indices in loader:
            logits = model(input_ids.to(device, non_blocking=True), lengths)
            total_loss += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum").item()
            predictions[indices.numpy()] = logits.argmax(dim=1).cpu().numpy()
    if np.any(predictions < 0):
        raise ValueError("Validation predictions do not cover the full split")
    metrics = classification_metrics(loader.dataset.labels.tolist(), predictions.tolist(), label_count)
    return total_loss / len(loader.dataset), metrics, predictions


def source_snapshot(output, config_path):
    paths = [ROOT / "scripts" / name for name in ("train_neural.py", "common.py", "evaluate.py")]
    if (ROOT / "scripts" / "prepare_embeddings.py").exists():
        paths.append(ROOT / "scripts" / "prepare_embeddings.py")
    paths.extend(sorted((ROOT / "src" / "neural").glob("*.py")))
    paths.extend([ROOT / "src" / "__init__.py", ROOT / "protocol.json", ROOT / "requirements-neural.txt"])
    hashes = {}
    for source in paths:
        relative = source.relative_to(ROOT)
        target = output / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[relative.as_posix()] = file_sha256(source)
    shutil.copy2(config_path, output / "original_config.json")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
            "source_sha256": hashes, "source_snapshot": str(output / "source")}


def train(arguments):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", arguments.run_id):
        raise ValueError("Invalid run ID")
    config = read_json(arguments.config)
    manifest = validate_inputs(config, arguments.data_dir, arguments.word_dir)
    embedding_weights, embedding_manifest = load_external_embeddings(
        config, ROOT, arguments.word_dir, read_json, file_sha256, canonical_sha256
    )
    if arguments.seed not in manifest["protocol"]["training_seeds"]:
        raise ValueError("Seed must be one of the registered public training seeds")
    if arguments.smoke_steps < 0:
        raise ValueError("smoke-steps must be nonnegative")
    if arguments.smoke_steps and arguments.predict_test:
        raise ValueError("Smoke runs cannot generate test predictions")
    if arguments.smoke_steps:
        config = {**config, "purpose": "diagnostic_smoke_only", "smoke_steps": arguments.smoke_steps}
    parameters = config["hyperparameters"]
    torch.set_num_threads(parameters["cpu_threads"])
    set_seed(arguments.seed)
    device = torch.device(arguments.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    output = ROOT / "artifacts" / ("smoke" if arguments.smoke_steps else "neural") / arguments.run_id
    prediction_root = ROOT / "results" / "predictions" / arguments.run_id
    evaluation_root = ROOT / "results" / ("smoke" if arguments.smoke_steps else "runs")
    shared_root = ROOT / "results" / "shared_runs"
    splits = ["val", "test"] if arguments.predict_test else ["val"]
    for split in splits:
        evaluation_id = f"{arguments.run_id}_{split}"
        if (evaluation_root / evaluation_id).exists() or (shared_root / evaluation_id).exists():
            raise FileExistsError(f"Evaluation run already exists: {evaluation_id}")
    if output.exists() or prediction_root.exists():
        raise FileExistsError("Training run already exists; choose a new run ID")
    output.mkdir(parents=True)
    prediction_root.mkdir(parents=True)
    write_json(output / "config.json", config)
    metadata = {
        "run_id": arguments.run_id, "seed": arguments.seed, "status": "loading_data",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_version": manifest["data_version"], "word_cache_version": config["word_cache_version"],
        "config_sha256": canonical_sha256(config), "command": sys.argv,
        "device": str(device), "torch_version": str(torch.__version__),
        "numpy_version": np.__version__, "python_version": sys.version,
        "package_versions": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "jieba")},
        "determinism": {
            "python_numpy_torch_cuda_seeds": arguments.seed,
            "dataloader_generator_seed": arguments.seed,
            "workers": parameters["num_workers"], "cudnn_benchmark": False,
            "cudnn_deterministic": True, "deterministic_algorithms": "warn_only",
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "limitation": "Warnings are logged for unsupported deterministic operations; cross-hardware equality is not guaranteed",
        },
        **source_snapshot(output, arguments.config),
    }
    if device.type == "cuda":
        metadata["gpu_name"] = torch.cuda.get_device_name(device)
        metadata["cuda_runtime"] = torch.version.cuda
        torch.cuda.reset_peak_memory_stats(device)
    write_json(output / "training.json", metadata)
    started = time.perf_counter()
    try:
        datasets = {split: NewsDataset(arguments.data_dir, arguments.word_dir, split, config["max_tokens"])
                    for split in ("train", "val")}
        write_json(output / "input_statistics.json", {split: dataset.statistics for split, dataset in datasets.items()})
        vocabulary_size = len(read_json(arguments.word_dir / "neural_word_vocab.json")["word_to_id"])
        label_count = len(manifest["protocol"]["labels"])
        model = build_model(config, vocabulary_size, label_count, weights=embedding_weights).to(device)
        initial_embeddings = model.embedding.weight.detach().cpu().clone()
        metadata["initial_embedding_sha256"] = tensor_sha256(initial_embeddings)
        metadata["initial_non_embedding_sha256"] = canonical_sha256({
            name: tensor_sha256(value) for name, value in model.state_dict().items() if name != "embedding.weight"
        })
        metadata["embedding_trainable"] = config["embedding_trainable"]
        metadata["trainable_parameter_count"] = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        if embedding_manifest is not None:
            write_json(output / "embedding_manifest.json", embedding_manifest)
            shutil.copy2(ROOT / config["embedding_source"]["manifest"], output / "embedding_manifest.original.json")
            metadata["embedding_version"] = embedding_manifest["embedding_version"]
        if parameters["optimizer"] != "AdamW" or parameters["precision"] != "float32":
            raise ValueError("Supported baseline optimizer/precision: AdamW, float32")
        optimizer = torch.optim.AdamW(model.parameters(), lr=parameters["learning_rate"],
                                     weight_decay=parameters["weight_decay"])
        train_loader = make_loader(datasets["train"], parameters["batch_size"], True,
                                   arguments.seed, parameters["num_workers"])
        validation_loader = make_loader(datasets["val"], parameters["evaluation_batch_size"], False,
                                        arguments.seed, parameters["num_workers"])
        metadata.update(status="training", parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                        training_samples=len(datasets["train"]), validation_samples=len(datasets["val"]))
        write_json(output / "training.json", metadata)
        print(json.dumps({"run_id": arguments.run_id, "device": str(device), "parameters": metadata["parameter_count"],
                          "train_samples": len(datasets["train"]), "val_samples": len(datasets["val"]) }), flush=True)
        best_f1 = -1.0
        best_epoch = None
        stale_epochs = 0
        history = []
        epochs = 1 if arguments.smoke_steps else parameters["max_epochs"]
        for epoch in range(1, epochs + 1):
            epoch_started = time.perf_counter()
            model.train()
            loss_sum = 0.0
            seen = 0
            correct = 0
            for step, (input_ids, lengths, labels, _) in enumerate(train_loader, 1):
                input_ids = input_ids.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(input_ids, lengths)
                loss = nn.functional.cross_entropy(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), parameters["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    model.embedding.weight[0].zero_()
                loss_sum += loss.item() * len(labels)
                correct += (logits.argmax(dim=1) == labels).sum().item()
                seen += len(labels)
                if step % 100 == 0:
                    print(json.dumps({"epoch": epoch, "step": step, "steps": len(train_loader),
                                      "train_loss": loss_sum / seen,
                                      "seconds": round(time.perf_counter() - epoch_started, 2)}), flush=True)
                if arguments.smoke_steps and step >= arguments.smoke_steps:
                    break
            validation_loss, validation_metrics, _ = run_validation(model, validation_loader, device, label_count)
            record = {"epoch": epoch, "train_samples_seen": seen, "train_loss": loss_sum / seen,
                      "train_accuracy": correct / seen, "val_loss": validation_loss,
                      "val_macro_f1": validation_metrics["macro_f1"], "val_accuracy": validation_metrics["accuracy"],
                      "epoch_seconds": time.perf_counter() - epoch_started}
            history.append(record)
            with (output / "history.jsonl").open("a", encoding="utf-8") as history_file:
                history_file.write(json.dumps(record) + "\n")
            if validation_metrics["macro_f1"] > best_f1:
                best_f1 = validation_metrics["macro_f1"]
                best_epoch = epoch
                stale_epochs = 0
                torch.save(model.state_dict(), output / "best.pt")
            else:
                stale_epochs += 1
            metadata.update(last_epoch=epoch, best_epoch=best_epoch, best_validation_macro_f1=best_f1)
            write_json(output / "training.json", metadata)
            print(json.dumps(record), flush=True)
            if stale_epochs >= parameters["patience"]:
                break
        model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
        final_embeddings = model.embedding.weight.detach().cpu()
        metadata["selected_embedding_sha256"] = tensor_sha256(final_embeddings)
        metadata["embedding_delta_l2"] = float(torch.linalg.vector_norm(final_embeddings - initial_embeddings))
        if not config["embedding_trainable"] and not torch.equal(initial_embeddings, final_embeddings):
            raise ValueError("Frozen embeddings changed during training")
        if torch.count_nonzero(final_embeddings[0]).item() != 0:
            raise ValueError("PAD embedding changed during training")
        metadata["evaluations"] = {}
        for split in splits:
            if split not in datasets:
                datasets[split] = NewsDataset(arguments.data_dir, arguments.word_dir, split, config["max_tokens"])
            loader = make_loader(datasets[split], parameters["evaluation_batch_size"], False,
                                 arguments.seed, parameters["num_workers"])
            _, _, predictions = run_validation(model, loader, device, label_count)
            prediction_path = prediction_root / f"{split}.csv"
            with prediction_path.open("w", encoding="utf-8", newline="") as target:
                writer = csv.writer(target)
                writer.writerow(["sample_id", "pred_label_id"])
                writer.writerows(zip(datasets[split].sample_ids, predictions.tolist()))
            evaluation_id = f"{arguments.run_id}_{split}"
            evaluate(argparse.Namespace(data_dir=arguments.data_dir, split=split, predictions=prediction_path,
                                        run_id=evaluation_id, model_id=config["model_id"], seed=arguments.seed,
                                        run_config=output / "config.json", output_root=evaluation_root))
            evaluation_output = evaluation_root / evaluation_id
            if not arguments.smoke_steps:
                shared_output = shared_root / evaluation_id
                shared_output.mkdir(parents=True, exist_ok=False)
                for name in ("metrics.json", "per_class.csv", "confusion_matrix.csv"):
                    shutil.copy2(evaluation_output / name, shared_output / name)
            metadata["evaluations"][split] = {"run_id": evaluation_id, "predictions": str(prediction_path),
                                               "prediction_sha256": file_sha256(prediction_path)}
        write_json(output / "input_statistics.json", {split: dataset.statistics for split, dataset in datasets.items()})
        metadata.update(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                        total_seconds=time.perf_counter() - started, epochs_completed=len(history),
                        checkpoint_sha256=file_sha256(output / "best.pt"))
        if device.type == "cuda":
            metadata["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated(device)
        write_json(output / "training.json", metadata)
        print(json.dumps({"status": "completed", "run_id": arguments.run_id, "best_epoch": best_epoch,
                          "best_val_macro_f1": best_f1, "seconds": metadata["total_seconds"]}), flush=True)
    except BaseException as error:
        metadata.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                        error=f"{type(error).__name__}: {error}", total_seconds=time.perf_counter() - started)
        write_json(output / "training.json", metadata)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train B's word-level neural baselines and use the public evaluator")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--word-dir", type=Path, default=ROOT / "data" / "word_cache")
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--predict-test", action="store_true", help="Use only after final configuration registration")
    train(parser.parse_args())
