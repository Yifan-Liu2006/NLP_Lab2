import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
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
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from common import ROOT, canonical_sha256, classification_metrics, file_sha256, read_json, read_rows, write_json
from evaluate import evaluate

sys.path.insert(0, str(ROOT))

from src.pretrained.qwen import QwenClassifier, QwenCollator, QwenNewsDataset, load_tokenizer


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def validate_resources(config, data_dir):
    if config["training_fraction"] != 1.0:
        raise ValueError("Only full public training split is registered")
    manifest = read_json(data_dir / "manifest.json")
    identity = {key: manifest[key] for key in ("protocol", "source_sha256", "implementation_sha256", "artifacts_sha256")}
    if canonical_sha256(identity) != manifest["data_version"]:
        raise ValueError("Public data manifest identity mismatch")
    if manifest["protocol"] != read_json(ROOT / "protocol.json"):
        raise ValueError("Public protocol differs from prepared data")
    for name in ("train.jsonl", "val.jsonl", "label_mapping.json"):
        if file_sha256(data_dir / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"Public data checksum mismatch: {name}")
    resource = read_json(ROOT / config["resource_manifest"])
    identity = {key: value for key, value in resource.items() if key != "resource_version"}
    if canonical_sha256(identity) != resource["resource_version"]:
        raise ValueError("Model resource identity mismatch")
    if (config["pretrained_model_id"], config["pretrained_model_revision"]) != (resource["model_id"], resource["revision"]):
        raise ValueError("Model ID or revision differs from configuration")
    for name, expected in resource["files_sha256"].items():
        if file_sha256(ROOT / resource["local_path"] / name) != expected:
            raise ValueError(f"Pinned model file checksum mismatch: {name}")
    return manifest, resource


def source_hashes():
    paths = [ROOT / "scripts" / name for name in ("train_pretrained.py", "prepare_qwen.py", "common.py", "evaluate.py")]
    paths.extend(sorted((ROOT / "src" / "pretrained").glob("*.py")))
    paths.extend([ROOT / "src" / "__init__.py", ROOT / "protocol.json", ROOT / "requirements-pretrained.txt"])
    return {path.relative_to(ROOT).as_posix(): file_sha256(path) for path in paths}


def parameter_digest(model, trainable):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad == trainable:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def save_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def make_loader(dataset, batch_size, shuffle, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      num_workers=0, pin_memory=True, collate_fn=QwenCollator(dataset.pad_token_id))


def validate(model, loader, label_count):
    model.eval()
    predictions = np.full(len(loader.dataset), -1, dtype=np.int64)
    loss_sum = 0.0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for input_ids, mask, labels, indices in loader:
            logits = model(input_ids.cuda(non_blocking=True), mask.cuda(non_blocking=True)).float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite validation logits")
            loss_sum += nn.functional.cross_entropy(logits, labels.cuda(), reduction="sum").item()
            predictions[indices.numpy()] = logits.argmax(dim=-1).cpu().numpy()
    if np.any(predictions < 0):
        raise ValueError("Incomplete validation predictions")
    metrics = classification_metrics(loader.dataset.labels.tolist(), predictions.tolist(), label_count)
    return loss_sum / len(predictions), metrics, predictions


def padding_check(model, dataset):
    model.eval()
    collator = QwenCollator(dataset.pad_token_id)
    batch = collator([dataset[0], dataset[1]])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(batch[0].cuda(), batch[1].cuda()).float()
        extra_ids = nn.functional.pad(batch[0], (0, 16), value=dataset.pad_token_id).cuda()
        extra_mask = nn.functional.pad(batch[1], (0, 16)).cuda()
        extra_logits = model(extra_ids, extra_mask).float()
        difference = (logits - extra_logits).abs().max().item()
        relative_difference = float(torch.linalg.vector_norm(logits - extra_logits) / torch.linalg.vector_norm(logits).clamp(min=1e-12))
        if relative_difference > 0.05:
            raise AssertionError("BF16 right-padding relative logit drift exceeds 5%")
    original_dtypes = {name: parameter.dtype for name, parameter in model.named_parameters()}
    try:
        model.float()
        with torch.inference_mode():
            reference = model(batch[0].cuda(), batch[1].cuda())
            reference_extra = model(extra_ids, extra_mask)
            reference_difference = (reference - reference_extra).abs().max().item()
            if not torch.allclose(reference, reference_extra, atol=1e-4, rtol=1e-4):
                raise AssertionError("FP32 reference reveals an actual padding/masking error")
    finally:
        for name, parameter in model.named_parameters():
            parameter.data = parameter.data.to(original_dtypes[name])
    torch.cuda.empty_cache()
    return {"status": "passed", "bf16_max_abs_logit_difference": difference,
            "bf16_relative_l2_difference": relative_difference,
            "fp32_max_abs_logit_difference": reference_difference, "fp32_atol_rtol": 1e-4,
            "note": "BF16 SDPA/GEMM may change with padded shape; structural invariance checked separately in FP32"}


def train(arguments):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", arguments.run_id):
        raise ValueError("Invalid run ID")
    if arguments.smoke_updates < 0:
        raise ValueError("smoke-updates must be nonnegative")
    config = read_json(arguments.config)
    manifest, resource = validate_resources(config, arguments.data_dir)
    if arguments.seed not in manifest["protocol"]["training_seeds"]:
        raise ValueError("Unregistered training seed")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This registered BF16 experiment requires a BF16-capable CUDA GPU")
    parameters = config["hyperparameters"]
    if parameters["batch_size"] * parameters["gradient_accumulation_steps"] != parameters["effective_batch_size"]:
        raise ValueError("Effective batch size does not match accumulation policy")
    if parameters["optimizer"] != "AdamW" or parameters["attention_implementation"] != "sdpa":
        raise ValueError("Unsupported registered optimizer or attention implementation")
    if arguments.smoke_updates:
        config = {**config, "purpose": "diagnostic_smoke_only", "smoke_optimizer_updates": arguments.smoke_updates}
    torch.set_num_threads(parameters["cpu_threads"])
    seed_all(arguments.seed)
    output = ROOT / "artifacts" / ("smoke" if arguments.smoke_updates else "pretrained_runs") / arguments.run_id
    prediction_root = ROOT / "results" / "predictions" / arguments.run_id
    evaluation_root = ROOT / "results" / ("smoke" if arguments.smoke_updates else "runs")
    evaluation_id = f"{arguments.run_id}_val"
    shared_output = ROOT / "results" / "shared_runs" / evaluation_id
    if (evaluation_root / evaluation_id).exists() or shared_output.exists():
        raise FileExistsError("Evaluation already exists; do not overwrite a completed run")
    hashes = source_hashes()
    if arguments.resume:
        metadata = read_json(output / "training.json")
        if metadata["config_sha256"] != canonical_sha256(config) or metadata["seed"] != arguments.seed:
            raise ValueError("Resume configuration or seed differs")
        if metadata["source_sha256"] != hashes or metadata["resource_version"] != resource["resource_version"]:
            raise ValueError("Resume source/resource differs; retain the original implementation")
        if metadata["data_version"] != manifest["data_version"] or metadata["status"] == "completed":
            raise ValueError("Resume data version differs or run is complete")
        if not (output / "resume.pt").exists():
            raise FileNotFoundError("No resumable optimizer checkpoint exists")
    else:
        if output.exists() or prediction_root.exists():
            raise FileExistsError("Run already exists; use --resume or a new run ID")
        output.mkdir(parents=True)
        prediction_root.mkdir(parents=True)
        write_json(output / "config.json", config)
        write_json(output / "resource_manifest.json", resource)
        for relative in hashes:
            target = output / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
        metadata = {
            "run_id": arguments.run_id, "seed": arguments.seed, "status": "loading",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_sha256": canonical_sha256(config), "data_version": manifest["data_version"],
            "resource_version": resource["resource_version"], "model_id": resource["model_id"], "revision": resource["revision"],
            "source_sha256": hashes, "git_commit": commit.stdout.strip(), "git_dirty": bool(dirty.stdout.strip()),
            "package_versions": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "peft", "accelerate", "numpy", "safetensors", "huggingface_hub")},
            "gpu_name": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda,
            "determinism": {"seed": arguments.seed, "dataloader_epoch_seed": "seed+epoch",
                            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                            "deterministic_algorithms": "warn_only", "cudnn_deterministic": True,
                            "cudnn_benchmark": False, "limitation": "SDPA and BF16 may vary across hardware; unsupported deterministic ops warn"},
            "command": sys.argv,
        }
    write_json(output / "training.json", metadata)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        model_path = ROOT / resource["local_path"]
        tokenizer = load_tokenizer(model_path)
        datasets = {split: QwenNewsDataset(list(read_rows(arguments.data_dir / f"{split}.jsonl")), tokenizer, config["max_tokens"])
                    for split in ("train", "val")}
        write_json(output / "input_statistics.json", {split: dataset.statistics for split, dataset in datasets.items()})
        label_count = len(manifest["protocol"]["labels"])
        model = QwenClassifier(model_path, config, label_count).cuda()
        trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
        if any(parameter.dtype != torch.float32 for _, parameter in trainable):
            raise ValueError("LoRA and classifier parameters must remain float32")
        if any("lora_" not in name and not name.startswith("classifier.") for name, _ in trainable):
            raise ValueError("Unexpected trainable base model parameter")
        groups = [
            {"params": [parameter for name, parameter in trainable if not name.startswith("classifier.")], "lr": parameters["learning_rate"]},
            {"params": list(model.classifier.parameters()), "lr": parameters["classifier_learning_rate"]},
        ]
        optimizer = torch.optim.AdamW(groups, weight_decay=parameters["weight_decay"])
        steps_per_epoch = math.ceil(len(datasets["train"]) / parameters["batch_size"])
        updates_per_epoch = math.ceil(steps_per_epoch / parameters["gradient_accumulation_steps"])
        maximum_updates = updates_per_epoch * parameters["max_epochs"]
        scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(maximum_updates * parameters["warmup_ratio"]), maximum_updates)
        validation_loader = make_loader(datasets["val"], parameters["evaluation_batch_size"], False, arguments.seed)
        if not arguments.resume:
            metadata.update(
                total_parameters=sum(parameter.numel() for parameter in model.parameters()),
                trainable_parameters=sum(parameter.numel() for _, parameter in trainable),
                trainable_parameter_names=[name for name, _ in trainable],
                frozen_backbone_sha256=parameter_digest(model, False),
                initial_trainable_sha256=parameter_digest(model, True),
                padding_check=padding_check(model, datasets["val"]),
                tokenizer_ids={"pad": tokenizer.pad_token_id, "eos": tokenizer.eos_token_id},
                steps_per_epoch=steps_per_epoch, updates_per_epoch=updates_per_epoch,
                maximum_optimizer_updates=maximum_updates,
            )
        epoch_start, next_batch, global_update = 1, 0, 0
        best_f1, best_epoch, stale_epochs = -1.0, None, 0
        loss_sum, seen, correct = 0.0, 0, 0
        history = []
        if arguments.resume:
            checkpoint = torch.load(output / "resume.pt", map_location="cpu", weights_only=False)
            model.load_trainable_state(checkpoint["trainable_state"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            epoch_start, next_batch = checkpoint["epoch"], checkpoint["next_batch"]
            global_update = checkpoint["global_update"]
            best_f1, best_epoch, stale_epochs = checkpoint["best_f1"], checkpoint["best_epoch"], checkpoint["stale_epochs"]
            loss_sum, seen, correct = checkpoint["loss_sum"], checkpoint["seen"], checkpoint["correct"]
            history = checkpoint["history"]
            random.setstate(checkpoint["python_rng"])
            np.random.set_state(checkpoint["numpy_rng"])
            torch.set_rng_state(checkpoint["torch_rng"])
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
            del checkpoint
        def save_resume(epoch, batch, epoch_loss, epoch_seen, epoch_correct):
            save_checkpoint(output / "resume.pt", {
                "trainable_state": model.trainable_state(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "epoch": epoch, "next_batch": batch, "global_update": global_update,
                "best_f1": best_f1, "best_epoch": best_epoch, "stale_epochs": stale_epochs,
                "loss_sum": epoch_loss, "seen": epoch_seen, "correct": epoch_correct, "history": history,
                "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            })
        metadata.update(status="training", resumed=arguments.resume)
        write_json(output / "training.json", metadata)
        print(json.dumps({"run_id": arguments.run_id, "trainable_parameters": metadata["trainable_parameters"],
                          "total_parameters": metadata["total_parameters"], "epoch_start": epoch_start,
                          "native_input_statistics": datasets["train"].statistics}), flush=True)
        epochs = 1 if arguments.smoke_updates else parameters["max_epochs"]
        for epoch in range(epoch_start, epochs + 1):
            epoch_started = time.perf_counter()
            model.train()
            loader = make_loader(datasets["train"], parameters["batch_size"], True, arguments.seed + epoch)
            optimizer.zero_grad(set_to_none=True)
            accumulation = parameters["gradient_accumulation_steps"]
            for batch_index, (input_ids, mask, labels, _) in enumerate(loader):
                if batch_index < next_batch:
                    continue
                group_start = (batch_index // accumulation) * accumulation
                group_end = min(group_start + accumulation, len(loader))
                group_samples = min(group_end * parameters["batch_size"], len(datasets["train"])) - group_start * parameters["batch_size"]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids.cuda(non_blocking=True), mask.cuda(non_blocking=True)).float()
                    labels = labels.cuda(non_blocking=True)
                    loss = nn.functional.cross_entropy(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                (loss * (len(labels) / group_samples)).backward()
                loss_sum += loss.item() * len(labels)
                correct += (logits.argmax(dim=-1) == labels).sum().item()
                seen += len(labels)
                if batch_index + 1 == group_end:
                    nn.utils.clip_grad_norm_([parameter for _, parameter in trainable], parameters["gradient_clip"], error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_update += 1
                    metadata.update(last_epoch=epoch, last_batch=batch_index + 1, global_optimizer_update=global_update,
                                    best_epoch=best_epoch, best_validation_macro_f1=best_f1)
                    if global_update % parameters["resume_every_optimizer_steps"] == 0:
                        save_resume(epoch, batch_index + 1, loss_sum, seen, correct)
                        write_json(output / "training.json", metadata)
                    if global_update % 25 == 0 or arguments.smoke_updates:
                        print(json.dumps({"epoch": epoch, "batch": batch_index + 1, "batches": len(loader),
                                          "optimizer_update": global_update, "train_loss": loss_sum / seen,
                                          "train_accuracy": correct / seen, "epoch_seconds": time.perf_counter() - epoch_started,
                                          "peak_gpu_mib": torch.cuda.max_memory_allocated() / 1024 ** 2}), flush=True)
                    if arguments.smoke_updates and global_update >= arguments.smoke_updates:
                        break
            next_batch = 0
            print(json.dumps({"epoch": epoch, "status": "validating"}), flush=True)
            validation_loss, metrics, _ = validate(model, validation_loader, label_count)
            record = {"epoch": epoch, "train_samples_seen": seen, "train_loss": loss_sum / seen,
                      "train_accuracy": correct / seen, "val_loss": validation_loss,
                      "val_macro_f1": metrics["macro_f1"], "val_accuracy": metrics["accuracy"],
                      "epoch_seconds": time.perf_counter() - epoch_started, "optimizer_updates": global_update}
            history.append(record)
            write_json(output / "history.json", history)
            if metrics["macro_f1"] > best_f1:
                best_f1, best_epoch, stale_epochs = metrics["macro_f1"], epoch, 0
                save_checkpoint(output / "best.pt", model.trainable_state())
            else:
                stale_epochs += 1
            save_resume(epoch + 1, 0, 0.0, 0, 0)
            metadata.update(best_epoch=best_epoch, best_validation_macro_f1=best_f1, last_epoch=epoch,
                            epochs_completed=len(history), status="training")
            write_json(output / "training.json", metadata)
            print(json.dumps(record), flush=True)
            loss_sum, seen, correct = 0.0, 0, 0
            if stale_epochs >= parameters["patience"]:
                break
        model.load_trainable_state(torch.load(output / "best.pt", map_location="cpu", weights_only=True))
        final_frozen_digest = parameter_digest(model, False)
        if final_frozen_digest != metadata["frozen_backbone_sha256"]:
            raise AssertionError("Frozen backbone parameters changed")
        metadata["selected_trainable_sha256"] = parameter_digest(model, True)
        if metadata["initial_trainable_sha256"] == metadata["selected_trainable_sha256"]:
            raise AssertionError("Adapter/classifier parameters did not change")
        _, metrics, predictions = validate(model, validation_loader, label_count)
        if not math.isclose(metrics["macro_f1"], best_f1, abs_tol=1e-12):
            raise AssertionError("Reloaded best adapter does not reproduce selected validation Macro-F1")
        prediction_path = prediction_root / "val.csv"
        with prediction_path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(["sample_id", "pred_label_id"])
            writer.writerows(zip(datasets["val"].sample_ids, predictions.tolist()))
        evaluate(argparse.Namespace(data_dir=arguments.data_dir, split="val", predictions=prediction_path,
                                    run_id=evaluation_id, model_id=config["model_id"], seed=arguments.seed,
                                    run_config=output / "config.json", output_root=evaluation_root))
        if not arguments.smoke_updates:
            shared_output.mkdir(parents=True, exist_ok=False)
            for name in ("metrics.json", "per_class.csv", "confusion_matrix.csv"):
                shutil.copy2(evaluation_root / evaluation_id / name, shared_output / name)
        metadata.update(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                        best_epoch=best_epoch, best_validation_macro_f1=best_f1, frozen_backbone_unchanged=True,
                        checkpoint_sha256=file_sha256(output / "best.pt"), prediction_sha256=file_sha256(prediction_path),
                        total_seconds=time.perf_counter() - started, peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
                        optimizer_updates=global_update)
        write_json(output / "training.json", metadata)
        print(json.dumps({"status": "completed", "run_id": arguments.run_id, "best_epoch": best_epoch,
                          "best_validation_macro_f1": best_f1, "total_seconds": metadata["total_seconds"],
                          "peak_gpu_mib": metadata["peak_gpu_memory_bytes"] / 1024 ** 2}), flush=True)
    except BaseException as error:
        metadata.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                        error=f"{type(error).__name__}: {error}", session_seconds=time.perf_counter() - started)
        write_json(output / "training.json", metadata)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pinned Qwen LoRA discriminative news classification; validation stage only")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "pretrained" / "qwen05_lora.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke-updates", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    train(parser.parse_args())
