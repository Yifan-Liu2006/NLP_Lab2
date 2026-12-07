import argparse
import subprocess
import sys
from datetime import datetime, timezone

from common import ROOT, canonical_sha256, file_sha256, read_json, write_json


CONFIG_NAMES = (
    "textcnn_random", "textcnn_fasttext_frozen", "textcnn_fasttext_trainable",
    "bilstm_random", "bilstm_fasttext_frozen", "bilstm_fasttext_trainable",
)
PLAN_PATH = ROOT / "results/p0/B_multiseed_plan.json"


def prepare_plan():
    from train_neural import validate_inputs
    from src.neural.embeddings import load_external_embeddings

    runs = []
    for name in CONFIG_NAMES:
        config_path = ROOT / "configs/neural" / f"{name}.json"
        config = read_json(config_path)
        baseline = ROOT / "artifacts/neural" / f"{config['model_id']}_s42"
        if config != read_json(baseline / "config.json"):
            raise ValueError(f"Configuration changed from seed 42: {name}")
        manifest = validate_inputs(config, ROOT / "data/processed", ROOT / "data/word_cache")
        _, embedding = load_external_embeddings(config, ROOT, ROOT / "data/word_cache", read_json, file_sha256, canonical_sha256)
        evaluator = read_json(ROOT / "results/shared_runs" / f"{config['model_id']}_s42_val/metrics.json")["metadata"]["evaluator_sha256"]
        if any(file_sha256(ROOT / "scripts" / script) != digest for script, digest in evaluator.items()):
            raise ValueError("Public evaluator changed from seed 42")
        for seed in (2026, 3407):
            runs.append({"run_id": f"{config['model_id']}_s{seed}", "seed": seed,
                         "config": config_path.relative_to(ROOT).as_posix(), "config_sha256": canonical_sha256(config),
                         "data_version": manifest["data_version"], "word_cache_version": config["word_cache_version"],
                         "embedding_version": embedding["embedding_version"] if embedding else None,
                         "evaluator_sha256": evaluator})
    sources = ["scripts/train_neural.py", "scripts/test_neural.py", "scripts/run_multiseed.py",
               "scripts/common.py", "scripts/evaluate.py"]
    sources.extend(path.relative_to(ROOT).as_posix() for path in sorted((ROOT / "src/neural").glob("*.py")))
    plan = {"purpose": "P0 fixed-configuration training-seed extension after test inspection",
            "runs": runs, "source_sha256": {name: file_sha256(ROOT / name) for name in sources}}
    if PLAN_PATH.exists():
        saved = read_json(PLAN_PATH)
        if any(saved[key] != plan[key] for key in plan):
            raise ValueError("Registered plan changed; inspect before proceeding")
    else:
        write_json(PLAN_PATH, {**plan, "registered_at_utc": datetime.now(timezone.utc).isoformat()})
    return runs


def execute(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f"Stage failed ({code}); preserve outputs and inspect {log_path}")


def run(stage):
    runs = prepare_plan()
    if stage == "check":
        print(f"Registered and verified {len(runs)} training runs; no training or test inference executed", flush=True)
        return
    if stage in ("train", "all"):
        for item in runs:
            training = ROOT / "artifacts/neural" / item["run_id"] / "training.json"
            if training.exists():
                metadata = read_json(training)
                if metadata["status"] != "completed":
                    raise ValueError(f"Existing incomplete run: {item['run_id']}; inspect before retrying")
                if metadata["config_sha256"] != item["config_sha256"] or metadata["seed"] != item["seed"]:
                    raise ValueError("Completed run identity mismatch")
                print(f"Already trained: {item['run_id']}", flush=True)
                continue
            print(f"Starting training: {item['run_id']}", flush=True)
            execute([sys.executable, "-u", str(ROOT / "scripts/train_neural.py"), "--config", str(ROOT / item["config"]),
                     "--seed", str(item["seed"]), "--run-id", item["run_id"]],
                    ROOT / "artifacts/logs" / f"{item['run_id']}_p0_train.log")
    if stage in ("test", "all"):
        for item in runs:
            training = read_json(ROOT / "artifacts/neural" / item["run_id"] / "training.json")
            if training["status"] != "completed" or training["config_sha256"] != item["config_sha256"]:
                raise ValueError("All registered training must complete before test stage")
        for item in runs:
            record = ROOT / "artifacts/neural" / item["run_id"] / "test_evaluation.json"
            if record.exists():
                if read_json(record)["status"] != "completed":
                    raise ValueError("Incomplete test stage")
                print(f"Already tested: {item['run_id']}", flush=True)
                continue
            execute([sys.executable, "-u", str(ROOT / "scripts/test_neural.py"), "--run-id", item["run_id"]],
                    ROOT / "artifacts/logs" / f"{item['run_id']}_p0_test.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run P0's 12 fixed-condition neural training runs, then separate test evaluation")
    parser.add_argument("--stage", choices=("check", "train", "test", "all"), required=True)
    run(parser.parse_args().stage)
