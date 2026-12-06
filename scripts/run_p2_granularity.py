"""Train all registered P2 validation runs before unlocking their test stage."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from common import ROOT, file_sha256, read_json, write_json
from prepare_p2_granularity import RESULTS


def check_freeze():
    frozen = read_json(RESULTS / "design_freeze.json")
    for relative, digest in frozen["implementation_sha256"].items():
        if file_sha256(ROOT / relative) != digest:
            raise ValueError(f"Frozen implementation changed: {relative}")
    if file_sha256(ROOT / "configs/analysis/p2_granularity.json") != frozen["plan_sha256"]:
        raise ValueError("P2 plan changed")
    index = read_json(RESULTS / "cache_index.json")
    for entry in index["caches"]:
        for key, filename in (("config_sha256", entry["config"]),
                              ("manifest_sha256", entry["path"] + "/manifest.json")):
            if file_sha256(ROOT / filename) != entry[key]:
                raise ValueError(f"Registered cache/config changed: {filename}")
    return frozen, index


def run_command(command, log):
    with log.open("x", encoding="utf-8", newline="\n") as target:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
        for line in process.stdout:
            print(line, end="", flush=True)
            target.write(line)
            target.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f"Child process failed ({code}); inspect {log}")


def run(stage, device, confirm_test=False):
    frozen, index = check_freeze()
    seed = frozen["plan"]["seed"]
    logs = RESULTS / "logs"
    logs.mkdir(exist_ok=True)
    if stage == "train":
        for entry in index["caches"]:
            config = read_json(ROOT / entry["config"])
            run_id = f"{config['model_id']}_s{seed}"
            metadata_path = ROOT / "artifacts/neural" / run_id / "training.json"
            if metadata_path.exists():
                if read_json(metadata_path)["status"] == "completed":
                    print(f"Already completed: {run_id}", flush=True)
                    continue
                raise ValueError(f"Incomplete prior run retained; do not silently overwrite: {run_id}")
            run_command([sys.executable, "-X", "utf8", "scripts/train_neural.py",
                         "--config", entry["config"], "--seed", str(seed), "--run-id", run_id,
                         "--device", device, "--word-dir", entry["path"]], logs / f"{run_id}.train.log")
        print("All six validation runs completed; testing remains locked until a separate freeze.", flush=True)
    elif stage == "freeze":
        path = RESULTS / "test_freeze.json"
        if path.exists():
            raise FileExistsError(path)
        runs = []
        for entry in index["caches"]:
            config = read_json(ROOT / entry["config"])
            run_id = f"{config['model_id']}_s{seed}"
            directory = ROOT / "artifacts/neural" / run_id
            metadata = read_json(directory / "training.json")
            if metadata["status"] != "completed" or set(metadata["evaluations"]) != {"val"}:
                raise ValueError("Only completed validation-only runs may unlock testing")
            if (ROOT / "results/runs" / f"{run_id}_test").exists():
                raise ValueError("Test output already exists before freeze")
            history = [json.loads(line) for line in (directory / "history.jsonl").read_text().splitlines()]
            selected = max(history, key=lambda row: row["val_macro_f1"])
            if selected["epoch"] != metadata["best_epoch"]:
                raise ValueError("Checkpoint not selected by validation")
            runs.append({
                "run_id": run_id, "config_sha256": metadata["config_sha256"],
                "checkpoint_sha256": file_sha256(directory / "best.pt"),
                "training_sha256": file_sha256(directory / "training.json"),
                "best_epoch": metadata["best_epoch"],
            })
        write_json(path, {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                          "design_freeze_sha256": file_sha256(RESULTS / "design_freeze.json"), "runs": runs})
        print("All six selected checkpoints frozen before test evaluation", flush=True)
    else:
        if not confirm_test:
            raise ValueError("The test stage requires --confirm-test")
        test_freeze = read_json(RESULTS / "test_freeze.json")
        if test_freeze["design_freeze_sha256"] != file_sha256(RESULTS / "design_freeze.json"):
            raise ValueError("Design freeze changed")
        records = {row["run_id"]: row for row in test_freeze["runs"]}
        for entry in index["caches"]:
            config = read_json(ROOT / entry["config"])
            run_id = f"{config['model_id']}_s{seed}"
            directory = ROOT / "artifacts/neural" / run_id
            record = records[run_id]
            if file_sha256(directory / "best.pt") != record["checkpoint_sha256"]:
                raise ValueError("Frozen checkpoint changed")
            if file_sha256(directory / "training.json") != record["training_sha256"]:
                raise ValueError("Frozen training metadata changed")
            output = directory / "test_evaluation.json"
            if output.exists():
                if read_json(output)["status"] == "completed":
                    print(f"Already tested: {run_id}", flush=True)
                    continue
                raise ValueError(f"Incomplete prior test: {run_id}")
            run_command([sys.executable, "-X", "utf8", "scripts/test_neural.py",
                         "--run-id", run_id, "--device", device, "--word-dir", entry["path"]],
                        logs / f"{run_id}.test.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "freeze", "test"), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--confirm-test", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.device, args.confirm_test)
