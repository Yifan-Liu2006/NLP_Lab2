import argparse
import subprocess
import sys

from common import ROOT, read_json


def run(smoke):
    for family in ("textcnn", "bilstm"):
        for mode in ("frozen", "trainable"):
            run_id = f"{family}_fasttext_{mode}_d300_l512_s42"
            if smoke:
                run_id += "_smoke"
            artifact_root = ROOT / "artifacts" / ("smoke" if smoke else "neural") / run_id
            training_path = artifact_root / "training.json"
            if training_path.exists():
                training = read_json(training_path)
                if training["status"] == "completed":
                    print(f"Already completed: {run_id}", flush=True)
                    continue
                raise ValueError(f"Existing run is {training['status']}; inspect before retrying: {run_id}")
            command = [sys.executable, "-u", str(ROOT / "scripts" / "train_neural.py"),
                       "--config", str(ROOT / "configs" / "neural" / f"{family}_fasttext_{mode}.json"),
                       "--seed", "42", "--run-id", run_id]
            if smoke:
                command.extend(["--smoke-steps", "2"])
            log_path = ROOT / "artifacts" / "logs" / f"{run_id}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if log_path.exists():
                raise FileExistsError(f"Log already exists: {log_path}")
            print(f"Starting: {run_id}", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, encoding="utf-8", errors="replace")
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                returncode = process.wait()
            if returncode:
                raise RuntimeError(f"Training failed ({returncode}): {run_id}; inspect {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the four registered seed-42 embedding ablations sequentially")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
