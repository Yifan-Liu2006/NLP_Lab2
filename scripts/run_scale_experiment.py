import sys

from common import ROOT, canonical_sha256, file_sha256, read_json
from run_multiseed import execute


def run():
    plan = read_json(ROOT / "results/p1_B/plan.json")
    config = read_json(ROOT / plan["config"])
    if canonical_sha256(config) != plan["config_sha256"]:
        raise ValueError("Registered configuration changed")
    for name, digest in plan["source_sha256"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError(f"Registered implementation changed: {name}")
    for run_id, seed in zip(plan["runs"], plan["seeds"]):
        output = ROOT / "artifacts/neural" / run_id
        if (output / "training.json").exists():
            metadata = read_json(output / "training.json")
            if metadata["status"] != "completed" or metadata["config_sha256"] != plan["config_sha256"] or metadata["seed"] != seed:
                raise ValueError(f"Inspect existing training before proceeding: {run_id}")
            print(f"Already trained: {run_id}", flush=True)
            continue
        execute([sys.executable, "-u", str(ROOT / "scripts/train_neural.py"), "--config", str(ROOT / plan["config"]),
                 "--seed", str(seed), "--run-id", run_id], ROOT / "artifacts/logs" / f"{run_id}_p1_train.log")
    controls = read_json(ROOT / "results/p1_B/scale_controls.json")
    for run_id, control in zip(plan["runs"], controls["controls"]):
        metadata = read_json(ROOT / "artifacts/neural" / run_id / "training.json")
        if metadata["initial_embedding_sha256"] != controls["scaled_initial_embedding_sha256"] or metadata["initial_non_embedding_sha256"] != control["non_embedding_sha256"]:
            raise AssertionError("Actual training initialization violates controls")
    for run_id in plan["runs"]:
        record = ROOT / "artifacts/neural" / run_id / "test_evaluation.json"
        if record.exists():
            if read_json(record)["status"] != "completed":
                raise ValueError(f"Incomplete test: {run_id}")
            continue
        execute([sys.executable, "-u", str(ROOT / "scripts/test_neural.py"), "--run-id", run_id],
                ROOT / "artifacts/logs" / f"{run_id}_p1_test.log")


if __name__ == "__main__":
    run()
