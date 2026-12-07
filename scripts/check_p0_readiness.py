"""Audit B's seed coverage without inventing missing independent runs."""

import argparse
import csv
from pathlib import Path

from common import ROOT, canonical_sha256, read_json, write_json
from summarize_results import summarize

MODELS = [f"{family}_{embedding}_d300_l512"
          for family in ("textcnn", "bilstm")
          for embedding in ("random", "fasttext_frozen", "fasttext_trainable")]
EXPECTED_SEEDS = {42, 2026, 3407}


def audit(run_root, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    summarize(run_root, output_dir / "summary.csv")
    groups = {}
    for path in sorted(run_root.glob("*/metrics.json")):
        result = read_json(path)
        meta = result["metadata"]
        if meta["model_id"] not in MODELS or meta["split"] not in ("val", "test"):
            continue
        key = (meta["model_id"], meta["split"], meta["data_version"],
               meta["config_sha256"], canonical_sha256(meta["evaluator_sha256"]))
        groups.setdefault(key, []).append(meta["seed"])
    rows = []
    for model in MODELS:
        for split in ("val", "test"):
            selected = [(key, seeds) for key, seeds in groups.items()
                        if key[:2] == (model, split)]
            if not selected:
                rows.append({"model_id": model, "split": split, "seeds": "",
                             "missing_seeds": "42;2026;3407", "status": "waiting_for_B"})
            for key, seeds in selected:
                complete = set(seeds) == EXPECTED_SEEDS and len(seeds) == 3
                rows.append({"model_id": model, "split": split,
                             "data_version": key[2], "config_sha256": key[3],
                             "evaluator_sha256": key[4], "seeds": ";".join(map(str, sorted(seeds))),
                             "missing_seeds": ";".join(map(str, sorted(EXPECTED_SEEDS - set(seeds)))),
                             "status": "ready" if complete else "waiting_for_B"})
    fields = ["model_id", "split", "data_version", "config_sha256", "evaluator_sha256",
              "seeds", "missing_seeds", "status"]
    with (output_dir / "B_seed_readiness.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = {"status": "ready" if all(row["status"] == "ready" for row in rows) else "waiting_for_B",
              "expected_seeds": sorted(EXPECTED_SEEDS), "groups": rows,
              "note": "Seed coverage only, not full prediction/log handoff verification. "
                      "Sample standard deviation is blank for one seed. "
                      "Run scripts/aggregate_a9.py for validated A9 tables; A10 remains separate."}
    write_json(output_dir / "readiness.json", result)
    print(result["status"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "results/shared_runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/p0")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    result = audit(args.run_root, args.output_dir)
    if args.require_complete and result["status"] != "ready":
        raise SystemExit(1)
