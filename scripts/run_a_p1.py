"""Reproducible A6-A8 follow-up, isolated from the historical experiment."""

import argparse
import csv
import gzip
import itertools
import json
import os
import pickle
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_selection import chi2
from threadpoolctl import threadpool_info, threadpool_limits

from common import ROOT, canonical_sha256, file_sha256, read_json, write_json
import run_statistical_matrix as matrix
import train_statistical as training

from src.statistical.features import binary_document_counts, information_gain
from src.statistical.models import build_classifier

WORKSPACE = ROOT / "artifacts/a_p1_v1"
OUTPUT = ROOT / "results/a_p1"
PLAN = ROOT / "configs/analysis/a_p1_plan.json"
CONFIGS = ROOT / "configs/a_p1"
MODELS = ("nb_count_ig_k5000", "dt_count_ig_k5000",
          "nb_count_full_cost", "nb_count_chi2_k20000_cost")


def csv_output(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def configure():
    matrix.configure_workspace(WORKSPACE)


def prepare():
    if PLAN.exists():
        raise FileExistsError("Plan already registered; use the existing plan without changes")
    spec = [
        ("nb", "ig", 5000, "nb_count_full", MODELS[0]),
        ("dt", "ig", 5000, "dt_count_frequency_k5000", MODELS[1]),
        ("nb", None, None, "nb_count_full", MODELS[2]),
        ("nb", "chi2", 20000, "nb_count_chi2_k20000", MODELS[3]),
    ]
    entries = []
    for family, selector, k, original, model_id in spec:
        source = ROOT / f"configs/statistical/{original}.json"
        config = read_json(source)
        config.update(model_id=model_id, experiment_id="A_P1",
                      feature_selection=selector, feature_count=k, record_selected_terms=True,
                      description=f"A6-A8 follow-up: {family}, selector={selector}, K={k}",
                      parent_config=str(source.relative_to(ROOT)),
                      parent_config_sha256=canonical_sha256(read_json(source)))
        destination = CONFIGS / f"{model_id}.json"
        matrix.write_config(destination, config)
        entries.append({"model_id": model_id, "config": str(destination.relative_to(ROOT)),
                        "sha256": canonical_sha256(config)})
    manifest = read_json(ROOT / "data/processed/manifest.json")
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "registered before follow-up training; historical test already inspected",
        "data_version": manifest["data_version"], "seed": 42,
        "questions": ["IG versus frequency and chi2 at K=5000 with frozen hyperparameters",
                      "NB all features versus chi2 K=20000: performance and measured cost"],
        "ig_definition": "I(1[term present]; Y) = H(Y)-H(Y|presence), log base 2, in bits",
        "fit_scope": "train only; Count/min_df=2; same candidate vocabulary; ties lexical",
        "selection_policy": "No new hyperparameter or K search; test all four preregistered configs",
        "test_policy": "Validation-only training, freeze all four artifacts, then explicit test stage",
        "benchmark": {"split": "val", "warmups": 1, "repeats": 5, "thread_limit": 1,
                      "order": "alternating full/chi2 each repeat",
                      "fit_scope": "classifier.fit only; shared precomputed training Count matrix",
                      "inference_scope": "pretokenized validation -> transform -> select -> predict",
                      "excluded": "segmentation, disk IO, metric calculation, training feature selection",
                      "sizes": "classifier-only pickle and complete bundle with original vocabulary"},
        "comparisons": [{"a": MODELS[0], "b": "nb_count_chi2_k5000"},
                        {"a": MODELS[1], "b": "dt_count_chi2_k5000"},
                        {"a": MODELS[3], "b": MODELS[2]}],
        "inference": "Descriptive comparisons; no new significance tests or claims of equivalence",
        "configs": entries,
        "implementation_sha256": {
            name: file_sha256(ROOT / name) for name in (
                "src/statistical/features.py", "scripts/run_a_p1.py",
                "scripts/train_statistical.py", "scripts/run_statistical_matrix.py")},
    }
    write_json(PLAN, {**payload, "plan_sha256": canonical_sha256(payload)})
    print(f"Registered {PLAN}", flush=True)


def verify_plan():
    plan = read_json(PLAN)
    if canonical_sha256({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise ValueError("Plan checksum mismatch")
    for entry in plan["configs"]:
        if canonical_sha256(read_json(ROOT / entry["config"])) != entry["sha256"]:
            raise ValueError("Preregistered configuration changed")
    for name, digest in plan["implementation_sha256"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError(f"Registered implementation changed: {name}")
    if read_json(ROOT / "data/processed/manifest.json")["data_version"] != plan["data_version"]:
        raise ValueError("Data version changed")
    return plan


def train():
    plan = verify_plan()
    configure()
    for entry in plan["configs"]:
        config = read_json(ROOT / entry["config"])
        path = matrix.config_path(entry["model_id"])
        matrix.write_config(path, config)
        matrix.run_config(path)
    print("Validation complete. Run freeze, then test --confirm-test.", flush=True)


def freeze():
    verify_plan()
    configure()
    matrix.stage_freeze()


def test():
    verify_plan()
    configure()
    matrix.stage_test()


def feature_analysis():
    """A7 uses training counts only; no test labels enter feature explanations."""
    inputs = training._load_inputs(ROOT / "data/processed", ROOT / "data/word_cache", 1, None)
    built = training._vectorize("count", 2, 1, inputs, None)
    values, terms, labels = built["matrix"], built["terms"], inputs["train_labels"]
    classes, sizes, present = binary_document_counts(values, labels)
    scores = {"frequency": np.asarray(values.sum(axis=0)).ravel().astype(np.int64),
              "chi2": np.nan_to_num(chi2(values, labels)[0], nan=0),
              "ig": information_gain(values, labels)}
    orders = {name: np.lexsort((terms, -score)) for name, score in scores.items()}
    sets = {name: set(order[:5000].tolist()) for name, order in orders.items()}
    df = present.sum(axis=0)
    ranks = {}
    for name, order in orders.items():
        ranks[name] = np.empty(len(terms), dtype=np.int64)
        ranks[name][order] = np.arange(1, len(terms) + 1)
    counts_rows = [{"term": term, "document_frequency": int(df[i]),
                    **{f"{method}_score": float(score[i]) for method, score in scores.items()},
                    **{f"{method}_rank": int(rank[i]) for method, rank in ranks.items()}}
                   for i, term in enumerate(terms)]
    csv_output(OUTPUT / "feature_scores.csv.gz", counts_rows)
    label_names = read_json(ROOT / "data/processed/manifest.json")["protocol"]["labels"]
    representatives = []
    for method, order in orders.items():
        exclusive = sets[method] - set.union(*(v for k, v in sets.items() if k != method))
        for group, chosen in (("top20", order[:20]),
                              ("exclusive_top20", [i for i in order if i in exclusive][:20])):
            for rank, index in enumerate(chosen, 1):
                dominant = int(np.argmax(present[:, index]))
                representatives.append({
                    "method": method, "group": group, "rank": rank, "term": terms[index],
                    "score": float(scores[method][index]), "document_frequency": int(df[index]),
                    "dominant_class": label_names[int(classes[dominant])],
                    "dominant_class_share": float(present[dominant, index] / df[index])})
    csv_output(OUTPUT / "representative_terms.csv", representatives)
    overlaps = []
    for a, b in itertools.combinations(sets, 2):
        overlaps.append({"method_a": a, "method_b": b, "k": 5000,
                         "intersection": len(sets[a] & sets[b]),
                         "jaccard": len(sets[a] & sets[b]) / len(sets[a] | sets[b])})
    csv_output(OUTPUT / "feature_overlap.csv", overlaps)
    summary = []
    for method, selected in sets.items():
        idx = sorted(selected)
        summary.append({
            "method": method, "k": 5000, "document_frequency_median": float(np.median(df[idx])),
            "document_frequency_mean": float(np.mean(df[idx])),
            "median_dominant_class_share": float(np.median(present[:, idx].max(axis=0) / df[idx])),
            "selected_terms_sha256": __import__("hashlib").sha256(
                "\n".join(terms[idx]).encode("utf-8")).hexdigest()})
    csv_output(OUTPUT / "feature_profiles.csv", summary)
    # Confirm independent feature analysis reproduced the actual IG training selection.
    for model_id in MODELS[:2]:
        recorded = read_json(WORKSPACE / f"records/{model_id}.json")
        assert recorded["selected_terms_sha256"] == summary[2]["selected_terms_sha256"]
    write_json(OUTPUT / "feature_analysis.json", {
        "fit_split": "train", "documents": len(labels), "candidate_features": len(terms),
        "classes": len(classes), "class_sizes": sizes.tolist(),
        "ig_units": "bits", "k": 5000, "overlap": overlaps, "profiles": summary,
        "note": "Top words and dominance are descriptive, not causal evidence"})
    return inputs, built


def benchmark(inputs, built):
    plan = verify_plan()
    samples = []
    models = {}
    for model_id in MODELS[2:]:
        record = read_json(WORKSPACE / f"records/{model_id}.json")
        artifact = ROOT / record["model_artifact"]
        if file_sha256(artifact) != record["model_artifact_sha256"]:
            raise ValueError("Model checksum mismatch")
        with artifact.open("rb") as source:
            models[model_id] = pickle.load(source)
    # Both bundles retain the same full vocabulary; do not mislabel size savings.
    assert models[MODELS[2]]["vectorizer"].vocabulary_ == models[MODELS[3]]["vectorizer"].vocabulary_
    selected_matrices = {
        name: built["matrix"][:, bundle["selected"]] for name, bundle in models.items()}
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        for repeat in range(6):
            order = MODELS[2:] if repeat % 2 == 0 else tuple(reversed(MODELS[2:]))
            for model_id in order:
                config = read_json(CONFIGS / f"{model_id}.json")
                bundle = models[model_id]
                clf = build_classifier("nb", config["hyperparameters"])
                start = time.perf_counter()
                clf.fit(selected_matrices[model_id], inputs["train_labels"])
                fit_seconds = time.perf_counter() - start
                start = time.perf_counter()
                val_matrix = bundle["vectorizer"].transform(inputs["tokens"]["val"])[:, bundle["selected"]]
                predicted = clf.predict(val_matrix)
                inference_seconds = time.perf_counter() - start
                start = time.perf_counter()
                predict_only = clf.predict(val_matrix)
                predict_seconds = time.perf_counter() - start
                np.testing.assert_array_equal(predicted, predict_only)
                np.testing.assert_array_equal(predicted, bundle["classifier"].predict(val_matrix))
                if repeat:
                    samples.append({"model_id": model_id, "repeat": repeat,
                                    "fit_seconds": fit_seconds,
                                    "inference_seconds": inference_seconds,
                                    "predict_only_seconds": predict_seconds,
                                    "documents": len(predicted)})
    csv_output(OUTPUT / "benchmark_samples.csv", samples)
    summary = []
    for model_id, bundle in models.items():
        record = read_json(WORKSPACE / f"records/{model_id}.json")
        rows = [r for r in samples if r["model_id"] == model_id]
        result = {"model_id": model_id, "features": len(bundle["selected"]), "repeats": 5,
                  "classifier_bytes": record["model_bytes"],
                  "bundle_bytes": (ROOT / record["model_artifact"]).stat().st_size}
        for key in ("fit_seconds", "inference_seconds", "predict_only_seconds"):
            numbers = [r[key] for r in rows]
            for suffix, number in (("mean", np.mean(numbers)), ("std", np.std(numbers, ddof=1)),
                                   ("median", np.median(numbers))):
                result[f"{key}_{suffix}"] = float(number)
        summary.append(result)
    csv_output(OUTPUT / "cost_summary.csv", summary)
    write_json(OUTPUT / "benchmark_protocol.json", {
        **plan["benchmark"], "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
        "packages": {n: training.package_version(n) for n in ("numpy", "scipy", "scikit-learn")},
        "threadpools": pools, "clock": "time.perf_counter",
        "training_feature_selection_seconds_single_run": {
            name: read_json(WORKSPACE / f"records/{name}.json")["timings"]
            for name in MODELS[2:]},
        "limitations": "Repeated measurements on one host, not across-machine speed guarantees"})


def analyze():
    verify_plan()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_id in MODELS:
        for split in ("val", "test"):
            payload = read_json(WORKSPACE / f"runs/{model_id}_s42_{split}/metrics.json")
            record = read_json(WORKSPACE / f"records/{model_id}.json")
            rows.append({"model_id": model_id, "split": split, "source": "a_p1_v1",
                         "features": record["selection"]["actual_feature_count"],
                         **{k: v for k, v in payload["metrics"].items()
                            if not isinstance(v, (list, dict))}})
    # Historical K=5000 baselines are clearly labeled and not pooled with re-runs.
    for model in ("nb", "dt"):
        for method in ("frequency", "chi2"):
            model_id = f"{model}_count_{method}_k5000"
            for split in ("val", "test"):
                payload = read_json(ROOT / f"results/shared_runs/{model_id}_s42_{split}/metrics.json")
                rows.append({"model_id": model_id, "split": split, "source": "historical",
                             "features": 5000,
                             **{k: v for k, v in payload["metrics"].items()
                                if not isinstance(v, (list, dict))}})
    csv_output(OUTPUT / "performance.csv", rows)
    inputs, built = feature_analysis()
    benchmark(inputs, built)
    archive()
    print(f"Analysis and evidence saved: {OUTPUT}", flush=True)


def archive():
    """Publish small evidence and compressed predictions, not large trusted pickles."""
    destination = OUTPUT / "evidence"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("test_freeze.json",):
        shutil.copyfile(WORKSPACE / "configs" / name, destination / name)
    for model_id in MODELS:
        shutil.copyfile(WORKSPACE / f"records/{model_id}.json", destination / f"{model_id}_record.json")
        for split in ("val", "test"):
            source = WORKSPACE / f"runs/{model_id}_s42_{split}"
            target = destination / source.name
            target.mkdir(exist_ok=True)
            for name in ("metrics.json", "per_class.csv", "confusion_matrix.csv", "freeze_receipt.json"):
                if (source / name).exists():
                    shutil.copyfile(source / name, target / name)
            with (source / "scored_predictions.csv").open("rb") as reader:
                with gzip.open(target / "scored_predictions.csv.gz", "wb") as writer:
                    shutil.copyfileobj(reader, writer)
    write_json(OUTPUT / "manifest.json", {
        "plan_sha256": read_json(PLAN)["plan_sha256"],
        "files": {str(path.relative_to(OUTPUT)): file_sha256(path)
                  for path in sorted(OUTPUT.rglob("*")) if path.is_file()
                  and path.name != "manifest.json"},
        "large_models": "Local artifacts/a_p1_v1/models; regenerate using the registered configs"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare", "train", "freeze", "test", "analyze"))
    parser.add_argument("--confirm-test", action="store_true")
    args = parser.parse_args()
    if args.stage == "test" and not args.confirm_test:
        parser.error("Independent test stage requires --confirm-test")
    if args.confirm_test and args.stage != "test":
        parser.error("--confirm-test is only valid with --stage test")
    globals()[args.stage]()


if __name__ == "__main__":
    main()
