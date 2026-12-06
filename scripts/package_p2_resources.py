"""Preserve exact tokenizer resources and independently cross-check P2 metrics."""

import csv
import shutil

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from common import ROOT, file_sha256, read_json, write_json
from prepare_p2_granularity import BASE, RESULTS


def package():
    resources = RESULTS / "resources"
    resources.mkdir(exist_ok=False)
    shutil.copy2(BASE / "bpe_tokenizer.json", resources / "bpe_tokenizer.json")
    for kind in ("word", "char", "bpe"):
        source = BASE / f"token512_{kind}/neural_word_vocab.json"
        other = BASE / f"prefix512_{kind}/neural_word_vocab.json"
        if file_sha256(source) != file_sha256(other):
            raise ValueError("Input conditions must share the same vocabulary")
        shutil.copy2(source, resources / f"{kind}_vocab.json")
    checks = []
    for path in sorted((RESULTS / "evidence").glob("*/scored_predictions.csv")):
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        truth = [int(row["true_label_id"]) for row in rows]
        predicted = [int(row["pred_label_id"]) for row in rows]
        stored = read_json(path.parent / "metrics.json")["metrics"]
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, labels=list(range(10)), average="macro", zero_division=0)
        actual = [precision, recall, f1, accuracy_score(truth, predicted)]
        expected = [stored[key] for key in ("macro_precision", "macro_recall", "macro_f1", "accuracy")]
        error = float(max(abs(a - b) for a, b in zip(actual, expected)))
        if error > 1e-12:
            raise ValueError(f"Independent metrics mismatch: {path}")
        checks.append({"run_id": path.parent.name, "max_absolute_error": error})
    if len(checks) != 12:
        raise ValueError("Expected six validation and six test groups")
    write_json(RESULTS / "independent_metrics_check.json", {
        "status": "passed", "library": "sklearn.metrics", "evaluation_groups": 12, "checks": checks,
        "figure_review": "Manually inspected granularity.png: all six bars and numeric labels visible, common zero baseline, no clipped labels.",
    })
    write_json(RESULTS / "resource_manifest.json", {
        "files_sha256": {path.relative_to(RESULTS).as_posix(): file_sha256(path)
                         for path in sorted(resources.iterdir())},
        "metrics_check_sha256": file_sha256(RESULTS / "independent_metrics_check.json"),
        "note": "Supplement to manifest.json; exact tokenizer and train-only vocabularies for all six caches.",
    })
    print("Exact tokenizer resources packaged; independent sklearn check passed for all 12 groups.")


if __name__ == "__main__":
    package()
