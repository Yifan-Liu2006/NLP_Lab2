import copy
import csv
import shutil
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate_a9 import collect, paired_differences, validate_evaluation
from common import read_json, write_json
from summarize_results import METRICS, summarize


class SummaryTests(unittest.TestCase):
    def test_sample_std_and_independent_metric_means(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for seed, p, r, f in ((42, .8, .6, .65), (2026, .7, .9, .75), (3407, .9, .6, .85)):
                directory = root / str(seed)
                directory.mkdir()
                write_json(directory / "metrics.json", {
                    "metadata": {"seed": seed, "data_version": "v", "split": "test",
                                 "model_id": "m", "config_sha256": "c", "evaluator_sha256": {},
                                 "run_id": str(seed)},
                    "metrics": dict(zip(METRICS, (p, r, f, .8, .8)))})
            summarize(root, root / "summary.csv")
            with (root / "summary.csv").open(encoding="utf-8-sig") as source:
                row = next(csv.DictReader(source))
            self.assertAlmostEqual(float(row["macro_f1_mean"]), .75)
            self.assertAlmostEqual(float(row["macro_f1_std"]), .1)
            self.assertAlmostEqual(float(row["macro_precision_mean"]), .8)
            self.assertAlmostEqual(float(row["macro_recall_mean"]), .7)
            self.assertNotAlmostEqual(float(row["macro_f1_mean"]), 2 * .8 * .7 / 1.5)
            self.assertNotAlmostEqual(float(row["macro_f1_std"]), statistics.pstdev((.65, .75, .85)))

    def test_versions_and_splits_are_not_pooled(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i, (data, split, config, evaluator) in enumerate((
                    ("v1", "test", "c1", {}), ("v2", "test", "c1", {}),
                    ("v1", "val", "c1", {}), ("v1", "test", "c2", {}),
                    ("v1", "test", "c1", {"code": "changed"}))):
                directory = root / str(i)
                directory.mkdir()
                write_json(directory / "metrics.json", {
                    "metadata": {"seed": 42, "data_version": data, "split": split,
                                 "model_id": "m", "config_sha256": config,
                                 "evaluator_sha256": evaluator, "run_id": str(i)},
                    "metrics": {key: .5 for key in METRICS}})
            summarize(root, root / "summary.csv")
            with (root / "summary.csv").open(encoding="utf-8-sig") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(row["macro_f1_std"] == "" for row in rows))


class A9AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_root = ROOT / "results/shared_runs"
        cls.plan = read_json(ROOT / "results/p0/B_multiseed_plan.json")
        cls.entries = collect(cls.run_root, cls.plan)

    def test_real_seed_coverage(self):
        self.assertEqual(len(self.entries), 36)

    def test_modified_metric_and_config_rejected(self):
        path, original = self.entries[0]
        for field in ("metric", "config"):
            changed = copy.deepcopy(original)
            if field == "metric":
                changed["metrics"]["macro_f1"] += .01
            else:
                changed["metadata"]["run_config"]["max_tokens"] = 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_evaluation(path, changed)

    def test_missing_duplicate_and_mixed_versions_rejected(self):
        for mode in ("missing", "duplicate", "version"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                for path, _ in self.entries:
                    shutil.copytree(path.parent, root / path.parent.name)
                path, original = self.entries[0]
                if mode == "missing":
                    (root / path.parent.name / "metrics.json").unlink()
                else:
                    changed = copy.deepcopy(original)
                    if mode == "duplicate":
                        directory = root / "extra"
                        shutil.copytree(path.parent, directory)
                        changed["metadata"]["run_id"] = "extra"
                    else:
                        directory = root / path.parent.name
                        changed["metadata"]["data_version"] = "other"
                    write_json(directory / "metrics.json", changed)
                with self.assertRaises(ValueError):
                    collect(root, self.plan)

    def test_plan_embedding_mismatch_rejected(self):
        changed = copy.deepcopy(self.plan)
        changed["runs"][0]["embedding_version"] = "other"
        with self.assertRaises(ValueError):
            collect(self.run_root, changed)

    def test_same_seed_differences(self):
        rows = paired_differences(self.entries)
        self.assertEqual(len(rows), 10)
        for row in rows:
            values = [row[f"seed_{seed}_delta_pp"] for seed in (42, 2026, 3407)]
            self.assertAlmostEqual(row["delta_mean_pp"], statistics.mean(values))
            self.assertAlmostEqual(row["delta_std_pp"], statistics.stdev(values))


if __name__ == "__main__":
    unittest.main()
