import copy
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_multiseed_handoff as handoff
from common import read_json, write_json


class HandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        archive = ROOT / "results/handoffs/B_multiseed_for_A.zip"
        if not archive.exists():
            # The current tree no longer ships this historical regression fixture.
            result = subprocess.run(
                ["git", "show", "2ddca5f:results/handoffs/B_multiseed_for_A.zip"],
                cwd=ROOT, capture_output=True)
            if result.returncode:
                cls.temporary.cleanup()
                raise unittest.SkipTest("Historical handoff fixture requires full repository history")
            archive = Path(cls.temporary.name) / "historical_handoff.zip"
            archive.write_bytes(result.stdout)
        cls.source, cls.count = handoff.extract_checked(
            archive, Path(cls.temporary.name))
        cls.plan = read_json(ROOT / "results/p0/B_multiseed_plan.json")
        cls.item = cls.plan["runs"][0]
        cls.directory = cls.source / "artifacts/neural" / cls.item["run_id"]
        cls.evaluations = {split: read_json(cls.source / "results/runs" /
                           f"{cls.item['run_id']}_{split}/metrics.json") for split in ("val", "test")}

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_manifest_and_training(self):
        self.assertEqual(self.count, 366)
        row = handoff.verify_training(self.source, self.item, self.evaluations, self.plan)
        self.assertEqual(row["best_epoch"], 4)
        self.assertEqual(row["epochs_completed"], 7)
        self.assertEqual(row["stop_reason"], "early_stopping")
        self.assertFalse(row["checkpoint_present"])

    def test_wrong_checkpoint_epoch_and_seed_rejected(self):
        path = self.directory / "training.json"
        original = path.read_bytes()
        try:
            for field, value in (("best_epoch", 1), ("seed", 42), ("checkpoint_sha256", "changed")):
                changed = json.loads(original)
                changed[field] = value
                write_json(path, changed)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    handoff.verify_training(self.source, self.item, self.evaluations, self.plan)
                path.write_bytes(original)
        finally:
            path.write_bytes(original)

    def test_training_log_mismatch_rejected(self):
        path = self.directory / "history.jsonl"
        original = path.read_bytes()
        try:
            records = list(handoff.read_rows(path))
            records[0]["train_loss"] += .1
            path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
            with self.assertRaises(ValueError):
                handoff.verify_training(self.source, self.item, self.evaluations, self.plan)
        finally:
            path.write_bytes(original)

    def test_modified_scored_predictions_rejected(self):
        _, public = handoff.public_rows(ROOT / "data/processed")
        path = self.source / "results/runs" / f"{self.item['run_id']}_val/scored_predictions.csv"
        original = path.read_bytes()
        try:
            rows = handoff.read_csv(path)
            rows[0]["char_length"] = str(int(rows[0]["char_length"]) + 1)
            handoff.write_csv(path, rows)
            with self.assertRaises(ValueError):
                handoff.verify_predictions(self.source, self.item["run_id"], "val", public["val"],
                                           ROOT / "results/shared_runs", self.item["data_version"])
        finally:
            path.write_bytes(original)

    def test_duplicate_scored_predictions_rejected(self):
        _, public = handoff.public_rows(ROOT / "data/processed")
        path = self.source / "results/runs" / f"{self.item['run_id']}_val/scored_predictions.csv"
        original = path.read_bytes()
        try:
            rows = handoff.read_csv(path)
            rows[1] = copy.deepcopy(rows[0])
            handoff.write_csv(path, rows)
            with self.assertRaises(ValueError):
                handoff.verify_predictions(self.source, self.item["run_id"], "val", public["val"],
                                           ROOT / "results/shared_runs", self.item["data_version"])
        finally:
            path.write_bytes(original)

    def test_archive_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("B_multiseed_for_A/../escape", "bad")
            with self.assertRaises(ValueError):
                handoff.extract_checked(archive, root / "output")
            self.assertFalse((root / "output").exists())

    def test_checksum_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("B_multiseed_for_A/SHA256SUMS.csv",
                                "path,sha256,bytes\npayload,wrong,3\n")
                bundle.writestr("B_multiseed_for_A/payload", "bad")
            with self.assertRaises(ValueError):
                handoff.extract_checked(archive, root / "output")

    def test_import_preflight_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, target = root / "source", root / "target"
            for folder in ("results/runs", "results/predictions", "artifacts"):
                (source / folder).mkdir(parents=True)
            (source / "results/runs/new.txt").write_text("new")
            (source / "artifacts/existing.txt").write_text("incoming")
            (target / "artifacts").mkdir(parents=True)
            (target / "artifacts/existing.txt").write_text("local")
            with patch.object(handoff, "ROOT", target), self.assertRaises(ValueError):
                handoff.import_files(source)
            self.assertFalse((target / "results/runs/new.txt").exists())
            self.assertEqual((target / "artifacts/existing.txt").read_text(), "local")


if __name__ == "__main__":
    unittest.main()
