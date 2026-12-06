import argparse
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_paired_f1 as paired
import run_statistical_matrix as matrix
import train_statistical as training
from common import canonical_sha256, file_sha256, write_json
from summarize_results import summarize


class PairedTests(unittest.TestCase):
    def test_self_and_reversal(self):
        y = np.array([0, 0, 1, 1, 2, 2])
        a = np.array([0, 1, 1, 1, 0, 2])
        b = np.array([0, 0, 0, 1, 2, 1])
        self_result = paired.paired_statistics(y, a, a, 3, 300)
        self.assertEqual((self_result["delta_macro_f1"], self_result["ci_low"],
                          self_result["ci_high"], self_result["p_value"]), (0, 0, 0, 1))
        forward = paired.paired_statistics(y, a, b, 3, 300)
        reverse = paired.paired_statistics(y, b, a, 3, 300)
        self.assertAlmostEqual(forward["delta_macro_f1"], -reverse["delta_macro_f1"])
        self.assertAlmostEqual(forward["ci_low"], -reverse["ci_high"])
        self.assertAlmostEqual(forward["ci_high"], -reverse["ci_low"])
        self.assertEqual(forward["p_value"], reverse["p_value"])
        cm_a = np.array([[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        cm_b = np.array([[2, 0, 0], [1, 1, 0], [0, 1, 1]])
        self.assertAlmostEqual(forward["delta_macro_f1"],
                               paired.macro_f1(cm_a) - paired.macro_f1(cm_b))

    def test_invalid_inputs(self):
        for a, b, c in [([], [], []), ([0], [0, 1], [0]), ([0], [0], [3]),
                         ([0], [0.5], [0])]:
            with self.assertRaises(ValueError):
                paired.paired_statistics(a, b, c, 3)

    def test_holm(self):
        rows = paired.holm([{"p_value": p} for p in (0.03, 0.001, 0.04)], 0.05)
        np.testing.assert_allclose([r["p_value_holm"] for r in rows], [0.06, 0.003, 0.06])

    def test_rejects_duplicate_and_missing_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "run"
            directory.mkdir()
            path = directory / "scored_predictions.csv"
            for text in ("a,0,0,1\na,0,0,1\n", "a,0,0,1\n"):
                path.write_text("sample_id,true_label_id,pred_label_id,correct\n" + text)
                with self.assertRaises(ValueError):
                    paired.load_predictions("run", Path(temp), Path(temp),
                                            {"a": 0, "b": 1}, "version", 2)


class PipelineTests(unittest.TestCase):
    def test_training_and_matrix_reject_test_before_work(self):
        with self.assertRaises(ValueError):
            training.run(None, None, None, None, None, 42, True, None, ("val", "test"))
        with self.assertRaises(ValueError):
            matrix.run_config(None, ("test",))

    def test_default_and_confirmation_gate(self):
        result = subprocess.run([sys.executable, "-X", "utf8",
                                 str(ROOT / "scripts/train_statistical.py"), "--help"],
                                capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--splits {val}", result.stdout)
        result = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/run_statistical_matrix.py"),
                                 "--stage", "test"], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"--confirm-test", result.stderr)

    def test_saved_model_lifecycle(self):
        # Use a tiny local corpus and real training/serialization/evaluation.
        base = ROOT / "artifacts"
        base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temp:
            workspace = Path(temp)
            data, words = workspace / "data", workspace / "words"
            data.mkdir()
            words.mkdir()
            rows = {
                "train": [(f"train-{i}", i % 2, ["alpha", "sport"] if i % 2 == 0 else ["beta", "house"])
                          for i in range(8)],
                "val": [("val-a", 0, ["alpha"]), ("val-b", 1, ["beta"])],
                "test": [("test-a", 0, ["sport"]), ("test-b", 1, ["house"])],
            }
            for split, values in rows.items():
                (data / f"{split}.jsonl").write_text("".join(json.dumps({
                    "sample_id": key, "label_id": label, "text": " ".join(tokens),
                    "char_length": len(" ".join(tokens))}) + "\n" for key, label, tokens in values))
                (words / f"{split}.tokens.jsonl").write_text("".join(json.dumps({
                    "sample_id": key, "tokens": tokens}) + "\n" for key, _, tokens in values))
            write_json(data / "label_mapping.json", {"labels": ["a", "b"]})
            identity = {"protocol": {"labels": ["a", "b"], "length_bin_upper_bounds": [256]},
                        "source_sha256": {}, "implementation_sha256": {},
                        "artifacts_sha256": {p.name: file_sha256(p) for p in data.glob("*")}}
            write_json(data / "manifest.json", {**identity, "data_version": canonical_sha256(identity)})
            wi = {"source_data_version": canonical_sha256(identity),
                  "artifacts_sha256": {p.name: file_sha256(p) for p in words.glob("*")}}
            write_json(words / "manifest.json", {**wi, "word_cache_version": canonical_sha256(wi)})
            config = {"model_id": "tiny_nb", "model_family": "MultinomialNB", "representation": "count",
                      "hyperparameters": {"alpha": 0.1, "fit_prior": True}, "training_fraction": 1,
                      "word_cache_version": canonical_sha256(wi)}
            paths = {"CONFIG_DIR": workspace / "configs", "RUN_ROOT": workspace / "runs",
                     "RECORD_DIR": workspace / "records", "FREEZE_PATH": workspace / "freeze.json",
                     "LOG_PATH": workspace / "log.jsonl", "PREDICTION_DIR": workspace / "predictions"}
            paths["CONFIG_DIR"].mkdir()
            config_path = paths["CONFIG_DIR"] / "tiny_nb.json"
            write_json(config_path, config)
            real_read_rows = training.read_rows
            real_token_rows = training.read_token_rows

            def validation_read(path):
                self.assertNotEqual(path.name, "test.jsonl")
                return real_read_rows(path)

            def validation_tokens(path):
                self.assertNotEqual(path.name, "test.tokens.jsonl")
                return real_token_rows(path)

            with patch.object(training, "read_rows", side_effect=validation_read), \
                    patch.object(training, "read_token_rows", side_effect=validation_tokens):
                record = training.run(config_path, data, words, paths["PREDICTION_DIR"],
                                      paths["RECORD_DIR"], 42, True, paths["RUN_ROOT"],
                                      artifact_dir=workspace / "models")
            self.assertEqual(set(record["predictions"]), {"val"})
            self.assertFalse((paths["PREDICTION_DIR"] / "tiny_nb_test.csv").exists())
            self.assertNotIn("test", record["split_samples"])
            with patch.multiple(matrix, **paths):
                matrix.stage_freeze()
                with self.assertRaises(ValueError):
                    matrix.run_config(config_path)
                artifact = ROOT / record["model_artifact"]
                original = artifact.read_bytes()
                artifact.write_bytes(original + b"changed")
                with self.assertRaises(ValueError):
                    matrix.stage_test()
                artifact.write_bytes(original)
                real_predict = training.predict_saved

                def fixture_predict(config, artifact, digest, unused_data, unused_words,
                                    predictions, runs, seed):
                    return real_predict(config, artifact, digest, data, words,
                                        predictions, runs, seed)

                with patch.object(training, "predict_saved", side_effect=fixture_predict) as predict, \
                        patch.object(training, "build_classifier",
                                     side_effect=AssertionError("Test must not retrain")):
                    matrix.stage_test()
                    self.assertEqual(predict.call_count, 1)
                    matrix.stage_test()
                    self.assertEqual(predict.call_count, 1)
                    scored = paths["RUN_ROOT"] / "tiny_nb_s42_test/scored_predictions.csv"
                    scored.write_bytes(scored.read_bytes() + b"\n")
                    with self.assertRaises(ValueError):
                        matrix.stage_test()
                with self.assertRaises(FileExistsError):
                    training.predict_saved(config_path, artifact, record["model_artifact_sha256"],
                                           data, words, paths["PREDICTION_DIR"], paths["RUN_ROOT"], 42)
                result = json.loads((paths["RUN_ROOT"] / "tiny_nb_s42_test/metrics.json").read_text())
                self.assertEqual(result["metrics"]["accuracy"], 1)

    def test_workspace_scopes_outputs(self):
        names = ("CONFIG_DIR", "SEARCH_DIR", "RUN_ROOT", "SHARED_ROOT", "RECORD_DIR",
                 "SELECTED_TERMS_DIR", "STATE_PATH", "LOG_PATH", "ARTIFACT_DIR",
                 "PREDICTION_DIR", "FREEZE_PATH", "REGISTRY_PATH", "SUMMARY_PATH",
                 "SEARCH_LOG_PATH")
        with tempfile.TemporaryDirectory(dir=ROOT / "artifacts") as temp, \
                patch.multiple(matrix, **{name: getattr(matrix, name) for name in names}):
            path = Path(temp)
            matrix.configure_workspace(path)
            for name in names:
                getattr(matrix, name).relative_to(path)

    def test_single_seed_std_blank_and_duplicate_seed_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            payload = {"metadata": {"seed": 42, "data_version": "x", "split": "test",
                       "model_id": "m", "config_sha256": "c", "evaluator_sha256": {},
                       "run_id": "m_s42_test"},
                       "metrics": {key: 0.5 for key in
                                   ("macro_precision", "macro_recall", "macro_f1", "accuracy", "weighted_f1")}}
            (root / "a").mkdir()
            write_json(root / "a/metrics.json", payload)
            summarize(root, root / "summary.csv")
            with (root / "summary.csv").open(encoding="utf-8-sig") as source:
                row = next(csv.DictReader(source))
            self.assertEqual(row["macro_f1_std"], "")
            (root / "b").mkdir()
            write_json(root / "b/metrics.json", payload)
            with self.assertRaises(ValueError):
                summarize(root, root / "summary.csv")


if __name__ == "__main__":
    unittest.main()
