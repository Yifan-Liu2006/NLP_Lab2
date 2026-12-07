import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_a_scale import CONDITIONS, METRICS, cumulative_holm, summary_rows


class AScaleTests(unittest.TestCase):
    def fixture(self):
        return [
            {"condition": condition, "split": split, "seed": seed,
             **{metric: value for metric in METRICS}}
            for condition in CONDITIONS for split in ("val", "test")
            for seed, value in ((42, .8), (2026, .9), (3407, 1.0))
        ]

    def test_summary_uses_sample_sd(self):
        rows = summary_rows(self.fixture())
        self.assertEqual(len(rows), 6)
        self.assertAlmostEqual(rows[0]["macro_f1_mean"], .9)
        self.assertAlmostEqual(rows[0]["macro_f1_std"], .1)

    def test_summary_rejects_missing_or_duplicate_seed(self):
        for rows in (self.fixture()[1:], self.fixture() + [self.fixture()[0]]):
            with self.assertRaises(ValueError):
                summary_rows(rows)

    def test_cumulative_holm_does_not_mutate_historical_results(self):
        old = [{"id": "old", "training_seed": 42, "p_value": .04, "p_value_holm": .04}]
        original = copy.deepcopy(old)
        new = [{"id": "new", "training_seed": 2026, "p_value": .001}]
        result = cumulative_holm(old, new, .05)
        self.assertEqual(old, original)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[1]["p_value_holm"], .002)


if __name__ == "__main__":
    unittest.main()
