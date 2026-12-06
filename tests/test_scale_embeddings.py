import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scale_embedding_utils import match_scale


class ScaleTests(unittest.TestCase):
    def test_global_scaling_preserves_directions_oov_and_pad(self):
        matrix = np.array([[0, 0], [0.2, -0.4], [3, 4], [0, 10]], dtype=np.float32)
        covered = np.array([False, False, True, True])
        scaled, report = match_scale(matrix, covered, 0.5)
        np.testing.assert_array_equal(scaled[:2], matrix[:2])
        np.testing.assert_allclose(scaled[covered], matrix[covered] / 15, rtol=1e-6)
        np.testing.assert_allclose(scaled[covered] / np.linalg.norm(scaled[covered], axis=1)[:, None],
                                   matrix[covered] / np.linalg.norm(matrix[covered], axis=1)[:, None], rtol=1e-6)
        self.assertAlmostEqual(report["covered_mean_norm_after"], 0.5, places=6)
        np.testing.assert_array_equal(matrix[2], [3, 4])

    def test_reject_invalid_inputs(self):
        matrix = np.array([[0, 0], [1, 2]], dtype=np.float32)
        covered = np.array([False, True])
        for target in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                match_scale(matrix, covered, target)
        with self.assertRaises(ValueError):
            match_scale(matrix, np.array([True, True]), 1)
        with self.assertRaises(ValueError):
            match_scale(matrix, np.array([False, False]), 1)


if __name__ == "__main__":
    unittest.main()
