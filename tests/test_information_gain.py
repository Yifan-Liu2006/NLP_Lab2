import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.metrics import mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.statistical.features import information_gain, select_features


class InformationGainTests(unittest.TestCase):
    def test_matches_discrete_mutual_information(self):
        rng = np.random.default_rng(2026)
        values = rng.integers(0, 5, size=(83, 17))
        labels = rng.integers(0, 4, size=83)
        expected = [mutual_info_score(labels, column > 0) / np.log(2)
                    for column in values.T]
        np.testing.assert_allclose(information_gain(sparse.csr_matrix(values), labels),
                                   expected, atol=1e-14)

    def test_presence_absence_constants_and_independence(self):
        values = sparse.csr_matrix([[1, 0, 1, 0, 1], [1, 0, 1, 0, 0],
                                    [1, 0, 0, 1, 1], [1, 0, 0, 1, 0]])
        np.testing.assert_allclose(information_gain(values, [0, 0, 1, 1]),
                                   [0, 0, 1, 1, 0], atol=1e-14)
        np.testing.assert_allclose(information_gain(values, [0, 0, 0, 0]), 0)

    def test_ignores_magnitude_and_preserves_input(self):
        values = sparse.csr_matrix([[0, 0.1], [1, 0], [0, 11], [3, 0]])
        original = values.copy()
        expected = information_gain(values, [0, 1, 0, 1])
        np.testing.assert_allclose(expected, [1, 1])
        self.assertEqual((values != original).nnz, 0)
        np.testing.assert_allclose(
            information_gain(values[[3, 1, 2, 0]], [1, 1, 0, 0]), expected)

    def test_duplicate_sparse_entries_and_explicit_zeros(self):
        matrix = sparse.csr_matrix(([2., 3., 0., 7.], [0, 0, 1, 1], [0, 2, 3, 4]),
                                   shape=(3, 2))
        expected = sparse.csr_matrix([[5, 0], [0, 0], [0, 7]])
        np.testing.assert_allclose(information_gain(matrix, [0, 1, 1]),
                                   information_gain(expected, [0, 1, 1]))

    def test_stable_ties_and_k(self):
        matrix = sparse.csr_matrix([[1, 1, 0], [0, 0, 1]])
        terms = np.array(["z", "a", "b"])
        selected, info = select_features(matrix, [0, 1], terms, "ig", 2)
        self.assertEqual(terms[selected].tolist(), ["a", "b"])
        selected, info = select_features(matrix, [0, 1], terms, "ig", 8)
        self.assertEqual(len(selected), 3)
        self.assertTrue(info["truncated"])
        for k in (0, -1, None):
            with self.assertRaises(ValueError):
                select_features(matrix, [0, 1], terms, "ig", k)

    def test_invalid_inputs_and_empty_vocabulary(self):
        valid = sparse.csr_matrix([[0, 1], [1, 0]])
        for matrix, labels in [(valid, [0]), (valid, [[0, 1]]),
                               (sparse.csr_matrix((0, 2)), []),
                               (np.eye(2), [0, 1]),
                               (sparse.csr_matrix([[-1], [1]]), [0, 1]),
                               (sparse.csr_matrix([[np.nan], [1]]), [0, 1])]:
            with self.assertRaises(ValueError):
                information_gain(matrix, labels)
        self.assertEqual(information_gain(sparse.csr_matrix((2, 0)), [0, 1]).size, 0)


if __name__ == "__main__":
    unittest.main()
