import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_p2_granularity import describe, input_text, padded_vocabulary, token_ends


class GranularityTests(unittest.TestCase):
    def test_vocabulary_keeps_ids_and_allocates_equal_rows(self):
        vocabulary, active = padded_vocabulary(["[PAD]", "[UNK]", "a", "b", "a"], 7)
        self.assertEqual([vocabulary[key] for key in ("[PAD]", "[UNK]", "a", "b")], [0, 1, 2, 3])
        self.assertEqual(active, 4)
        self.assertEqual(len(vocabulary), 7)
        with self.assertRaises(ValueError):
            padded_vocabulary(["a", "b"], 3)

    def test_prefix_is_taken_before_segmentation_including_whitespace(self):
        self.assertEqual(input_text("abc def", "prefix512", 5), "abc d")
        self.assertEqual(input_text("abc def", "token512", 5), "abc def")
        with self.assertRaises(ValueError):
            input_text("text", "unknown", 4)

    def test_offsets_preserve_whitespace_and_repeated_tokens(self):
        self.assertEqual(token_ends("ab ab c", ["ab", "ab", "c"]), [2, 5, 7])
        with self.assertRaises(ValueError):
            token_ends("abc", ["missing"])

    def test_actual_input_unknowns_separate_from_discarded_suffix(self):
        statistics = describe([{
            "tokens": ["known", "unknown", "missing"], "token_ends": [5, 12, 20],
            "original_characters": 20,
        }], {"known": 2}, 1)
        self.assertEqual(statistics["unk_ratio_after_truncation"], 0)
        self.assertAlmostEqual(statistics["unk_ratio_before_truncation"], 2 / 3)
        self.assertEqual(statistics["truncated_sample_ratio"], 1)
        self.assertEqual(statistics["retained_character_endpoint"]["mean"], 5)
        self.assertEqual(statistics["mean_retained_original_character_ratio"], .25)


if __name__ == "__main__":
    unittest.main()
