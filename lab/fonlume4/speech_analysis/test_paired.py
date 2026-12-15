"""Fabricated counters only."""

import itertools
import unittest

import numpy as np
import paired as p


class PairedTests(unittest.TestCase):
    def test_exact_against_all_draws(self):
        table = np.array(
            [[4, 24, 1, 4], [8, 41, -1, 2], [19, 96, 3, -2], [9, 33, 0, 1]]
        )
        draws = [
            p.rates(table[list(k)].sum(axis=0))
            for k in itertools.product(range(4), repeat=4)
        ]
        expected = np.quantile(draws, [0.025, 0.975], axis=0, method="inverted_cdf").T
        np.testing.assert_allclose(p.exact_intervals(table), expected)

    def test_single_group_has_no_interval(self):
        a = np.array([[5, 12, 0, 0, 0, 0, 0], [4, 11, 1, 2, 0, 1, 0]])
        self.assertIsNone(p.compare(a, a, [0, 0])["paired_95pct"])

    def test_reference_pairing_and_denominators(self):
        a = np.array(
            [[4, 21, 1, 3, 1, 0, 0], [6, 29, 1, 4, 0, 1, 0], [0, 0, 1, 5, 1, 0, 0]]
        )
        b = a.copy()
        b[0, 2:] = [3, 6, 3, 0, 0]
        b[-1, 2:] = [2, 10, 2, 0, 0]
        out = p.compare(a, b, [0, 1, 1])
        self.assertEqual(out["wer_pp"], 30)
        self.assertEqual(out["edits_on_empty_references"], 1)
        self.assertEqual(out["leave_cluster_out_wer_range_pp"], [100 / 6, 50])
        b[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "Reference mismatch"):
            p.compare(a, b, [0, 1, 1])

    def test_dropped_recording_uses_paired_denominator(self):
        a = np.array(
            [[2, 6, 0, 0, 0, 0, 0], [10, 44, 0, 0, 0, 0, 0], [10, 44, 0, 0, 0, 0, 0]]
        )
        b = a.copy()
        b[0, 2:] = [9, 35, 9, 0, 0]
        b[1, 2:] = [1, 3, 0, 0, 1]
        out = p.influence(a, b, [0, 0, 1])
        self.assertEqual(out["worst_insertions_delta"], 9)
        self.assertEqual(out["without_worst"]["wer_pp"], 5)

    def test_invalid_edit_decomposition(self):
        x = {
            "words": 1,
            "chars": 5,
            "edits": 1,
            "char_edits": 2,
            "insertions": 0,
            "deletions": 0,
            "sub": 2,
        }
        with self.assertRaisesRegex(ValueError, "Broken alignment"):
            p.matrix([x])


if __name__ == "__main__":
    unittest.main()
