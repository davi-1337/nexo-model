"""Use artificial character counts only. No text, predictions or weights needed."""

import unittest

import distance
import numpy as np


def row(persona, length, counts):
    return {
        "group": persona,
        "target": length,
        "errors": counts,
        "lengths": [length] * len(distance.MODELS),
    }


class Distance(unittest.TestCase):
    def test_zero_length_and_micro_average(self):
        # The insertion on an empty reference contributes one error and no denominator.
        rows = [
            row("a", 0, [0, 0, 0, 0, 1, 0]),
            row("a", 8, [1, 0, 0, 0, 0, 0]),
            row("b", 2, [1, 0, 0, 0, 1, 0]),
        ]
        out = distance.summarize(rows, draws=200)
        self.assertEqual(out["groups"], 2)
        self.assertEqual(out["systems"]["Checked"]["cer_pct"], 20)
        self.assertEqual(out["checked_minus_other"]["copy"]["cer_pp"], 0)
        self.assertEqual(out["checked_minus_other"]["copy"]["better"], 1)
        self.assertEqual(out["checked_minus_other"]["copy"]["worse"], 1)

    def test_identical_systems_share_every_draw(self):
        rows = [row(str(i), 10, [i] * 6) for i in range(8)]
        out = distance.summarize(rows, draws=200)
        paired = out["checked_minus_other"]["Direct"]
        self.assertEqual(paired["cer_95pct_interval_pp"], [0, 0])
        self.assertEqual(paired["drop_one_persona_pp"], [0, 0])

    def test_sign_reversal_and_group_denominator(self):
        # Holding out the negative difference leaves +3 operations in 30 characters.
        delta, chars = np.array([-5, 2, 1]), np.array([10, 20, 10])
        self.assertEqual(distance.leave_one_out(delta, chars), [-20, 10])
        self.assertIsNone(distance.leave_one_out(np.array([1]), np.array([10])))
        rows = [row("a", 10, [0] * 6), row("b", 0, [1] * 6)]
        out = distance.summarize(rows, draws=300)
        self.assertTrue(0 < out["valid_draws"] < 300)
        with self.assertRaises(ValueError):
            distance.summarize(rows[1:])


if __name__ == "__main__":
    unittest.main()
