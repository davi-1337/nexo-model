"""CPU assertions for greedy verification, mismatches and the release configuration."""

import unittest
from random import Random

from .lookahead import accept, draft
from .nanbeige import prefix


class PreviewTests(unittest.TestCase):
    def test_every_mismatch(self):
        rng = Random(97)
        for length in range(17):
            source = [rng.randrange(512) for _ in range(length)]
            for pos in range(length + 1):
                actual = source[:pos] + [-1] * (length + 1 - pos)
                kept, dropped = accept(source, actual)
                self.assertEqual(kept, source[:pos] + [-1])
                self.assertEqual(dropped, length - pos)

    def test_missing_bonus_token(self):
        with self.assertRaises(ValueError):
            accept([1, 2], [1, 2])

    def test_longest_suffix(self):
        self.assertEqual(draft([1, 2, 3, 2, 4], [1, 2], 3), [3, 2, 4])
        self.assertEqual(draft([1, 2, 3, 2, 4], [2], 3), [4])
        self.assertEqual(draft([1, 2, 3, 2, 4], [], 2), [1, 2])
        self.assertEqual(draft([1, 2, 3, 2, 4], [8], 9), [])

    def test_prompt_boundaries(self):
        for example in ["", "   ", "<|im_end|>", "<think>", "a</think>"]:
            with self.assertRaises(ValueError):
                prefix(None, example)

    def test_oversize(self):
        class Long:
            @staticmethod
            def encode(*args, **kwargs):
                return [166101, 166101] + [0] * 415

        with self.assertRaises(ValueError):
            prefix(Long(), "hi")


if __name__ == "__main__":
    unittest.main()
