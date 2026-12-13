"""Pure checks for local scoring and download boundaries."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from external import compare, evaluate


class Metrics(unittest.TestCase):
    def test_failure_is_counted(self):
        self.assertEqual(evaluate.word_errors(["a b c", "hi"], ["a b c", ""]),
                         {"errors": 1, "words": 4, "micro": 0.25, "macro": 0.5})

    def test_unicode_case_and_punctuation(self):
        self.assertEqual(evaluate.word_errors(["A PÉ, já?"], ["a pé já."])["errors"], 0)
        self.assertEqual(evaluate.word_errors(["café"], ["cafe"])["errors"], 1)

    def test_reject_partial_run(self):
        with self.assertRaises(ValueError):
            evaluate.word_errors(["one", "two"], ["one"])

    def test_bad_checksum(self):
        with TemporaryDirectory() as folder, patch.object(evaluate, "ROOT", Path(folder)):
            with patch.dict(evaluate.FILES, {"file": ("", hashlib.sha256(b"approved").hexdigest())}):
                path = Path(folder, "file")
                path.write_bytes(b"approved")
                self.assertEqual(evaluate.checked("file"), path)
                path.write_bytes(b"different")
                with self.assertRaises(ValueError):
                    evaluate.checked("file")

    def test_complete_predictions_only(self):
        row = {"id":"x", "text":"ok"}
        with self.assertRaises(ValueError):
            compare.keyed([row, row], {"x"}, "text")
        with self.assertRaises(ValueError):
            compare.keyed([row], {"x", "y"}, "text")
        with self.assertRaises(ValueError):
            compare.keyed([row], {"x"}, "wrong")
        self.assertEqual(compare.keyed([row], {"x"}, "text"), {"x":"ok"})

    def test_clustered_interval(self):
        result = compare.interval([("p1", 1), ("p1", 1), ("p2", 1)], 100)
        self.assertEqual(result, dict(groups=2, delta_pp=100, low=100, high=100))

    def test_pool_long_messages(self):
        metrics = compare.by_length([
            dict(identity=True, exact=True, damaged=False, bucket="500_plus"),
            dict(identity=False, exact=False, damaged=True, bucket="800_plus"),
        ])
        self.assertEqual(metrics["500+"], {"retained": (1, 1), "correct_edits": (0, 1), "damage": (1, 2)})

    def test_average_per_reference(self):
        self.assertAlmostEqual(evaluate.distance([("abc", "ab"), ("b", "b")]), 0.25)


if __name__ == "__main__":
    unittest.main()
