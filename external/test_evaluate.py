"""Pure checks for local scoring and download boundaries."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from external import evaluate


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

    def test_average_per_reference(self):
        self.assertAlmostEqual(evaluate.distance([("abc", "ab"), ("b", "b")]), 0.25)


if __name__ == "__main__":
    unittest.main()
