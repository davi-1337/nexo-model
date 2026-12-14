"""Run from the repository root. No network, models or training data required."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import audit
import build_pairs
import strict_dev


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        with contextlib.redirect_stdout(io.StringIO()):
            build_pairs.main(cls.root)
        strict_dev.resample(cls.root)
        cls.dev = list(
            map(json.loads, (cls.root / "dev-strict.jsonl").read_text().splitlines())
        )

    def test_byte_identity(self):
        for split, name in audit.SPLITS.items():
            self.assertEqual(audit.digest(self.root / name), audit.DIGESTS[split])

    def test_replacements(self):
        old = list(map(json.loads, (self.root / "dev.jsonl").read_text().splitlines()))
        changed = 0
        for a, b in zip(old, self.dev, strict=True):
            if a != b:
                changed += 1
                self.assertEqual(a["id"] + "r", b["id"])
                for key in ("family", "lang", "origin"):
                    self.assertEqual(a[key], b[key])
        self.assertEqual(changed, 7)

    def test_validation_and_id(self):
        for row in self.dev:
            audit.validate(row, "validation")
        for key, value in [
            ("lang", "other"),
            ("id", "invalid"),
            ("input", "@"),
            ("target", "www.invalid.example"),
            ("origin", "guess"),
        ]:
            with self.assertRaises(ValueError):
                audit.validate({**self.dev[0], key: value}, "validation")

    def test_fact_drift(self):
        for suffix in ("number", "name", "time"):
            row = next(r for r in self.dev if r["origin"].endswith("-" + suffix))
            with self.assertRaisesRegex(ValueError, "Repair"):
                audit.validate({**row, "target": "Only " + row["target"]}, "validation")

    def test_condition_and_negation(self):
        row = next(
            r
            for r in self.dev
            if " if " in r["target"] and r["origin"].endswith("-filler")
        )
        with self.assertRaisesRegex(ValueError, "Condition"):
            audit.validate(
                {**row, "target": row["target"].split(" if ")[0] + "."}, "validation"
            )
        row = next(
            r
            for r in self.dev
            if " não " in r["target"] and r["origin"].endswith("-repeat")
        )
        with self.assertRaisesRegex(ValueError, "Negation"):
            audit.validate(
                {**row, "target": row["target"].replace(" não ", " ")}, "validation"
            )


if __name__ == "__main__":
    unittest.main()
