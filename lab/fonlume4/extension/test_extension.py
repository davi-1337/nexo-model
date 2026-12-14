"""Rebuild the extension in isolation and check the editing contracts."""

import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("train_extension", HERE / "build.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


class Extension(unittest.TestCase):
    def test_output(self):
        rows = list(e.generate())
        self.assertEqual(len(rows), 2414)
        self.assertEqual(len({r["input"] for r in rows}), len(rows))
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual(len({r["target"] for r in rows}), 2287)
        self.assertEqual(Counter(r["language"] for r in rows), {"pt": 1207, "en": 1207})
        self.assertEqual(
            Counter(r["language"] for r in rows if r["input"] == r["target"]),
            {"pt": 306, "en": 306},
        )
        for r in rows:
            x, y = r["input"], r["target"]
            self.assertEqual(
                x == y,
                r["category"]
                in {"literal", "clean", "formatted", "choice", "prior_version"},
            )
            if r["category"] in {"line", "mixed_break", "literal_break"}:
                self.assertIn("\n", y)
            if r["category"] == "paragraph":
                self.assertIn("\n\n", y)
            if r["category"] == "quote":
                self.assertEqual(y.count('"'), 2)
            self.assertFalse(
                any(
                    q in x + y
                    for q in ("<|", "<think>", "  ", "\t", "\\n", " i ", "{", "}")
                )
            )
        self.assertEqual(
            e.sha(e.encoded(sorted(rows, key=lambda r: e.sha(r["id"].encode())))),
            "c3fe755e1e07a398f0398996ec7bfaf7a31b7c52975d52ee2f7ac4ce01f78496",
        )

    def test_preserve_context(self):
        for key, *parts in e.lexicon("reroutes.psv", ";", 5):
            for locale, pattern, note in (("pt", *parts[:2]), ("en", *parts[2:])):
                for category, x, y in e.repairs(key, locale, pattern, note):
                    self.assertEqual(note in x, note in y)
                    if category == "long_range":
                        self.assertTrue(y.endswith(note))
                    if category == "cascade":
                        self.assertTrue(y.endswith("."))
                        self.assertNotIn('"', y)

    def test_rebuild(self):
        if not (e.BASE / "dev.jsonl").is_file():
            self.skipTest("Rebuild ../text_data first")
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            data = e.build(dest=root)
            self.assertEqual(data, json.loads((HERE / "manifest.json").read_text()))
            new = (root / "train-extra.jsonl").read_bytes()
            self.assertEqual(new, (root / "public/data/train.jsonl").read_bytes())
            self.assertEqual(
                (root / "train.jsonl").read_bytes(),
                (e.BASE / "train.jsonl").read_bytes() + new,
            )
            self.assertEqual(
                (root / "dev.jsonl").read_bytes(), (e.BASE / "dev.jsonl").read_bytes()
            )


if __name__ == "__main__":
    unittest.main()
