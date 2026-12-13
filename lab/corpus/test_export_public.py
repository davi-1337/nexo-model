"""Offline NexoCorpus v3 release checks. No remote cache or credentials required."""

import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from rapidfuzz import fuzz, process

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build
import export_public as public
import sources

import corpus
import corpus2


def texts(rows):
    return sorted(
        {
            build.normalize(value)
            for row in rows
            for value in (
                row["verbatim"],
                *row["alternatives"],
                *row.get("negatives", []),
            )
        }
    )


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.release = public.export()
        cls.rows = {
            split: list(
                map(
                    json.loads,
                    (cls.release / (split + ".jsonl")).read_text().splitlines(),
                )
            )
            for split in public.DIGESTS
        }

    def test_reproducible(self):
        with TemporaryDirectory(dir=public.OUTPUT) as temp:
            copy = public.export(Path(temp))
            self.assertEqual(
                {p.name for p in copy.iterdir()},
                {"train.jsonl", "dev.jsonl", "SHA256SUMS"},
            )
            for path in copy.iterdir():
                self.assertEqual(
                    path.read_bytes(), (self.release / path.name).read_bytes()
                )
            for line in (copy / "SHA256SUMS").read_text().splitlines():
                digest, path = line.split()
                self.assertEqual(sources.checksum(Path(temp) / path), digest)
            (copy / "extra").touch()
            with self.assertRaises(ValueError):
                public.export(Path(temp))

    def test_dimensions_and_provenance(self):
        all_ids = set()
        for split, per_lang, groups, copies in [
            ("train", 251, 80, 240),
            ("dev", 36, 24, 60),
        ]:
            rows = self.rows[split]
            self.assertEqual(
                Counter(row["lang"] for row in rows),
                {"pt": per_lang, "en": per_lang, "mixed": per_lang},
            )
            self.assertEqual(len({r["family"] for r in rows}), groups)
            self.assertEqual(
                len({build.normalize(r["verbatim"]) for r in rows}), len(rows)
            )
            self.assertEqual(sum(r["input"] == r["target"] for r in rows), copies)
            self.assertEqual(sum(r["review_required"] for r in rows), 3)
            for r in rows:
                public.verify_row(r, split)
                self.assertNotIn(r["id"], all_ids)
                all_ids.add(r["id"])
                self.assertEqual(r["schema"], 3)
                self.assertEqual(r["verbatim"], r["input"])
                self.assertEqual(r["alternatives"], [r["target"]])
                self.assertNotIn(r["target"], r["negatives"])
                self.assertTrue(r["is_copy"] or not r["review_required"])

    def test_fail_closed(self):
        row = self.rows["train"][0]
        for field, invalid in (
            ("origin", "third-party"),
            ("source", "cards-test"),
            ("split", "test"),
            ("rights", "CC-BY-4.0"),
            ("consent", None),
            ("persona", "fictional"),
            ("audio", "voice.wav"),
            ("revisions", ["other"]),
        ):
            with self.assertRaises(ValueError):
                public.verify_row({**row, field: invalid}, "train")
        for placeholder in (
            "user@example.invalid",
            "@placeholder",
            "000 000 0000",
            "/Users/example/",
            "https://example.invalid",
            "Rua Exemplo",
            "192.0.2.1",
            "CPF",
        ):
            with self.assertRaises(ValueError):
                public.verify_row(
                    {**row, "prefixes": [{"input": placeholder}]}, "train"
                )

    def test_family_and_similarity(self):
        held = [
            r
            for seed in build.card_seeds()
            if seed["split"] == "test"
            for r in build.variations(seed)
        ]
        train, dev = self.rows["train"], self.rows["dev"]
        previous = []
        for split, n in [("train", [18] * 3), ("dev", [3, 3, 2]), ("bench", [3] * 3)]:
            previous.extend(corpus.rows(split, getattr(corpus, split.upper()), n))
            previous.extend(corpus2.make_rows(split))
        for a, b in ((train, dev), (train + dev, held)):
            self.assertFalse({r["family"] for r in a} & {r["family"] for r in b})
        for name, a, b in (
            ("train / validation", train, dev),
            ("released / held out", train + dev, held),
            ("released / older versions", train + dev, previous),
        ):
            left, right = texts(a), texts(b)
            self.assertFalse(set(left) & set(right))
            words = {g for s in left for g in build.Guard.grams(s)}
            self.assertFalse(words & {g for s in right for g in build.Guard.grams(s)})
            worst = max(
                process.extractOne(s, right, scorer=fuzz.ratio)[1] for s in left
            )
            self.assertLess(worst, 90)
            print(f"{name}  {worst:.2f}", flush=True)

    @unittest.skipUnless(
        (sources.OUT / "manifest.json").exists(), "optional full training corpus absent"
    )
    def test_frozen_training_subset(self):
        sources.verify(
            sources.OUT / "manifest.json",
            "9daf9c99a8f285b117adba32bdd0df1951c3fe41e7dee9392c29ac13268699b8",
        )
        manifest = json.loads((sources.OUT / "manifest.json").read_text())
        for split in public.DIGESTS:
            path = sources.OUT / (split + ".jsonl")
            sources.verify(path, manifest["files"][split]["sha256"])
            with path.open("rb") as original:
                subset = b"".join(
                    line
                    for line in original
                    if json.loads(line)["origin"] == "original-synthetic"
                )
            self.assertEqual(subset, (self.release / path.name).read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=2)
