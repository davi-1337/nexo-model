"""No network or audio downloads are required."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from corpus import Duplicates, audit, fingerprint, norm, quality, sample
from evaluate import metrics, paired
from fetch import ASSETS, check
from verify import distance


class SpeechTest(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(len(ASSETS), 31)
        for spec in ASSETS.values():
            self.assertRegex(spec["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(spec["url"], r"/[a-f0-9]{40}/")
            self.assertNotIn("/test", spec["url"])
            self.assertNotIn("/main/", spec["url"])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "invalid"
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                check("weights/config.json", path)

    def test_audio_screen(self):
        silence = np.zeros(32000, np.int16)
        self.assertEqual(quality(silence, "three sample words"), "low_energy")
        self.assertEqual(quality(silence + 32767, "three sample words"), "clipping")
        self.assertEqual(
            quality(silence[:15], "three sample words"), "duration_or_channels"
        )
        signal = np.random.default_rng(1).integers(
            -1800, 1800, size=48000, dtype=np.int16
        )
        self.assertIsNone(quality(signal, "three sample words"))
        self.assertEqual(fingerprint(signal), fingerprint(2 * signal))

    def test_duplicates(self):
        seen = Duplicates()
        fp = int("aaaa" * 8, 16)
        phrase = "a sequence of seven separate input words"
        self.assertIsNone(seen.inspect("one", fp, phrase))
        self.assertEqual(seen.inspect("one", 0, "this changes nothing"), "pcm_repeat")
        self.assertEqual(
            seen.inspect("two", fp ^ 127, "a different phrase"), "similar_envelope"
        )
        self.assertEqual(seen.inspect("two", 0, phrase[:-1]), "similar_text")

    def test_split_guards(self):
        a = {
            "id": "a",
            "speaker": "u",
            "book_or_chapter": "v",
            "pcm_sha256": "w",
            "normalized": "x",
            "split": "train",
            "upstream_split": "train",
        }
        b = {
            "id": "b",
            "speaker": "c",
            "book_or_chapter": "d",
            "pcm_sha256": "e",
            "normalized": "f",
            "split": "holdout",
            "upstream_split": "dev",
        }
        audit([a, b])
        for key in [
            "id",
            "speaker",
            "book_or_chapter",
            "pcm_sha256",
            "normalized",
            "upstream_split",
        ]:
            with self.assertRaises(ValueError):
                audit([a, {**b, key: a[key]}])

    def test_sampling(self):
        rows = [
            {"id": i, "split": "train", "language": "pt", "speaker": str(i % 4)}
            for i in range(14)
        ]
        first = sample(rows, "train", "pt", 4)
        self.assertEqual(len({r["speaker"] for r in first}), 4)
        self.assertEqual(first, sample(rows, "train", "pt", 4))
        self.assertFalse(sample(rows, "train", "en", 4))

    def test_wer(self):
        self.assertEqual(norm("NA\u0303O! É?"), "não é")
        self.assertEqual(norm("IT'S"), "it s")
        a = metrics("Um dois três.", "um DOIS")
        self.assertEqual((a["word_edits"], a["words"], a["deletions"]), (1, 3, 1))
        self.assertEqual(a["char_edits"], distance("um dois três", "um dois"))
        self.assertEqual(metrics("test input", "")["word_edits"], 2)
        self.assertEqual(metrics("one", "one two three")["word_edits"], 2)

    def test_paired_corpus_weighting(self):
        rows = [
            {
                "speaker": "a",
                "tiny": metrics("one two", "one two"),
                "adapted": metrics("one two", "one"),
            },
            {
                "speaker": "a",
                "tiny": metrics("one", "one"),
                "adapted": metrics("one", "one"),
            },
        ]
        self.assertAlmostEqual(paired(rows)["delta_wer"], 1 / 3)
        self.assertEqual(paired(rows)["ci95"], [1 / 3, 1 / 3])

    @unittest.skipUnless(sys.platform == "darwin", "MLX study requires Apple Silicon")
    def test_target_mask(self):
        from model import labels

        x, y, w = map(
            np.asarray,
            labels(
                [
                    {"language": "pt", "text": "a casa"},
                    {"language": "en", "text": "the house in the countryside"},
                ]
            ),
        )
        self.assertTrue((x[:, 1:] == y[:, :-1]).all())
        self.assertTrue((w[:, :3] == 0).all())
        self.assertTrue((w[:, 3] == 1).all())
        self.assertFalse(w[0, -1])
        self.assertTrue(w[1, -1])
        self.assertEqual(y[1, -1], 50257)


if __name__ == "__main__":
    unittest.main()
