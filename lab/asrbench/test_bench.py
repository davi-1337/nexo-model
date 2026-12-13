"""Small CPU checks independent of model weights, user audio or Hub access."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from bench import ARMS, add_noise, add_pause, capture, controls, order
from score import annotation, decision, lexical, non_speech, reading_report, trace


class AudioTests(unittest.TestCase):
    def test_noise_level_and_determinism(self):
        x = np.sin(np.arange(32000) / 80).astype(np.float32) * 0.05
        y = add_noise(x, 2)
        self.assertTrue(np.array_equal(add_noise(x, 2), y))
        self.assertFalse(np.array_equal(add_noise(x, 3), y))
        ratio = 20 * np.log10(np.linalg.norm(x) / np.linalg.norm(x - y))
        self.assertAlmostEqual(float(ratio), 10, places=4)
        self.assertLessEqual(float(np.abs(add_noise(x * 20, 2)).max()), 1)

    def test_pause_preserves_original_samples(self):
        x = np.ones(48000, dtype=np.float32)
        offset = 16000 + 640 * 5
        x[offset : offset + 640] = 0.01
        y = add_pause(x)
        self.assertEqual(len(y), 80000)
        self.assertTrue(np.all(y[offset + 320 : offset + 32320] == 0))
        self.assertTrue(np.array_equal(y[y != 0], x))

    def test_alternating_order(self):
        for offset in [0, 1]:
            arms = [order(i // 2 + i % 2)[0] for i in range(offset, 200, 2)]
            self.assertEqual(arms.count("base"), 50)
            self.assertEqual(arms.count("released"), 50)

    def test_counts_and_guards(self):
        records = []
        for lang in ["auto", "pt", "en"]:
            for kind, wave in controls():
                records.append(
                    {
                        "language": lang,
                        "kind": kind,
                        "samples": len(wave),
                        "blocked": kind == "zero",
                        **{
                            a: {"raw": "X", "guarded": "" if kind == "zero" else "X"}
                            for a in ARMS
                        },
                    }
                )
        result = non_speech(records)
        self.assertEqual(result["all"]["released"]["guarded"], 27)
        records[0]["base"]["guarded"] = "X"
        with self.assertRaises(ValueError):
            non_speech(records)

    def test_refuse_overwrite_and_bad_digest(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "x.jsonl"
            digest = capture(path, [{"index": 1}], 1)
            with self.assertRaises(FileExistsError):
                capture(path, [], 0)
            path.write_text(json.dumps({"index": 0}))
            with self.assertRaises(ValueError):
                trace(path.parent, "x", {"files": {"x": digest}})


class ScoreTests(unittest.TestCase):
    def test_literal_probe_counts_duplicates(self):
        result = lexical(["dois", "não", "não"], ["2", "não"], "pt")
        self.assertEqual(
            result,
            {
                "number_words": 1,
                "number_word_matches": 0,
                "negations": 2,
                "negation_matches": 1,
            },
        )

    def test_case_punctuation_and_omission(self):
        src = {"text": "two days left", "normalized": "two days left", "speaker": "one"}
        raw = {
            "language": "en",
            "samples": 16000,
            "base": {"text": "Two days left.", "ms": 2},
            "released": {"text": "two days", "ms": 1},
        }
        result = reading_report([annotation(raw, src)])
        self.assertEqual(result["base"]["marked"], 1)
        self.assertEqual(result["released"]["deletions"], 1)
        self.assertEqual(result["released"]["last_match"], 0)
        self.assertAlmostEqual(result["paired"]["delta_wer"], 1 / 3)
        checks = decision({"pt": result, "en": result})
        self.assertFalse(json.loads(json.dumps(checks))["passed"])

    def test_rate_threshold(self):
        control = {
            "wer": 0.1,
            "cer": 0.02,
            "rtf": 0.01,
            "empty": 0,
            "p50_p95_p99_ms": [1, 2, 3],
        }
        entry = {
            "base": control,
            "released": {**control, "wer": 0.097},
            "paired": {"delta_wer": -0.003},
        }
        primary = {"pt": entry, "en": entry}
        self.assertTrue(decision(primary)["passed"])
        entry["released"]["p50_p95_p99_ms"] = [1, 2.5, 3]
        self.assertFalse(decision(primary)["passed"])


if __name__ == "__main__":
    unittest.main()
