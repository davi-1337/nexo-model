"""Offline tests with generated waveforms and a fake engine. No MLX or network."""

import ast
import hashlib
import io
import json
import random
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import metrics
import numpy as np
import run

import corpus


def slow(a, b):
    cost = list(range(len(a) + 1))
    for i, token in enumerate(b, 1):
        row = [i]
        for j, other in enumerate(a, 1):
            row.append(min(row[-1] + 1, cost[j] + 1, cost[j - 1] + (token != other)))
        cost = row
    return cost[-1]


def stub_case(index):
    return corpus.Case(
        str(index),
        "ignored",
        "scene",
        str(index % 3),
        "fictitious first pass",
        "fictitious second pass",
        index if index < 40 else None,
    )


def tone(path, streamed=False):
    pcm = (np.sin(np.arange(2400) * 0.2) * 1600).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", ""))
        f.writeframes(pcm)
    if streamed:
        data = bytearray(path.read_bytes())
        data[4:8] = data[40:44] = b"\xff" * 4
        path.write_bytes(data)
    return pcm


class MetricChecks(unittest.TestCase):
    def test_levenshtein(self):
        rng = random.Random(902)
        for _ in range(200):
            x, y = ([rng.randrange(5) for _ in range(rng.randrange(47))] for _ in range(2))
            self.assertEqual(metrics.distance(x, y), slow(x, y))
        self.assertEqual(metrics.distance("Āé😀", "Aé😀"), 1)
        self.assertEqual(metrics.distance("", "0123"), 4)

    def test_two_normalizations(self):
        row = metrics.measure("FALL.", "fall")
        self.assertEqual(row["words_exact"], 1)
        self.assertEqual(row["exact"], 0)
        self.assertEqual(row["char_errors"], 5)
        self.assertEqual(metrics.measure("", "hello")["empty"], 1)
        with self.assertRaises(ValueError):
            metrics.measure("hello", "!!!")

    def test_micro_aggregation_and_pairing(self):
        a = metrics.row_counts("x", "y", "y", "y", "y")
        b = metrics.row_counts("x a b", "x a b", "x a b", "x a b", "x a b")
        result = metrics.summarize([a, b], ["one", "two"])
        self.assertEqual(result["systems"]["oral_clean"]["wer"], 0.25)
        self.assertEqual(result["systems"]["oral_clean"]["macro_wer"], 0.5)
        self.assertEqual(result["paired"]["edit_oral_clean_minus_oral_clean"]["wer"], -0.25)
        self.assertEqual(
            result["paired"]["edit_asr_clean_minus_asr_clean"]["ci95"]["wer"], [0, 0]
        )
        self.assertEqual(result, metrics.summarize([a, b], ["one", "two"]))
        self.assertNotIn(
            "ci95", metrics.summarize([a, b], ["one", "one"])["systems"]["oral_clean"]
        )

    def test_subset_counts(self):
        data = [stub_case(i) for i in range(407)]
        obs = metrics.row_counts("z", "y", "z", "y", "y")
        result = metrics.report(data, {c.id: obs for c in data})
        self.assertTrue(result["complete"])
        self.assertEqual(result["by_subset"]["legacy40"]["rows"], 40)
        self.assertEqual(result["by_subset"]["remaining367"]["rows"], 367)
        self.assertIsNone(result["by_subset"]["unchanged_reference"])


class OfflineChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_lock_matches_legacy(self):
        source = (corpus.ROOT / "external/evaluate.py").read_text()
        values = {
            n.targets[0].id: n.value
            for n in ast.parse(source).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        }
        self.assertEqual(ast.literal_eval(values["AASR"]), corpus.URL)
        entries = values["FILES"]
        for key, pair in zip(entries.keys, entries.values, strict=True):
            name = ast.literal_eval(key)
            if name in corpus.LOCK:
                ref, digest = pair.elts
                self.assertEqual(ref.left.id, "AASR")
                self.assertEqual(
                    (ast.literal_eval(ref.right), ast.literal_eval(digest)), corpus.LOCK[name]
                )

    def test_decode_header_and_length(self):
        path = self.root / "tone.wav"
        for streamed in (False, True):
            raw = tone(path, streamed)
            self.assertEqual(corpus.read_pcm(path), raw)
            with patch.object(corpus, "audio_path", return_value=path):
                signal = run.signal(stub_case(0))
            self.assertEqual(signal.shape, (1600,))
            self.assertEqual(signal.dtype, np.float32)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                corpus.read_pcm(path)

    def test_cache_fails_closed(self):
        expected = hashlib.sha256(b"ok").hexdigest()
        current, previous = self.root / "copy", self.root / "original"
        previous.write_bytes(b"ok")
        self.assertEqual(corpus.materialize(current, "", expected, False, previous), previous)
        self.assertFalse(current.exists())
        previous.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            corpus.materialize(current, "", expected, False, previous)
        self.assertEqual(previous.read_bytes(), b"corrupt")

    def test_resume_and_redaction(self):
        class Fake:
            def transcribe(self, audio, language):
                if language != "en" or audio.dtype != np.float32:
                    raise ValueError("Wrong inputs")
                return "never persist this output"

            def rewrite(self, text):
                return text

        data = [stub_case(i) for i in range(3)]
        with (
            patch.object(run, "signal", return_value=np.zeros(10, np.float32)),
            redirect_stdout(io.StringIO()),
        ):
            run.evaluate(self.root, {}, data, Fake, 2)
            resumed = run.evaluate(self.root, {}, data, Fake, 3)
            self.assertEqual(resumed, run.evaluate(self.root, {}, data, None, 3))
            self.assertFalse(resumed["complete"])
            with self.assertRaises(ValueError):
                run.evaluate(self.root, {"new_run": True}, data, Fake, 3)
            for p in self.root.rglob("*.json"):
                self.assertNotIn("never persist", p.read_text())
                self.assertNotIn("fictitious", p.read_text())
            path = self.root / "counts" / (data[0].id + ".json")
            damaged = json.loads(path.read_bytes())
            damaged["oral_clean"]["word_errors"] += 1
            path.write_text(json.dumps(damaged))
            with self.assertRaises(ValueError):
                run.evaluate(self.root, {}, data, Fake, 3)

    def test_models_mapping(self):
        paths = {k: self.root / k for k in run.KEYS}
        for key, path in paths.items():
            path.mkdir()
            for name in run.FILES[key]:
                (path / name).write_bytes(b"fixture")
        value = json.dumps({k: str(v) for k, v in paths.items()})
        self.assertEqual(run.model_paths(value), {k: v.resolve() for k, v in paths.items()})
        self.assertTrue(run.fingerprint(paths, run.FILES))
        with self.assertRaises(ValueError):
            run.model_paths(json.dumps(dict.fromkeys(run.KEYS, "relative")))
        (paths["s8"] / "adapter.safetensors").unlink()
        with self.assertRaises(ValueError):
            run.fingerprint(paths, run.FILES)


if __name__ == "__main__":
    unittest.main()
