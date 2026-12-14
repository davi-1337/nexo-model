"""CPU checks use invented counts only, including fixtures of complete benchmark size."""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "voice_metrics", Path(__file__).with_name("voice_metrics.py")
)
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


def score(words=4, errors=0):
    return {
        "words": words,
        "chars": 4 * words,
        "edits": errors,
        "char_edits": errors,
        "ins": 0,
        "delete": 0,
        "sub": errors,
        "exact": int(errors == 0),
        "empty": int(words == 0),
        "chunks": 1,
        "capped": 0,
    }


def write_rows(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fixture_fleurs(folder, *, robust, sidecars=True, pcm=True, drift=False):
    for locale, (size, n, words) in v.FLEURS.items():
        for condition in v.CONDITIONS:
            rows = []
            for i in range(size):
                length = words // size + int(i < words % size)
                base = score(length, 1 + int(drift and i == 1))
                edited = score(
                    length, int(not (robust and condition == "noise" and i % 5 == 0))
                )
                row = {
                    "name": f"{i}.wav",
                    "sid": str(i % n),
                    "base": base,
                    "adapted": edited,
                }
                if pcm:
                    row["pcm_sha256"] = v.digest(f"{locale}-{condition}-{i}".encode())
                rows.append(row)
            path = folder / f"{locale}-{condition}.jsonl"
            write_rows(path, reversed(rows) if robust else rows)
            if sidecars:
                path.with_suffix(".json").write_text(
                    json.dumps(
                        {
                            "revision": v.REVISION,
                            "locale": locale,
                            "snr": 12 if condition == "noise" else None,
                            "rows": size,
                            "cap": 192,
                            "batch": 64,
                            "weights": ("b" if robust else "a") * 64,
                            "script": "f" * 64,
                            "seconds": 1.3,
                            "peak": 15_000_000_000,
                            "source": [size, *v.SOURCE_HASHES[locale]],
                            "counts": v.digest(path.read_bytes()),
                        }
                    )
                )


def fixture_mac(folder, adapted):
    for lang, n in v.SHARDS.items():
        rows = []
        for i in range(n):
            blk = i // 50 if lang == "pt" else 55 + i // 32
            old = i < 100 if lang == "pt" else blk == 55
            empty = lang == "en" and i == 34
            rec = score(0 if empty else 4, int(not empty and (old or not adapted)))
            if empty and not adapted:
                rec.update(ins=1, edits=1, exact=0, empty=0, char_edits=3)
            rec.update(
                i=i,
                block=blk,
                old=old,
                samples=16000,
                ms=50.0,
                insertions=rec.pop("ins"),
                deletions=rec.pop("delete"),
            )
            for k in ("chunks", "capped", "sub"):
                rec.pop(k)
            rows.append(rec)
        write_rows(folder / (lang + ".jsonl"), rows)
    (folder / "settings.json").write_text(
        json.dumps(
            {
                "script": "b" * 64,
                "runtime": ("a" if adapted else "f") * 64,
                "adapter": "c" * 64 if adapted else None,
                "limit": None,
                "strength": 1.0,
            }
        )
    )


class Core(unittest.TestCase):
    def test_invariants(self):
        for change in [
            {"sub": 1},
            {"chunks": 0},
            {"exact": True},
            {"ins": -1},
            {"words": 0},
            {"empty": 1},
            {"char_edits": 1},
            {"edits": 3.0},
            {"text": "x"},
            {"capped": 2},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                v.validate({**score(), **change}, chunks=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            json.loads('{"n":1,"n":0}', object_pairs_hook=v.distinct)
        suppressed = dict(score(), edits=4, delete=4, empty=1, exact=0, char_edits=16)
        self.assertEqual(v.validate(suppressed, chunks=True), suppressed)

    def test_recording_weights_and_sentence_resampling(self):
        arms = {
            "base": [score(1, 1), score(1), score(8)],
            "model": [score(1), score(1, 1), score(8, 1)],
        }
        ids = ["s1", "s1", "s2"]
        a = v.counts_by_group(ids, arms)
        self.assertEqual(a["s1"].tolist(), [2, 8, 1, 1, 1, 1])
        draws = v.resample({"pt": a, "en": a}, np.random.default_rng(99), v.DRAWS)
        np.testing.assert_array_equal(draws["pt"], draws["en"])
        report, _ = v.evaluate(ids, arms, {"model": ("base", "model")}, draws["pt"])
        self.assertEqual(report["arms"]["model"]["wer_pct"], 20)
        diff = report["comparisons"]["model"]
        self.assertEqual(diff["wer_pp"], 10)
        self.assertEqual(diff["paired_95pct_ci"]["wer_pp"], [0.0, 12.5])
        self.assertEqual(diff["paired"]["worse"], 2)
        self.assertEqual(diff["paired"]["better"], 1)
        self.assertEqual(diff["paired"]["net_edits"], 1)

    def test_relative_to_clean_and_negative_sign(self):
        point = np.array([0.3, 0.07])
        errors = np.random.default_rng(7).normal(size=(50, 2))
        result = v.contrast((point, errors), (point, errors))
        self.assertEqual(result["paired_95pct_ci"]["wer_pp"], [0, 0])
        self.assertTrue(v.gate(-0.05, {"pt": 0.05, "en": 0.05})["passed"])
        self.assertFalse(v.gate(-0.04, {"pt": 0, "en": 0})["passed"])
        self.assertFalse(v.gate(-1, {"pt": 0.051, "en": -3})["passed"])

    def test_missing_denominator(self):
        vals = {"a": np.array([0, 0, 1, 1]), "b": np.array([3, 9, 1, 3])}
        draws = v.resample({"x": vals}, np.random.default_rng(9), 1000)["x"]
        self.assertGreater(np.isnan(draws).sum(), 0)
        self.assertIsNotNone(v.interval(draws[:, 0, 0]))


class Reports(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name) / "base"
        self.new = Path(d.name) / "new"

    def test_paired_fleurs_full_size(self):
        fixture_fleurs(self.base, robust=False)
        fixture_fleurs(self.new, robust=True)
        result = v.fleurs({"control": self.base, "robust": self.new})
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["base_identical"])
        self.assertTrue(result["metadata"]["pcm_digests_present"])
        self.assertEqual(result["metadata"]["shared_sentence_ids"], 349)
        noisy = result["macro"]["noise"]["comparisons"]
        self.assertEqual(noisy["robust"]["valid_draws"], 10_000)
        self.assertAlmostEqual(
            noisy["robust"]["wer_pp"], -50 * (184 / 21471 + 130 / 14571)
        )
        self.assertEqual(noisy["robust"], noisy["robust-vs-control"])
        self.assertTrue(result["protocol"]["robust"]["passed"])
        self.assertFalse(result["protocol"]["control"]["passed"])
        self.assertEqual(
            result["noise_minus_clean_delta"]["macro"]["robust"], noisy["robust"]
        )
        self.assertEqual(
            result["cells"]["pt_br-clean"]["comparisons"]["robust"]["paired"][
                "same_word_edits"
            ],
            919,
        )
        self.assertNotIn(".wav", json.dumps(result))

    @patch.dict(v.FLEURS, {"pt_br": (4, 3, 20), "en_us": (4, 3, 20)})
    def test_cli_and_condition_identity(self):
        fixture_fleurs(self.new, robust=True, sidecars=False)
        out = self.new / "aggregate.json"
        args = ["fleurs", "--model", f"robust={self.new}", "--out", str(out)]
        with redirect_stdout(io.StringIO()):
            v.main(args)
            data = json.loads(out.read_text())
            self.assertIsNone(data["base_identical"])
            self.assertEqual(data["metadata"]["bootstrap"]["draws"], 10_000)
            with self.assertRaises(FileExistsError):
                v.main(args)
        clean = list(v.records(self.new, "en_us-clean", {}))
        noise = list(v.records(self.new, "en_us-noise", {}))
        noise[1]["pcm_sha256"] = clean[1]["pcm_sha256"]
        write_rows(self.new / "en_us-noise.jsonl", noise)
        with self.assertRaisesRegex(ValueError, "noise PCM matches clean"):
            v.fleurs({"robust": self.new})

    @patch.dict(v.FLEURS, {"pt_br": (4, 3, 20), "en_us": (4, 3, 20)})
    def test_base_drift_is_reported(self):
        fixture_fleurs(self.base, robust=False, sidecars=False, pcm=False)
        fixture_fleurs(self.new, robust=True, drift=True, sidecars=False, pcm=False)
        result = v.fleurs({"control": self.base, "robust": self.new}, draws=300)
        self.assertFalse(result["base_identical"])
        self.assertIsNone(result["metadata"]["sidecars"])
        self.assertFalse(result["metadata"]["pcm_digests_present"])
        audit = result["base_audit"]["pt_br-noise"]["vs_reference"]["robust"]
        self.assertEqual(audit["different_recordings"], 1)
        self.assertEqual(audit["fields"]["edits"], 1)
        self.assertEqual(audit["wer_pp"], 5)
        comp = result["macro"]["noise"]["comparisons"]
        self.assertEqual(comp["robust"]["wer_pp"], -10)
        self.assertEqual(comp["robust-vs-control"]["wer_pp"], -5)

    @patch.dict(v.FLEURS, {"pt_br": (4, 3, 20), "en_us": (4, 3, 20)})
    def test_fleurs_rejects_incompatible_runs(self):
        models = {"old": self.base, "new": self.new}
        fixture_fleurs(self.base, robust=False, sidecars=False)
        fixture_fleurs(self.new, robust=True, sidecars=False)
        path = self.new / "pt_br-noise.jsonl"
        for field, value, reason in [
            ("name", "1.wav", "duplicate recording"),
            ("sid", "1", "mismatch"),
            ("pcm_sha256", "0" * 64, "PCM inputs differ"),
            ("pcm_sha256", "X", "invalid PCM"),
            ("ref", "accidental", "unexpected FLEURS"),
        ]:
            rows = list(v.records(self.base, "pt_br-noise", {}))
            rows[0][field] = value
            write_rows(path, rows)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                v.fleurs(models, draws=100)
        write_rows(path, rows[1:])
        with self.assertRaisesRegex(ValueError, "coverage"):
            v.fleurs(models, draws=100)
        fixture_fleurs(self.base, robust=False, sidecars=True)
        fixture_fleurs(self.new, robust=True, sidecars=True)
        path.write_text(path.read_text().replace(" ", ""))
        with self.assertRaisesRegex(ValueError, "sidecar mismatch in counts"):
            v.fleurs(models, draws=100)

    def test_full_conversation(self):
        fixture_mac(self.base, False)
        fixture_mac(self.new, True)
        result = v.conversation(self.base, {"model": self.new})
        json.dumps(result, allow_nan=False)
        self.assertFalse(result["metadata"]["same_runtime"])
        pt, en = result["shards"]["pt"], result["shards"]["en"]
        self.assertEqual(pt["all"]["recordings"], 3654)
        self.assertEqual(pt["all"]["timing"]["base"]["after_first"]["median_ms"], 50)
        self.assertEqual(pt["new"]["groups"], 72)
        self.assertEqual(pt["new"]["comparisons"]["model"]["wer_pp"], -25)
        self.assertEqual(pt["new"]["timing"]["model"]["real_time_factor"], 0.05)
        self.assertEqual(en["all"]["recordings"], 1641)
        self.assertEqual(en["new"]["recordings"], 1609)
        self.assertIsNone(
            en["previous"]["comparisons"]["model"]["paired_95pct_ci"]["wer_pp"]
        )
        self.assertEqual(en["new"]["arms"]["base"]["insertions_on_empty_references"], 1)

    @patch.dict(v.SHARDS, {"pt": 101, "en": 35})
    def test_conversation_exposure_and_settings(self):
        fixture_mac(self.base, False)
        fixture_mac(self.new, True)
        rows = list(v.records(self.new, "pt", {}))
        rows[-1]["old"] = True
        write_rows(self.new / "pt.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "exposure flag"):
            v.conversation(self.base, {"model": self.new}, draws=10)
        path = self.new / "settings.json"
        path.write_text(
            json.dumps({**json.loads(path.read_text()), "script": "d" * 64})
        )
        with self.assertRaisesRegex(ValueError, "code changed"):
            v.conversation(self.base, {"model": self.new}, draws=10)


if __name__ == "__main__":
    unittest.main()
