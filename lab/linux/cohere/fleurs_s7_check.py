"""Offline CPU regression tests for S7 pairing, public split checks and optional noise."""

import io
import json
import math
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fleurs as f
import fleurs_audit as a
import fleurs_s7 as run
import numpy as np
import soundfile as sf


class TestS7(unittest.TestCase):
    def test_noise(self):
        wave = np.random.default_rng(55).normal(0, 0.06, 32000).astype(np.float32)
        self.assertIs(run.noise(wave, "a.wav", None), wave)
        first = run.noise(wave, "a.wav", 12)
        other = run.noise(wave, "b.wav", 12)
        self.assertFalse(np.array_equal(first, other))
        np.testing.assert_array_equal(first, run.noise(wave, "a.wav", 12))
        measured = 10 * math.log10(np.mean(wave**2) / np.mean((first - wave) ** 2))
        self.assertAlmostEqual(measured, 12, places=4)
        self.assertEqual(first.dtype, np.float32)
        loud = run.noise(wave * 10, "loud.wav", 12)
        self.assertLessEqual(float(abs(loud).max()), 1.0)
        with self.assertRaises(ValueError):
            run.noise(np.zeros(16000), "silent.wav", 12)

    def synthetic_rows(self):
        # Artificial metadata avoids shipping training audio for the duration test.
        return [
            {
                "id": str(i),
                "normalized": "Unique training text " + str(i),
                "samples": 51 * 3600 * 16000,
                "split": "train",
                "language": lang,
            }
            for i, lang in enumerate(["pt", "en"])
        ]

    @staticmethod
    def save_rows(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            rows = self.synthetic_rows()
            self.save_rows(path, rows)
            texts, stats = run.train_texts(path)
            self.assertEqual(stats["training_hours"], 102)
            self.assertEqual(stats["training_rows"], 2)
            with self.assertRaisesRegex(ValueError, "overlap"):
                run.mark_inputs([{"ref": rows[0]["normalized"]}], texts, 12)
            for bad in [
                rows[:1],
                rows + rows[:1],
                [dict(r, source="google/fleurs") for r in rows],
                [dict(r, split="test") for r in rows],
                [dict(r, samples=50 * 3600 * 16000) for r in rows],
                [dict(r, language="bad") for r in rows],
            ]:
                self.save_rows(path, bad)
                with self.assertRaises(ValueError):
                    run.train_texts(path)

    def test_pair_and_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "train.jsonl"
            self.save_rows(train, self.synthetic_rows())
            texts, stats = run.train_texts(train)
            adapter = root / "adapter.safetensors"
            adapter.write_bytes(b"metadata fixture")
            script = root / "train_s7.py"
            script.write_text("# test metadata only\n")
            report = {
                "study": "S7",
                "sha256": run.s6.BASE,
                "split": "train",
                "script_sha256": f.t.sha(script),
                "manifest_sha256": f.t.sha(train),
                "checkpoints": {"adapter.safetensors": f.t.sha(adapter)},
            }
            (root / "report.json").write_text(json.dumps(report))
            tab = root / "pt_br.tsv"
            tab.write_text("1\treading.wav\tProjeto 2024.\tprojeto 2024\t_\t16000\t_\n")
            buf = io.BytesIO()
            sf.write(buf, np.sin(np.arange(16000) * 0.02) * 0.05, 16000, format="WAV")
            archive = root / "pt_br.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                item = tarfile.TarInfo("test/reading.wav")
                item.size = buf.tell()
                tar.addfile(item, io.BytesIO(buf.getvalue()))
            spec = (1, f.t.sha(tab), f.t.sha(archive))
            outputs = [(("Projeto 2023.", 1, 0), ("Projeto 2024.", 1, 0))]
            with (
                patch.object(run, "TRAIN_S7", script),
                patch.dict(f.FILES, {"pt_br": spec}),
                patch.object(f.torch.cuda, "reset_peak_memory_stats"),
                patch.object(f.torch.cuda, "max_memory_allocated", return_value=0),
                patch.object(f, "batches", return_value=outputs),
                redirect_stdout(io.StringIO()),
            ):
                digest = run.verify(root)
                for noise_db in (None, 12):
                    folder = root / run.folder_name(noise_db)
                    folder.mkdir()
                    args = SimpleNamespace(out=folder, data=root, noise_db=noise_db)
                    meta = {
                        "revision": f.REV,
                        "strength": 1,
                        "cap": f.CAP,
                        "batch": 64,
                        "adapter_sha256": digest,
                        "base_sha256": f.t.WEIGHTS,
                        "train_sha256": f.s.TRAIN,
                        "script_sha256": f.t.sha(Path(run.__file__)),
                        "fleurs_sha256": run.FLEURS,
                        "s5_sha256": run.s6.S5_SCRIPT,
                        "s6_sha256": run.TRAIN_S6,
                        "s7_sha256": f.t.sha(script),
                        "manifest_sha256": f.t.sha(train),
                        "noise_db": noise_db,
                        "noise_method": None if noise_db is None else run.NOISE,
                        **stats,
                    }
                    run.run(args, (), "pt_br", meta, texts)
                    result = a.audit(folder, tab, train, "pt_br", "s7", noise_db, True)
                    self.assertEqual(result["paired"]["better"], 1)
                    self.assertTrue(result["pcm_recomputed"])
                    self.assertEqual(result["diagnostics"]["s7"]["year_exact"], 1)
                    with self.assertRaisesRegex(ValueError, "noise_db"):
                        a.audit(folder, tab, train, "pt_br", "s7", 24)
                script.write_text("# modified\n")
                with self.assertRaisesRegex(ValueError, "script_sha256"):
                    run.verify(root)


if __name__ == "__main__":
    unittest.main()
