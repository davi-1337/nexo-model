"""Small CPU checks for FLEURS loading, generation and paired report integrity."""

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fleurs as f
import fleurs_audit as a
import fleurs_s6 as benchmark
import numpy as np
import soundfile as sf
import train_s6 as trainer
from transformers import CohereAsrV2Config


class Checks(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(f.normalize("É, e\u0301... 24!"), "é é 24")
        self.assertEqual(f.score("one two three", "one three")["delete"], 1)
        self.assertEqual(f.score("one three", "one two three")["ins"], 1)
        self.assertEqual(f.score("a b", "a c")["sub"], 1)
        self.assertEqual(f.score("hello", "")["empty"], 1)
        self.assertEqual(a.numbers("03, 4.2"), ["03", "4", "2"])
        self.assertEqual(a.ending("“Good?”"), "?")

    def test_intervals(self):
        rng = a.bootstrap({"a": (1, 4, 2, 20), "b": (1, 4, 2, 20)})
        self.assertEqual(rng["wer_pp"], [25, 25])
        self.assertEqual(rng["cer_pp"], [10, 10])

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            table = folder / "en_us.tsv"
            table.write_text(
                "".join(f"34\t{j}.wav\tRoom 9?\troom 9\t_\t1600\t_\n" for j in (1, 2))
            )
            manifest = folder / "train.jsonl"
            manifest.write_text('{"normalized":"unrelated"}\n')
            archive = folder / "en_us.tar.gz"
            buf = io.BytesIO()
            sf.write(buf, np.zeros(1600), 16000, format="WAV")
            with tarfile.open(archive, "w:gz") as tar:
                for j in (2, 1, 3):
                    item = tarfile.TarInfo(f"test/{j}.wav")
                    item.size = buf.tell()
                    tar.addfile(item, io.BytesIO(buf.getvalue()))
            key = (2, f.t.sha(table), f.t.sha(archive))
            args = SimpleNamespace(data=folder, out=folder, batch=2)
            meta = {
                "revision": f.REV,
                "strength": 1,
                "cap": f.CAP,
                "adapter_sha256": f.S5,
                "base_sha256": f.t.WEIGHTS,
                "train_sha256": f.s.TRAIN,
                "script_sha256": f.t.sha(Path(f.__file__)),
                "s5_sha256": f.t.sha(Path(f.s.__file__)),
            }
            outputs = [
                (("Room 4.", 1, 0), ("Room 9?", 1, 0)),
                (("Room 9?", 1, 0), ("Room 9?", 1, 0)),
            ]
            with (
                patch.dict(f.FILES, {"en_us": key}),
                patch.object(f.s, "MANIFEST", f.t.sha(manifest)),
                patch.object(f.torch.cuda, "reset_peak_memory_stats"),
                patch.object(f.torch.cuda, "max_memory_allocated", return_value=0),
                patch.object(f, "batches", return_value=outputs),
                redirect_stdout(io.StringIO()),
            ):
                f.run(args, (), "en_us", meta)
                report = a.audit(folder, table, manifest, "en_us")
                self.assertEqual(report["recordings"], 2)
                self.assertEqual(report["sentences"], 1)
                self.assertEqual(report["paired"]["better"], 1)
                self.assertEqual(report["diagnostics"]["s5"]["digit_exact"], 2)
                self.assertEqual(report["paired_95pct_ci"]["wer_pp"], [-25, -25])
                with self.assertRaises(FileExistsError):
                    f.run(args, (), "en_us", meta)
                pred = folder / "en_us.jsonl"
                pred.write_text(pred.read_text() + "\n")
                with self.assertRaisesRegex(ValueError, "Wrong SHA"):
                    a.audit(folder, table, manifest, "en_us")

    def small_model(self):
        root = a.V2 / "large/base"
        if not (root / "tokenizer.json").exists():
            self.skipTest("Local Cohere tokenizer unavailable")
        f.torch.set_num_threads(2)
        f.torch.manual_seed(505)
        tk = f.t.Tokenizer.from_file(str(root / "tokenizer.json"))
        fe = f.t.CohereAsrFeatureExtractor(
            **json.loads((root / "processor_config.json").read_text())[
                "feature_extractor"
            ]
        )
        fe.dither = 0
        common = {
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
        }
        cfg = CohereAsrV2Config(
            encoder_config={**common, "subsampling_conv_channels": 8},
            decoder_config={**common, "num_key_value_heads": 2, "head_dim": 8},
            alignment_head_config={
                "word_timestamp_layer": 0,
                "word_boundary_layer": 1,
                "vocab_size": 64,
                "hidden_size": 32,
            },
        )
        model = f.t.CohereAsrV2ForConditionalGeneration(cfg).to(dtype=f.torch.bfloat16)
        return model, fe, tk

    def test_real_prompts_on_small_cpu_model(self):
        model, fe, tk = self.small_model()
        switches, _ = f.s.attach(model)
        waves = [
            np.zeros(16000, dtype=np.float32),
            np.zeros(37 * 16000, dtype=np.float32),
        ]
        for lang in ("pt", "en"):
            outputs = f.pair(model, switches, fe, tk, lang, waves, cap=4)
            self.assertEqual([base[1] for base, _ in outputs], [1, 2])
            self.assertTrue(all(base == adapted for base, adapted in outputs))

    def test_s6_training(self):
        model, fe, tk = self.small_model()
        frozen = [(p, p._version) for p in model.parameters()]
        switches, params = f.s.attach(model)
        rng = np.random.default_rng(606)
        # Synthetic audio exercises gradients only and cannot measure quality.
        rows = [
            {"locale": "pt_br", "raw": "Em 1994, o projeto terminou."},
            {"locale": "en_us", "raw": "The project ended in 1994."},
        ]
        for r in rows:
            r["wave"] = rng.normal(0, 0.1, 16000).astype(np.float32)
        data, y, weights = trainer.batch(rows, fe, tk, model.config, "cpu")
        self.assertTrue(y[:, :5].eq(-100).all())
        self.assertTrue(weights.eq(0).equal(y.eq(-100)))
        self.assertTrue(weights.eq(2).any())
        opt = f.torch.optim.Adam(params.values(), lr=trainer.LR)
        for _ in range(2):
            stats = trainer.step(model, switches, opt, params, data, y, weights)
            self.assertGreater(stats["grad_norm"], 0)
            self.assertTrue(all(p._version == v and p.grad is None for p, v in frozen))
        self.assertTrue(
            any(p.count_nonzero() for k, p in params.items() if k.endswith("lora_b"))
        )

    def test_s6_selection(self):
        root = a.V2 / "large/base"
        raw = a.V2 / "corpus/raw"
        if (
            not (root / "tokenizer.json").exists()
            or not (raw / "pt_br-train.tsv").exists()
        ):
            self.skipTest("Local tables or tokenizer unavailable")
        tk = f.t.Tokenizer.from_file(str(root / "tokenizer.json"))
        rows = trainer.select(raw, tk)
        digest = hashlib.sha256(trainer.manifest(rows).encode()).hexdigest()
        self.assertEqual(digest, benchmark.MANIFEST)
        self.assertEqual(len(rows), 512)
        self.assertEqual(len({r["sid"] for r in rows}), 512)
        self.assertTrue(all(r["split"] == "train" for r in rows))
        self.assertEqual(sum(r["samples"] for r in rows), 92971520)
        for offset in range(0, 512, 8):
            self.assertEqual(
                sum(r["locale"] == "pt_br" for r in rows[offset : offset + 8]), 4
            )
        train = {f.normalize(row["raw"]) for row in rows}
        for source in ("speech/manifest.jsonl", "transfer/manifest.jsonl"):
            path = a.V2 / source
            if path.exists():
                texts = {
                    f.normalize(json.loads(l)["normalized"])
                    for l in path.read_text().splitlines()
                }
                self.assertFalse(train & texts)
        parquet = a.V2.parent / "external/test-00000-of-00017.parquet"
        if parquet.exists():
            from pyarrow.parquet import ParquetFile

            records = (
                ParquetFile(parquet).read_row_group(0, columns=["text"]).to_pylist()
            )
            self.assertEqual(len(records), 100)
            self.assertFalse(train & {f.normalize(r["text"]) for r in records})


if __name__ == "__main__":
    unittest.main()
