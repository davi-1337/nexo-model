"""Synthetic CPU tests. No external recordings, model weights or accelerator."""

import io
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from datetime import timedelta
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch

import readings4 as r

f = import_module("fleurs")


def synthetic(index, lang):
    key = index or 1
    samples = 140 + (key % 25) * 4
    pcm = np.full(samples, key * 8 + (lang == "en"), dtype="<i2")
    data = io.BytesIO()
    sf.write(data, pcm, 16000, format="WAV", subtype="PCM_16")
    field = "text" if lang == "en" else "transcript"
    return {
        "id": f"test-{index}",
        "speaker_id": "private-reader-" + str(index % 4),
        "chapter_id": "private-chapter",
        "audio": {"bytes": data.getvalue()},
        field: "Árvore azul rara!" if lang == "pt" else "A blue tree.",
    }


def mocked_pair(lang, waves):
    assert all(w.ndim == 1 and w.dtype == np.float32 for w in waves)
    hyp = (
        ("árvore azul", "Árvore azul rara.")
        if lang == "pt"
        else ("A blue tree", "A tree")
    )
    return [[(hyp[0], 1, 0), (hyp[1], 1, 0)] for _ in waves]


def cpu_replica(rank, root, files, train, fake_base):
    """Mock only device placement, base loading and generation. The adapter,
    scatter, shared PCM, synchronization, score and bootstrap paths are real."""
    import voice_train as vt

    def fake_load(base, verify):
        assert base == root and not verify
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.decoder = torch.nn.Module()
        layer = torch.nn.Module()
        layer.encoder_attn = torch.nn.Module()
        for name in ("q_proj", "v_proj"):
            setattr(layer.encoder_attn, name, torch.nn.Linear(2, 2, device="cpu"))
        model.model.decoder.layers = torch.nn.ModuleList([layer])
        return model, None, None

    def fake_decode(model, switches, fe, tok, lang, waves):
        assert len(switches) == 2
        assert all(
            block.delta.device.type == "cpu" and not block.delta.requires_grad
            for block in switches
        )
        return mocked_pair(lang, waves)

    init = vt.dist.init_process_group

    def start(backend):
        init(
            backend=backend,
            init_method=(root / "gloo.init").as_uri(),
            world_size=2,
            rank=rank,
            timeout=timedelta(seconds=45),
        )

    env = {
        "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo",
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "LOCAL_WORLD_SIZE": "2",
        "WORLD_SIZE": "2",
    }
    args = SimpleNamespace(
        official=root,
        data=root,
        out=root / "result",
        base=root,
        weights=root / "weights",
        workers=2,
    )
    with (
        patch.dict(os.environ, env),
        patch.object(r.official, "FILES", files),
        patch.object(r, "TRAIN", train),
        patch.object(vt.a.s6, "BASE", fake_base),
        patch.object(vt.torch.cuda, "set_device"),
        patch.object(vt.torch.cuda, "get_device_name", return_value="CPU"),
        patch.object(vt.torch, "manual_seed"),
        patch.object(vt.dist, "init_process_group", side_effect=start),
        patch.object(vt, "load_model", side_effect=fake_load) as loader,
        patch.object(vt.f, "pair", side_effect=fake_decode),
        patch.object(r, "decode_split", wraps=r.decode_split) as decode,
    ):
        r.run(args)
        loader.assert_called_once()
        assert decode.call_count == (2 if rank == 0 else 0)


class Coverage(unittest.TestCase):
    def test_assignment(self):
        totals = {k: v["rows"] for k, v in r.official.FILES.items()}
        jobs = list(r.batches(totals, 8))
        self.assertEqual(len(jobs), 81)
        self.assertEqual(sorted(Counter(j[0] for j in jobs).values()), [10] * 7 + [11])
        self.assertEqual(max(len(j[2]) for j in jobs), 48)
        for lang, n in totals.items():
            indices = [i for _, l, part in jobs if l == lang for i in part]
            self.assertEqual(indices, list(range(n)))

    def test_reject_overlap_and_duplicate_ids(self):
        item = synthetic(3, "en")
        digest = r.official.decode(item)["pcm_sha256"]
        with self.assertRaisesRegex(ValueError, "training or development"):
            r.stage([item], ({digest}, set(), set()), io.BytesIO(), 1)
        rows = [r.official.decode(synthetic(1, "pt")) for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "Duplicate test ID"):
            r.stage(rows, (set(), set(), set()), io.BytesIO(), 2)

    def test_speaker_bootstrap(self):
        a, b = (
            dict(f.score("one two", h), chunks=1, capped=0) for h in ("one", "one two")
        )
        # A prolific speaker improves while a different one regresses.
        rows = [{"speaker": 0, "base": a, "adapted": b, "changed": 1} for _ in range(9)]
        rows.append({"speaker": 1, "base": b, "adapted": a, "changed": 1})
        output = r.summarize({"pt": rows}, draws=500, seed=123)["pt"]
        comp = output["comparisons"]["adapted_minus_base"]
        self.assertEqual(output["groups"], 2)
        self.assertAlmostEqual(comp["wer_pp"], -40)
        self.assertEqual(comp["paired_95pct_ci"]["wer_pp"], [-50, 50])
        single = r.summarize({"en": rows[:-1]}, draws=32)["en"]
        self.assertIsNone(
            single["comparisons"]["adapted_minus_base"]["paired_95pct_ci"]["cer_pp"]
        )
        self.assertIsNone(single["arms"]["base"]["95pct_ci"]["wer_pct"])
        rows[-1]["adapted"] = dict(a, chars=11)
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            r.summarize({"pt": rows}, draws=12)


class PairedRun(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.root = Path(context.name)
        self.private = self.root / "private"
        self.private.mkdir()
        self.args = SimpleNamespace(
            data=self.root, official=self.root, workers=2, batch=r.BATCH
        )
        self.weights = "f" * 64
        train, files = {}, {}
        for split, text in (("train", "A blue tree!"), ("dev", "Árvoreazul rara.")):
            path = self.root / (split + ".jsonl")
            row = {
                "normalized": text,
                "sha256": r.vm.digest(split.encode()),
                "split": split,
            }
            path.write_text(json.dumps(row) + "\n")
            train[path.name] = r.official.sha(path)
        for lang, n in (("pt", 147), ("en", 193)):
            path = self.root / (lang + ".parquet")
            table = pa.Table.from_pylist([synthetic(i, lang) for i in range(n)])
            pq.write_table(table, path, row_group_size=18)
            files[lang] = {
                "rows": n,
                "size": path.stat().st_size,
                "sha256": r.official.sha(path),
            }
        for target, key, value in ((r, "TRAIN", train), (r.official, "FILES", files)):
            mock = patch.object(target, key, value)
            mock.start()
            self.addCleanup(mock.stop)
        self.cache = self.root / "temporary.pcm"

    def make_shards(self):
        jobs, inputs = r.prepare(self.args, self.cache, 8)
        pcm = np.memmap(self.cache, dtype="<i2", mode="r")
        for rank, tasks in enumerate(jobs):
            scores = r.scores(self.args, (), f, pcm, tasks)
            with patch.object(f, "pair", side_effect=mocked_pair):
                r.save_shard(self.private, rank, scores, {"weights": self.weights})
        meta = {
            "world": 8,
            "sources": r.official.FILES,
            "training": r.TRAIN,
            "weights": self.weights,
            "batch": r.BATCH,
            **inputs,
        }
        r.write(self.private / "run.json", meta)
        return meta

    def test_complete_cpu_pipeline(self):
        info = self.make_shards()["audit"]
        self.assertEqual(info["pt"]["repeated_pcm_rows"], 1)
        self.assertEqual(info["pt"]["repeated_reference_rows"], 146)
        self.assertEqual(info["pt"]["train_dev_normalized_text_overlap"], 0)
        self.assertEqual(info["pt"]["train_dev_compact_text_overlap"], 147)
        self.assertEqual(info["en"]["train_dev_normalized_text_overlap"], 193)
        r.aggregate(self.root)
        summary = self.root / "summary.json"
        first = summary.read_bytes()
        r.aggregate(self.root)
        self.assertEqual(summary.read_bytes(), first)
        report = r.read(summary)
        for lang, n in (("pt", 147), ("en", 193)):
            test = report["tests"][lang]
            self.assertEqual(test["groups"], 4)
            self.assertEqual(test["recordings"], n)
            self.assertEqual(test["changed"], n)
            pp = test["comparisons"]["adapted_minus_base"]["wer_pp"]
            self.assertAlmostEqual(pp, (-100 if lang == "pt" else 100) / 3)
        for path in [summary, *self.private.glob("*.json*")]:
            data = path.read_text().lower()
            for forbidden in (
                "tree",
                "azul",
                "test-1",
                "private-reader",
                "private-chapter",
                "transcript",
                "hypothesis",
            ):
                self.assertNotIn(forbidden, data)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "requires Gloo")
    def test_two_cpu_processes(self):
        from safetensors.torch import save_file

        weights = self.root / "weights"
        folder = weights / "4"
        folder.mkdir(parents=True)
        state = {
            f"model.decoder.layers.0.encoder_attn.{k}.delta": torch.zeros(
                (2, 2), device="cpu"
            )
            for k in ("q_proj", "v_proj")
        }
        adapter = folder / "adapter.safetensors"
        save_file(state, str(adapter))
        base = {"base_stub": r.vm.digest(b"cpu")}
        (self.root / "base_stub").write_bytes(b"cpu")
        best = {"step": 4, "objective": 0.1, "sha256": r.official.sha(adapter)}
        r.write(
            weights / "report.json",
            {
                "complete": True,
                "best": best,
                "history": [best],
                "identity": {"data": r.TRAIN, "base": base},
            },
        )
        torch.multiprocessing.spawn(
            cpu_replica, args=(self.root, r.official.FILES, r.TRAIN, base), nprocs=2
        )
        result = self.root / "result"
        report = r.read(result / "summary.json")
        self.assertEqual(report["world"], 2)
        self.assertEqual(report["weights"], best["sha256"])
        self.assertEqual(report["tests"]["en"]["recordings"], 193)
        self.assertEqual(report["tests"]["pt"]["recordings"], 147)
        self.assertFalse(list(result.rglob("*.pcm")))

    def test_wrong_split_digest(self):
        (self.root / "pt.parquet").write_bytes(b"not a test split")
        with self.assertRaisesRegex(ValueError, "changed test split"):
            r.prepare(self.args, self.cache, 8)

    def test_reject_partial_mixed_or_tampered_shards(self):
        meta = self.make_shards()
        path = self.private / "rank-0.jsonl"
        raw = path.read_text()
        manifest = path.with_suffix(".json")
        lock = r.read(manifest)
        r.write(manifest, dict(lock, weights="0" * 64))
        with self.assertRaisesRegex(ValueError, "Mixed ranks"):
            r.collect(self.private, meta)
        for field, value, message in (
            ("hypothesis", "secret", "Unexpected private"),
            ("index", 48, "batch assignment"),
            ("index", 1, "Duplicate output"),
            ("speaker", 19, "speaker coverage"),
        ):
            rows = [json.loads(line) for line in raw.splitlines()]
            rows[0][field] = value
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            r.write(manifest, dict(lock, sha256=r.official.sha(path)))
            with self.assertRaisesRegex(ValueError, message):
                r.collect(self.private, meta)
        path.write_text(raw[raw.index("\n") + 1 :])
        r.write(
            manifest, dict(lock, sha256=r.official.sha(path), rows=lock["rows"] - 1)
        )
        with self.assertRaisesRegex(ValueError, "Incomplete paired"):
            r.collect(self.private, meta)


if __name__ == "__main__":
    unittest.main()
