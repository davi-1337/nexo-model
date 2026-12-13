"""Regression checks on synthetic arrays. No pretrained files or network required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from mlx import nn

import download
from large import QuantizedUpdate, silent, transcribe


class ControlTests(unittest.TestCase):
    def test_zeros_and_one_pcm_unit(self):
        tiny = np.array([-1, 0, 1], np.float32) / 32768
        self.assertTrue(silent(tiny))
        self.assertEqual(transcribe(None, tiny, "pt"), "")
        self.assertFalse(silent(tiny * 2))
        with patch("large.nano.predict", return_value="word") as call:
            self.assertEqual(transcribe(None, tiny * 2, "en"), "word")
            self.assertEqual(transcribe(None, tiny, "pt", guard=False), "word")
            self.assertEqual(call.call_count, 2)

    def test_wrong_projection_fails(self):
        with self.assertRaises(ValueError):
            QuantizedUpdate(nn.Linear(1024, 1024))
        with self.assertRaises(ValueError):
            QuantizedUpdate(nn.QuantizedLinear(256, 1024, bits=6, group_size=64))

    def test_update_and_bypass(self):
        proj = nn.QuantizedLinear(1024, 1024, bits=6, group_size=64)
        update = QuantizedUpdate(proj)
        x = mx.ones((1, 1, 1024), dtype=mx.float32)
        original = proj(x)
        self.assertEqual(proj.weight.shape, (1024, 192))
        self.assertTrue(mx.array_equal(original, update(x)).item())
        update.lora_a = mx.ones_like(update.lora_a) / 1024
        update.lora_b = mx.ones_like(update.lora_b)
        update.strength = 0.25
        self.assertTrue(mx.allclose(original + 2, update(x)).item())
        update.strength = 0
        self.assertTrue(mx.array_equal(original, update(x)).item())

    def test_damaged_base_and_extra_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "model.safetensors"
            path.write_bytes(b"fixture")
            lock = {"files": {path.name: download.sha(path)}}
            with (
                patch.object(download, "BASE", root),
                patch.object(download, "LOCK", lock),
            ):
                download.verify()
                stranger = root / "stray.safetensors"
                stranger.write_bytes(b"unexpected")
                with self.assertRaises(ValueError):
                    download.verify()
                stranger.unlink()
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    download.verify()


if __name__ == "__main__":
    unittest.main()
