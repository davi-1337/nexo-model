"""CPU smoke tests of the dense teacher/student objective and inference paths."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import CohereAsrV2Config

import acoustic
import voice_train as fit

HERE = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("VOICE_DATA", HERE / ".local/v4/voice_data/pack"))
BASE = Path(os.getenv("COHERE_BASE", HERE / ".local/v2/large/base"))


class SpeechTest(unittest.TestCase):
    def test_bounded_update(self):
        torch.manual_seed(23)
        base = torch.nn.Linear(6, 5, bias=False).requires_grad_(False)
        module = acoustic.Bridge(base, width=4)
        x = torch.randn(2, 12, 6)
        torch.testing.assert_close(module(x), base(x))
        with torch.no_grad():
            module.up.normal_()
        module.start()
        module.enabled = False
        clean = module(x)
        module.enabled = True
        changed = module(x)
        self.assertTrue(
            (
                (changed - clean).abs()
                <= acoustic.BOUND * clean.square().mean(-1, keepdim=True).sqrt() + 1e-6
            ).all()
        )
        mask = torch.ones((2, 96), dtype=torch.bool)
        mask[0, 24:] = False
        penalty = module.discrepancy(mask, 8)
        penalty.backward()
        self.assertTrue(penalty > 0 and module.gate.grad.norm() > 0)
        self.assertEqual(module.trace, [])

    def test_disagreement(self):
        teacher = torch.tensor([[[0.3, 0.7], [0.2, 0.8], [0.1, 0.9], [0.4, 0.6]]])
        y = torch.tensor([[1, 0, 1, 0]])
        weak, info = fit.targets(teacher.log(), teacher, y, torch.tensor([False]), 0)
        self.assertAlmostEqual(info[-1].item(), 0.16 * 0.9, places=5)
        written, extra = fit.targets(teacher.log(), teacher, y, torch.tensor([True]), 0)
        self.assertGreater(written, weak)
        self.assertAlmostEqual(extra[-1].item(), 1.6, places=5)

    @unittest.skipUnless(BASE.exists(), "Requires a local config")
    def test_real_dimensions(self):
        settings = json.loads((BASE / "config.json").read_text())
        for name in ("quantization", "quantization_config"):
            settings.pop(name, None)
        with torch.device("meta"):
            model = fit.t.CohereAsrV2ForConditionalGeneration(
                CohereAsrV2Config.from_dict(settings)
            )
            _, params = fit.attach(model)
        self.assertEqual(len(params), 16)
        self.assertEqual(sum(p.numel() for p in params.values()), 16777216)
        self.assertTrue(all(tuple(p.shape) == (1024, 1024) for p in params.values()))

    @unittest.skipUnless(
        DATA.exists() and BASE.exists(), "Requires reconstructed voice data"
    )
    def test_step(self):
        torch.set_num_threads(2)
        torch.manual_seed(47)
        rows, dev, pcm = fit.verify(DATA)
        self.assertEqual((len(rows), len(dev)), (4096, 128))
        blocks = fit.a.layout(rows, 4, 8)
        self.assertEqual(len(blocks), 128)
        tok = fit.t.Tokenizer.from_file(str(BASE / "tokenizer.json"))
        fe = fit.t.CohereAsrFeatureExtractor(
            **json.loads((BASE / "processor_config.json").read_text())[
                "feature_extractor"
            ]
        )
        fe.dither = 0.0
        enc = {
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
        }
        cfg = CohereAsrV2Config(
            encoder_config=dict(enc, subsampling_conv_channels=8),
            decoder_config=dict(enc, num_key_value_heads=2, head_dim=8),
            alignment_head_config={
                "word_timestamp_layer": 0,
                "word_boundary_layer": 1,
                "vocab_size": 64,
                "hidden_size": 32,
            },
        )
        model = fit.t.CohereAsrV2ForConditionalGeneration(cfg).bfloat16().eval()
        frozen = [(p, p._version) for p in model.parameters()]
        switches, params = fit.attach(model)
        params.update(acoustic.augment(model, switches))
        runner = (model, switches, fe, tok)
        batch = [
            min((r for r in rows if r["source"] == source), key=lambda r: r["samples"])
            for source in ["mls", "ami", "fleurs"]
        ]
        views = fit.a.batch(batch, fit.a.samples(batch, pcm), fe, tok, cfg, "cpu", 1)
        anchor = fit.s.anchor(model, switches, views[0])
        opt = torch.optim.AdamW(params.values(), lr=0.01)
        for clean in (False, True):
            stats = fit.update(runner, params, opt, views, batch, 1, None, clean)
            self.assertGreater(stats["grad"], 0)
        self.assertTrue(all(p.grad is None and p._version == v for p, v in frozen))
        self.assertTrue(all(torch.count_nonzero(p) for p in params.values()))
        torch.testing.assert_close(fit.s.anchor(model, switches, views[0]), anchor)
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(len(fit.save(Path(directory) / "export", params)), 64)


if __name__ == "__main__":
    unittest.main()
