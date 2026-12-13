"""Use the checked architecture at tiny dimensions and random weights. CPU only."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as t

PAIRS = [([1, 10, 11, 12, 2], 2), ([1, 21, 22, 23, 24, 25, 2], 4)]


def tiny():
    torch.manual_seed(34)
    cfg, lm = t.classes()
    config = cfg.from_pretrained(
        t.BASE,
        local_files_only=True,
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=5,
        intermediate_size=64,
        num_loops=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        kv_channels=8,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        attn_implementation="sdpa",
        max_position_embeddings=512,
    )
    return lm(config)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_index_and_data(self):
        t.check()

    def test_sharded_bf16(self):
        with tempfile.TemporaryDirectory(dir=t.HERE / ".local") as tmp:
            model = tiny()
            model.save_pretrained(tmp, max_shard_size="100KB")
            cfg, lm = t.classes()
            config = cfg.from_pretrained(
                tmp, local_files_only=True, attn_implementation="sdpa"
            )
            copy, info = lm.from_pretrained(
                tmp,
                config=config,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                output_loading_info=True,
            )
            self.assertFalse(any(info.values()))
            t.attach(copy)
            loss, _ = t.objective(copy, PAIRS, "cpu")
            loss.backward()
            self.assertTrue(torch.isfinite(loss))

    def test_response_only(self):
        model = tiny()
        # Full labels with -100 over prefix and padding provide an independent oracle.
        ids = torch.tensor([[1, 10, 11, 12, 2, 0, 0], [1, 21, 22, 23, 24, 25, 2]])
        labels = torch.tensor(
            [[-100, -100, 11, 12, 2, -100, -100], [-100, -100, -100, -100, 24, 25, 2]]
        )
        before = model(ids, labels=labels, use_cache=False).loss
        weights = t.attach(model)
        self.assertEqual(
            set(weights),
            {
                f"model.layers.{layer}.self_attn.{proj}.lora_{suffix}"
                for layer in (1, 2, 3, 4)
                for proj in ("q_proj", "v_proj")
                for suffix in ("a", "b")
            },
        )
        loss, n = t.objective(model, PAIRS, "cpu")
        self.assertEqual(n, 6)
        torch.testing.assert_close(before, loss)
        loss.backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in weights.values()
            )
        )
        self.assertTrue(
            all(p.grad is None for p in model.parameters() if not p.requires_grad)
        )
        self.assertGreater(sum(p.grad.abs().sum() for p in weights.values()), 0)

    def test_recovery(self):
        with (
            tempfile.TemporaryDirectory(dir=t.HERE / ".local") as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            args = SimpleNamespace(
                out=root / "full", batch_size=16, limit=999, command="train", seconds=30
            )
            data = (PAIRS * 67, PAIRS)

            def run():
                t.train(tiny(), data, args, "cpu", time.monotonic())
                return json.loads((args.out / "state.json").read_text())

            complete = run()
            args.out = root / "resumed"
            args.limit = 128
            partial = run()
            self.assertEqual(partial["seen"], 128)
            self.assertFalse(partial["complete"])
            args.limit = 999
            args.command = "resume"
            resumed = run()
            self.assertTrue(resumed["complete"])
            self.assertEqual(complete["sha256"], resumed["sha256"])
            self.assertEqual(complete["validation"], resumed["validation"])
            path = args.out / "134" / "adapters.safetensors"
            path.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                run()

    @unittest.skipUnless(
        os.getenv("MLX_PYTHON"), "set MLX_PYTHON to run MLX equivalence"
    )
    def test_mlx(self):
        with tempfile.TemporaryDirectory(dir=t.HERE / ".local") as tmp:
            root = Path(tmp)
            model = tiny().eval()
            save_file(model.state_dict(), root / "base.safetensors")
            t.write(root / "config.json", model.config.to_dict())
            weights = t.attach(model)
            with torch.no_grad():
                for name, tensor in weights.items():
                    if name.endswith("lora_b"):
                        tensor.normal_(0, 0.03)
                t.export(root, weights)
                ids = torch.tensor([[1, 10, 11, 12], [1, 21, 22, 23]])
                save_file(
                    {"ids": ids, "logits": model(ids, use_cache=False).logits},
                    root / "outputs.safetensors",
                )
            subprocess.run(
                [
                    os.environ["MLX_PYTHON"],
                    "-B",
                    str(t.HERE / "check_mlx.py"),
                    str(root),
                ],
                check=True,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
