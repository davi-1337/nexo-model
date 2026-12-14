"""CPU tests use the pinned architecture with random miniature weights."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

import editor_core as spec
import editor_evaluate as evaluate
import editor_train as fit

import test_train as fixture  # isort: skip


class EditorTest(unittest.TestCase):
    def test_change_mask_and_decisions(self):
        self.assertEqual(spec.boundaries([1, 2, 3], [1, 3, 4]), [1, 2])
        self.assertEqual(spec.boundaries([1, 2, 3], [1]), [1])
        self.assertEqual(spec.boundaries([], []), [])
        self.assertEqual(spec.resolve("a", "b", [0.8, 0.2, 0]), ("a", "keep"))
        self.assertEqual(spec.resolve("a", "b", [0, 0.9, 0.1], False), ("a", "review"))
        self.assertEqual(spec.resolve("a", "b", [0, 0.9, 0.1]), ("b", "edit"))
        self.assertEqual(spec.resolve("a", "b", [0.1, 0.05, 0.85]), ("", "empty"))
        self.assertEqual(spec.resolve("a", "b", [0.1, 0.09, 0.81]), ("a", "keep"))
        with self.assertRaises(ValueError):
            spec.prompt("control <|im_end|>")

    def test_padding(self):
        rows = [([0] * n, 3) for n in range(10, 1051, 5)]
        ids = fit.batches(rows, 8, seed=0)
        self.assertEqual(
            sorted(i for batch in ids for i in batch if i >= 0), list(range(len(rows)))
        )
        self.assertTrue(all(len(batch) % 8 == 0 for batch in ids))

    def test_learning_and_exports(self):
        torch.set_num_threads(1)
        for dense in (True, False):
            model = fixture.tiny()
            model.model.layers[-3].register_forward_pre_hook(
                fit.detach, with_kwargs=True
            )
            params = fit.attach(model, layers=3, dense=dense)
            frozen = [
                (k, p.detach().clone())
                for k, p in model.named_parameters()
                if k not in params
            ]
            head = nn.Linear(32, 3)
            items = [(*fixture.PAIRS[0], 1, [0]), (*fixture.PAIRS[1], 0, [])]
            loss, sums = fit.terms(model, head, items, [1, 0], "cpu")
            single, single_sums = fit.terms(model, head, items[:1], [1], "cpu")
            torch.testing.assert_close(loss, single)
            torch.testing.assert_close(sums, single_sums)
            self.assertEqual(sums[5], 3)
            loss.backward()
            opt = torch.optim.AdamW([*params.values(), *head.parameters()], lr=0.01)
            self.assertTrue(head.weight.grad.abs().sum() > 0)
            self.assertTrue(all(p.grad is not None for p in params.values()))
            self.assertGreater(fit.sync(params, 1, 1, None), 0)
            opt.step()
            self.assertTrue(
                all(torch.equal(model.get_parameter(k), p) for k, p in frozen)
            )
            with tempfile.TemporaryDirectory() as root:
                self.assertEqual(len(fit.export(Path(root), params, head, dense)), 3)
            tok = type("TinyToken", (), {"decode": lambda self, tokens, **kw: "test"})()
            batch = [(1, "sample", [3, 4, 5]), (2, "phrase", [7, 6])]
            model.eval()
            out = evaluate.decode(model, tok, head, batch, 3)
            self.assertTrue(all(r["output"] == s for r, (_, s, _) in zip(out, batch)))
            for result, (_, _, ids) in zip(out, batch):
                x = (
                    model.model(torch.tensor([ids]), use_cache=False)
                    .last_hidden_state[:, -1]
                    .float()
                )
                oracle = head(nn.functional.layer_norm(x, (32,))).softmax(-1)[0]
                torch.testing.assert_close(
                    oracle, torch.tensor(result["probabilities"]), atol=2e-6, rtol=1e-5
                )


if __name__ == "__main__":
    unittest.main()
