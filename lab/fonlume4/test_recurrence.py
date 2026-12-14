"""Check per-pass updates against one another and a full autograd reference."""

import unittest

import torch

import editor_evaluate as evaluate
import editor_train as fit
import recurrence

import test_train as fixture  # isort: skip


class PassTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def step(self, mode, checkpointing):
        model = fixture.tiny()
        model.train()
        weights = recurrence.attach(model, mode, layers=3, checkpointing=checkpointing)
        for p in weights.values():
            torch.nn.init.normal_(p, std=0.02)
        head = torch.nn.Linear(32, 3)
        rows = [(*fixture.PAIRS[0], 1, [0]), (*fixture.PAIRS[1], 0, [])]
        loss, _ = fit.terms(model, head, rows, [1, 1], "cpu")
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in weights.values()))
        if mode == "split":
            early = [
                p.grad.norm() for name, p in weights.items() if name.endswith(".early")
            ]
            self.assertTrue(len(early) == 6 and min(early) > 0)
            self.assertTrue(all(p.grad.norm() > 0 for p in weights.values()))
        return model, loss, [p.grad.clone() for p in weights.values()]

    def test_recompute(self):
        for mode in recurrence.MODES:
            with self.subTest(mode=mode):
                model, orig, gradient = self.step(mode, False)
                other, check, redo = self.step(mode, True)
                torch.testing.assert_close(orig, check)
                for a, b in zip(gradient, redo, strict=True):
                    torch.testing.assert_close(a, b)
                tok = type(
                    "TinyToken", (), {"decode": lambda self, tokens, **kw: "test"}
                )()
                batch = [(1, "sample", [3, 4, 5]), (2, "phrase", [7, 6])]
                head = torch.nn.Linear(32, 3)
                x = evaluate.decode(model.eval(), tok, head, batch, 3)
                y = evaluate.decode(other.eval(), tok, head, batch, 3)
                self.assertEqual(x, y)

    def test_specialization(self):
        torch.manual_seed(11)
        base = torch.nn.Linear(3, 2)
        v = torch.ones((1, 2, 3))
        layer = recurrence.PassLinear(base, "split")
        with torch.no_grad():
            layer.delta.fill_(0.5)
            layer.early.fill_(-0.5)
        layer.index = 0
        torch.testing.assert_close(layer(v), base(v) - 1.5)
        layer.index = 1
        torch.testing.assert_close(layer(v), base(v) + 1.5)
        layer.mode = "late"
        layer.index = 0
        torch.testing.assert_close(layer(v), base(v))

    def test_tied_passes_equivalent_at_inference(self):
        baseline = fixture.tiny()
        pp = fit.attach(baseline, layers=3, dense=True)
        target = fixture.tiny()
        tp = recurrence.attach(target, "tied", layers=3)
        with torch.no_grad():
            for name, p in pp.items():
                p.normal_(std=0.02)
                tp[name].copy_(p)
        ids = torch.tensor([[1, 3, 4, 5]])
        torch.testing.assert_close(
            baseline.eval()(ids).logits, target.eval()(ids).logits
        )


if __name__ == "__main__":
    unittest.main()
