import tempfile
import unittest
from pathlib import Path

import torch

from .actions import choices, delta
from .metrics import reward, score
from .model import Ranker, prepare, select
from .train import objective, optimizer, resume, save_state


class Tests(unittest.TestCase):
    def test_preservation(self):
        for s in [
            "Um, dois, três.",
            "Please wait, I mean it.",
            "Vamos testar um dia.",
            "Ele usa `node js`",
            "Ele ficou muito muito triste.",
            "X 10, digo, 12.",
            "x" * 511,
            "",
            "Leia https://example.com/github",
            "Não, digo, sim.",
        ]:
            self.assertEqual(choices(s), [("copy", s, ())], s)

    def test_span(self):
        self.assertEqual(delta("abc", "ac"), (1, 2, 1))
        self.assertEqual(delta("ab", "a.b"), (1, 1, 2))
        for s, d in [
            ("A gente, hum, testa.", "A gente testa."),
            ("We fixed, um, the test.", "We fixed the test."),
            ("Usa github.", "Usa GitHub."),
        ]:
            self.assertIn(d, [a[1] for a in choices(s)])

    def test_batch(self):
        x, mask, opts = prepare(["Um, dois, três.", "Usa github."], None)
        m = Ranker(False)
        z = m(x, mask)
        self.assertEqual(z[0, 0].item(), 0)
        self.assertEqual(z[0, 1].item(), -1e4)
        self.assertEqual(len(opts[0]), 1)
        self.assertEqual(select(torch.tensor([[0.4, 0.6], [0.2, 0.8]]), 0.75), [0, 1])

    def test_reward(self):
        for d in ["", "short", "no"]:
            self.assertEqual(reward("a", "a", d), -4.0)
        self.assertEqual(reward("a", "b", "a"), 0.0)
        self.assertEqual(reward("a", "b", "b"), 2.0)
        z = torch.tensor([[0.0, 0.0]], requires_grad=True)
        loss = objective(z, torch.tensor([[0.0, 2.0]]), z.detach().log_softmax(-1))
        loss.backward()
        self.assertEqual(loss.item(), -1)
        self.assertEqual(z.grad.tolist(), [[0.5, -0.5]])

    def test_resume(self):
        m = Ranker(False)
        opt = optimizer(m)
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "state.pt"
            save_state(p, m, opt, 17, "a")
            self.assertEqual(resume(p, m, opt, "a"), 17)
            with self.assertRaises(ValueError):
                resume(p, m, opt, "b")

    def test_cost(self):
        rows = [{"input": "a", "target": "b"}, {"input": "c", "target": "c"}]
        self.assertEqual(score(rows, ["b", "d"])["utility"], -3)
        self.assertEqual(score(rows, ["a", "c"])["utility"], 0)


if __name__ == "__main__":
    unittest.main()
