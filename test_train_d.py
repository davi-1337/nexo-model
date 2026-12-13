import math
from types import SimpleNamespace
from unittest import TestCase, mock

import mlx.core as mx

import predict_d
import train_d


class TestD(TestCase):
    def test_mask_ignores_prompts_and_right_padding(self):
        with mx.stream(mx.cpu):
            batch = train_d.batch([([4, 1, 3, 5], 2), ([1, 5], 1)])
            x, mask, first = batch
            self.assertEqual(first, 1)
            self.assertEqual(x.tolist(), [[4, 1, 3, 5], [1, 5, 0, 0]])
            self.assertEqual(mask.tolist(), [[0, 1, 1], [1, 0, 0]])
            logits = lambda inp: mx.zeros((*inp.shape, 6))
            self.assertAlmostEqual(
                float(train_d.loss(logits, *batch)), math.log(6), places=5
            )

    def test_target_eos_and_length_bound(self):
        t = SimpleNamespace(encode=lambda s, **kw: [4] * len(s), eos_token_id=5)
        rows = [{"input": "abc", "output": s} for s in ("", "abc", "x" * train_d.MAX)]
        with mock.patch.object(train_d, "prefix", return_value=[1, 2]):
            self.assertEqual(
                train_d.encode(t, rows), [([1, 2, 5], 2), ([1, 2, 4, 4, 4, 5], 2)]
            )

    def test_generation_preserves_ids_and_rejects_missing_outputs(self):
        result = SimpleNamespace(texts=["x", "y"], token_ids=[[1], [2]])
        with (
            mock.patch.object(predict_d, "prefix", return_value=[1]),
            mock.patch.object(predict_d, "batch_generate", return_value=result),
        ):
            pairs = [("z", "hello"), ("a", "world")]
            self.assertEqual(
                predict_d.predict(None, None, pairs),
                [{"id": "z", "text": "x"}, {"id": "a", "text": "y"}],
            )
            result.texts.pop()
            self.assertRaises(ValueError, predict_d.predict, None, None, pairs)
