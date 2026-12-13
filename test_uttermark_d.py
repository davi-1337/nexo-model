import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import uttermark_d as runner


class UtterMarkD(TestCase):
    def test_prompt_budget_and_capped_output(self):
        response = SimpleNamespace(
            text=" edited ", finish_reason="length", generation_tokens=384
        )
        with (
            mock.patch.object(runner, "prefix", return_value=[1] * 80) as prompt,
            mock.patch.object(
                runner, "stream_generate", return_value=[response]
            ) as call,
        ):
            self.assertEqual(runner.decode(None, None, "source"), ("edited", True, 384))
            self.assertEqual(call.call_args.kwargs["max_tokens"], 384)
            prompt.assert_called_once_with(None, "source")
            prompt.return_value = [1] * 400
            runner.decode(None, None, "long source")
            self.assertEqual(call.call_args.kwargs["max_tokens"], 528)

    def test_input_does_not_contain_annotations(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "de.jsonl"
            rows = [
                {"id": str(i), "verbatim": "Guten Tag", "expected": "hidden"}
                for i in range(34)
            ]
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertRaises(ValueError, runner.inputs, root, True)
            with mock.patch.object(runner, "GERMAN", runner.hashfile(source)):
                self.assertEqual(
                    dict(runner.inputs(root, True)),
                    {str(i): "Guten Tag" for i in range(34)},
                )

    def test_batch_one_keeps_empty_output(self):
        with (
            TemporaryDirectory() as tmp,
            mock.patch.object(runner, "decode", return_value=("", False, 1)) as decode,
        ):
            root = Path(tmp)
            runner.track(None, None, [("a", "first"), ("b", "second")], root)
            self.assertEqual(decode.call_count, 3)
            output = root / "dizfio-d.json"
            self.assertEqual(json.loads(output.read_text())["a"]["text"], "")
            meta = json.loads((root / "dizfio-d.meta.json").read_text())
            self.assertEqual(meta["sha256"], runner.hashfile(output))
            self.assertEqual(meta["revision"], runner.HUB)
