import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from corpus2 import make_rows
import ditabench_run as runner


class PublicRunner(unittest.TestCase):
    def test_bound_public_inputs(self):
        rows=make_rows("bench")
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner,"ROOT",Path(tmp)):
            source=Path(tmp)/"bench.jsonl"
            source.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
            pairs=runner.inputs()
            self.assertEqual(dict(pairs),{r["id"]:r["verbatim"] for r in rows})
            self.assertEqual(pairs,runner.inputs())
            source.write_text(source.read_text()+"\n")
            self.assertRaises(ValueError,runner.inputs)

    def test_ablations_share_exports(self):
        for reference,ablation in [("dizfio-a","all-edits"),("dizfio-b","all-edits-b")]:
            self.assertEqual(runner.SWIFT[reference][1],runner.SWIFT[ablation][1])
