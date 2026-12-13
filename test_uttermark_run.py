import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from corpus2 import make_rows
import uttermark_run as runner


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

    def test_german_is_separate_and_strips_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"de.jsonl"
            source.write_text("".join(json.dumps({"id":str(i),"verbatim":"Danke.","language":"de","alternatives":["Nicht zeigen."]})+"\n" for i in range(34)))
            self.assertRaises(ValueError,runner.inputs,source)
            with patch.object(runner,"GERMAN",runner.hashfile(source)):
                self.assertEqual(dict(runner.inputs(source)),{str(i):"Danke." for i in range(34)})
            source.write_text(source.read_text().replace('"id": "1"', '"id": "0"'))
            with patch.object(runner,"GERMAN",runner.hashfile(source)):
                self.assertRaises(ValueError,runner.inputs,source)
