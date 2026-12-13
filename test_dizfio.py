import json
from pathlib import Path
import tempfile
import unittest
from stage_data import build
from portable import ROOT,DEST,hashfile,run
from evaluate2 import guard
from review import BASE_SHA


class PolicyTests(unittest.TestCase):
    def test_refuse_unsafe_free_rewrite(self):
        for a,b in [("I read two.", "I did not read two."),
                    ("Acho que posso ir.", "Posso ir."),
                    ("Tem 32?", "Tem 32."),
                    ("It's 18.", "It's 80.")]:
            self.assertEqual(guard(a,b),(a,True))

    def test_unsafe_stage_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            extra=Path(tmp)/"NexoCorpus"/"example.txt"
            extra.parent.mkdir()
            extra.touch()
            with self.assertRaises(ValueError):
                build(Path(tmp))

    @unittest.skipUnless((ROOT/"risk/Dizfio").is_file(),"run make dizfio first")
    def test_compiled(self):
        self.assertEqual(hashfile(DEST/"Dizfio.swift"),BASE_SHA)
        tests=json.loads(Path("portable/vectors.json").read_text())
        results=run(ROOT/"risk/Dizfio",[t["input"] for t in tests],"trained")
        for t,r in zip(tests,results,strict=True):
            self.assertEqual((r["text"],r["review"]),(t["text"],t["review"]))

    @unittest.skipUnless((ROOT/"risk/Dizfio").is_file(),"run make dizfio first")
    def test_review_and_decimal_boundaries(self):
        source=["O transporte custa 13 e o ingresso 21. Era 18.",
                "The lake is blue and the bridge is grey. Make it yellow.",
                "A redução foi de três por cento.","I didn't order that.",
                "O acréscimo foi de vinte e três por cento.",
                "We saved two point three percent."]
        result=run(ROOT/"risk/Dizfio",source,"trained")
        self.assertEqual([p["review"] for p in result],[True,True,False,False,False,False])
        self.assertEqual([p["text"] for p in result],[*source[:2],"A redução foi de 3%.",*source[3:]])
