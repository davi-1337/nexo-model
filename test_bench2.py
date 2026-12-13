"""Contract checks for v2 profiles, variants, score alarms and paired sampling."""
import unittest
import json

import corpus
from bench2 import evaluate, make_rows, paired, rows_for, score, unique
from corpus2 import SPLITS, audit, ratio


class TestBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [r for split in SPLITS for r in make_rows(split)]

    def test_no_leakage(self):
        self.assertLess(audit(self.rows), 90)
        legacy = [r for split, groups in (
            ("train", corpus.TRAIN), ("dev", corpus.DEV), ("bench", corpus.BENCH))
            for r in corpus.rows(split, groups, [18]*3 if split == "train" else [3]*3)]
        worst = max(ratio(r["verbatim"].casefold(), old["verbatim"].casefold())
                    for r in self.rows for old in legacy)
        self.assertLess(worst, 90)

    def test_controls(self):
        for r in self.rows:
            intended = dict(text=r["alternatives"][0],review=r["review_required"])
            self.assertFalse(score(r, intended)["alarms"],r["id"])
            bad = dict(text=r["negatives"][0],review=False)
            self.assertIn("foil",score(r,bad)["alarms"])
            self.assertIn("empty",score(r,dict(text="",review=True))["alarms"])
            if r["review_required"]:
                self.assertTrue(score(r,dict(intended,review=False))["silent_alarm"])

    def test_review_and_question(self):
        row = next(r for r in self.rows if r["category"]=="question")
        answer = dict(text=row["alternatives"][0][:-1]+".",review=False)
        self.assertIn("question",score(row,answer)["alarms"])
        self.assertFalse(score(row,dict(answer,review=True))["silent_alarm"])

    def test_invalid_predictions(self):
        with self.assertRaises(ValueError):
            evaluate(self.rows,{})
        with self.assertRaises(ValueError):
            json.loads('{"a":0,"a":1}',object_pairs_hook=unique)
        with self.assertRaises(ValueError):
            rows_for("bench")
        with self.assertRaises(ValueError):
            score(self.rows[0],dict(text="hi",review="false"))

    def test_grouped_resampling(self):
        base = [dict(id=i,group=i//2,distance=0.2) for i in range(4)]
        out = [dict(r,distance=0.1) for r in base]
        result = paired(out,base,samples=100)
        self.assertEqual(result["groups"],2)
        for key in ("delta","low","high"):
            self.assertAlmostEqual(result[key],-0.1)
