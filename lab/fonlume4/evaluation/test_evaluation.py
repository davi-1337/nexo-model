"""CPU-only checks for measurement, fallback retention and input integrity."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import overlap
import prepare
import score
import transfer


class GuardTests(unittest.TestCase):
    def test_pipeline_contract(self):
        refs = {"a": {"input": "hello"}}
        prepare.CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=prepare.CACHE) as temp:
            path = Path(temp) / "records.jsonl"
            item = {"id": "a", "output": "", "foo": "kept out of the report"}
            path.write_text(json.dumps(item))
            self.assertEqual(score.outputs(path, refs)["a"], item)
            for bad in (
                [],
                [item, item],
                [dict(item, id="b")],
                [dict(item, input="x")],
            ):
                path.write_text("\n".join(json.dumps(r) for r in bad))
                with self.assertRaises(ValueError):
                    score.outputs(path, refs)
            path.write_text(json.dumps(dict(item, output=None)))
            with self.assertRaises(TypeError):
                score.outputs(path, refs)

    def test_multiset_damage_counts_repeated_words(self):
        row = {"input": "A B B, sorry C", "expected": "A, B B C"}
        self.assertEqual(score.grade_dc(row, "a b c")["words_lost"], 1)
        self.assertEqual(score.grade_dc(row, "A B B C")["word_loss"], 0)
        self.assertEqual(score.grade_dc(row, "A B B C")["exact"], 0)

    def test_exact_nonlexical_and_near(self):
        words = " ".join(str(i) for i in range(24))
        idx = overlap.Index(
            [{"input": words, "target": "Café"}, {"input": "...", "target": ""}]
        )
        self.assertEqual(idx.test("CAFE\u0301!"), {"normalized"})
        self.assertEqual(idx.test(""), {"raw", "nonlexical_collision"})
        self.assertEqual(idx.test("!" * 2), set())
        self.assertEqual(idx.test(words + " 24"), {"near_distinct"})
        self.assertEqual(idx.test(words[:7]), set())
        marks = idx.compare({"a": {"input": "", "reference": ""}})[
            "matches_by_test_row"
        ]
        self.assertNotIn("identical_raw_pair", marks)
        self.assertNotIn("input_against_input_raw", marks)
        self.assertEqual(marks["either_raw"], 1)

    def test_cluster_bootstrap(self):
        rows = [("same", "en", [0]), ("same", "en", [1]), ("same", "en", [1])]
        np.testing.assert_allclose(score.bootstrap(rows, draws=100), [[2 / 3], [2 / 3]])
        rows += [("other", "pt", [0])]
        np.testing.assert_allclose(score.bootstrap(rows, True, 100), [[0.5], [0.5]])
        np.testing.assert_allclose(score.bootstrap(rows, False, 1000), [[0], [2 / 3]])

    def test_frozen_pairs(self):
        refs = prepare.reference("transfer")
        transfer.validate(refs)
        preds = {
            uid: {"output": r["reference"], "action": "review", "fallback": True}
            for uid, r in refs.items()
        }
        report, _ = score.evaluate("transfer", refs, preds, None)
        self.assertEqual(report["pairs_exact"], 72)
        self.assertEqual(report["action_by_track"]["edit"]["review"]["exact"], 72)
        self.assertEqual(report["fallback"]["flagged"], len(refs))
        self.assertEqual(report["languages"]["mix"]["clean"]["n"], 24)

    def test_lexical_probe(self):
        row = {
            "input": "Plan for two, wait, four.",
            "reference": "Plan for four.",
            "required": [["plan"], ["four", "4"]],
            "reject": ["two"],
        }
        self.assertTrue(transfer.evaluate(row, "PLAN FOR 4")["anchors_without_stale"])
        self.assertTrue(transfer.evaluate(row, "plan for four")["lexical_exact"])
        self.assertTrue(transfer.evaluate(row, "plan for two or four")["stale"])
        self.assertFalse(transfer.evaluate(row, "Four plans")["ordered_anchors"])
        self.assertFalse(transfer.evaluate(row, "Four, plan")["ordered_anchors"])
        self.assertEqual(transfer.evaluate(row, "")["missing_anchors"], 2)
        self.assertFalse(transfer.evaluate(row, "plan for twofold")["stale"])


class UpstreamTests(unittest.TestCase):
    @unittest.skipUnless(
        (prepare.CACHE / score.DC_PEER).exists(), "run prepare.py --fetch"
    )
    def test_dictation_cleanup_peer(self):
        refs = prepare.reference("dc")
        preds = score.outputs(prepare.checked(score.DC_PEER), refs)
        result, _ = score.evaluate("dc", refs, preds, None)
        self.assertEqual(result["tracks"]["clean"]["exact"], 164)
        self.assertEqual(result["tracks"]["edit"]["exact"], 90)
        self.assertEqual(result["official"]["damage"]["rows"], 36)

    @unittest.skipUnless(
        (prepare.CACHE / "kanso/data/test.jsonl").exists(), "run prepare.py --fetch"
    )
    def test_kanso_peers(self):
        refs = prepare.reference("kanso")
        for peer, edit, copy in (("koi-1.0", 768, 295), ("satori-1.0", 835, 296)):
            preds = score.outputs(
                prepare.checked("kanso/results/" + peer + ".jsonl"), refs
            )
            result, _ = score.evaluate("kanso", refs, preds, None)
            self.assertEqual(result["tracks"]["formatting"]["exact"], edit)
            self.assertEqual(result["tracks"]["preservation"]["exact"], copy)


if __name__ == "__main__":
    unittest.main()
