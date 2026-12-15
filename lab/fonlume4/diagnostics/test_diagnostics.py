"""Offline tests with invented text and optional full replay."""

import importlib.util
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("diagnose", HERE / "diagnose.py")
d = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(d)


def grade(x, y, o):
    return d.grade({"input": x, "expected": y}, o, True)


class Diagnostic(unittest.TestCase):
    def test_aggregates_do_not_store_text(self):
        data = json.loads((HERE / "aggregate.json").read_text())

        def check_node(node):
            if isinstance(node, dict):
                self.assertFalse(
                    set(node)
                    & {
                        "input",
                        "output",
                        "id",
                        "persona",
                        "expected",
                        "required",
                        "reject",
                        "reference",
                    }
                )
                for child in node.values():
                    check_node(child)
            elif isinstance(node, list):
                for child in node:
                    check_node(child)
            else:
                self.assertIsInstance(node, (int, float))

        for suite in ("dc", "transfer"):
            check_node(data[suite])

    def test_retention_and_count_only(self):
        self.assertFalse(grade("red no blue", "blue", "red no blue")["warnings"])
        changed = grade("red no blue", "blue", "red")
        self.assertEqual(changed["lost"], 1)
        self.assertTrue(changed["absent_type"])
        repeated = grade("go go", "go go", "go")
        self.assertTrue(repeated["count_only"])
        self.assertFalse(repeated["absent_type"])

    def test_unicode_and_digit(self):
        row = grade("we’ll start", "we’ll start", "we'll start")
        self.assertTrue(row["official_only"])
        self.assertTrue(row["lexical_exact"])
        self.assertFalse(grade("at 7 no 9", "at 9", "at 9")["digit_loss"])
        self.assertTrue(grade("at 7 no 9", "at 9", "at 7")["digit_loss"])

    def test_suffix_and_threshold(self):
        x = " ".join(str(n) for n in range(40))
        r = grade(x, x, " ".join(x.split()[20:]))
        self.assertEqual(r["lost"], 20)
        self.assertTrue(r["large_suffix"])
        self.assertFalse(grade(x, x, " ".join(x.split()[:20]))["large_suffix"])
        self.assertFalse(grade(x, x, " ".join(x.split()[19:]))["large"])
        self.assertFalse(grade(x, x, "")["large_suffix"])

    def test_anchor_and_regression(self):
        r = {
            "input": "bring two no three pears",
            "reference": "bring three pears",
            "reject": ["two"],
            "required": [["three"], ["pears"]],
        }
        good = d.grade(r, r["reference"], False)
        missed = d.grade(r, "bring two pears", False)
        self.assertTrue(missed["warned_and_missing"])
        self.assertTrue(missed["stale"])
        rows = [{"scores": {"left": good, "right": missed}}]
        c = d.transitions(rows, "left", "right")
        self.assertEqual(
            (c["gains"], c["regressions"], c["regressions_with_loss"]), (0, 1, 1)
        )

    def test_frozen_replay(self):
        if not (d.LOCAL / "v4/replay/bf/results/extended/dc.details").exists():
            self.skipTest("Requires local frozen predictions")
        data = d.report()
        self.assertEqual(data, json.loads((HERE / "aggregate.json").read_text()))
        for key in ["dc", "transfer"]:
            suite = data[key]
            for arm, metrics in suite["models"].items():
                self.assertEqual(
                    metrics["warnings"],
                    sum(
                        metrics[k]
                        for k in ("absent_type", "official_only", "count_only")
                    ),
                )
                self.assertEqual(
                    metrics["lost"],
                    sum(g["models"][arm]["lost"] for g in suite["tracks"].values()),
                )
        self.assertEqual(data["dc"]["models"]["routed"]["lost"], 2229)
        self.assertEqual(
            data["transfer"]["tracks"]["edit"]["paired"]["routed_vs_direct"][
                "regressions"
            ],
            3,
        )


if __name__ == "__main__":
    unittest.main()
