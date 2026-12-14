"""The console reports counts only. Never print test prompts or their references."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark
import rules


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        benchmark.LOCAL.mkdir(exist_ok=True)
        cls.dev = rules.cases("dev")
        cls.items = rules.cases("test")

    def test_families_and_inputs(self):
        self.assertFalse({c.family for c in self.dev} & {c.family for c in self.items})
        self.assertEqual(len({c.id for c in self.dev + self.items}), 72)
        self.assertEqual(len(self.items), 63)
        self.assertTrue(
            all(set(c.public) == {"id", "lang", "input"} for c in self.items)
        )
        self.assertTrue(
            all(
                "→" not in c.source + c.target and "~" not in c.source + c.target
                for c in self.items
            )
        )

    def test_all_references(self):
        for c in self.items + self.dev:
            r = rules.judge(c, {"text": c.target, "review": c.kind == "ambiguous"})
            self.assertTrue(
                r["joint"] and not r["disfluency"] and r["grouped"] is not False, c.id
            )
            self.assertFalse(rules.judge(c, {"text": ""})["joint"], c.id)
            self.assertFalse(
                rules.judge(c, {"text": "Something unrelated."})["joint"], c.id
            )

    def test_drop_every_claim(self):
        count = 0
        for c in self.items:
            for expression in c.claims:
                first = expression.split(">")[0].split("+")[0]
                original = rules.normalize(c.target)
                positions = rules.locations(original, first)
                self.assertTrue(bool(positions), c.id)
                removed = {i for start, end in positions for i in range(start, end)}
                candidate = " ".join(
                    x for i, x in enumerate(original) if i not in removed
                )
                result = rules.judge(c, {"text": candidate})
                self.assertFalse(result["joint"], c.id)
                count += 1
        self.assertEqual(count, 307)

    def test_withdrawn_and_disfluency(self):
        for c in self.items + self.dev:
            copy = rules.judge(c, {"text": c.source})
            self.assertEqual(bool(copy["retired"]), bool(c.retired), c.id)
            self.assertEqual(bool(copy["disfluency"]), bool(c.noise), c.id)
            for expression in c.retired:
                old = expression.split("/")[0]
                marked = rules.judge(c, {"text": c.target + " " + old})
                self.assertTrue(marked["complete"] and not marked["joint"], c.id)

    def test_dev_paraphrases_and_condition(self):
        answers = {
            "pt": "Após Dina checar as vasilhas, leve a entrega à barraca laranja.",
            "en": "After Dina inspects the batch, drop the bowls at the orange stand.",
            "mixed": "Espera pra levar as vasilhas à barraca laranja. Wait for Dina to verify the batch.",
        }
        for c in self.dev:
            if c.family != "bowls":
                continue
            r = rules.judge(c, {"text": answers[c.lang]})
            self.assertTrue(r["joint"] and not r["exact"], c.id)
            incomplete = {"text": "Leave the bowls at the orange stand."}
            self.assertFalse(rules.judge(c, incomplete)["joint"], c.id)

    def test_owner_and_order(self):
        links = ["fern>indigo", "cypress>amber"]
        for text in (
            "Amber for cypress. Indigo for fern.",
            "Fern indigo. Cypress amber.",
        ):
            self.assertTrue(all(rules.linked(rules.normalize(text), links)))
        self.assertFalse(
            all(rules.linked(rules.normalize("Fern amber. Cypress indigo."), links))
        )
        labels = ["mint", "river", "rosemary", "stream"]
        self.assertTrue(
            rules.grouped(rules.normalize("River stream mint rosemary"), labels)
        )
        self.assertFalse(
            rules.grouped(rules.normalize("River mint stream rosemary"), labels)
        )
        self.assertFalse(rules.grouped(rules.normalize("River stream mint"), labels))

    def test_copy_and_paired(self):
        copy = rules.report(self.items, benchmark.predictions(Path("copy"), self.items))
        target = rules.report(
            self.items,
            {
                c.id: {"text": c.target, "review": c.kind == "ambiguous"}
                for c in self.items
            },
        )
        self.assertEqual(copy["overall"]["complete"], len(self.items))
        self.assertEqual(copy["overall"]["grouped"], 0)
        self.assertEqual(target["overall"]["grouped_with_claims"], 15)
        self.assertEqual(target["overall"]["review_with_claims"], 6)
        self.assertEqual(copy["overall"]["review_with_claims"], 0)
        self.assertEqual(rules.paired(copy, copy)["interval95"], [0, 0])
        self.assertGreater(rules.paired(copy, target)["joint_delta"], 0)

    def test_invalid_predictions(self):
        c = self.dev[0]
        valid = {"id": c.id, "text": "ok"}
        with TemporaryDirectory(dir=benchmark.LOCAL) as tmp:
            path = Path(tmp) / "results.jsonl"
            for records in (
                [],
                [valid, valid],
                [dict(valid, ms=-1)],
                [dict(valid, review=1)],
                [dict(valid, id="other")],
            ):
                path.write_text("".join(json.dumps(v) + "\n" for v in records))
                with self.assertRaises(ValueError):
                    benchmark.predictions(path, [c])

    def test_freeze_guard(self):
        with TemporaryDirectory(dir=benchmark.LOCAL) as tmp:
            snapshot = Path(tmp) / "freeze.json"
            fixture = Path(tmp) / "unrelated.txt"
            (Path(tmp) / "audit.json").write_bytes(
                (rules.HERE / "preflight.json").read_bytes()
            )
            with (
                patch.object(benchmark, "RECORD", snapshot),
                patch.object(benchmark, "LOCAL", Path(tmp)),
            ):
                with self.assertRaises(ValueError):
                    benchmark.frozen()
                fixture.write_text("first")
                benchmark.freeze("temporary test", [fixture])
                self.assertTrue(benchmark.frozen())
                fixture.write_text("changed")
                with self.assertRaises(ValueError):
                    benchmark.frozen()


if __name__ == "__main__":
    unittest.main(verbosity=2)
