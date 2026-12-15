"""Small deterministic CPU tests. No weights, private examples or network."""

import math
import unittest

import fit
import omissions as check


def model(cutoff=0.5):
    return {
        "version": 1,
        "cutoff": cutoff,
        "coefficients": [0.0] * len(check.FEATURES),
        "features": list(check.FEATURES),
        "intercept": 0.0,
    }


def example(n):
    target = f"Na quinta vamos enviar os documentos para o encontro {n}."
    return {"id": str(n), "input": f"Ah, {target}", "target": target}


class Omissions(unittest.TestCase):
    def test_tokenization_and_repeat_counts(self):
        self.assertEqual(
            check.words("Ação AÇA\u0303O O’NEIL ２"), ["ação", "ação", "o’neil", "2"]
        )
        f = dict(
            zip(check.FEATURES, check.features("já já vou", "já vou"), strict=True)
        )
        self.assertAlmostEqual(f["missing_rate"], 1 / 3)
        self.assertEqual(f["lost_types_log"], 0)
        self.assertTrue(all(math.isfinite(t) for t in check.features("", "")))

    def test_alignment_tracks_both_edges(self):
        for out, end in [("c d", "prefix"), ("a b", "suffix")]:
            values = dict(
                zip(check.FEATURES, check.features("a b c d", out), strict=True)
            )
            self.assertAlmostEqual(values[end + "_log"], math.log(3))
            self.assertAlmostEqual(values["gap_rate"], 0.5)

    def test_invalid_models_and_exact_boundary(self):
        for field, bad in [
            ("features", []),
            ("intercept", math.inf),
            ("cutoff", 1.1),
            ("version", 2),
        ]:
            with self.assertRaises(ValueError):
                check.Verifier({**model(), field: bad})
        trial = check.Verifier(model())
        self.assertEqual(trial.risk("oi", "oi"), 0)
        self.assertEqual(trial.verify("hoje", "amanhã"), "amanhã")
        self.assertEqual(check.Verifier(model(0.49)).verify("hoje", "amanhã"), "hoje")

    def test_corruptions_are_repeatable_and_skip_short_text(self):
        self.assertEqual(list(fit.damaged({"target": "Olá", "id": "short"})), [])
        rows = list(fit.damaged(example(1)))
        self.assertEqual(rows, list(fit.damaged(example(1))))
        self.assertEqual(
            {k for k, _ in rows}, {"beginning", "middle", "end", "overwrite"}
        )

    def test_fit_uses_development_for_cutoff_only(self):
        train = [example(i) for i in range(32)]
        dev = [example(i) for i in range(100, 355)]
        params, summary = fit.fit(train, dev)
        self.assertEqual(summary["development"]["rank"], 254)
        self.assertLessEqual(summary["development"]["rejected_genuine_edits"], 1)
        trial = check.Verifier(params)
        self.assertTrue(trial.flag(dev[0]["input"], "encontro 100."))
        with self.assertRaises(ValueError):
            fit.fit(train, dev[:10])
        changed, _ = fit.fit(train, [{**r, "target": "Oi."} for r in dev])
        self.assertEqual(changed["coefficients"], params["coefficients"])
        self.assertNotEqual(changed["cutoff"], params["cutoff"])


if __name__ == "__main__":
    unittest.main()
