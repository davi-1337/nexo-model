import unittest
from corpus import audit, read
from lab import rules, measure


class Audit(unittest.TestCase):
    def test_templates(self):
        data = read("dev")
        self.assertEqual(len(data),80)
        for r in data:
            self.assertEqual(rules(r["verbatim"]),r["alternatives"][0])

    def test_reject_duplicate(self):
        sample = read("dev")[0]
        self.assertRaises(AssertionError, audit, [sample, sample])

    def test_empty(self):
        results = measure(read("dev")[:8], "empty", lambda s:"")
        self.assertTrue(all(s["numeric_error"] and s["distance"]==1 for s in results))

    def test_preservation(self):
        for s in ["Keep 2, 3, and 7.", "Não remova 20 arquivos.", "Can I go?"]:
            self.assertEqual(rules(s), s)
