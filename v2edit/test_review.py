import unittest

from .review import review


class ReviewTests(unittest.TestCase):
    def test_new_quantity(self):
        self.assertEqual(review("one half", "0.5")["suggestion"], "one half")
        self.assertEqual(review("Keep 8%", "Keep 80%")["reason"], "unsupported_number")

    def test_missing_content(self):
        self.assertEqual(
            review("A cor ficou clara", "A ficou clara")["reason"], "missing_word"
        )

    def test_ambiguous(self):
        self.assertEqual(
            review("a 1 and b 2. Change to 5.", "a 5 and b 2.")["reason"],
            "ambiguous_number",
        )

    def test_direct(self):
        target = "Começa às 9 amanhã."
        self.assertEqual(
            review("Começa às 8, digo, 9 amanhã.", target)["suggestion"], target
        )
        self.assertTrue(review("A, hum, dúvida.", "A dúvida.")["review"])

    def test_condition(self):
        self.assertEqual(
            review("Call if possible.", "Call.")["reason"], "condition_or_polarity"
        )
