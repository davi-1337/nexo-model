import unittest
from unittest.mock import patch
import detect
import score_detector


class DetectorChecks(unittest.TestCase):
    def test_identity_and_limits(self):
        self.assertEqual(detect.choose({}, "same", "same"), "same")
        self.assertEqual(detect.choose({}, "a"*9000, "other"), "a"*9000)
        with self.assertRaises(TypeError):
            detect.choose({}, 5, "not text")

    def test_model_sees_source_only(self):
        with patch.object(detect, "score", return_value=1) as score:
            self.assertEqual(detect.choose({"threshold":1,"weights":{}}, "source", "other"), "source")
            score.assert_called_once_with({}, "source")
        with patch.object(detect, "score", return_value=2):
            self.assertEqual(detect.choose({"threshold":1,"weights":{}}, "source", "other"), "other")

    @unittest.skipUnless(detect.MODEL.exists(),"run detect.py before checking refit")
    def test_freeze(self):
        model = detect.load(score_detector.FROZEN)
        self.assertEqual(model["source"],detect.SHA)
        self.assertEqual(len(model["weights"]),36616)
        with self.assertRaises(ValueError):
            detect.load("0"*64)
