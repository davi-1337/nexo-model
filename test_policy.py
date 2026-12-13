from unittest import TestCase

import numpy as np

from policy import actions, fit, gradient, predict, reward, softmax


class TestPolicy(TestCase):
    def test_gradient_matches_expected_regularized_return(self):
        mask = np.array([[True, True, True, False]])
        r = np.array([[0.0, 2.0, -4.0, 300.0]])
        base = np.array([[-1.0, 0.3, 0.5, 4.0]])
        prior = softmax(base, mask)
        z = np.array([[0.1, 0.5, -0.9, 2.0]])

        def objective(a):
            p = softmax(a, mask)[mask]
            return np.sum(p * (r[mask] - 0.25 * np.log(p / prior[mask])))

        g = gradient(softmax(z, mask), r, prior)
        for i in range(4):
            h = np.zeros_like(z)
            h[0, i] = 1e-5
            self.assertAlmostEqual(
                (objective(z + h) - objective(z - h)) / 2e-5, g[0, i], places=7
            )
        self.assertEqual(g[0, -1], 0.0)
        self.assertAlmostEqual(g.sum(), 0.0)

    def test_anchor_stays_frozen_and_reward_reversal_changes_direction(self):
        x = np.array([[[0.0], [1.0]]])
        mask = np.array([[True, True]])
        prior = np.array([0.0])
        self.assertGreater(fit(x, mask, np.array([[0.0, 2.0]]), 42, prior)[0], 0.0)
        self.assertLess(fit(x, mask, np.array([[0.0, -4.0]]), 42, prior)[0], 0.0)
        self.assertEqual(prior[0], 0.0)

    def test_reward(self):
        self.assertEqual(reward("go", "go", "go", 4.0), 0.0)
        self.assertEqual(reward("go", "go", "stay", 4.0), -4.0)
        self.assertEqual(reward("go go", "go", "go", 4.0), 2.0)

    def test_actions_never_take_labels(self):
        for source, target in [
            ("The the result is ready.", "The result is ready."),
            ("A large red kite. A large red kite.", "A large red kite."),
            ("Save. New line. Close.", "Save.\nClose."),
            ("Set snake case task name to three.", "Set task_name to three."),
            ("Start at 6. Sorry, 7.", "Start at 7."),
        ]:
            candidates = [text for _, text, _ in actions(source)]
            self.assertEqual(candidates[0], source)
            self.assertIn(target, candidates)
            self.assertEqual(len(candidates), len(set(candidates)))
            self.assertEqual(predict(source, {}), source)
        for text in ("", "x " * 2100):
            self.assertEqual(len(actions(text)), 1)
