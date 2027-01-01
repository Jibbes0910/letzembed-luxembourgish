"""Small checks that require neither the classifier nor training downloads."""

import unittest

import numpy as np

from training.distill import alternatives, check_glosses, fit, flips, objective, targets


class DistillationChecks(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(8, 3, 7))
        w = rng.normal(size=(8, 7))
        t = targets(rng.uniform(-1, 1, (8, 2)), "teacher")
        delta = rng.normal(size=w.shape)
        eps = 1e-6
        numeric = (
            objective(x, w + eps * delta, t)[0] - objective(x, w - eps * delta, t)[0]
        ) / (2 * eps)
        self.assertAlmostEqual(
            numeric, float((objective(x, w, t)[1] * delta).sum()), places=6
        )

    def test_no_self_alternative(self):
        rng = np.random.default_rng(2027)
        x = rng.normal(size=(10, 2, 7))
        w = rng.normal(size=(8, 7))
        ids = alternatives(x, w)
        self.assertTrue(np.all(ids != np.arange(len(x))))

    def test_controls(self):
        scores = np.column_stack([np.linspace(-1, 1, 100), np.zeros(100)])
        soft = targets(scores, "teacher")
        self.assertTrue((np.diff(soft) > 0).all())
        self.assertTrue(((soft > 0.75) & (soft < 1)).all())
        shuffled = targets(scores, "shuffled")
        self.assertFalse(np.array_equal(soft, shuffled))
        np.testing.assert_array_equal(np.sort(soft), np.sort(shuffled))
        np.testing.assert_array_equal(targets(scores, "hard"), np.ones(100))

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            check_glosses([("a", "Äddi!"), ("b", "a\u0308ddi")])

    def test_paired(self):
        ref = np.array([0, 2, 1, 3])
        pred = np.array([1, 1, 0, 3])
        self.assertEqual(
            flips(ref, pred, np.arange(4)), {"changed": 3, "gained": 1, "lost": 1}
        )

    def test_zero_allowed(self):
        from unittest.mock import patch

        initial = np.ones((3, 2))
        with (
            patch("training.distill.measure", return_value={"en_lb": 1}),
            patch("training.distill.epochs", return_value=[(initial * 2, 0.0)] * 5),
        ):
            models, report = fit(None, initial, {"parallel": [1]}, np.ones((2, 2)))
        for key in ("student", "hard", "shuffled"):
            self.assertEqual(len(report["history"][key]), 16)
            self.assertEqual(report["selection"][key]["epoch"], 0)
            np.testing.assert_array_equal(initial, models[key])
