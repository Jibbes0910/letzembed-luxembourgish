import unittest

import numpy as np

from training.negation import fit, isolate, project, score, unit


class NegationTests(unittest.TestCase):
    def test_pairs(self):
        z = np.eye(2)[[[0, 1, 0, 1], [0, 0, 0, 1], [0, 1, 0, 0]]]
        self.assertEqual(score(z), {"pairs": 1, "choices": 3, "ties": 2})
        with self.assertRaises(ValueError):
            unit(np.zeros((1, 2)))

    def test_isolation(self):
        rows = {
            "test": [["one", "two", "three", "four"]],
            "validation": [["ONE!", "five", "six", "seven"]],
            "train": [
                ["eight", "nine", "ten", "seven"],
                ["x", "x", "y", "z"],
                ["apple", "bear", "cat", "dog"],
            ],
        }
        self.assertEqual(isolate(rows), {"test": [0], "validation": [], "train": [2]})

    def test_fit(self):
        a = np.random.default_rng(42).normal(size=(40, 4, 5, 12)).astype("float32")
        (i, mean, w, best), log = fit(a[:32], a[32:], np.repeat(np.arange(16), 2))
        z = project(a[32:, :, i], mean, w)
        np.testing.assert_allclose(np.linalg.norm(z, axis=-1), 1, atol=1e-5)
        self.assertEqual(
            score(z),
            next(x["development"] for x in log if (x["layer"], x["method"]) == best),
        )
