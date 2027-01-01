import unittest

import numpy as np

from training.lexical_metric import candidates, fit, transform


class MetricTests(unittest.TestCase):
    def test_fit(self):
        z = np.random.default_rng(42).normal(size=(9, 3, 6)).astype("float32")
        rows = [[str(i), str(i + 10), str(i + 20)] for i in range(len(z))]
        for _, mean, w in candidates(z):
            np.testing.assert_allclose(w, w.T, atol=1e-6)
            y = transform(z, mean, w)
            np.testing.assert_allclose(np.linalg.norm(y, axis=2), 1, atol=1e-6)
        (name, _, _), log = fit(z, z, rows)
        self.assertEqual(len(log), 26)
        self.assertEqual(
            name,
            max(
                (r for r in log if r["choice"] >= log[0]["choice"] - 1),
                key=lambda r: r["mrr"],
            )["method"],
        )

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            transform(np.zeros(2), np.zeros(2), np.eye(2))
        with self.assertRaises(ValueError):
            list(candidates(np.ones((4, 3, 2))))
