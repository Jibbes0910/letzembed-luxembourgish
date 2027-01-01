"""Small offline checks for the objective, split manifest and grouping code."""

import json
import unittest
from pathlib import Path

import numpy as np

from training.baseline import contrast
from training.fit import batches, loss_and_gradient, neighborhoods

HERE = Path(__file__).resolve().parent


class TrainingChecks(unittest.TestCase):
    def test_partitions(self):
        manifest = json.loads((HERE / "splits.json").read_text(encoding="utf-8"))
        expected = json.loads(
            (HERE.parent / "src/letzembed/retrieval/training.json").read_text(
                encoding="utf-8"
            )
        )["splits"]
        self.assertEqual(set(manifest), set(expected))
        for task, parts in manifest.items():
            self.assertEqual(set(parts), {"train", "dev", "test"})
            seen = set()
            for name, ids in parts.items():
                self.assertEqual(len(ids), expected[task][name]["n"])
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(all(i >= 0 for i in ids))
                self.assertTrue(seen.isdisjoint(ids))
                seen.update(ids)

    def test_gradients(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(8, 5))
        w = rng.normal(size=(6, 5))
        delta = rng.normal(size=w.shape)
        eps = 1e-6
        for objective in (contrast, loss_and_gradient):
            with self.subTest(objective=objective.__name__):
                approx = (
                    objective(x, w + eps * delta, 0.08)[0]
                    - objective(x, w - eps * delta, 0.08)[0]
                ) / (2 * eps)
                _, grad = objective(x, w, 0.08)
                self.assertAlmostEqual(approx, float((grad * delta).sum()), places=6)

    def test_aligned_rows(self):
        rng = np.random.default_rng(42)
        ids = np.arange(1, 401)
        rows = rng.normal(size=(len(ids), 4, 768)).astype(np.float32)
        rows[:, :, 0] = ids[:, None]
        train = {"parallel": rows}
        w = np.vstack([np.eye(768), np.zeros(768)]).astype(np.float32)
        jobs = batches(train, neighborhoods(train, w), rng, 1)
        seen = []
        for x in jobs:
            a, b = np.split(x, 2)
            np.testing.assert_array_equal(a[:, 0], b[:, 0])
            seen.extend(a[:, 0])
        np.testing.assert_array_equal(sorted(seen), ids)


if __name__ == "__main__":
    unittest.main()
