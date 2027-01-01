import unittest

import numpy as np

from evaluation.native_compare import (
    character,
    components,
    evaluate,
    gold_ranks,
    paired,
    ranks,
)


class ComparisonTests(unittest.TestCase):
    def test_tied_positives(self):
        scores = np.array([[0.9, 0.9, 0.9], [0.1, 0.2, 0.3]])
        np.testing.assert_array_equal(gold_ranks(scores, [{0, 1}, {0, 2}]), [2, 1])
        np.testing.assert_array_equal(ranks(scores, [0, 0]), [3, 3])

    def test_pairing(self):
        a = np.array([True, False])
        b = ~a
        self.assertEqual(
            paired(a, b, [1, 1]), {"gained": 1, "lost": 1, "interval_pp": [0.0, 0.0]}
        )
        self.assertEqual(paired(a * 0.5, b * 0.5, [1, 2])["interval"], [-0.5, 0.5])
        self.assertEqual(
            len(set(components([["cat", "bat"], ["Dog", "fox"], ["CAT", "dog"]]))), 1
        )

    def test_shortcut(self):
        rows = [["x", "a", "b"], ["y", "b", "a"]]
        z = np.eye(2)[[[0, 0, 1], [1, 1, 0]]]
        scores = evaluate("syn", rows, z, [{"a"}, {"b"}])
        self.assertTrue(scores["choice"].all())
        self.assertFalse(scores["unpaired_choice"].any())
        with self.assertRaises(ValueError):
            evaluate("syn", rows, z, [{"b"}, {"a"}])
        self.assertTrue(
            character([["Gudde Moien", "Gudde Moien"], ["Äddi", "Äddi"]])[
                "reverse"
            ].all()
        )
