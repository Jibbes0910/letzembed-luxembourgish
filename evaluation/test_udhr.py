"""Small offline checks for the evaluation protocol."""

import unittest

import numpy as np

from evaluation.udhr import check_overlap, ranks


class Protocol(unittest.TestCase):
    def test_ties_count_against_retrieval(self):
        sim = np.array([[1.0, 1.0], [0.2, 0.3]])
        np.testing.assert_array_equal(ranks(sim), [2, 1])

    def test_overlap_stops_evaluation(self):
        pool = [
            {
                part: [["ABCD efgh ijkl mnop qrst uvwx yz"]]
                for part in ("train", "dev", "test")
            }
        ]
        self.assertEqual(check_overlap(["unrelated"], pool), 3)
        for text in (
            "abcd, efgh ijkl mnop qrst uvwx yz 42",
            "abcd efgh ijkl mnop qrst uvwx yx",
        ):
            with self.assertRaisesRegex(ValueError, "overlap"):
                check_overlap([text], pool)
