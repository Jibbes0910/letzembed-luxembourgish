"""Offline regression checks for filtering and scoring."""

import unittest

import numpy as np

from .cldr import LANGS, conflicts, filter_rows
from .documents import score


class AuditTests(unittest.TestCase):
    def test_overlap(self):
        rows = {"task": {"train": [["abcdefghiJ!"]], "test": [["other text"]]}}
        self.assertEqual(
            conflicts({"abcdefghi", "unrelated"}, rows), {"abcdefghi": {"train"}}
        )

    def test_ambiguity(self):
        rows = [("a", "d"), ("c", "d"), ("b", "b"), ("e", "f")]
        selected, counts = filter_rows(rows, {})
        self.assertEqual(selected, [("e", "f")])
        self.assertEqual(counts["excluded"]["ambiguous_or_empty"], 2)

    def test_ties(self):
        docs = [{"doc_id": 1}, {"doc_id": 2}]
        queries = [
            {"language": lang, "query_id": i, "pair_id": i, "wording": w}
            for lang in LANGS
            for i in range(5)
            for w in ["original", "paraphrase"]
        ]
        labels = {i: {"answerable": True, "gold_doc_id": 1} for i in range(5)}
        scores = np.ones((len(queries), 2))
        scores[::2, 0] = 2
        self.assertEqual(
            score(docs, queries, labels, scores)["lb"],
            {"original": 5, "paraphrase": 0, "both": 0},
        )
