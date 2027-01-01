"""Structural tests on artificial identifiers. No evaluation records are bundled."""

import unittest

from data.synonyms import metrics, select


def pair():
    return [
        {
            "lang": "lb",
            "entry_id": "E",
            "meaning_id": "S",
            "lemma": "Q",
            "text": "abc xyz",
            "class": i,
            "label": label,
        }
        for i, label in enumerate(["negative", "positive"])
    ]


class SynonymTests(unittest.TestCase):
    def test_isolation(self):
        for blocked, entries, senses in [
            ({"abc xyz"}, set(), set()),
            ({"q"}, set(), set()),
            ({"positive"}, set(), set()),
            ({"negative"}, set(), set()),
            (set(), {"E"}, set()),
            (set(), set(), {"S"}),
        ]:
            self.assertEqual(select(pair(), blocked, entries, senses)[0], [])

    def test_order_and_ambiguity(self):
        a, b = pair()
        self.assertEqual(
            select([b, a], set(), set(), set())[0],
            [["abc xyz", "positive", "negative"]],
        )
        duplicates = [dict(row, entry_id="Y") for row in (a, b)]
        self.assertEqual(select([a, b, *duplicates], set(), set(), set())[0], [])
        with self.assertRaises(ValueError):
            select([a], set(), set(), set())

    def test_ties(self):
        r = metrics([[1, 0], [0, 1], [1, 1]])
        self.assertEqual(r["tie_adjusted_accuracy"], 0.5)
        self.assertEqual(r["ties"], 1)

    def test_metadata_sense_and_cluster(self):
        from unittest.mock import patch

        from data.synonyms import test_metadata

        source = pair()
        for text, entry, sense, label in [
            ("context alpha", "E", "S", "another"),
            ("context beta", "E", "T", "other"),
            ("context gamma", "Z", "S", "separate"),
        ]:
            source.extend(
                [
                    dict(
                        r,
                        text=text,
                        entry_id=entry,
                        meaning_id=sense,
                        label=label if r["class"] else r["label"],
                    )
                    for r in pair()
                ]
            )
        rows = [
            ["context gamma", "separate", "negative"],
            ["ABC, xyz!", "positive", "negative"],
            ["context beta", "other", "negative"],
        ]
        with patch("data.synonyms.original", return_value={"test": source}):
            clusters, labels = test_metadata(".", rows)
        self.assertEqual(clusters[1], clusters[2])
        self.assertNotEqual(clusters[0], clusters[1])
        self.assertEqual(labels, [{"separate"}, {"positive", "another"}, {"other"}])

    def test_metadata_rejects_mismatches(self):
        from unittest.mock import patch

        from data.synonyms import test_metadata

        with patch("data.synonyms.original", return_value={"test": pair()}):
            for row in (
                ["abc xyz", "negative", "positive"],
                ["absent", "positive", "negative"],
            ):
                with self.assertRaises(ValueError):
                    test_metadata(".", [row])
        with (
            patch(
                "data.synonyms.original",
                return_value={"test": pair() + [dict(pair()[1], meaning_id="T")]},
            ),
            self.assertRaises(ValueError),
        ):
            test_metadata(".", [["abc xyz", "positive", "negative"]])
