"""Offline regression tests for speech partition integrity."""

import unittest
from collections import Counter

from .speech import MANIFEST, SOURCES, aligned, dedup, normalize, reason


class Speech(unittest.TestCase):
    def test_timing(self):
        a = {"id": "x", "begin": "0", "end": "1", "lines": ["abc"]}
        b = dict(a, begin="1", end="3", lines=["xyz"])
        self.assertEqual(
            list(aligned([a, b], [b, a])),
            [(True, ["abc", "abc"]), (True, ["xyz", "xyz"])],
        )
        with self.assertRaises(ValueError):
            list(aligned([a], [dict(a, end="1.001")]))
        with self.assertRaises(ValueError):
            list(aligned([a, a], [a, a]))
        self.assertEqual(reason(False, ["a", "b"]), "invalid_times")

    def test_isolation(self):
        parts = {
            "train": [
                ["outside", "blocked"],
                ["an example unchanged between two groups", "other"],
            ],
            "dev": [["fresh", "second"]],
            "test": [["test", "an example unchanged between two groups x"]],
        }
        stats = {k: Counter() for k in parts}
        selected = dedup(parts, {normalize("blocked")}, stats)
        self.assertEqual(selected["train"], [])
        self.assertEqual(stats["train"]["duplicates"], 1)
        self.assertEqual(stats["train"]["v1_overlap"], 1)

    def test_manifest(self):
        groups = [g for sources in SOURCES.values() for g in sources]
        self.assertCountEqual(groups, MANIFEST.keys())
        paths = [name for g in groups for pair in MANIFEST[g] for name, _ in pair]
        self.assertEqual(len(paths), 950)
        self.assertEqual(len(paths), len(set(paths)))

    def test_clusters(self):
        from unittest.mock import patch

        from . import speech

        self.assertEqual(
            speech.cluster_id("group/record__part01.json"),
            speech.cluster_id("group/record__part02.json"),
        )
        self.assertNotEqual(
            speech.cluster_id("group/record__part01.json"),
            speech.cluster_id("group/other__part01.json"),
        )
        self.assertEqual(
            set(speech.CLUSTERS),
            {pair[0][0] for group in SOURCES["test"] for pair in MANIFEST[group]},
        )
        self.assertEqual(len(set(speech.CLUSTERS.values())), 33)
        row = ["one two three four five", "one two three four changed"]
        paths = list(speech.CLUSTERS)
        first = paths[0]
        other = next(k for k in paths if speech.CLUSTERS[k] != speech.CLUSTERS[first])
        manifest = {SOURCES["test"][0]: [[[first, "a"], ["b", "c"]]]}
        with (
            patch.object(speech, "MANIFEST", manifest),
            patch.object(speech, "read", return_value=[]),
            patch.object(speech, "aligned", return_value=[(True, row)]),
        ):
            self.assertEqual(
                speech.test_clusters(".", [[s.upper() for s in row]]),
                [speech.CLUSTERS[first]],
            )
            with self.assertRaises(ValueError):
                speech.test_clusters(".", [row[::-1]])
            manifest[SOURCES["test"][0]].append([[other, "d"], ["e", "f"]])
            with self.assertRaises(ValueError):
                speech.test_clusters(".", [row])
