import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from letzembed import CueEncoder, Index
from letzembed.cues import cues, quantities


class CueTests(unittest.TestCase):
    def test_numeric(self):
        self.assertEqual(quantities("−5 3,50 1.234,50"), ["-5", "3.5", "1234.5"])
        self.assertEqual(quantities("eng zwou siwe 12 000"), ["2", "7", "12000"])
        self.assertEqual(quantities("5-8"), ["5", "8"])
        self.assertFalse(np.array_equal(cues("-5"), cues("5")))
        a, b = cues("3 5"), cues("5 3")
        np.testing.assert_array_equal(a[129:257], b[129:257])
        self.assertFalse(np.array_equal(a[:129], b[:129]))

    def test_words(self):
        self.assertGreater(cues("Internet")[257], 0)
        self.assertLess(cues("net")[257], 0)
        self.assertEqual(cues("méi manner")[258], 0)
        self.assertGreater(cues("MÉI")[258], 0)
        self.assertLess(cues("manner")[258], 0)

    @patch("letzembed.cues.Encoder")
    def test_index(self, encoder):
        base = encoder.return_value
        base.fingerprint = "base"
        base.encode.side_effect = lambda t: np.eye(1, 768, dtype=np.float32).repeat(
            len(t), 0
        )
        m = CueEncoder()
        index = Index(m, ["zwee", "dräi"])
        self.assertEqual(index.vectors.shape, (2, 1152))
        self.assertEqual(index.search("3", 1)[0]["row"], 1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cues.index"
            index.save(path)
            Index.load(m, path)
            Index.open_vectors(path)
            with self.assertRaises(ValueError):
                Index.load(base, path)
