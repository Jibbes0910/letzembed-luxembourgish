import unittest
from pathlib import Path

import numpy as np

from letzembed import Index


class CollectionTest(unittest.TestCase):
    def test_dictionary(self):
        path = Path(__file__).resolve().parents[1] / "embeddings/lod.safetensors"
        if not path.exists():
            self.skipTest("Dictionary collection distributed with source repository")
        index = Index.open_vectors(path)
        self.assertEqual(index.vectors.shape, (4868, 768))
        self.assertEqual(len(set(index.texts)), 4868)
        self.assertTrue(np.isfinite(index.vectors).all())
        self.assertEqual(index.neighbors(892, 1)[0]["row"], 893)
