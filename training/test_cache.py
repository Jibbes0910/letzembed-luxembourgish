"""Verify partition identity and row ordering on a miniature cache."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from training.prepare import feature_record, load_partition


class CacheTest(unittest.TestCase):
    def test_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            p = d / "src/letzembed/retrieval"
            p.mkdir(parents=True)
            (p / "training.json").write_text(
                json.dumps(
                    {"splits": {"gloss": {"train": {"n": 2, "sha256": "texts"}}}}
                )
            )
            z = np.arange(3072, dtype=np.float32).reshape(2, 2, 768)
            with patch("training.prepare.HERE", d / "training"):
                record = feature_record("train", {"gloss": z})
                (d / "train.features.json").write_text(json.dumps(record))
                np.savez(d / "train.npz", gloss=z)
                np.testing.assert_array_equal(load_partition(d, "train")["gloss"], z)
                np.savez(d / "train.npz", gloss=z[::-1])
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    load_partition(d, "train")
