"""Offline tests for the optional large encoder and index compatibility."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.numpy import load_file

from letzembed import Index, LargeEncoder
from letzembed import large
from letzembed.resources import checksum, ensure


class LargeModelTests(unittest.TestCase):
    def test_projection_integrity(self):
        for name, digest in [
            ("large.json", large.MANIFEST),
            ("large.safetensors", large.PROJECTIONS),
            ("letz-v1.safetensors", large.V1),
        ]:
            self.assertEqual(checksum(large.ROOT / name), digest)
        weights = load_file(large.ROOT / "large.safetensors")
        for name, d in [("labse", 768), ("e5", 1024), ("instruct", 1024)]:
            self.assertEqual(weights[name + ".matrix"].shape, (d, d))
            self.assertEqual(weights[name + ".mean"].shape, (d,))
            result = large.project(np.zeros((1, d), np.float32), weights, name)
            self.assertAlmostEqual(float(np.linalg.norm(result)), 1, places=5)

    def test_downloads_are_pinned_and_bounded(self):
        with patch.object(large, "ensure") as fetch:
            large.assets(True)
        self.assertEqual(fetch.call_count, 9)
        for call in fetch.call_args_list:
            _, url, digest, download = call.args
            self.assertTrue(download)
            self.assertRegex(
                url, r"^https://huggingface\.co/[^/]+/[^/]+/resolve/[0-9a-f]{40}/"
            )
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            self.assertGreater(call.kwargs["max_bytes"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source"
            src.write_bytes(b"123")
            target = Path(tmp) / "target"
            with self.assertRaisesRegex(ValueError, "exceeds"):
                ensure(target, src.as_uri(), checksum(src), True, max_bytes=2)
            self.assertFalse(target.exists())

    def test_offline_missing(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(large, "CACHE", Path(tmp)),
            patch("urllib.request.urlopen") as download,
        ):
            with self.assertRaisesRegex(FileNotFoundError, "setup --large"):
                large.assets(False)
            download.assert_not_called()

    def test_large_index(self):
        encoder = LargeEncoder.__new__(LargeEncoder)
        self.assertEqual(encoder.encode([]).shape, (0, 2816))
        with self.assertRaises(TypeError):
            encoder.encode("one")
        with self.assertRaises(ValueError):
            encoder.encode([" "])
        encoder._batch = lambda texts: np.eye(len(texts), 2816, dtype="f")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample"
            Index(encoder, ["a", "b"]).save(path)
            self.assertEqual(Index.open_vectors(path).vectors.shape, (2, 2816))
            self.assertEqual(Index.load(encoder, path).search("a", 1)[0]["row"], 0)
            encoder.fingerprint = "other"
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                Index.load(encoder, path)
