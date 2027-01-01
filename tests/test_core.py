import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from letzembed import Encoder, Index, Reranker
from letzembed.__main__ import main
from letzembed.resources import checksum, ensure


class TestEncoder:
    fingerprint = "first"

    def encode(self, texts):
        z = np.zeros((len(texts), 768), dtype=np.float32)
        for i, t in enumerate(texts):
            z[i, 0 if t == "A" else 1] = 1
        return z


class PublicApi(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "folder" / "saved.index"
        self.enc = TestEncoder()
        self.idx = Index(self.enc, ["A", "Moien", "Äddi", "A"])

    def test_topk(self):
        from letzembed.search import top_rows

        for n in (1, 5, 103):
            scores = np.random.default_rng(n).integers(-4, 5, n).astype(np.float32)
            for k in range(1, n + 2):
                np.testing.assert_array_equal(
                    top_rows(scores, k), np.argsort(-scores, kind="stable")[:k]
                )

    def test_output_protection(self):
        self.idx.save(self.path)
        if os.name == "posix":
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            self.idx.save(self.path)
        self.idx.save(self.path, replace=True)
        link = self.path.with_name("link")
        link.symlink_to(self.path)
        with self.assertRaises(ValueError):
            self.idx.save(link, replace=True)
        with self.assertRaises(ValueError):
            Index.load(self.enc, link)
        self.enc.fingerprint = "other"
        with self.assertRaises(ValueError):
            self.idx.search("A")

    def test_source_alias(self):
        source = Path(self.temp.name) / "source"
        source.write_text("untouched")
        alias = source.with_name("alias")
        alias.hardlink_to(source)
        with (
            patch("letzembed.__main__.Encoder", return_value=self.enc),
            patch(
                "sys.argv", ["letzembed", "index", str(source), str(alias), "--replace"]
            ),
            patch("sys.stderr"),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertEqual(alias.read_text(), "untouched")

    def test_precomputed(self):
        self.idx.save(self.path)
        index = Index.open_vectors(self.path)
        self.assertEqual([x["row"] for x in index.neighbors(0, 20)], [3, 1, 2])
        for bad in (True, -1, 4):
            with self.assertRaises(ValueError):
                index.neighbors(bad)
        with self.assertRaises(ValueError):
            index.search("A")
        with self.assertRaises(ValueError):
            index.save(self.path)

    def test_runtime_drift(self):
        self.idx.save(self.path)
        changed = TestEncoder()
        changed.encode = lambda texts: np.roll(self.enc.encode(texts), 1, axis=1)
        with self.assertWarnsRegex(RuntimeWarning, "rebuild"):
            native = Index.load(changed, self.path)
        np.testing.assert_array_equal(native.vectors, changed.encode(self.idx.texts))
        self.assertEqual(native.search("A", 1)[0]["row"], 0)
        np.testing.assert_array_equal(
            Index.open_vectors(self.path).vectors, self.idx.vectors
        )
        target = self.path.with_name("native.index")
        with (
            patch("letzembed.__main__.Encoder", return_value=changed),
            patch("sys.argv", ["letzembed", "rebuild", str(self.path), str(target)]),
            patch("builtins.print"),
        ):
            main()
        self.assertEqual(Index.load(changed, target).texts, self.idx.texts)
        self.assertEqual(Index.open_vectors(self.path).texts, self.idx.texts)

    def test_roundtrip(self):
        self.idx.save(self.path)
        restored = Index.load(self.enc, self.path)
        self.assertEqual(restored.texts, self.idx.texts)
        self.assertEqual([x["row"] for x in restored.search("A", 2)], [0, 3])
        self.assertFalse(restored.vectors.flags.writeable)
        self.enc.fingerprint = "different"
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            Index.load(self.enc, self.path)

    def test_corruption(self):
        self.idx.save(self.path)
        raw = bytearray(self.path.read_bytes())
        raw[-1] ^= 1
        self.path.write_bytes(raw)
        with self.assertRaises(ValueError):
            Index.load(self.enc, self.path)
        self.path.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            Index.load(self.enc, self.path)

    def test_validation(self):
        for k in (0, -1, True, 2.1):
            with self.assertRaises(ValueError):
                self.idx.search("A", k)
        with self.assertRaises(TypeError):
            Index(self.enc, "single string")
        with self.assertRaises(ValueError):
            Index(self.enc, [])
        with self.assertRaises(ValueError):
            Index(self.enc, [" "])
        with self.assertRaises(ValueError):
            self.idx.paraphrase("A", Mock(), 1)

    def test_rerank(self):
        r = object.__new__(Reranker)
        r.scores = Mock(return_value=np.array([0.15, 0.88]))
        result = self.idx.paraphrase("A", r)
        self.assertEqual(result["preferred"], "Äddi")
        r.scores.assert_called_once_with([("A", "Moien"), ("A", "Äddi")])
        for v, reason in [
            ([0.2, 0.2000001], "tie"),
            ([-0.99, -0.98], "all_candidates_conflict"),
        ]:
            r.scores.return_value = np.array(v)
            result = r.rank("A", ["B", "C"])
            self.assertIsNone(result["preferred"])
            self.assertEqual(result["abstention"], reason)

    def test_readonly_and_repair(self):
        file = Path(self.temp.name) / "model"
        file.write_bytes(b"verified")
        self.path.parent.mkdir()
        self.path.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            ensure(self.path, file.as_uri(), checksum(file), False)
        with self.assertRaises(ValueError):
            ensure(self.path, file.as_uri(), "wrong", True)
        self.assertEqual(self.path.read_bytes(), b"bad")
        ensure(self.path, file.as_uri(), checksum(file), True)
        self.assertEqual(self.path.read_bytes(), b"verified")

    def test_cli_lines(self):
        source = Path(self.temp.name) / "in"
        source.write_text("A\u2028B\nC\n", encoding="utf-8")
        with (
            patch("letzembed.__main__.Encoder", return_value=self.enc),
            patch("sys.argv", ["letzembed", "index", str(source), str(self.path)]),
            patch("builtins.print"),
        ):
            main()
        self.assertEqual(Index.load(self.enc, self.path).texts, ("A\u2028B", "C"))


@unittest.skipUnless(
    os.getenv("LETZEMBED_INTEGRATION") == "1", "requires verified offline models"
)
class Integration(unittest.TestCase):
    def test_encoder(self):
        enc = Encoder()
        texts = ["Gudde Moien", "Wéi geet et dir?"]
        z = enc.encode(texts)
        self.assertEqual(z.shape, (2, 768))
        np.testing.assert_array_equal(enc.encode(texts[:1]), z[:1])
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
        with self.assertRaises(ValueError):
            enc.encode(["Moien " * 400])
        with self.assertRaises(TypeError):
            enc.encode("test")
        with self.assertRaises(ValueError):
            Encoder("meaning")

    def test_symmetric(self):
        r = Reranker()
        a, b = "Ech sinn haut doheem.", "Haut sinn ech doheem."
        p = ("Gudde Moien", "Wéi geet et dir?")
        self.assertEqual(r.scores([p])[0], r.scores([(a, b), p])[1])
        for bad in ([], ["ab"], [("a", "")]):
            with self.assertRaises(ValueError):
                r.scores(bad)
        s = r.scores([(a, b), (b, a)])
        self.assertAlmostEqual(float(s[0]), float(s[1]), places=5)
        self.assertEqual(r.rank(a, ["Ech sinn haut net doheem.", b])["preferred"], b)
        with self.assertRaises(ValueError):
            r.scores([(a, "Moien " * 600)])
