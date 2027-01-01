"""Small exact cosine indexes with model and corpus identity."""

import hashlib
import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file


def digest(meta, vectors):
    h = hashlib.sha256(json.dumps(meta, sort_keys=True, ensure_ascii=False).encode())
    h.update(memoryview(np.ascontiguousarray(vectors)))
    return h.hexdigest()


def top_rows(scores, k):
    """Match stable descending sort, including ties at the cutoff."""
    if k >= len(scores):
        return np.argsort(-scores, kind="stable")
    pos = len(scores) - k
    cutoff = np.partition(scores, pos)[pos]
    better = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[: k - len(better)]
    ids = np.concatenate([better, tied])
    return ids[np.argsort(-scores[ids], kind="stable")]


class Index:
    """Reusable index. Row positions refer to the caller's original collection."""

    def __init__(self, encoder, texts):
        if isinstance(texts, str):
            raise TypeError("Pass a list of strings")
        self.encoder = encoder
        self.texts = tuple(texts)
        self.vectors = encoder.encode(self.texts)
        self._validate()

    def _validate(self):
        if not self.texts or not all(
            isinstance(t, str) and t.strip() for t in self.texts
        ):
            raise ValueError("An index needs nonempty texts")
        x = self.vectors
        model = self._fingerprint if self.encoder is None else self.encoder.fingerprint
        width = 1152 if model.startswith("lb-cues-v1:") else 768
        if model.startswith("lb-large-v1:"):
            width = 2816
        if (
            x.shape != (len(self.texts), width)
            or x.dtype != np.float32
            or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4)
        ):
            raise ValueError(
                f"Expected one normalized {width}-dimensional vector per row"
            )
        x.flags.writeable = False
        if self.encoder is not None:
            self._fingerprint = self.encoder.fingerprint
        first = {}
        for i, t in enumerate(self.texts):
            first.setdefault(t, i)
        self._unique = np.fromiter(first.values(), dtype=np.intp)

    def _check(self):
        if self.encoder is None:
            raise ValueError("Load with an encoder for free-text search or saving")
        if self._fingerprint != self.encoder.fingerprint:
            raise ValueError("Encoder changed. Rebuild the index.")

    def save(self, path, *, replace=False):
        self._check()
        path = Path(path)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError("Expected a regular index file")
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"version": 1, "encoder": self.encoder.fingerprint, "texts": self.texts}
        # Keep variable-length UTF-8 data out of the safetensors header.
        data = np.frombuffer(
            json.dumps(meta, ensure_ascii=False).encode(), dtype=np.uint8
        )
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            out = Path(tmp) / "index"
            save_file(
                {"vectors": self.vectors, "metadata": data},
                str(out),
                metadata={"digest": digest(meta, self.vectors)},
            )
            if out.stat().st_size > 2**30:
                raise ValueError(
                    "Index exceeds 1 GiB. Split it into smaller collections."
                )
            out.chmod(0o600)
            if replace:
                out.replace(path)
            else:
                path.hardlink_to(out)

    @classmethod
    def load(cls, encoder, path):
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected an existing regular index file")
        if path.stat().st_size > 2**30:
            raise ValueError("Index exceeds 1 GiB. Split it into smaller collections.")
        try:
            with safe_open(str(path), framework="numpy") as f:
                if (
                    set(f.keys()) != {"metadata", "vectors"}
                    or len(f.get_slice("metadata").get_shape()) != 1
                ):
                    raise ValueError("Unexpected index layout")
                meta = json.loads(f.get_tensor("metadata").tobytes())
                vectors = f.get_tensor("vectors")
                if not isinstance(meta, dict) or set(meta) != {
                    "encoder",
                    "texts",
                    "version",
                }:
                    raise ValueError("Invalid index metadata")
                if (f.metadata() or {}).get("digest") != digest(meta, vectors):
                    raise ValueError("Index checksum mismatch")
        except (SafetensorError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "Cannot read this index. Rebuild it from the original documents."
            ) from exc
        if (
            meta["version"] != 1
            or not isinstance(meta["encoder"], str)
            or (encoder is not None and meta["encoder"] != encoder.fingerprint)
        ):
            raise ValueError("Incompatible index. Rebuild with the selected encoder.")
        if not isinstance(meta["texts"], list) or not meta["texts"]:
            raise ValueError("Invalid text list")
        obj = cls.__new__(cls)
        obj.encoder = encoder
        obj._fingerprint = meta["encoder"]
        obj.texts = tuple(meta["texts"])
        obj.vectors = vectors
        obj._validate()
        if encoder is not None:
            rows = np.linspace(
                0, len(obj.texts) - 1, min(len(obj.texts), 32), dtype=int
            )
            fresh = encoder.encode([obj.texts[i] for i in rows])
            minimum = float(np.min(np.sum(obj.vectors[rows] * fresh, axis=1)))
            if minimum < 0.95:
                warnings.warn(
                    f"Stored vectors differ from the current runtime (minimum sampled cosine {minimum:.3f}). "
                    "Re-encoding in memory. Run letzembed rebuild INPUT OUTPUT to keep a local copy.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                texts = obj.texts
                del obj, vectors
                return cls(encoder, texts)
        return obj

    @classmethod
    def open_vectors(cls, path):
        """Read a precomputed index without downloading or initializing a model."""
        return cls.load(None, path)

    def neighbors(self, row, k=5):
        """Return nearest rows excluding the selected row itself."""
        if type(row) is not int or not 0 <= row < len(self.texts):
            raise ValueError("Row is outside the index")
        if type(k) is not int or k < 1:
            raise ValueError("k must be positive")
        scores = self.vectors @ self.vectors[row]
        scores[row] = -np.inf
        return (
            self._hits(scores, min(k, len(self.texts) - 1)) if len(scores) > 1 else []
        )

    def search(self, query, k=5):
        if type(k) is not int or k < 1:
            raise ValueError("k must be positive")
        self._check()
        scores = self.vectors @ self.encoder.encode([query])[0]
        return self._hits(scores, k)

    def _hits(self, scores, k):
        return [
            {"row": int(i), "text": self.texts[i], "cosine": float(scores[i])}
            for i in top_rows(scores, k)
        ]

    def paraphrase(self, query, reranker, k=5):
        """Shortlist unique alternatives before the more expensive pair scoring."""
        if type(k) is not int or k < 2:
            raise ValueError("Paraphrase search requires k >= 2")
        self._check()
        scores = self.vectors @ self.encoder.encode([query])[0]
        rows = self._unique[top_rows(scores[self._unique], k + 1)]
        candidates = [self.texts[i] for i in rows if self.texts[i] != query][:k]
        return reranker.rank(query, candidates)
