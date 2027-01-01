"""Local multilingual search using pinned LaBSE weights."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as rt
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from .resources import CACHE, ensure, verify

BASE = CACHE / "labse"
MODEL = "https://huggingface.co/Xenova/LaBSE/resolve/147002d501fc76ecd313c631999ea796520fea74/"
FILES = {
    "model.onnx": (
        MODEL + "onnx/model_quantized.onnx",
        "2d209704455c8e5718dbef9c46ca22c823eb35256b74b4122d90845310c7ef82",
    ),
    "tokenizer.json": (
        MODEL + "tokenizer.json",
        "09216b42d2697b7b4a26ac05ff09ba8bf52dc19b896c5ceee8bbff9f39055322",
    ),
    "dense.safetensors": (
        "https://huggingface.co/sentence-transformers/LaBSE/resolve/836121a0533e5664b21c7aacc5d22951f2b8b25b/2_Dense/model.safetensors",
        "f866c945fa2147ce4940c8ead0b4b20af4217e0f4664bd35f41c2a0967c4fe77",
    ),
}


def fingerprint():
    return json.dumps([FILES, "cls-tanh-l2-256-f16-v1"], sort_keys=True)


class Encoder:
    def __init__(self, projection="retrieval", *, fetch=False):
        if projection != "retrieval":
            raise ValueError("Unknown projection")
        self.projection = projection
        for name, (url, digest) in FILES.items():
            if name != "dense.safetensors":
                ensure(BASE / name, url, digest, fetch)
        self.tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
        self.tok.enable_padding(pad_id=self.tok.token_to_id("[PAD]"), pad_token="[PAD]")
        self.tok.no_truncation()
        root = Path(__file__).parent / projection
        meta = json.loads((root / "training.json").read_text(encoding="utf-8"))
        if meta["base"] != json.loads(fingerprint()):
            raise ValueError("Incompatible projection")
        weights = root / "letz-v1.safetensors"
        verify(weights, meta["weights_sha256"])
        self.dense = load_file(weights)
        for k, shape in (("linear.weight", (768, 768)), ("linear.bias", (768,))):
            a = self.dense[k]
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError("Invalid projection weights")
        self.fingerprint = hashlib.sha256(
            (fingerprint() + meta["weights_sha256"] + "single-f32-v1").encode()
        ).hexdigest()
        self.model = self.session(BASE / "model.onnx")

    def session(self, path):
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = min(os.cpu_count() or 1, 6)
        return rt.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def encode(self, texts):
        """Return unit vectors, encoding singly to isolate dynamic quantization."""
        if isinstance(texts, str):
            raise TypeError("Pass a list of strings")
        texts = tuple(texts)
        vectors = np.empty((len(texts), 768), np.float32)
        first = {}
        for i, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Expected nonempty text")
            j = first.setdefault(text, i)
            vectors[i] = vectors[j] if j < i else self._encode([text])[0]
        return vectors

    __call__ = encode

    def features(self, texts):
        """Frozen transformer outputs before the trainable projection."""
        return self.model.run(None, self.inputs(texts))[0][:, 0].copy()

    def inputs(self, texts):
        if isinstance(texts, str) or not texts:
            raise ValueError("Expected a nonempty collection of sentences")
        batch = self.tok.encode_batch(texts)
        if len(batch[0].ids) > 256:
            raise ValueError(
                "Input exceeds the 256-token limit. Split it before encoding."
            )
        inputs = {
            name: np.asarray([getattr(e, key) for e in batch], dtype=np.int64)
            for name, key in (
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            )
        }
        return inputs

    def _encode(self, texts):
        cls = self.features(texts)
        out = np.tanh(cls @ self.dense["linear.weight"].T + self.dense["linear.bias"])
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("Invalid embedding")
        return out / norms
