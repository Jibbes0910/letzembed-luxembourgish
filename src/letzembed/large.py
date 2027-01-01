"""Optional three-encoder Luxembourgish retrieval model."""

import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from .resources import CACHE, ensure, verify

ROOT = Path(__file__).parent / "retrieval"
MANIFEST = "9f18aff00dbb596a585d45091e684133aff9ef0203493a5eb0e1c5f3dafc61e0"
PROJECTIONS = "c3c13b9e0818ae7aa5028ecdff568c3d26040c1f04f6f5d10ae5bed1fae338b2"
V1 = "725e40bcafc63c15537784b384338f88099d90507526e8f83f2c4b371ac1656a"
INSTRUCTION = "Instruct: Identify the main topic of this text.\nQuery: "


def assets(fetch):
    verify(ROOT / "large.json", MANIFEST)
    verify(ROOT / "large.safetensors", PROJECTIONS)
    verify(ROOT / "letz-v1.safetensors", V1)
    manifest = json.loads((ROOT / "large.json").read_text(encoding="utf-8"))
    folders = {}
    for name, item in manifest.items():
        folder = CACHE / "large" / name
        folders[name] = folder
        for filename, (digest, size) in item["files"].items():
            url = f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{filename}"
            try:
                ensure(folder / filename, url, digest, fetch, max_bytes=size)
            except FileNotFoundError as e:
                raise FileNotFoundError(
                    f"Missing {name}/{filename}. Run letzembed setup --large."
                ) from e
    return folders


def project(vectors, weights, name):
    x = (vectors - weights[name + ".mean"]) @ weights[name + ".matrix"]
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 1e-10)):
        raise ValueError("Invalid projection output")
    return x / norm


class LargeEncoder:
    """Encode sentences in 2,816 dimensions. Only setup downloads base models."""

    fingerprint = (
        "lb-large-v1:"
        + hashlib.sha256(
            (MANIFEST + PROJECTIONS + V1 + INSTRUCTION).encode()
        ).hexdigest()
    )

    def __init__(self, *, fetch=False):
        try:
            import torch
            from transformers import BertModel, XLMRobertaModel
        except ImportError as e:
            raise ImportError(
                'Install the torch extra with python -m pip install ".[torch]"'
            ) from e
        roots = assets(fetch)
        self.weights = load_file(ROOT / "large.safetensors")
        self.head = {
            k: torch.from_numpy(v.copy())
            for k, v in load_file(ROOT / "letz-v1.safetensors").items()
        }
        self.branches = []
        for key, name, prefix, weight in [
            ("e5", "multilingual-e5-large", "query: ", 0.4875),
            ("labse", "labse", "", 0.2625),
            ("instruct", "multilingual-e5-large-instruct", INSTRUCTION, 0.25),
        ]:
            root = roots[name]
            tok = Tokenizer.from_file(str(root / "tokenizer.json"))
            tok.no_truncation()
            bert = key == "labse"
            tok.enable_padding(
                pad_id=0 if bert else 1, pad_token="[PAD]" if bert else "<pad>"
            )
            cls = BertModel if bert else XLMRobertaModel
            options = {"attn_implementation": "eager"} if bert else {}
            model = cls.from_pretrained(
                str(root),
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.float32,
                **options,
            ).eval()
            self.branches.append((key, tok, model, prefix, np.sqrt(np.float32(weight))))

    def _batch(self, texts):
        import torch
        from torch.nn import functional as F

        out = []
        with torch.inference_mode():
            for key, tok, model, prefix, scale in self.branches:
                batch = tok.encode_batch([prefix + t for t in texts])
                limit = 256 if key == "labse" else 512
                if len(batch[0].ids) > limit:
                    raise ValueError(
                        f"Input exceeds {key} limit of {limit} tokens including prefix. Split it before encoding."
                    )
                mask = torch.tensor([b.attention_mask for b in batch])
                h = model(
                    input_ids=torch.tensor([b.ids for b in batch]), attention_mask=mask
                ).last_hidden_state
                if key == "labse":
                    x = F.linear(
                        h[:, 0], self.head["linear.weight"], self.head["linear.bias"]
                    ).tanh()
                else:
                    x = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
                out.append(
                    scale * project(F.normalize(x, dim=1).numpy(), self.weights, key)
                )
        return np.concatenate(out, axis=1)

    def encode(self, texts):
        if isinstance(texts, str):
            raise TypeError("Pass a list of strings")
        texts = tuple(texts)
        if not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError("Expected nonempty text")
        if not texts:
            return np.empty((0, 2816), dtype=np.float32)
        return np.vstack(
            [self._batch(texts[i : i + 32]) for i in range(0, len(texts), 32)]
        )

    __call__ = encode
