"""Optional frozen multilingual entailment classifier for short candidate lists."""

import json
import os

import numpy as np

from .resources import CACHE, ensure

ROOT = CACHE / "nli"
URL = "https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/resolve/8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c/"
FILES = {
    "config.json": "4e4430c95100d613df80fa01276f231931e1b535557cf62fbb3cc50323e50cca",
    "model.safetensors": "65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e",
    "tokenizer.json": "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810",  # gitleaks:allow tokenizer SHA-256
}


ONNX = "model_quantized.onnx"


def setup(fetch=False, *, quantized=True):
    files = FILES.copy()
    if quantized:
        del files["model.safetensors"]
        files[ONNX] = "27c39e884c14b03cf46cfc5485971b6db70ff330220d93dfe729c63fde43af0e"
    for name, digest in files.items():
        url = URL + ("onnx/" if name == ONNX else "") + name
        ensure(ROOT / name, url, digest, fetch)


class Reranker:
    def __init__(self, device="cpu", *, quantized=True):
        from tokenizers import Tokenizer

        try:
            setup(quantized=quantized)
        except FileNotFoundError as e:
            flag = "" if quantized else " --full"
            raise ValueError(f"Run letzembed setup --rerank{flag} first") from e
        self.tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        self.tok.no_truncation()
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        if (
            config["id2label"]
            != {"0": "entailment", "1": "neutral", "2": "contradiction"}
            or config["type_vocab_size"] != 0
        ):
            raise ValueError("Unexpected NLI configuration")
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.device = device
        self.quantized = quantized
        if quantized:
            if device != "cpu":
                raise ValueError("The ONNX path supports only CPU")
            import onnxruntime as rt

            opts = rt.SessionOptions()
            opts.intra_op_num_threads = min(os.cpu_count() or 1, 4)
            self.model = rt.InferenceSession(
                str(ROOT / ONNX), opts, providers=["CPUExecutionProvider"]
            )
            return
        from transformers.models.deberta_v2.modeling_deberta_v2 import (
            DebertaV2ForSequenceClassification,
        )

        self.model = (
            DebertaV2ForSequenceClassification.from_pretrained(
                str(ROOT), local_files_only=True, use_safetensors=True
            )
            .to(device)
            .eval()
        )
        if self.model.config.id2label != {
            0: "entailment",
            1: "neutral",
            2: "contradiction",
        }:
            raise ValueError("Unexpected NLI label mapping")

    def probabilities(self, tok):
        if self.quantized:
            arrays = {
                "input_ids": [t.ids for t in tok],
                "attention_mask": [t.attention_mask for t in tok],
                "token_type_ids": [t.type_ids for t in tok],
            }
            inputs = {
                k.name: np.array(arrays[k.name], dtype=np.int64)
                for k in self.model.get_inputs()
            }
            logits = self.model.run(None, inputs)[0]
            probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
            return probs / probs.sum(-1, keepdims=True)
        import torch

        with torch.inference_mode():
            ids = torch.tensor([t.ids for t in tok], device=self.device)
            mask = torch.tensor([t.attention_mask for t in tok], device=self.device)
            return (
                self.model(input_ids=ids, attention_mask=mask)
                .logits.softmax(-1)
                .cpu()
                .numpy()
            )

    def scores(self, pairs):
        rows = []
        for pair in pairs:
            if (
                not isinstance(pair, (tuple, list))
                or len(pair) != 2
                or not all(isinstance(t, str) and t.strip() for t in pair)
            ):
                raise ValueError("Expected pairs of nonempty strings")
            a, b = pair
            rows.extend([(a, b), (b, a)])
        if not rows:
            raise ValueError("Expected nonempty pairs")
        z = np.empty(len(rows), dtype=np.float32)
        # Dynamic quantization shares activation ranges between rows.
        # Only the two directions of the same pair may share a batch.
        size = 2 if self.quantized else 16
        for i in range(0, len(rows), size):
            idx = list(range(i, min(i + size, len(rows))))
            tok = self.tok.encode_batch([rows[j] for j in idx])
            if len(tok[0].ids) > 512:
                raise ValueError("NLI inputs exceed 512 tokens")
            probs = self.probabilities(tok)
            if probs.shape != (len(idx), 3):
                raise ValueError("Unexpected NLI output")
            z[idx] = probs[:, 0] - probs[:, 2]
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite NLI scores")
        return z.reshape(-1, 2).mean(1)

    def rank(self, query, candidates):
        """Score alternatives in both directions. Abstain on ties or strong conflict."""
        if isinstance(candidates, str):
            raise TypeError("Pass a list of alternatives")
        options = [t for t in dict.fromkeys(candidates) if t != query]
        if len(options) < 2:
            raise ValueError("Need at least two distinct alternatives to the query")
        scores = self.scores([(query, t) for t in options])
        order = np.argsort(-scores, kind="stable")
        ranked = [{"text": options[i], "score": float(scores[i])} for i in order]
        reason = None
        if ranked[0]["score"] <= -0.9:
            reason = "all_candidates_conflict"
        elif ranked[0]["score"] - ranked[1]["score"] <= 1e-6:
            reason = "tie"
        return {
            "preferred": None if reason else ranked[0]["text"],
            "abstention": reason,
            "ranking": ranked,
        }
