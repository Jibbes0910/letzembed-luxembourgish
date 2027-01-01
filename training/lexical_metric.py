"""Fit a shared linear transformation on verified LETZ-SYN training vectors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from evaluation.native_compare import encode_rows, fingerprint, ranks, sample
from letzembed import Encoder
from letzembed.resources import checksum, verify


def transform(x, mean, weight):
    y = (x - mean) @ weight
    norms = np.linalg.norm(y, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid metric output")
    return y / norms


class SynonymEncoder:
    """Load a locally trained transformation and isolate its index space."""

    def __init__(self, directory):
        root = Path(directory)
        report = json.loads((root / "report.json").read_text(encoding="utf-8"))
        path = root / "lexical.safetensors"
        verify(path, report["sha256"])
        self.base = Encoder()
        if self.base.fingerprint != report["encoder"]:
            raise ValueError("Incompatible lexical encoder")
        self.params = load_file(path)
        if {k: v.shape for k, v in self.params.items()} != {
            "mean": (768,),
            "weight": (768, 768),
        }:
            raise ValueError("Wrong lexical parameter dimensions")
        self.fingerprint = hashlib.sha256(
            ("syn-v1" + self.base.fingerprint + report["sha256"]).encode()
        ).hexdigest()

    def encode(self, texts):
        return transform(self.base.encode(texts), **self.params)


def measure(rows, z):
    a, b, c = z.transpose(1, 0, 2)
    labels = {}
    for row, v in zip(rows, z, strict=True):
        labels.setdefault(row[1], v[1])
        labels.setdefault(row[2], v[2])
    ids = {label: i for i, label in enumerate(labels)}
    r = ranks(a @ np.stack(list(labels.values())).T, [ids[row[1]] for row in rows])
    return {
        "queries": len(rows),
        "labels": len(labels),
        "choice": int((np.sum(a * (b - c), axis=1) > 0).sum()),
        "top1": int((r == 1).sum()),
        "top5": int((r <= 5).sum()),
        "mrr": float(np.mean(1 / r)),
    }


def candidates(train):
    # Positive context-word pairs alone estimate a shared subspace. Center
    # context and word columns separately for the cross-covariance estimate.
    a, b, _ = train.transpose(1, 0, 2)
    mean = (a.mean(0) + b.mean(0)) * 0.5
    x = a - a.mean(0)
    y = b - b.mean(0)
    eye = np.eye(len(mean), dtype=np.float32)
    yield "identity", np.zeros_like(mean), eye
    yield "center", mean, eye
    for name, m in [("alignment", x.T @ y), ("residual", -(x - y).T @ (x - y))]:
        values, basis = np.linalg.eigh((m + m.T) * 0.5)
        scale = np.mean(np.abs(values))
        if not scale > 0:
            raise ValueError("Degenerate lexical training set")
        for strength in (0.0625, 0.25, 1.0, 4.0):
            # Shrink noisy or negative eigenvalues toward an identity map.
            if name == "alignment":
                gains = np.sqrt(1 + strength * np.maximum(values, 0) / scale)
            else:
                gains = 1 / np.sqrt(1 + strength * np.maximum(-values, 0) / scale)
            w = (basis * gains) @ basis.T
            for shift in (0.0, 0.5, 1.0):
                yield f"{name}-{strength}-{shift}", mean * shift, w


def fit(train, dev, rows):
    best = None
    log = []
    for name, mean, w in candidates(train):
        scores = measure(rows, transform(dev, mean, w))
        log.append({"method": name, **scores})
        if scores["choice"] >= log[0]["choice"] - 1 and (
            best is None or scores["mrr"] > best[0]
        ):
            best = (scores["mrr"], name, mean, w)
    return best[1:], log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("synonyms", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(
        args.synonyms,
        "de84c4e7b1ea5a13275bd741aead95dddd977cebab70a8b5534414fead8c1645",
    )
    rows = sample(json.loads(args.synonyms.read_text(encoding="utf-8")))
    encoder = Encoder()
    (name, mean, w), history = fit(
        encode_rows(encoder.encode, rows["train"]),
        encode_rows(encoder.encode, rows["dev"]),
        rows["dev"],
    )
    print(name, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "lexical.safetensors"
    save_file(
        {"mean": mean, "weight": w},
        str(path),
        metadata={"encoder": encoder.fingerprint},
    )
    z = encode_rows(encoder.encode, rows["test"])
    result = {
        "encoder": encoder.fingerprint,
        "sha256": checksum(path),
        "splits": {k: fingerprint(r) for k, r in rows.items()},
        "selection": name,
        "development": history,
        "test": {
            "v1": measure(rows["test"], z),
            "selected": measure(rows["test"], transform(z, mean, w)),
        },
    }
    print(result["test"])
    (args.output / "report.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
