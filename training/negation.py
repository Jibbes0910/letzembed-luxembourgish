"""Fit independent sentence embeddings on verified NevIR contrast pairs."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from data.cldr import conflicts, normalize
from evaluation.native_compare import fingerprint
from letzembed.resources import verify

FILES = {
    "test": "5eb79ec32e82ff17ef6c2f47b75baca182013053ed74672d426bbc338af05d67",
    "validation": "01915fa27134ceb0439abd61a7427bddf5b3be6356aaac962bef6520ab446ae4",
    "train": "341a291bc603b8d70393568dcba939bffb8da699cced300f14ebddc94510a03d",
}
LAYERS = (6, 9, 11, 12, "cls")


def load(folder):
    data = {}
    for part, digest in FILES.items():
        path = folder / (part + ".jsonl")
        verify(path, digest)
        records = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        data[part] = [[r[k] for k in ("q1", "q2", "doc1", "doc2")] for r in records]
    return data


def isolate(data):
    previous = []
    kept = {}
    for part in FILES:
        rows = data[part]
        blocked = (
            conflicts(
                {normalize(t) for r in rows for t in r}, {"held": {"eval": previous}}
            )
            if previous
            else set()
        )
        kept[part] = [
            i
            for i, r in enumerate(rows)
            if all(normalize(t) not in blocked for t in r)
            and (part == "test" or (r[0] != r[1] and r[2] != r[3]))
        ]
        previous.extend(rows)
    return kept


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError("Invalid vector")
    return x / length


def margins(z):
    if z.shape[1] == 3:
        return np.sum(z[:, 0] * (z[:, 1] - z[:, 2]), -1)[:, None]
    return np.sum(z[:, :2] * (z[:, 2] - z[:, 3])[:, None], -1) * [1, -1]


def score(z):
    m = margins(z)
    return dict(
        pairs=int((m > 0).all(1).sum()),
        choices=int((m > 0).sum()),
        ties=int((m == 0).sum()),
    )


def directions(x):
    a = unit(x[:, 0] - x[:, 1])
    b = unit(x[:, 2] - x[:, 3])
    cross = a.T @ b
    values, basis = np.linalg.eigh(cross + cross.T)
    return values[::-1], basis[:, ::-1]


def project(x, mean, weight):
    return unit((x - mean) @ weight)


def options(x):
    mean = x.mean((0, 1))
    identity = np.eye(len(mean), dtype=np.float32)
    yield "raw", np.zeros_like(mean), identity
    yield "center", mean, identity
    for mode in ("plain", "normalized", "whiten"):
        start = identity
        if mode == "whiten":
            common = (x[:, ::2] + x[:, 1::2]).reshape(-1, len(mean)) * 0.5 - mean
            ev, e = np.linalg.eigh(common.T @ common)
            start = (e / np.sqrt(np.maximum(ev, 0) + 0.1 * ev.mean())) @ e.T
        features = (x - mean) @ start
        values, basis = directions(unit(features) if mode == "normalized" else features)
        for k in (4, 16, 64, 128, 256):
            if k > len(values) or values[k - 1] <= 0:
                continue
            w = start @ basis[:, :k]
            yield f"{mode}-{k}", mean, w
            yield f"{mode}-{k}-scaled", mean, w * np.sqrt(values[:k])


def grid(train, dev):
    for i, layer in enumerate(LAYERS):
        for name, mean, w in options(train[:, :, i]):
            yield (layer, name), score(project(dev[:, :, i], mean, w))


def fit(train, dev, groups):
    ids = sorted(set(groups))
    random.Random(43).shuffle(ids)
    cv = {}
    for fold in range(4):
        idx = np.isin(groups, ids[fold::4])
        for key, s in grid(train[~idx], train[idx]):
            cv.setdefault(key, []).append(s)

    def quality(records):
        return tuple(sum(s[k] for s in records) for k in ("pairs", "choices"))

    # Within each layer, nominate one candidate using only training folds.
    nominees = [
        max(
            (k for k in cv if k[0] == layer and len(cv[k]) == 4),
            key=lambda k: quality(cv[k]),
        )
        for layer in LAYERS
    ]
    dev_scores = {k: v for k, v in grid(train, dev) if k in nominees or k[1] == "raw"}
    best = max(dev_scores, key=lambda k: quality([dev_scores[k]]))
    i = LAYERS.index(best[0])
    _, mean, w = next(t for t in options(train[:, :, i]) if t[0] == best[1])
    log = [
        dict(layer=k[0], method=k[1], folds=cv[k], development=v)
        for k, v in dev_scores.items()
    ]
    return (i, mean, w, best), log


def clusters(folder, part, rows):
    from evaluation.native_compare import components

    path = folder / (part + ".jsonl")
    verify(path, FILES[part])
    ids = [
        json.loads(line)["id"].split("-")[0]
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    # Keep related questions together even if no complete sentence repeats.
    tags = {k: "group" + "".join(chr(97 + int(v)) for v in k) for k in set(ids)}
    return components([[*r, tags[k]] for r, k in zip(rows, ids, strict=True)])


def features(model, texts):
    import torch

    if (
        not texts
        or isinstance(texts, str)
        or not all(isinstance(t, str) and t.strip() for t in texts)
    ):
        raise ValueError("Expected nonempty sentences")
    items = sorted(set(texts), key=lambda t: (len(t), t))
    with torch.inference_mode():
        vectors = {}
        for i in range(0, len(items), 20):
            batch = items[i : i + 20]
            tok = model.tok.encode_batch(batch)
            mask = torch.tensor([k.attention_mask for k in tok])
            if mask.shape[1] > 512:
                raise ValueError("Over 512 tokens")
            out = model.model.deberta(
                input_ids=torch.tensor([k.ids for k in tok]),
                attention_mask=mask,
                output_hidden_states=True,
            )
            layers = [
                (out.hidden_states[l] * mask[:, :, None]).sum(1)
                / mask.sum(1, keepdim=True)
                for l in LAYERS[:-1]
            ]
            layers.append(out.last_hidden_state[:, 0])
            z = torch.stack(layers, 1).numpy()
            vectors.update(zip(batch, z, strict=True))
    return np.stack([vectors[t] for t in texts])


def encode_features(model, rows):
    return features(model, [t for row in rows for t in row]).reshape(
        len(rows), len(rows[0]), len(LAYERS), 768
    )


def compare(models, groups):
    from evaluation.native_compare import paired

    hits = {k: margins(z) > 0 for k, z in models.items()}
    out = {
        "n": len(groups),
        "groups": len(set(groups)),
        "scores": {k: score(z) for k, z in models.items()},
        "changes": {},
    }
    for key, h in hits.items():
        if key == "selected":
            continue
        out["changes"][key] = paired(hits["selected"].all(1), h.all(1), groups)
    return out


def save(directory, layer, mean, w):
    from safetensors.numpy import save_file

    from letzembed.resources import checksum

    path = directory / "negation.safetensors"
    save_file(
        {
            "mean": mean,
            "weight": np.ascontiguousarray(w),
            "layer": np.array([layer], dtype=np.int64),
        },
        str(path),
    )
    return checksum(path)


class ContrastEncoder:
    """Experimental sentence encoder for focused comparisons of near duplicates."""

    def __init__(self, directory):
        from safetensors.numpy import load_file

        from letzembed.inference import FILES as MODEL
        from letzembed.inference import Reranker

        directory = Path(directory)
        path = directory / "negation.safetensors"
        digest = json.loads((directory / "report.json").read_text(encoding="utf-8"))[
            "sha256"
        ]
        verify(path, digest)
        params = load_file(path)
        self.mean = params["mean"]
        self.w = params["weight"]
        self.i = int(params["layer"].item())
        if (
            self.mean.shape != (768,)
            or self.w.ndim != 2
            or self.w.shape[0] != 768
            or not 1 <= self.w.shape[1] <= 768
            or self.i not in range(len(LAYERS))
        ):
            raise ValueError("Invalid contrast projection")
        self.fingerprint = fingerprint(["contrast-v1", MODEL, digest])
        self.model = Reranker(quantized=False)

    def encode(self, texts):
        x = features(self.model, texts)[:, self.i]
        z = project(x, self.mean, self.w)
        # Match the index width while preserving every dot product.
        return np.pad(z, ((0, 0), (0, 768 - z.shape[1])))


def experiment(folder, output):
    import torch

    from letzembed.inference import Reranker

    torch.set_num_threads(4)
    raw = load(folder)
    kept = isolate(raw)
    model = Reranker(quantized=False)
    groups = clusters(folder, "train", raw["train"])
    x = {}
    for part in ("train", "validation"):
        x[part] = encode_features(model, raw[part])[kept[part]]
    (i, mean, w, best), log = fit(
        x["train"], x["validation"], [groups[j] for j in kept["train"]]
    )
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "selection": best,
        "development": log,
        "sha256": save(output, i, mean, w),
        "partitions": {
            k: {"n": len(ids), "sha256": fingerprint([raw[k][j] for j in ids])}
            for k, ids in kept.items()
        },
    }
    print("Selected", best, flush=True)

    def predict(rows):
        z = encode_features(model, rows)[:, :, i]
        return {"raw": unit(z), "selected": project(z, mean, w)}

    test = raw["test"]
    vectors = predict(test)
    group = clusters(folder, "test", test)
    report["test"] = compare(vectors, group)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        from letzembed.resources import ensure

        args.data.mkdir(parents=True, exist_ok=True)
        for part, digest in FILES.items():
            name = part + ".jsonl"
            ensure(
                args.data / name,
                "https://huggingface.co/datasets/orionweller/NevIR/resolve/6263585072ce3b435ed09658613553fbf4e74184/"
                + name,
                digest,
                True,
            )
    experiment(args.data, args.output)


if __name__ == "__main__":
    main()
