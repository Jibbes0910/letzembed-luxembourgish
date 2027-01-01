"""Shared sampling, ranking and paired evaluation utilities."""

import hashlib
import json
import random

import numpy as np

from data.cldr import normalize


def sample(parts):
    return {
        key: random.Random(43).sample(rows, n) if len(rows) > n else rows
        for key, rows in parts.items()
        for n in [1024 if key == "train" else 512]
    }


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def encode_rows(encode, rows):
    texts = sorted({t for row in rows for t in row}, key=lambda t: (len(t), t))
    z = np.vstack([encode(texts[i : i + 32]) for i in range(0, len(texts), 32)])
    if len(z) != len(texts) or not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4):
        raise ValueError("Expected unit vectors")
    table = dict(zip(texts, z, strict=True))
    return np.stack([[table[t] for t in row] for row in rows])


def ranks(scores, target):
    target = np.asarray(target)
    return (scores >= scores[np.arange(len(target)), target, None]).sum(1)


def components(rows):
    parent = list(range(len(rows)))
    seen = {}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        for text in row:
            parent[root(i)] = root(seen.setdefault(normalize(text), i))
    return [root(i) for i in range(len(rows))]


def paired(a, b, groups):
    _, idx = np.unique(groups, return_inverse=True)
    counts = np.bincount(idx)
    delta = np.bincount(idx, weights=a.astype(float) - b)
    draw = np.random.default_rng(43).integers(len(counts), size=(5000, len(counts)))
    ci = np.percentile(100 * delta[draw].sum(1) / counts[draw].sum(1), [2.5, 97.5])
    if a.dtype != bool:
        return {"interval": (ci / 100).round(6).tolist()}
    return {
        "gained": int((a & ~b).sum()),
        "lost": int((~a & b).sum()),
        "interval_pp": ci.round(2).tolist(),
    }


def gold_ranks(scores, positives):
    out = []
    for row, gold in zip(scores, positives, strict=True):
        best = max(row[i] for i in gold)
        wrong = row >= best
        wrong[list(gold)] = False
        out.append(1 + wrong.sum())
    return np.array(out)


def evaluate(task, rows, z, known=None):
    a, b = z[:, 0], z[:, 1]
    result = {}
    if z.shape[1] == 3:
        result["choice"] = np.sum(a * (b - z[:, 2]), axis=1) > 0
    if task == "syn":
        candidates = {}
        for row, v in zip(rows, z, strict=True):
            for i in (1, 2):
                candidates.setdefault(row[i], v[i])
        ids = {label: i for i, label in enumerate(candidates)}
        positives = [{ids[t] for t in labels if t in ids} for labels in known]
        if any(ids[r[1]] not in gold for r, gold in zip(rows, positives, strict=True)):
            raise ValueError("Missing annotated synonym")
        rank = gold_ranks(a @ np.stack(list(candidates.values())).T, positives)
        result.update(top1=rank == 1, top5=rank <= 5, mrr=1 / rank)
        # Average over every nonidentity cyclic shift of the contexts.
        margins = a @ (b - z[:, 2]).T
        result["unpaired_choice"] = (
            (margins > 0).sum(0) - (margins.diagonal() > 0)
        ) / (len(a) - 1)
    if task == "speech":
        result = matching(a @ b.T)
    return result


def matching(sim):
    result = {}
    for direction, s in (("forward", sim), ("reverse", sim.T)):
        rank = ranks(s, np.arange(len(s)))
        result[direction] = rank == 1
        result[direction + "_top5"] = rank <= 5
    return result


def character(rows):
    from data.cldr import grams

    a, b = ([grams(normalize(r[i])) for r in rows] for i in (0, 1))
    return matching(np.array([[len(x & y) / len(x | y) for y in b] for x in a]))
