"""Distill a fixed multilingual entailment margin on dictionary training pairs."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from letzembed import Reranker
from letzembed.inference import URL
from letzembed.resources import checksum
from training.fit import BASE, measure, vectors
from training.prepare import load_partition, prepare

SEED = 20270103


def baseline():
    meta = json.loads((BASE / "training.json").read_text(encoding="utf-8"))
    path = BASE / "letz-v1.safetensors"
    if checksum(path) != meta["weights_sha256"]:
        raise ValueError("Unexpected projection")
    dense = load_file(path)
    return np.vstack([dense["linear.weight"].T, dense["linear.bias"]])


def check_glosses(texts):
    keys = [
        re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", gloss).casefold()).strip()
        for _, gloss in texts
    ]
    if not all(keys) or len(set(keys)) != len(texts):
        raise ValueError("Empty or duplicate normalized training explanation")


def alternatives(x, w):
    """Choose one challenging alternative explanation for each dictionary example."""
    z = vectors(x.reshape(-1, x.shape[-1]), w)[0].reshape(x.shape)
    sim = z[:, 0] @ z[:, 1].T
    np.fill_diagonal(sim, -np.inf)
    return sim.argmax(axis=1)


def teach(texts, other):
    model = Reranker()
    pairs = [
        (row[0], texts[j][1]) for i, row in enumerate(texts) for j in (i, other[i])
    ]
    scores = []
    for start in range(0, len(pairs), 128):
        scores.append(model.scores(pairs[start : start + 128]))
        print("Teacher pairs scored", start + len(scores[-1]), flush=True)
    return np.concatenate(scores).reshape(-1, 2)


def targets(scores, mode):
    """Keep the original pairing preferred even if the classifier disagrees."""
    if mode == "hard":
        return np.ones(len(scores), dtype=np.float32)
    if mode == "shuffled":
        scores = np.random.default_rng(SEED).permutation(scores)
    elif mode != "teacher":
        raise ValueError("Unknown supervision type")
    margin = scores[:, 0] - scores[:, 1]
    return 0.75 + 0.25 / (1 + np.exp(-margin / 0.5))


def objective(batch, w, target):
    """Cross entropy over two cosine scores and its projection gradient."""
    x = batch.reshape(-1, batch.shape[-1])
    z, y, norm = vectors(x, w)
    a, b, c = z.reshape(len(batch), 3, -1).transpose(1, 0, 2)
    margin = (a * (b - c)).sum(axis=1) / 0.08
    loss = np.logaddexp(0, margin) - target * margin
    p = 1 / (1 + np.exp(-margin))
    g = (p - target) / (0.08 * len(batch))
    dz = (g[:, None, None] * np.stack((b - c, a, -a), axis=1)).reshape(z.shape)
    dh = (dz - z * (dz * z).sum(1, keepdims=True)) * (1 - y * y) / norm
    return float(loss.mean()), np.vstack([x.T @ dh, dh.sum(0)])


def epochs(x, initial, target, lr):
    w = initial.copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    rng = np.random.default_rng(SEED)
    step = 0
    for _ in range(5):
        losses = []
        for ids in np.array_split(rng.permutation(len(x)), 16):
            loss, grad = objective(x[ids], w, target[ids])
            grad += 0.01 * (w - initial)
            step += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad**2
            w -= lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
            losses.append(loss)
        if not np.isfinite(w).all():
            raise ValueError("Nonfinite projection")
        yield w, float(np.mean(losses))


def quality(m, dev):
    return float(
        np.mean(
            [
                v / len(dev["parallel" if k.endswith("_lb") else "gloss"])
                for k, v in m.items()
            ]
        )
    )


def fit(x, initial, dev, scores):
    """Run the same development search for the student and each control."""
    baseline_dev = measure(dev, initial)
    zero = {"epoch": 0, "dev": baseline_dev, "mean": quality(baseline_dev, dev)}
    models = {"v1": initial}
    choices = {}
    trials = {}
    for mode in ("student", "hard", "shuffled"):
        target = targets(scores, "teacher" if mode == "student" else mode)
        selection = zero
        best = initial
        history = [zero]
        for lr in (1e-5, 4e-5, 1.2e-4):
            for epoch, (w, loss) in enumerate(epochs(x, initial, target, lr), 1):
                m = measure(dev, w)
                report = {
                    "lr": lr,
                    "epoch": epoch,
                    "loss": loss,
                    "dev": m,
                    "mean": quality(m, dev),
                }
                history.append(report)
                if report["mean"] > selection["mean"]:
                    selection = report
                    best = w.copy()
        models[mode] = best
        choices[mode] = selection
        trials[mode] = history
    return models, {
        "baseline_dev": baseline_dev,
        "selection": choices,
        "history": trials,
        "relative_weight_change": {
            k: float(np.linalg.norm(w - initial) / np.linalg.norm(initial))
            for k, w in models.items()
        },
    }


def flips(reference, current, expected):
    return {
        "changed": int(np.count_nonzero(reference != current)),
        "gained": int(
            np.count_nonzero((reference != expected) & (current == expected))
        ),
        "lost": int(np.count_nonzero((reference == expected) & (current != expected))),
    }


def retrieval(data, models):
    """Compare top-1 row identifiers on the same query order for every model."""

    def predict(w):
        def z(task):
            x = data[task]
            return vectors(x.reshape(-1, 768), w)[0].reshape(x.shape).transpose(1, 0, 2)

        en, lb, fr, de = z("parallel")
        ex, gl = z("gloss")
        return {
            k: (a @ b.T).argmax(axis=1)
            for k, a, b in [
                ("en_lb", en, lb),
                ("de_lb", de, lb),
                ("fr_lb", fr, lb),
                ("example_gloss", ex, gl),
                ("gloss_example", gl, ex),
            ]
        }

    preds = {k: predict(w) for k, w in models.items()}
    totals = {
        k: {
            task: int(np.count_nonzero(p == np.arange(len(p))))
            for task, p in group.items()
        }
        for k, group in preds.items()
    }
    changes = {
        k: {
            task: flips(preds["v1"][task], p, np.arange(len(p)))
            for task, p in group.items()
        }
        for k, group in preds.items()
        if k != "v1"
    }
    return totals, changes


def run(cache, output, rows, scores, other, initial):
    dev = load_partition(cache, "dev")
    x = np.concatenate([rows, rows[other, 1:]], axis=1)
    models, report = fit(x, initial, dev, scores)
    print("Selected", report["selection"], flush=True)
    save_file(
        {
            "linear.weight": models["student"][:-1].T.copy(),
            "linear.bias": models["student"][-1].copy(),
        },
        str(output / "student.safetensors"),
    )
    report["seed"] = SEED
    report["weights_sha256"] = checksum(output / "student.safetensors")
    report["initial_sha256"] = checksum(BASE / "letz-v1.safetensors")
    report["teacher"] = {
        "source": URL,
        "backend": "quantized ONNX",
        "pair_count": int(scores.size),
        "aligned_preferred": int((scores[:, 0] > scores[:, 1]).sum()),
        "ties": int((scores[:, 0] == scores[:, 1]).sum()),
        "scores_sha256": hashlib.sha256(scores.tobytes()).hexdigest(),
    }
    test = load_partition(cache, "test")
    report["test"], report["changes_vs_v1"] = retrieval(test, models)
    print(report["test"])
    (output / "distill-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    initial = baseline()
    rows = load_partition(args.cache, "train")["gloss"]
    texts = prepare(args.cache)["gloss"]["train"]
    check_glosses(texts)
    if rows.shape != (len(texts), 2, 768) or not np.isfinite(rows).all():
        raise ValueError("Unexpected dictionary feature cache")
    other = alternatives(rows, initial)
    scores = teach(texts, other)
    run(args.cache, args.output, rows, scores, other, initial)


if __name__ == "__main__":
    main()
