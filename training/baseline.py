"""Reproduce the retrieval projection from the original frozen LaBSE features."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from letzembed.encoder import BASE, FILES
from letzembed.resources import checksum, ensure
from training.prepare import load_partition

SEED = 20270101


def project(x, w):
    y = np.tanh(x @ w[:-1] + w[-1])
    norms = np.linalg.norm(y, axis=1, keepdims=True)
    return y / norms, y, norms


def contrast(x, w, temp):
    """Mean of the row and column cross-entropies. First half pairs with second."""
    z, y, norms = project(x, w)
    a, b = np.split(z, 2)
    logits = (a @ b.T) / temp

    def softmax(v):
        shifted = v - v.max(axis=1, keepdims=True)
        e = np.exp(shifted)
        den = e.sum(axis=1, keepdims=True)
        return e / den, float((np.log(den[:, 0]) - np.diag(shifted)).mean())

    p, l = softmax(logits)
    q, r = softmax(logits.T)
    g = (p + q.T) * 0.5
    g.flat[:: len(g) + 1] -= 1
    g /= len(g) * temp
    dz = np.vstack([g @ b, g.T @ a])
    dy = (dz - z * (dz * z).sum(axis=1, keepdims=True)) / norms
    dh = dy * (1 - y * y)
    result = (l + r) / 2, np.vstack([x.T @ dh, dh.sum(axis=0)])
    return result


def metrics(data, w):
    def vectors(task):
        shape = data[task].shape
        return (
            project(data[task].reshape(-1, w.shape[1]), w)[0]
            .reshape(shape)
            .transpose(1, 0, 2)
        )

    def rate(a, b):
        return float(np.mean((a @ b.T).argmax(axis=1) == np.arange(len(a))))

    en, lb, fr, de = vectors("parallel")
    example, gloss = vectors("gloss")
    mixed = lb + fr + de
    mixed /= np.linalg.norm(mixed, axis=1, keepdims=True)
    return {
        "en_lb": rate(en, lb),
        "fr_lb": rate(fr, lb),
        "de_lb": rate(de, lb),
        "en_multi": rate(en, mixed),
        "en_fr": rate(en, fr),
        "en_de": rate(en, de),
        "gloss": (rate(example, gloss) + rate(gloss, example)) / 2,
    }


def quality(m):
    return (
        0.35 * m["gloss"]
        + 0.25 * m["en_lb"]
        + 0.20 * m["en_multi"]
        + 0.05 * (m["fr_lb"] + m["de_lb"] + m["en_fr"] + m["en_de"])
    )


def batches(train, rng, include_gloss):
    jobs = []
    for task, values in train.items():
        if task == "gloss" and not include_gloss:
            continue
        indexes = rng.permutation(len(values))
        for chunk in np.array_split(indexes, max(1, len(indexes) // 128)):
            x = values[chunk]
            if task == "parallel":
                # Draw each aligned group once, varying the non-LB language.
                other = rng.choice([0, 2, 3], size=len(x), p=[0.5, 0.25, 0.25])
                jobs.append(np.vstack([x[:, 1], x[np.arange(len(x)), other]]))
            else:
                jobs.append(np.vstack([x[:, 0], x[:, 1]]))
    rng.shuffle(jobs)
    return jobs


def fit(train, dev, initial):
    baseline = metrics(dev, initial)
    best = initial.copy()
    history = [{"trial": "base", "epoch": 0, "metrics": baseline}]
    selected = history[0]
    for name, lr, temp, decay, mix in [
        ("parallel", 0.00015, 0.05, 0.003, False),
        ("joint", 0.00015, 0.05, 0.003, True),
        ("joint_soft", 0.0003, 0.08, 0.008, True),
    ]:
        rng = np.random.default_rng(SEED)
        w = initial.copy()
        m = np.zeros_like(w)
        v = np.zeros_like(w)
        step = 0
        for epoch in range(1, 7):
            losses = []
            for x in batches(train, rng, mix):
                step += 1
                loss, g = contrast(x, w, temp)
                g += decay * (w - initial)
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                w -= (
                    lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
                )
                losses.append(loss)
            if not np.isfinite(w).all():
                raise ValueError("Nonfinite projection")
            dev_metrics = metrics(dev, w)
            record = {
                "trial": name,
                "epoch": epoch,
                "lr": lr,
                "temperature": temp,
                "anchor": decay,
                "loss": float(np.mean(losses)),
                "metrics": dev_metrics,
            }
            history.append(record)
            print(name, epoch, round(quality(dev_metrics), 5), dev_metrics, flush=True)
            if quality(dev_metrics) > quality(selected["metrics"]) and all(
                dev_metrics[k] >= baseline[k] - 0.01
                for k in ("en_lb", "en_multi", "en_fr", "en_de")
            ):
                selected = record
                best = w.copy()
    return best, selected, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch the original pinned LaBSE projection",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    path = BASE / "dense.safetensors"
    ensure(path, *FILES[path.name], args.fetch)
    dense = load_file(path)
    initial = np.vstack([dense["linear.weight"].T, dense["linear.bias"]])
    best, selection, history = fit(
        load_partition(args.cache, "train"), load_partition(args.cache, "dev"), initial
    )
    if not selection["epoch"]:
        raise RuntimeError("No candidate passed the development gate")
    out = args.output / "letz-v1.safetensors"
    save_file(
        {"linear.weight": best[:-1].T.copy(), "linear.bias": best[-1].copy()}, str(out)
    )
    report = {
        "selection": selection,
        "history": history,
        "weights_sha256": checksum(out),
    }
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print("Selected", selection, report["weights_sha256"])


if __name__ == "__main__":
    main()
