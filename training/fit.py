"""Hard negative training on verified multilingual and dictionary splits."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from letzembed.resources import checksum
from training.prepare import load_partition

BASE = Path(__file__).resolve().parents[1] / "src/letzembed/retrieval"
SEED = 20270102


def vectors(x, w):
    y = np.tanh(x @ w[:-1] + w[-1])
    norm = np.linalg.norm(y, axis=-1, keepdims=True)
    return y / norm, y, norm


def loss_and_gradient(x, w, temp):
    """Bidirectional InfoNCE with one positive per row."""
    z, y, norm = vectors(x, w)
    a, b = np.split(z, 2)
    scores = (a @ b.T) / temp

    def objective(s):
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        loss = -np.log(p.diagonal()).mean()
        p.flat[:: len(p) + 1] -= 1
        return loss, p

    left, dl = objective(scores)
    right, dr = objective(scores.T)
    g = (dl + dr.T) / (2 * len(a) * temp)
    dz = np.vstack([g @ b, g.T @ a])
    dh = (dz - z * (dz * z).sum(1, keepdims=True)) * (1 - y * y) / norm
    return (left + right) / 2, np.vstack([x.T @ dh, dh.sum(0)])


def measure(data, w):
    def projected(task):
        rows = data[task]
        z = vectors(rows.reshape(-1, 768), w)[0]
        return z.reshape(rows.shape).transpose(1, 0, 2)

    def hits(x, y):
        return int(((x @ y.T).argmax(1) == np.arange(len(x))).sum())

    en, lb, fr, de = projected("parallel")
    ex, gl = projected("gloss")
    return {
        "en_lb": hits(en, lb),
        "de_lb": hits(de, lb),
        "fr_lb": hits(fr, lb),
        "example_gloss": hits(ex, gl),
        "gloss_example": hits(gl, ex),
    }


def neighborhoods(train, initial):
    result = {}
    for task, rows in train.items():
        z = vectors(rows.reshape(-1, 768), initial)[0].reshape(rows.shape).mean(1)
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        blocks = []
        for i in range(0, len(z), 256):
            sims = z[i : i + 256] @ z.T
            blocks.append(np.argsort(-sims, kind="stable")[:, :32])
        result[task] = np.vstack(blocks)
    return result


def batches(train, neighbors, rng, repeats):
    jobs = []
    for task, rows in train.items():
        for _ in range(repeats if task == "gloss" else 1):
            order = []
            seen = set()
            for i in rng.permutation(len(rows)):
                if i in seen:
                    continue
                order.append(i)
                seen.add(i)
                for j in neighbors[task][i]:
                    if j not in seen:
                        order.append(j)
                        seen.add(j)
                        if len(order) % 8 == 0:
                            break
            for ids in np.array_split(order, max(1, len(rows) // 192)):
                x = rows[ids]
                if task == "parallel":
                    other = rng.choice([0, 2, 3], size=len(x), p=[0.5, 0.25, 0.25])
                    jobs.append(np.vstack([x[:, 1], x[np.arange(len(x)), other]]))
                else:
                    jobs.append(np.vstack([x[:, 0], x[:, 1]]))
    rng.shuffle(jobs)
    return jobs


def fit(train, dev, initial):
    baseline = measure(dev, initial)

    def quality(m):
        return (
            sum(
                m[k] / len(dev["parallel" if k.endswith("_lb") else "gloss"]) for k in m
            )
            / 5
        )

    print("baseline", baseline, flush=True)
    history = [{"epoch": 0, "metrics": baseline}]
    selected = history[0]
    best = initial.copy()
    neighbors = neighborhoods(train, initial)
    centered = initial * 0.25
    mean = train["parallel"].mean((0, 1))
    centered[-1] -= 0.25 * (mean @ centered[:-1] + centered[-1])
    for lr, temp, repeats, noise in [
        (0.00012, 0.08, 2, 0),
        (0.00025, 0.1, 3, 0),
        (0.00008, 0.05, 1, 0),
        (0.000015, 0.08, 1, 0.1),
        (0.000025, 0.06, 2, 0.15),
        (0.000005, 0.1, 2, 0.05),
    ]:
        rng = np.random.default_rng(SEED)
        w = initial.copy() if noise == 0 else centered.copy()
        m, v = np.zeros_like(w), np.zeros_like(w)
        step = 0
        for epoch in range(1, 7):
            losses = []
            for x in batches(train, neighbors, rng, repeats):
                if noise:
                    x = (
                        x
                        * (rng.random(x.shape, dtype=np.float32) > noise)
                        / (1 - noise)
                    )
                loss, g = loss_and_gradient(x, w, temp)
                g += 0.005 * (w - (initial if noise == 0 else centered))
                step += 1
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                w -= (
                    lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
                )
                losses.append(loss)
            if not np.isfinite(w).all():
                raise ValueError("Nonfinite projection")
            for mix in (1.0, 0.25, 0.05):
                # Blending controls drift from the initial multilingual space.
                candidate = w if mix == 1 else centered + mix * (w - centered)
                metrics = measure(dev, candidate)
                report = {
                    "fraction": mix,
                    "dropout": noise,
                    "lr": lr,
                    "temperature": temp,
                    "gloss_repeats": repeats,
                    "epoch": epoch,
                    "metrics": metrics,
                    "loss": float(np.mean(losses)),
                }
                history.append(report)
                print(epoch, lr, metrics, round(quality(metrics), 6), flush=True)
                if quality(metrics) > quality(selected["metrics"]) and all(
                    metrics[k] >= baseline[k] - 2 for k in metrics
                ):
                    best = candidate.copy()
                    selected = report
    return best, selected, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    def data(part):
        return load_partition(args.cache, part)

    meta = json.loads((BASE / "training.json").read_text())
    path = BASE / "letz-v1.safetensors"
    if checksum(path) != meta["weights_sha256"]:
        raise ValueError("Incorrect baseline")
    dense = load_file(path)
    initial = np.vstack([dense["linear.weight"].T, dense["linear.bias"]])
    best, choice, history = fit(data("train"), data("dev"), initial)
    print("selected", choice, flush=True)
    if not choice["epoch"]:
        raise RuntimeError("Baseline was strongest on development")
    path = args.output / "candidate.safetensors"
    save_file(
        {"linear.weight": best[:-1].T.copy(), "linear.bias": best[-1].copy()}, str(path)
    )
    test = data("test")
    result = {
        "seed": SEED,
        "initial": meta["weights_sha256"],
        "weights_sha256": checksum(path),
        "selection": choice,
        "history": history,
        "test": {"baseline": measure(test, initial), "candidate": measure(test, best)},
    }
    print(result["test"], flush=True)
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
